"""Block-tridiagonal covariances: the class, its numerics and a campaign with one.

The numerics are compared with dense matrices of a short record. A dense matrix
here is (K N, K N): channel by channel, then in time order or, on a WDM grid, in
the order of the raveled coefficient array.
"""

import pickle
from copy import deepcopy

import numpy as np
import pytest
from domania.wilson.grid import cells
from domania.wilson.matrix import build_W
from scipy.sparse import csr_array

from _campaign import fresh_output_path
from conftest import white_covariance
from enchilada import (
    BlockState,
    BlockTridiagonalCovariance,
    Covariance,
    FixedNoiseBlock,
    Grid,
    L2Data,
    WDMGrid,
    Wheel,
    transform,
)
from enchilada.testing import check_block

N, FS = 256, 0.5
SHAPES = [(8, 32), (32, 8), (2, 128)]
CHANNELS = ("A", "E", "T")


# ---- dense matrices to compare with -------------------------------------------


def grid_of(shape):
    nf, nt = shape
    wdm_grid = WDMGrid(num_frequency_divisions=nf, num_time_divisions=nt)
    return Grid("wdm", nf * nt, FS, wdm_grid)


def spectra(count, n=N):
    """Per-bin channel matrices (K, K, bins) with complex cross terms."""
    f = np.linspace(0.0, 1.0, n // 2 + 1)
    c = np.zeros((count, count, f.size), dtype=complex)
    for a in range(count):
        c[a, a] = (1.0 + a) * (1.0 + 4.0 / (1.0 + (f / 0.15) ** 2))
    for a in range(count):
        for b in range(a + 1, count):
            phase = np.exp(1j * np.pi * (3 * a + 5 * b) * f * (1 - f))
            c[a, b] = -0.4 * np.sqrt(c[a, a] * c[b, b]) * phase
            c[a, b, [0, -1]] = c[a, b, [0, -1]].real
            c[b, a] = c[a, b].conj()
    return c.real if count == 1 else c


def in_time(c):
    """The covariance of the samples: the inverse rfft of c / (N dt^2) at t - s."""
    lags = np.fft.irfft(c, n=N, axis=-1) * FS**2 / N
    gap = (np.arange(N)[:, None] - np.arange(N)) % N
    return lags[..., gap].swapaxes(1, 2).reshape(len(c) * N, len(c) * N)


def slowly_varying(c):
    """`in_time(c)` with each channel's gain varying once over the record."""
    t = np.arange(N) / N
    gains = [1.0 + 0.3 * np.cos(2 * np.pi * t + a) for a in range(len(c))]
    return in_time(c) * np.outer(gains, gains)


def forward(shape, count):
    """W with w = W x for every channel; W W^T is dt times the identity."""
    return np.kron(np.eye(count), build_W(*shape, 1.0 / FS))


def band_positions(grid, count):
    position = np.arange(grid.num_time_samples).reshape(grid.wdm_grid.array_shape)
    for m in range(grid.wdm_grid.num_frequency_divisions + 1):
        one = position[grid.wdm_grid.band_index(m)]
        yield np.concatenate([a * grid.num_time_samples + one for a in range(count)])


def from_dense(matrix, shape, cutoff=0.0):
    """The block-tridiagonal part of a dense matrix on a WDM grid."""
    grid, count = grid_of(shape), len(matrix) // N
    rows = list(band_positions(grid, count))
    bands = (
        (matrix[np.ix_(m, m)], None if after is None else matrix[np.ix_(m, after)])
        for m, after in zip(rows, [*rows[1:], None], strict=True)
    )
    return BlockTridiagonalCovariance.from_bands(
        bands, channel_names=CHANNELS[:count], grid=grid, cutoff=cutoff
    )


def dense(covariance):
    count, n = len(covariance.channel_names), covariance.grid.num_time_samples
    rows = list(band_positions(covariance.grid, count))
    out = np.zeros((count * n, count * n))
    for m, matrix in zip(rows, covariance.same_band, strict=True):
        out[np.ix_(m, m)] = matrix.toarray()
    for m, after, matrix in zip(rows, rows[1:], covariance.next_band, strict=False):
        out[np.ix_(m, after)] = matrix.toarray()
        out[np.ix_(after, m)] = matrix.toarray().T
    return out


def stationary(c, shape, cutoff=0.0):
    names, grid = CHANNELS[: len(c)], Grid("frequency", N, FS)
    return BlockTridiagonalCovariance.stationary(
        Covariance(c, channel_names=names, grid=grid),
        num_frequency_divisions=shape[0],
        cutoff=cutoff,
    )


def assert_close(actual, expected, tolerance=1e-12):
    """Agreement relative to the cells' standard deviations."""
    sd = np.sqrt(np.diag(expected))
    assert np.max(np.abs(actual - expected) / np.outer(sd, sd)) < tolerance


# ---- numerics -----------------------------------------------------------------


# Every shape, with one channel (a real spectrum) once and three channels otherwise.
@pytest.mark.parametrize(
    ("shape", "count"), [(SHAPES[0], 1), (SHAPES[1], 3), (SHAPES[2], 3)]
)
class TestNumerics:
    def test_stationary_noise(self, shape, count):
        c, w = spectra(count), forward(shape, count)
        built = stationary(c, shape)
        assert_close(dense(built), w @ in_time(c) @ w.T)
        np.testing.assert_allclose(
            transform(built, "frequency").blocks, c, rtol=0, atol=1e-12 * abs(c).max()
        )
        assert transform(built, "wdm", num_frequency_divisions=shape[0]) is built
        zero_lag = in_time(c).reshape(count, N, count, N)[:, 0, :, 0]
        np.testing.assert_allclose(
            transform(built, "time").blocks,
            np.broadcast_to(zero_lag[..., None], (count, count, N)),
            rtol=0,
            atol=1e-12 * abs(zero_lag).max(),
        )

    def test_to_another_wdm_grid(self, shape, count):
        """To finer and to coarser bands: each shape moves to the next one."""
        target = SHAPES[(SHAPES.index(shape) + 1) % len(SHAPES)]
        truth = slowly_varying(spectra(count))
        w, w_target = forward(shape, count), forward(target, count)
        moved = transform(
            from_dense(w @ truth @ w.T, shape),
            "wdm",
            num_frequency_divisions=target[0],
        )
        assert moved.grid == grid_of(target)
        expected = dense(from_dense(w_target @ truth @ w_target.T, target))
        assert_close(dense(moved), expected)

    def test_to_frequency_and_time(self, shape, count):
        truth, w = slowly_varying(spectra(count)), forward(shape, count)
        dft = np.fft.rfft(np.eye(N), axis=0) / FS
        blocks = truth.reshape(count, N, count, N)
        bins = np.einsum("kt,atbs,ks->abk", dft, blocks, dft.conj(), optimize=True)
        given = from_dense(w @ truth @ w.T, shape)
        result = transform(given, "frequency")
        np.testing.assert_allclose(
            result.blocks, bins, rtol=0, atol=1e-12 * abs(bins).max()
        )
        np.testing.assert_array_equal(
            transform(given, "time").blocks,
            transform(given.to_diagonal(), "time").blocks,
        )


def test_a_matrix_with_no_structure_is_mapped_linearly():
    """No approximation but the cut to neighbouring bands: T C T^T."""
    noise = np.random.default_rng(4).standard_normal((2 * N, 2 * N)) / N
    c = from_dense(np.eye(2 * N) + noise + noise.T, (8, 32))
    t = forward((32, 8), 2) @ forward((8, 32), 2).T * FS
    moved = transform(c, "wdm", num_frequency_divisions=32)
    assert_close(dense(moved), dense(from_dense(t @ dense(c) @ t.T, (32, 8))))


def test_the_sign_of_a_delay():
    """Channel E is A five samples late, built without any spectrum formula."""
    one = in_time(spectra(1)) + 0.1 * np.eye(N)
    late = np.roll(one, 5, axis=1)  # E[A(t) A(s - 5)]
    truth = np.block([[one, late], [late.T, one]]) + 1e-3 * np.eye(2 * N)
    own = spectra(1)[0, 0] + 0.1 * N / FS**2
    cross = own * np.exp(2j * np.pi * np.arange(N // 2 + 1) * 5 / N)
    cross[[0, -1]] = cross[[0, -1]].real
    extra = 1e-3 * N / FS**2
    c = np.array([[own + extra, cross], [cross.conj(), own + extra]])
    w = forward((8, 32), 2)
    assert_close(dense(stationary(c, (8, 32))), w @ truth @ w.T)
    with pytest.raises(AssertionError):  # the conjugate would be an advance
        assert_close(dense(stationary(c.conj(), (8, 32))), w @ truth @ w.T, 0.05)


def test_the_cutoff_drops_small_correlations():
    c, cutoff = spectra(3), 1e-3
    whole = dense(stationary(c, (8, 32)))
    sd = np.sqrt(np.diag(whole))
    kept = np.where(np.abs(whole) > cutoff * np.outer(sd, sd), whole, 0.0)
    assert 0 < np.count_nonzero(kept) < 0.5 * np.count_nonzero(whole)
    built = stationary(c, (8, 32), cutoff)
    np.testing.assert_array_equal(dense(built), kept)
    np.testing.assert_allclose(
        dense(from_dense(whole, (8, 32), cutoff)), kept, rtol=1e-12
    )
    moved = transform(built, "wdm", num_frequency_divisions=32)
    sd = np.sqrt(np.diag(dense(moved)))
    small = np.abs(dense(moved)) <= cutoff * np.outer(sd, sd)
    assert not dense(moved)[small].any()


# ---- the class ----------------------------------------------------------------


def example(scale=1.0, cutoff=0.0):
    return stationary(scale * spectra(2), (8, 32), cutoff)


def rebuilt(covariance, **changes):
    fields = ("same_band", "next_band", "channel_names", "grid")
    values = {name: getattr(covariance, name) for name in fields}
    return BlockTridiagonalCovariance(**{**values, **changes})


def test_band_index_agrees_with_domania():
    wdm_grid = grid_of((8, 32)).wdm_grid
    band, column = cells(8, 32)
    for m in range(9):
        where = wdm_grid.band_index(m)
        assert np.all(band[where] == m)
        assert np.all(np.diff(column[where]) > 0)
    with pytest.raises(ValueError, match="band must be 0 to 8"):
        wdm_grid.band_index(9)


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        ("same_band", lambda m: m.toarray()),
        ("next_band", lambda m: m.astype(np.float32)),
        ("same_band", lambda m: m[:-1]),  # noqa: FURB118 - clearer than itemgetter
        ("next_band", lambda m: np.nan * m),
    ],
)
def test_a_wrong_matrix_is_refused(name, replacement):
    matrices = list(getattr(example(), name))
    matrices[1] = replacement(matrices[1])
    with pytest.raises(ValueError, match=rf"{name}\[1\] must be a finite float64"):
        rebuilt(example(), **{name: matrices})


def test_wrong_settings_are_refused():
    with pytest.raises(ValueError, match="next_band must have 8 matrices, got 0"):
        rebuilt(example(), next_band=())
    with pytest.raises(ValueError, match="needs a WDM grid"):
        rebuilt(example(), grid=Grid("time", N, FS))
    with pytest.raises(ValueError, match="must be on a frequency grid"):
        BlockTridiagonalCovariance.stationary(
            example().to_diagonal(), num_frequency_divisions=8
        )


@pytest.mark.parametrize(
    "cell, value, match",
    [
        ((3, 3), 0.0, "positive variances"),
        ((3, 3), -1.0, "positive variances"),
        ((3, 4), 0.1, "symmetric"),
    ],
)
def test_variances_and_symmetry_are_checked(cell, value, match):
    matrices = list(example().same_band)
    changed = matrices[2].toarray()
    changed[cell] = value
    matrices[2] = csr_array(changed)
    with pytest.raises(ValueError, match=rf"same_band\[2\] must .*{match}"):
        rebuilt(example(), same_band=matrices)


def test_the_arrays_are_shared_and_read_only():
    given = [m.copy() for m in example().same_band]
    covariance = rebuilt(example(), same_band=given)
    assert covariance.same_band[1].data is given[1].data
    for name in ("data", "indices", "indptr"):
        assert not getattr(given[1], name).flags.writeable
    assert not covariance.next_band[0].data.flags.writeable
    assert deepcopy(covariance) is covariance
    copied = pickle.loads(pickle.dumps(covariance))
    assert not copied.same_band[0].data.flags.writeable
    np.testing.assert_array_equal(dense(copied), dense(covariance))
    assert copied.cutoff == covariance.cutoff


def test_the_indices_are_sorted_before_they_are_frozen():
    base = example().same_band[1]
    data, indices = base.data.copy(), base.indices.copy()
    for row in range(base.shape[0]):
        rest = slice(base.indptr[row], base.indptr[row + 1])
        data[rest], indices[rest] = data[rest][::-1].copy(), indices[rest][::-1].copy()
    shuffled = csr_array((data, indices, base.indptr.copy()), shape=base.shape)
    assert not shuffled.has_sorted_indices
    given = list(example().same_band)
    given[1] = shuffled
    matrix = rebuilt(example(), same_band=given).same_band[1]
    assert matrix.has_sorted_indices
    np.testing.assert_array_equal(matrix.toarray(), base.toarray())


def test_to_diagonal_keeps_the_channel_matrix_of_each_cell():
    covariance = stationary(spectra(3), (8, 32))
    diagonal = covariance.to_diagonal()
    matrix = dense(covariance).reshape(3, N, 3, N)
    np.testing.assert_array_equal(
        diagonal.blocks, np.einsum("apbp->abp", matrix).reshape(3, 3, 8, 32)
    )
    assert diagonal.to_diagonal() is diagonal


def test_sums():
    one, two = example(cutoff=1e-3), example(2.0, cutoff=1e-5)
    total = one + two
    np.testing.assert_allclose(dense(total), dense(one) + dense(two), rtol=1e-15)
    assert total.cutoff == 1e-5
    assert (two + one).cutoff == 1e-5
    diagonal = two.to_diagonal()
    for mixed in (one + diagonal, diagonal + one):
        np.testing.assert_allclose(
            mixed.to_diagonal().blocks,
            one.to_diagonal().blocks + diagonal.blocks,
            rtol=1e-15,
        )
        added = dense(mixed) - dense(one)
        assert np.count_nonzero(added) == 4 * N
        assert mixed.next_band[0] is one.next_band[0]
        assert mixed.cutoff == 1e-3
    with pytest.raises(ValueError, match="only on one grid"):
        one + stationary(spectra(2), (32, 8))
    with pytest.raises(ValueError, match="one channel order"):
        one + rebuilt(one, channel_names=("E", "A"))
    with pytest.raises(TypeError, match="unsupported operand"):
        one + 1.0


def test_from_bands_refuses_a_nan_off_the_diagonal():
    matrix = dense(example())
    matrix[100, 132] = np.nan  # next band
    with pytest.raises(ValueError, match="finite"):
        from_dense(matrix, (8, 32))


def test_from_bands_refuses_an_asymmetric_same_band_matrix():
    matrix = dense(example())
    matrix[100, 101] += 1e-6 * matrix[100, 100]  # one side only: a transposed block
    with pytest.raises(ValueError, match="must be symmetric"):
        from_dense(matrix, (8, 32))


def test_from_bands_drops_both_halves_of_a_pair_at_the_cutoff():
    matrix = dense(example())
    sd = np.sqrt(np.diag(matrix))
    matrix[100, 101] = 1e-3 * sd[100] * sd[101] * (1 + 1e-12)
    matrix[101, 100] = 1e-3 * sd[100] * sd[101] * (1 - 1e-12)
    from_dense(matrix, (8, 32), cutoff=1e-3)


def test_a_steep_spectrum_moves_to_a_finer_grid():
    n, f = 4096, np.fft.rfftfreq(4096, 1 / FS)
    spectrum = Covariance(
        (np.maximum(f / f[-1], 1e-3) ** -10.0)[None, None],
        channel_names=("A",),
        grid=Grid("frequency", n, FS),
    )

    def built(divisions):
        return BlockTridiagonalCovariance.stationary(
            spectrum, num_frequency_divisions=divisions, cutoff=0.0
        )

    moved, direct = transform(built(64), "wdm", num_frequency_divisions=128), built(128)
    for band in (1, 2, 3):
        expected = direct.same_band[band].toarray()
        sd = np.sqrt(np.diag(expected))
        error = np.abs(moved.same_band[band].toarray() - expected)
        assert np.all(error <= 1e-5 * np.outer(sd, sd))


def test_from_bands_refuses_a_next_band_matrix_for_the_last_band():
    covariance = example()
    size = covariance.same_band[-1].shape[0]
    bands = [
        (m.toarray(), n.toarray())
        for m, n in zip(covariance.same_band, covariance.next_band, strict=False)
    ]
    bands.append((covariance.same_band[-1].toarray(), np.zeros((size, size))))
    with pytest.raises(ValueError, match="last band's next-band matrix"):
        BlockTridiagonalCovariance.from_bands(
            bands, channel_names=covariance.channel_names, grid=covariance.grid
        )


# ---- in a campaign ------------------------------------------------------------

NF, OTHER_NF = 8, 4  # home-grid rows for the 64-sample `observed`, and another's


def noise_on(observed, nf=NF, level=1.0):
    grid = transform(observed, "frequency").grid
    c = level * spectra(3, observed.num_time_samples)
    return BlockTridiagonalCovariance.stationary(
        Covariance(c, channel_names=observed.channel_names, grid=grid),
        num_frequency_divisions=nf,
        cutoff=0.0,
    )


class Reader:
    """A signal block that records the covariance it receives."""

    role = "signal"

    def __init__(self, name):
        self.name, self.received = name, []

    def state_from_parameters(self, parameters, reference_data):
        return BlockState()

    def initial_sample(self, conditional_residual, covariance, *, rng):
        assert covariance.grid == conditional_residual.grid
        self.received.append(covariance)
        return BlockState()

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        return self.initial_sample(conditional_residual, covariance, rng=rng)


def test_each_block_receives_the_noise_on_its_own_grid(observed):
    noise, floor = noise_on(observed), white_covariance(observed, 0.5)
    home = Reader("home")
    other, frequency, time = Reader("other"), Reader("frequency"), Reader("time")
    wheel = Wheel(observed, num_frequency_divisions=NF, output_path=fresh_output_path())
    wheel.add(FixedNoiseBlock("white", floor))
    wheel.add(FixedNoiseBlock("coloured", noise), data_domain="wdm")
    wheel.add(home, data_domain="wdm")
    wheel.add(other, data_domain="wdm", num_frequency_divisions=OTHER_NF)
    wheel.add(frequency, data_domain="frequency")
    wheel.add(time, data_domain="time")
    wheel.run(1)
    assert home.received[-1] is wheel.covariance
    total = noise + transform(floor, "wdm", num_frequency_divisions=NF)
    np.testing.assert_allclose(dense(home.received[-1]), dense(total), rtol=1e-14)
    moved = transform(total, "wdm", num_frequency_divisions=OTHER_NF)
    np.testing.assert_allclose(dense(other.received[-1]), dense(moved), atol=1e-14)
    for reader in (frequency, time):
        expected = transform(total, reader.name)
        assert type(reader.received[-1]) is Covariance
        np.testing.assert_allclose(
            reader.received[-1].blocks, expected.blocks, rtol=1e-12
        )


def test_a_noise_block_off_the_home_grid_is_translated_onto_it(observed):
    noise = noise_on(observed, OTHER_NF)
    wheel = Wheel(observed, num_frequency_divisions=NF, output_path=fresh_output_path())
    with pytest.raises(ValueError, match="the block is registered on grid"):
        wheel.add(FixedNoiseBlock("noise", noise))  # the observation's time grid
    wheel.add(
        FixedNoiseBlock("noise", noise),
        data_domain="wdm",
        num_frequency_divisions=OTHER_NF,
    )
    assert wheel.ledger["noise"].covariance is noise
    assert_close(dense(wheel.covariance), dense(noise_on(observed)))


def test_check_block_compares_a_rebuilt_one(observed):
    class Drifting(FixedNoiseBlock):
        rebuild = None

        def state_from_parameters(self, parameters, reference_data):
            return BlockState(covariance=self.rebuild)

    home = transform(observed, "wdm", num_frequency_divisions=NF)
    block = Drifting("noise", noise_on(observed))
    block.rebuild = noise_on(observed)
    check_block(block, home)
    block.rebuild = noise_on(observed, level=1.1)
    with pytest.raises(ValueError, match="must determine the covariance"):
        check_block(block, home)
    block.rebuild = noise_on(observed).to_diagonal()
    with pytest.raises(ValueError, match="the rebuild is a"):
        check_block(block, home)

    # A Covariance subclass is the diagonal kind, as on main.
    class Diagonal(Covariance):
        pass

    diagonal = noise_on(observed).to_diagonal()
    block = Drifting("noise", diagonal)
    block.rebuild = Diagonal(
        diagonal.blocks, channel_names=diagonal.channel_names, grid=diagonal.grid
    )
    check_block(block, home)
    block.rebuild = noise_on(observed)
    with pytest.raises(ValueError, match="the rebuild is a"):
        check_block(block, home)


def test_a_campaign_file_rebuilds_the_sum(observed, tmp_path):
    path = tmp_path / "campaign"
    blocks = [
        FixedNoiseBlock("home", noise_on(observed)),
        FixedNoiseBlock("other", noise_on(observed, OTHER_NF)),
        FixedNoiseBlock("white", white_covariance(observed, 0.5)),
    ]
    with Wheel(observed, num_frequency_divisions=NF, output_path=path) as wheel:
        wheel.add(blocks[0], data_domain="wdm")
        wheel.add(blocks[1], data_domain="wdm", num_frequency_divisions=OTHER_NF)
        wheel.add(blocks[2])
        wheel.run(1)
        expected = dense(wheel.covariance)
    recorded = L2Data.open(path, observed_data=observed)
    np.testing.assert_array_equal(dense(recorded.covariance(1, blocks)), expected)
