# Block-Tridiagonal Covariance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:subagent-driven-development (recommended) or superpowers-extended-cc:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A noise block on a WDM grid may publish a `BlockTridiagonalCovariance`, which enchilada checks, adds, translates and hands to blocks; today's `Covariance` keeps its code path and its cost.

**Architecture:** `block_tridiagonal.py` holds the class, `_wdm_bands.py` (private) its numerics. The Wheel and the types around it only learn that a covariance may be of either kind.

**Tech Stack:** Python 3.12+, NumPy, SciPy (`scipy.sparse`), domania 3.0; pytest, ruff, mypy. No dependency changes.

**User decisions (already made):**
- "Try to make the changes minimal and maintainable." Add nothing the spec does not ask for.
- "The explicit block-tridiagonal matrix with K x K cross-channel blocks for now."
- "Make sure we also handle the case of diagonal noise matrices explicitly, because the diagonal version should be MUCH faster and we want to support that."
- "Do not implement any likelihoods. These are implemented by the user."
- "We definitely need the cross terms to be possibly used in all scenarios." Slowly time-varying noise counts as block-tridiagonal; nothing may refuse it.
- Sparse storage with a cutoff (1e-8, settable); translation by the exact map between WDM grids; no check of positive definiteness; gaps and masked cells later.
- Slow translation is acceptable: "these options won't be used often."

**Do not "fix" these:**
- The conjugate sits on the row's atoms in the stationary builder; `test_the_sign_of_a_delay` pins it.
- Blocks are made exactly symmetric before the cutoff. Otherwise rounding can keep one of two mirrored entries, and the symmetry check fails.
- The two kinds stay separate types (the spec says why).

**Spec:** `docs/superpowers/specs/2026-12-11-block-tridiagonal-covariance-design.md`. **Branch:** `block-tridiagonal`, in the worktree `/Users/aaron/Documents/lisa/enchilada/.claude/worktrees/block-tridiagonal`. Nothing is pushed by this plan. Every commit ends with:

```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```

## Rules for every task

- **Where:** start every command with `cd /Users/aaron/Documents/lisa/enchilada/.claude/worktrees/block-tridiagonal`. Other sessions share the repository: before any git command, `git branch --show-current` must print `block-tridiagonal`; stop if it does not.
- **Python:** `/Users/aaron/Documents/lisa/enchilada/.venv/bin/python`. That environment's editable install imports the *main checkout's* `src`, so set `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src`, absolute because some tests run from other folders. Never `uv`, `prek` or a bare `ruff format`.
- **Setup**, once per shell:

```bash
cd /Users/aaron/Documents/lisa/enchilada/.claude/worktrees/block-tridiagonal
PY=/Users/aaron/Documents/lisa/enchilada/.venv/bin/python
export PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl
```

- **Full check**, called "the full check" below:

```bash
$PY -m pytest -q -p no:cacheprovider --cov=enchilada
$PY -m ruff check src tests examples benchmarks forge
$PY -m ruff format --check src tests examples benchmarks forge
$PY -m mypy --config-file pyproject.toml
```

- Before this plan the suite gives 870 passed, 5 skipped. The five skips need optional packages and stay skipped. CI requires 95 % coverage.
- **Commits** need the sandbox off (the worktree's index lock is outside it). Stage the named paths only.
- A patch that does not apply means the branch has moved: stop and report, do not force it.

### Taking the code from this document

Every code block below was run in a copy of this branch. Each is preceded by a marker such as `<!-- 1a: tests/test_block_tridiagonal.py -->`. A `python` block is a whole new file; a `diff` block is a patch. Save this, then pass it the markers a step names. `$TMPDIR` can differ between sessions and subagents, so save it again wherever `$TMPDIR/take.py` is missing:

```bash
cat > $TMPDIR/take.py <<'END'
import pathlib
import re
import subprocess
import sys

plan = "docs/superpowers/plans/2026-12-11-block-tridiagonal-covariance.md"
text = pathlib.Path(plan).read_text()
for marker in sys.argv[1:]:
    found = re.search(
        rf"^<!-- {marker}: (.+?) -->\n(`{{3,}})(\w+)\n(.*?\n)\2$", text, re.S | re.M
    )
    paths, _, kind, body = found.groups()
    if kind == "diff":
        subprocess.run(["git", "apply", "-"], input=body, text=True, check=True)
    else:
        pathlib.Path(paths).write_text(body)
    print(marker, paths)
END
```

---

### Task 1: The covariance and its numerics

**Goal:** `BlockTridiagonalCovariance` exists: built, checked, added, reduced to a `Covariance`, and translated by `transform`.

**Files:**
- Create: `src/enchilada/block_tridiagonal.py`, `src/enchilada/_wdm_bands.py`, `tests/test_block_tridiagonal.py`
- Modify: `src/enchilada/domains.py` (`WDMGrid.band_index`), `src/enchilada/covariance.py` (`to_diagonal`), `src/enchilada/translation.py` (`transform`), `src/enchilada/__init__.py` (exports), `tests/test_typing.py` (the pinned list of exports)

**Acceptance Criteria:**
- [ ] The stationary builder and the translations to WDM and frequency agree with dense matrices to 1e-12, for 1 and 3 channels, stationary and slowly varying
- [ ] A conjugated cross spectrum fails the test against a delayed channel
- [ ] Wrong shapes, types, variances and asymmetry are refused; the arrays are shared and read-only
- [ ] Sums in both orders match dense sums; mismatched grids and types are refused
- [ ] The existing suite passes with only the list of exports edited

**Verify:** `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl /Users/aaron/Documents/lisa/enchilada/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_block_tridiagonal.py tests/test_typing.py` → all pass

**Steps:**

- [ ] **Step 1: Write the tests**, and see them fail

```bash
$PY $TMPDIR/take.py 1a 1b
$PY -m pytest -q -p no:cacheprovider tests/test_block_tridiagonal.py
```

Expected: `ImportError: cannot import name 'BlockTridiagonalCovariance' from 'enchilada'`.

<!-- 1a: tests/test_block_tridiagonal.py -->
```python
"""Block-tridiagonal covariances: the class and its numerics.

The numerics are compared with dense matrices of a short record. A dense matrix
here is (K N, K N): channel by channel, then in time order or, on a WDM grid, in
the order of the raveled coefficient array.
"""

from copy import deepcopy

import numpy as np
import pytest
from domania.wilson.grid import cells
from domania.wilson.matrix import build_W
from scipy.sparse import csr_array

from enchilada import (
    BlockTridiagonalCovariance,
    Covariance,
    Grid,
    WDMGrid,
    transform,
)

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


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("shape", SHAPES)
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

    @pytest.mark.parametrize("target", SHAPES)
    @pytest.mark.parametrize("noise", [in_time, slowly_varying])
    def test_to_another_wdm_grid(self, shape, count, target, noise):
        truth = noise(spectra(count))
        w, w_target = forward(shape, count), forward(target, count)
        moved = transform(
            from_dense(w @ truth @ w.T, shape),
            "wdm",
            num_frequency_divisions=target[0],
        )
        assert moved.grid == grid_of(target)
        expected = dense(from_dense(w_target @ truth @ w_target.T, target))
        assert_close(dense(moved), expected)

    def test_to_frequency(self, shape, count):
        truth, w = slowly_varying(spectra(count)), forward(shape, count)
        dft = np.fft.rfft(np.eye(N), axis=0) / FS
        blocks = truth.reshape(count, N, count, N)
        bins = np.einsum("kt,atbs,ks->abk", dft, blocks, dft.conj(), optimize=True)
        result = transform(from_dense(w @ truth @ w.T, shape), "frequency")
        np.testing.assert_allclose(
            result.blocks, bins, rtol=0, atol=1e-12 * abs(bins).max()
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
    "replacement",
    [
        lambda m: m.toarray(),
        lambda m: m.astype(np.float32),
        lambda m: m[:-1],
        lambda m: np.nan * m,
    ],
)
@pytest.mark.parametrize("name", ["same_band", "next_band"])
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


@pytest.mark.parametrize("cell", [(100, 101), (100, 132)])  # same band, next band
def test_from_bands_refuses_a_nan_off_the_diagonal(cell):
    matrix = dense(example())
    matrix[cell] = np.nan
    with pytest.raises(ValueError, match="finite"):
        from_dense(matrix, (8, 32))
```

<!-- 1b: tests/test_typing.py -->
````diff
diff --git a/tests/test_typing.py b/tests/test_typing.py
index 2af1ec6..db105e3 100644
--- a/tests/test_typing.py
+++ b/tests/test_typing.py
@@ -374,7 +374,9 @@ def test_public_surface_is_pinned():
     import enchilada

     assert enchilada.__all__ == [
+        "AnyCovariance",
         "Block",
+        "BlockTridiagonalCovariance",
         "Covariance",
         "FixedNoiseBlock",
         "Grid",
````

- [ ] **Step 2: Write the code**

```bash
$PY $TMPDIR/take.py 1c 1d 1e
```

<!-- 1c: src/enchilada/block_tridiagonal.py -->
```python
"""Noise covariance between cells of neighbouring frequency bands on a WDM grid."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import chain, combinations_with_replacement, pairwise
from operator import add
from typing import Any, Self

import numpy as np
from scipy.sparse import block_array, csr_array, diags_array

from enchilada._wdm_bands import band_sizes, stationary_matrices
from enchilada.covariance import Covariance, _validated_channel_names
from enchilada.domains import Grid, WDMGrid, resolve_wdm_grid


@dataclass(frozen=True, eq=False)
class BlockTridiagonalCovariance:
    """Noise covariance of a WDM record, block-tridiagonal in frequency band.

    Two cells may covary when they lie in the same band or in neighbouring ones,
    at any two times and in any two channels. Stationary noise has exactly this
    form on every WDM grid, and slowly varying noise has it closely.

    Bands run from 0 (DC) to ``Nf`` (Nyquist). List band ``m``'s coefficients
    channel by channel::

        cells = grid.wdm_grid.band_index(m)
        w_m = np.concatenate([values[ch][cells] for ch in channel_names])

    Then ``same_band[m]`` is ``E[w_m w_m^T]`` and ``next_band[m]`` is
    ``E[w_m w_{m+1}^T]``, each a ``scipy.sparse.csr_array`` of float64 in the
    units of `Covariance` on a WDM grid. The block from band ``m + 1`` back to
    ``m`` is ``next_band[m].T``.

    Build one from the sparse matrices, from dense ones with :meth:`from_bands`,
    or from a spectrum with :meth:`stationary`. The last two, and a translation
    to another WDM grid, drop correlations at or below ``cutoff``. It is relative
    to a whole band: at a very deep spectral null, such as an exact TDI null, the
    variance of a frequency bin can then come out wrong or not positive, and a
    smaller cutoff is needed.

    Construction checks shapes, finiteness, positive variances and symmetry, but
    NOT positive definiteness, which costs a factorisation. The matrices are
    kept, not copied, and become read-only.
    """

    same_band: tuple[csr_array, ...] = field(repr=False)
    next_band: tuple[csr_array, ...] = field(repr=False)
    channel_names: tuple[str, ...] = field(kw_only=True)
    grid: Grid = field(kw_only=True)
    cutoff: float = field(default=1e-8, kw_only=True)

    def __post_init__(self) -> None:
        channels = _validated_channel_names(self.channel_names)
        sizes = [len(channels) * n for n in band_sizes(_wdm_grid(self.grid))]
        object.__setattr__(self, "channel_names", channels)
        object.__setattr__(self, "same_band", tuple(self.same_band))
        object.__setattr__(self, "next_band", tuple(self.next_band))
        _check("same_band", self.same_band, list(zip(sizes, sizes, strict=True)))
        _check("next_band", self.next_band, list(pairwise(sizes)))
        for band, matrix in enumerate(self.same_band):
            variance = matrix.diagonal()
            if np.any(variance <= 0):
                raise ValueError(f"same_band[{band}] must have positive variances")
            sd = np.sqrt(variance)
            difference = (matrix - matrix.T).tocoo()
            bound = 1e-10 * sd[difference.row] * sd[difference.col]
            if np.any(np.abs(difference.data) > bound):
                raise ValueError(f"same_band[{band}] must be symmetric")
        for matrix in chain(self.same_band, self.next_band):
            # scipy sorts in place, which read-only arrays forbid
            matrix.sum_duplicates()
            for array in (matrix.data, matrix.indices, matrix.indptr):
                array.setflags(write=False)

    @classmethod
    def from_bands(
        cls,
        bands: Iterable[tuple[np.ndarray, np.ndarray | None]],
        *,
        channel_names: tuple[str, ...],
        grid: Grid,
        cutoff: float = 1e-8,
    ) -> Self:
        """Build one from dense matrices, given one band at a time.

        ``bands`` yields ``(same_band[m], next_band[m])`` as dense arrays for
        each band in turn, with None for the last band's second one. From a
        generator, only two bands are dense at once. Each ``same_band[m]`` is
        made exactly symmetric before small correlations are dropped.
        """
        same_band: list[csr_array] = []
        next_band: list[csr_array] = []
        waiting, previous_sd = None, np.empty(0)
        for same, following in bands:
            sd = np.sqrt(np.diag(same))
            same = 0.5 * (same + same.T)
            same_band.append(_sparse(same, cutoff * np.outer(sd, sd)))
            if waiting is not None:
                next_band.append(_sparse(waiting, cutoff * np.outer(previous_sd, sd)))
            waiting, previous_sd = following, sd
        return cls(
            tuple(same_band),
            tuple(next_band),
            channel_names=channel_names,
            grid=grid,
            cutoff=cutoff,
        )

    @classmethod
    def stationary(
        cls,
        spectrum: Covariance,
        *,
        num_frequency_divisions: int | None = None,
        num_time_divisions: int | None = None,
        cutoff: float = 1e-8,
    ) -> Self:
        """The exact covariance of stationary noise, from its spectrum.

        ``spectrum`` is a `Covariance` on a frequency grid, with real or complex
        cross terms. Give at least one division count, as for `transform`.
        """
        source = spectrum.grid
        if source.data_domain != "frequency":
            raise ValueError("spectrum must be on a frequency grid")
        wdm_grid = resolve_wdm_grid(
            source.num_time_samples,
            num_frequency_divisions=num_frequency_divisions,
            num_time_divisions=num_time_divisions,
        )
        grid = Grid("wdm", source.num_time_samples, source.sample_rate_hz, wdm_grid)
        return cls(
            *stationary_matrices(grid, spectrum.blocks, cutoff),
            channel_names=spectrum.channel_names,
            grid=grid,
            cutoff=cutoff,
        )

    def to_diagonal(self) -> Covariance:
        """The channel matrix of every cell, without covariances between cells."""
        wdm_grid = _wdm_grid(self.grid)
        count = len(self.channel_names)
        blocks = np.empty((count, count, *wdm_grid.array_shape))
        for band, matrix in enumerate(self.same_band):
            row, cells = wdm_grid.band_index(band)
            n = matrix.shape[0] // count
            for a, b in combinations_with_replacement(range(count), 2):
                values = matrix.diagonal((b - a) * n)[a * n :][:n]
                blocks[a, b, row, cells] = blocks[b, a, row, cells] = values
        return Covariance(blocks, channel_names=self.channel_names, grid=self.grid)

    def __add__(self, other: object) -> "BlockTridiagonalCovariance":
        """The sum with a covariance of either kind on the same grid."""
        if not isinstance(other, AnyCovariance):
            return NotImplemented
        if (other.grid, other.channel_names) != (self.grid, self.channel_names):
            raise ValueError("covariances add only on one grid, in one channel order")
        cutoff, next_band = self.cutoff, self.next_band
        if isinstance(other, Covariance):
            same_band = tuple(map(add, self.same_band, _cell_matrices(other)))
        else:
            cutoff = min(cutoff, other.cutoff)
            same_band = tuple(map(add, self.same_band, other.same_band))
            next_band = tuple(map(add, self.next_band, other.next_band))
        return BlockTridiagonalCovariance(
            same_band,
            next_band,
            channel_names=self.channel_names,
            grid=self.grid,
            cutoff=cutoff,
        )

    __radd__ = __add__

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self  # read-only and large, so shared


AnyCovariance = Covariance | BlockTridiagonalCovariance
"""Either kind of noise covariance a block may publish or receive."""


def _wdm_grid(grid: Grid) -> WDMGrid:
    if grid.wdm_grid is None:
        raise ValueError("a block-tridiagonal covariance needs a WDM grid")
    return grid.wdm_grid


def _check(
    name: str, matrices: tuple[csr_array, ...], shapes: list[tuple[int, int]]
) -> None:
    if len(matrices) != len(shapes):
        raise ValueError(
            f"{name} must have {len(shapes)} matrices, got {len(matrices)}"
        )
    for band, (matrix, shape) in enumerate(zip(matrices, shapes, strict=True)):
        if (
            not isinstance(matrix, csr_array)
            or matrix.dtype != np.float64
            or matrix.shape != shape
            or not np.isfinite(matrix.data).all()
        ):
            raise ValueError(
                f"{name}[{band}] must be a finite float64 csr_array of shape {shape}"
            )


def _sparse(matrix: np.ndarray, bound: np.ndarray) -> csr_array:
    """The entries of a dense matrix that exceed ``bound`` in magnitude."""
    # NaN compares False, so it is kept for the constructor to refuse.
    return csr_array(np.where(np.abs(matrix) <= bound, 0.0, matrix))


def _cell_matrices(covariance: Covariance) -> Iterator[csr_array]:
    """A `Covariance` on a WDM grid, in the layout of ``same_band``."""
    wdm_grid = _wdm_grid(covariance.grid)
    for band in range(wdm_grid.num_frequency_divisions + 1):
        row, cells = wdm_grid.band_index(band)
        blocks = covariance.blocks[:, :, row, cells]
        lines = [[diags_array(values) for values in line] for line in blocks]
        yield block_array(lines, format="csr")
```

<!-- 1d: src/enchilada/_wdm_bands.py -->
```python
"""Numerics of block-tridiagonal WDM covariances, one frequency band at a time.

Everything rests on the rfft of the WDM atoms. With A_m the rfft of band m's
atoms, a real record x with coefficients w_m in band m has

    rfft(x) = sum over m of A_m w_m,

and A_m is nonzero only on the bins (m - 1) Nt/2 to (m + 1) Nt/2. The atoms are
orthogonal, so w_m = (dt / N) Re[A_m^H (eta * rfft(x))], where eta is 1 at DC and
Nyquist and 2 at every other bin: the rfft stores one of each conjugate pair.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
from domania.wilson.windows import MEYER, sample_window
from scipy.sparse import coo_array, csr_array

from enchilada.domains import Grid, WDMGrid

if TYPE_CHECKING:
    from enchilada.block_tridiagonal import BlockTridiagonalCovariance


def band_sizes(wdm_grid: WDMGrid) -> list[int]:
    """The number of cells in each of the bands 0..Nf."""
    nf, nt = wdm_grid.array_shape
    return [nt // 2, *[nt] * (nf - 1), nt // 2]


class _Atoms:
    """The rfft of one WDM grid's atoms, band by band."""

    def __init__(self, grid: Grid) -> None:
        assert grid.wdm_grid is not None
        nf, nt = grid.wdm_grid.array_shape
        self.dt = 1.0 / grid.sample_rate_hz
        self.num_time_samples = nf * nt
        self.num_bins = nf * nt // 2 + 1
        self.num_bands = nf + 1
        self.num_columns = nt
        self.half = nt // 2
        self.window = sample_window(MEYER, nf, nt, self.dt)
        self.roots = np.exp(-2j * np.pi * np.arange(nt) / nt)
        self.eta = np.full(self.num_bins, 2.0)
        self.eta[[0, -1]] = 1.0

    def parities(self, band: int) -> int:
        """1 in the DC and Nyquist bands, with cells at even columns only; else 2."""
        return 1 if band in (0, self.num_bands - 1) else 2

    def shared_bins(self, band: int, other: "_Atoms", other_band: int) -> np.ndarray:
        """The rfft bins where the atoms of both bands are nonzero."""
        low = max((band - 1) * self.half, (other_band - 1) * other.half, 0)
        high = min((band + 1) * self.half, (other_band + 1) * other.half, self.num_bins)
        return np.arange(low, high)

    def bands_at(self, bins: np.ndarray) -> range:
        """The bands whose atoms reach any of a run of bins."""
        last = min(bins[-1] // self.half + 1, self.num_bands - 1)
        return range(bins[0] // self.half, last + 1)

    def spectra(
        self, band: int, bins: np.ndarray, count: int | None = None
    ) -> np.ndarray:
        """A_band at these bins, for the band's first `count` cells or for all."""
        stride = 2 // self.parities(band)
        column = np.arange(0, self.num_columns, stride)[:count]
        sample = bins - (band - 1) * self.half
        turn = np.where((band + column) % 2 == 0, 1.0, 1j)
        scale = np.sqrt(self.parities(band)) * self.dt
        fourier = self.roots[np.outer(bins, column) % self.num_columns]
        return self.window[sample, None] * fourier * turn / scale


def _rows(
    covariance: "BlockTridiagonalCovariance", band: int
) -> Iterator[tuple[int, np.ndarray]]:
    """One band's covariance with each neighbour: (other band, (K, K, n, n'))."""
    count = len(covariance.channel_names)

    def dense(matrix: csr_array) -> np.ndarray:
        rows, columns = (size // count for size in matrix.shape)
        return matrix.toarray().reshape(count, rows, count, columns).swapaxes(1, 2)

    if band > 0:
        yield band - 1, dense(covariance.next_band[band - 1].T)
    yield band, dense(covariance.same_band[band])
    if band < len(covariance.next_band):
        yield band + 1, dense(covariance.next_band[band])


def stationary_matrices(
    grid: Grid, spectrum: np.ndarray, cutoff: float
) -> tuple[tuple[csr_array, ...], tuple[csr_array, ...]]:
    """``same_band`` and ``next_band`` of stationary noise, exact up to ``cutoff``.

    ``spectrum`` is the per-bin covariance c, (K, K, bins). The block of bands m
    and m' is Re[A_m^H diag(eta c) A_m'] / N^2. The conjugate sits on the row's
    atoms; on the column's it would give the conjugate spectrum's covariance.

    Cell n of a band is n = parity + parities * j. An atom's spectrum depends on
    j through exp(-2 pi i k j / (Nt / 2)) alone, so an entry depends on the two
    parities and on j - j' only, and one inverse FFT gives them all.
    """
    atoms = _Atoms(grid)
    half, count = atoms.half, len(spectrum)
    weighted = atoms.eta * spectrum / atoms.num_time_samples**2

    def entries(band: int, other: int) -> np.ndarray:
        """(K, parity, K, parity', j - j'), the covariances of two bands."""
        bins = atoms.shared_bins(band, atoms, other)
        left = atoms.spectra(band, bins, atoms.parities(band))
        right = atoms.spectra(other, bins, atoms.parities(other))
        values = np.einsum("ki,abk,kj->aibjk", left.conj(), weighted[..., bins], right)
        return 2 * half * np.fft.ifft(values, 2 * half)[..., ::2].real

    def matrix(band: int, other: int, values: np.ndarray) -> csr_array:
        bound = cutoff * (sd[band][..., None, None, None] * sd[other][..., None])
        keep = np.abs(values) > bound
        kept = np.argwhere(keep).astype(np.int32)  # 32-bit indices, to save memory
        # Each kept entry stands for one per j: a cyclic diagonal.
        a, parity, b, other_parity, gap = kept.T[..., None]
        step, other_step = atoms.parities(band), atoms.parities(other)
        j = np.arange(half, dtype=np.int32)
        rows = (a * half + j) * step + parity
        columns = (b * half + (j - gap) % half) * other_step + other_parity
        data = np.broadcast_to(values[keep][:, None], rows.shape)
        shape = (count * half * step, count * half * other_step)
        return coo_array((data.ravel(), (rows.ravel(), columns.ravel())), shape).tocsr()

    sd: dict[int, np.ndarray] = {}
    same_band, next_band = [], []
    for band in range(atoms.num_bands):
        values = entries(band, band)
        mirrored = np.roll(values[..., ::-1], 1, axis=-1).transpose(2, 3, 0, 1, 4)
        values = 0.5 * (values + mirrored)  # exactly symmetric before the cutoff
        sd[band] = np.sqrt(np.einsum("aiai->ai", values[..., 0]))
        same_band.append(matrix(band, band, values))
        if band > 0:
            next_band.append(matrix(band - 1, band, entries(band - 1, band)))
    return tuple(same_band), tuple(next_band)


def translated_bands(
    covariance: "BlockTridiagonalCovariance", target: Grid
) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    """The dense bands of the covariance on another WDM grid.

    The two grids' coefficients are related by an orthogonal matrix T with blocks
    T(p, m) = (dt / N) Re[A'_p^H diag(eta) A_m]. This is T C T^T, cut to
    neighbouring target bands.
    """
    old, new = _Atoms(covariance.grid), _Atoms(target)

    def block_of_t(p: int, m: int) -> np.ndarray:
        bins = new.shared_bins(p, old, m)
        weighted = old.eta[bins, None] * old.spectra(m, bins)
        product = new.spectra(p, bins).conj().T @ weighted
        return old.dt / old.num_time_samples * product.real

    def sources(p: int) -> range:
        return old.bands_at(new.shared_bins(p, new, p))

    def target_band(p: int) -> tuple[np.ndarray, np.ndarray | None]:
        half_done: dict[int, np.ndarray] = {}  # m': sum over m of T(p, m) C(m, m')
        for m in sources(p):
            t_block = block_of_t(p, m)
            for other, block in _rows(covariance, m):
                half_done[other] = half_done.get(other, 0.0) + t_block @ block

        def with_band(q: int) -> np.ndarray:
            reached = [m for m in sources(q) if m in half_done]
            blocks = sum(half_done[m] @ block_of_t(q, m).T for m in reached)
            count, _, rows, columns = blocks.shape
            return blocks.swapaxes(1, 2).reshape(count * rows, count * columns)

        return with_band(p), with_band(p + 1) if p + 1 < new.num_bands else None

    return map(target_band, range(new.num_bands))


def bin_covariance(covariance: "BlockTridiagonalCovariance") -> np.ndarray:
    """The channel matrix at every rfft bin, in `Covariance`'s units.

    dt^2 times the diagonal of sum over m, m' of A_m C(m, m') A_m'^H.
    """
    atoms, count = _Atoms(covariance.grid), len(covariance.channel_names)
    out = np.zeros((count, count, atoms.num_bins), dtype=complex)
    for band in range(atoms.num_bands):
        for other, block in _rows(covariance, band):
            bins = atoms.shared_bins(band, atoms, other)
            left = atoms.spectra(band, bins) @ block
            right = atoms.spectra(other, bins).conj()
            out[..., bins] += np.einsum("abkn,kn->abk", left, right)
    out = 0.5 * atoms.dt**2 * (out + out.conj().swapaxes(0, 1))
    return out.real if count == 1 else out
```

<!-- 1e: src/enchilada/domains.py src/enchilada/covariance.py src/enchilada/translation.py src/enchilada/__init__.py -->
````diff
diff --git a/src/enchilada/__init__.py b/src/enchilada/__init__.py
index 40d2a28..c9ecd83 100644
--- a/src/enchilada/__init__.py
+++ b/src/enchilada/__init__.py
@@ -3,6 +3,7 @@ from importlib.metadata import PackageNotFoundError, version

 from enchilada.block import Block
 from enchilada.block_state import BlockState
+from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
 from enchilada.covariance import Covariance
 from enchilada.data import L1Data
 from enchilada.domains import Grid, WDMGrid
@@ -21,7 +22,9 @@ except PackageNotFoundError:  # pragma: no cover - source tree without install
     __version__ = "0+unknown"

 __all__ = [
+    "AnyCovariance",
     "Block",
+    "BlockTridiagonalCovariance",
     "Covariance",
     "FixedNoiseBlock",
     "Grid",
diff --git a/src/enchilada/covariance.py b/src/enchilada/covariance.py
index 6bc2837..03570ef 100644
--- a/src/enchilada/covariance.py
+++ b/src/enchilada/covariance.py
@@ -87,7 +87,7 @@ class Covariance:
     ``blocks[i, j]`` is ``E[x_i conj(x_j)]`` at every point of ``grid``, so
     ``blocks`` has shape ``(K, K) + grid.channel_shape`` for ``K`` channels and
     ``blocks[j, i] == conj(blocks[i, j])``. There is one value per point; a
-    covariance between different points is out of scope.
+    `BlockTridiagonalCovariance` also covers pairs of points.

     Build one from a mapping with :meth:`like`. Read it through channel
     attributes: ``cov.X`` is ``pair("X", "X")``, ``cov.XY`` is
@@ -373,9 +373,13 @@ class Covariance:
                 f"{data.grid}"
             )

+    def to_diagonal(self) -> "Covariance":
+        """Itself; a `BlockTridiagonalCovariance` gives its cells' matrices."""
+        return self
+
     # ---- arithmetic -------------------------------------------------------

-    def __add__(self, other: object) -> "Covariance":
+    def __add__(self, other: "Covariance") -> "Covariance":
         """The elementwise sum of two covariances on one grid: a new Covariance.

         Both operands must carry the same grid and channel order. The result is
diff --git a/src/enchilada/domains.py b/src/enchilada/domains.py
index 35b7e05..72ecf5d 100644
--- a/src/enchilada/domains.py
+++ b/src/enchilada/domains.py
@@ -52,6 +52,19 @@ class WDMGrid:
         """Number of samples in the underlying real time series."""
         return self.num_frequency_divisions * self.num_time_divisions

+    def band_index(self, band: int) -> tuple[int, slice]:
+        """Where band 0 (DC) to Nf (Nyquist) sits in a coefficient array.
+
+        ``values[wdm_grid.band_index(m)]`` is band ``m`` in time order.
+        """
+        if not 0 <= band <= self.num_frequency_divisions:
+            raise ValueError(f"band must be 0 to {self.num_frequency_divisions}")
+        if band == 0:
+            return 0, slice(0, None, 2)
+        if band == self.num_frequency_divisions:
+            return 0, slice(1, None, 2)
+        return band, slice(None)
+

 @dataclass(frozen=True)
 class Grid:
diff --git a/src/enchilada/translation.py b/src/enchilada/translation.py
index c021ec4..bc1075d 100644
--- a/src/enchilada/translation.py
+++ b/src/enchilada/translation.py
@@ -6,7 +6,9 @@ from typing import overload

 from enchilada._spectral import translate_blocks
 from enchilada._transforms import transform_channels
+from enchilada._wdm_bands import bin_covariance, translated_bands
 from enchilada.block_state import BlockState, check_on_grid
+from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
 from enchilada.covariance import Covariance
 from enchilada.data import L1Data
 from enchilada.domains import Grid, WDMGrid, resolve_wdm_grid
@@ -68,14 +70,25 @@ def transform(
 ) -> Covariance: ...


+@overload
 def transform(
-    value: L1Data | BlockState | Covariance,
+    value: BlockTridiagonalCovariance,
     target_domain: str,
     *,
     num_frequency_divisions: int | None = None,
     num_time_divisions: int | None = None,
     reference_data: L1Data | None = None,
-) -> L1Data | BlockState | Covariance:
+) -> AnyCovariance: ...
+
+
+def transform(
+    value: L1Data | BlockState | AnyCovariance,
+    target_domain: str,
+    *,
+    num_frequency_divisions: int | None = None,
+    num_time_divisions: int | None = None,
+    reference_data: L1Data | None = None,
+) -> L1Data | BlockState | AnyCovariance:
     """Return an independent representation of data, a block state or a covariance.

     Args:
@@ -112,6 +125,12 @@ def transform(
     over a column and, the record being read as periodic, its two ends match;
     sharper variations are smoothed, and only the DC and Nyquist rows stay
     exact. The same grid in and out returns ``value.copy()``.
+
+    A BlockTridiagonalCovariance becomes another one on a different WDM grid, by
+    the exact linear map cut to neighbouring bands and to correlations above its
+    cutoff. On a frequency grid it becomes a Covariance with each bin's exact
+    channel matrix; on a time grid, what ``value.to_diagonal()`` becomes. On its
+    own grid it is returned itself.
     """
     if target_domain not in L1Data.DOMAINS:
         raise ValueError(f"target_domain must be one of {L1Data.DOMAINS}")
@@ -181,7 +200,7 @@ def transform(
                 target_wdm_grid=grid,
             )
         return replace(source_state, template=signal)
-    if isinstance(value, Covariance):
+    if isinstance(value, AnyCovariance):
         source_grid = value.grid
         target_grid = Grid(
             target_domain,
@@ -195,6 +214,8 @@ def transform(
                 num_time_divisions,
             ),
         )
+        if isinstance(value, BlockTridiagonalCovariance):
+            return _block_tridiagonal_on_grid(value, target_grid)
         if target_grid == source_grid:
             return value.copy()
         return Covariance(
@@ -205,6 +226,25 @@ def transform(
     raise TypeError("transform expects L1Data, BlockState or Covariance")


+def _block_tridiagonal_on_grid(
+    covariance: BlockTridiagonalCovariance, grid: Grid
+) -> AnyCovariance:
+    channel_names = covariance.channel_names
+    if grid == covariance.grid:
+        return covariance
+    if grid.data_domain == "wdm":
+        return BlockTridiagonalCovariance.from_bands(
+            translated_bands(covariance, grid),
+            channel_names=channel_names,
+            grid=grid,
+            cutoff=covariance.cutoff,
+        )
+    if grid.data_domain == "frequency":
+        blocks = bin_covariance(covariance)
+        return Covariance(blocks, channel_names=channel_names, grid=grid)
+    return transform(covariance.to_diagonal(), "time")
+
+
 def _data_on_grid(data: L1Data, grid: Grid) -> L1Data:
     """`data` on `grid`: itself when already there, else its translation."""
     if data.grid == grid:
````

- [ ] **Step 3: Run the Verify command, then the full check.** Expected: 940 passed, 5 skipped.

- [ ] **Step 4: Commit**

```bash
git add tests/test_block_tridiagonal.py tests/test_typing.py src/enchilada/block_tridiagonal.py src/enchilada/_wdm_bands.py src/enchilada/domains.py src/enchilada/covariance.py src/enchilada/translation.py src/enchilada/__init__.py
git commit -m "BlockTridiagonalCovariance: sparse noise covariance between neighbouring WDM bands" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: In a campaign

**Goal:** A noise block may publish either kind, the Wheel hands each block the sum on its own grid, and the README says how.

**Files:**
- Modify: `src/enchilada/_sum_tree.py`, `src/enchilada/block.py`, `src/enchilada/block_state.py`, `src/enchilada/data.py`, `src/enchilada/fixed_noise.py`, `src/enchilada/l2.py`, `src/enchilada/testing.py`, `src/enchilada/wheel.py`
- Modify: `tests/test_block_tridiagonal.py`, `tests/test_typing.py`, `README.md`, `CHANGELOG.md`

**Acceptance Criteria:**
- [ ] Blocks on the home grid, another WDM grid, frequency and time each receive what the spec's table says
- [ ] A noise block off the home grid is translated onto it, and the ledger keeps the original
- [ ] `check_block` refuses a rebuild of the other kind or with other variances; `L2Data.covariance` rebuilds the sum
- [ ] The existing suite passes with only annotations edited

**Verify:** `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl /Users/aaron/Documents/lisa/enchilada/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_block_tridiagonal.py tests/test_typing.py tests/test_docs.py` → all pass

**Steps:**

- [ ] **Step 1: Extend the tests**, and see them fail

```bash
$PY $TMPDIR/take.py 2a
$PY -m pytest -q -p no:cacheprovider tests/test_block_tridiagonal.py
```

Expected: the four new tests fail with `TypeError`, "FixedNoiseBlock covariance must be a Covariance, got BlockTridiagonalCovariance".

<!-- 2a: tests/test_block_tridiagonal.py tests/test_typing.py -->
````diff
diff --git a/tests/test_block_tridiagonal.py b/tests/test_block_tridiagonal.py
index c7bdc25..9962d13 100644
--- a/tests/test_block_tridiagonal.py
+++ b/tests/test_block_tridiagonal.py
@@ -1,4 +1,4 @@
-"""Block-tridiagonal covariances: the class and its numerics.
+"""Block-tridiagonal covariances: the class, its numerics and a campaign with one.

 The numerics are compared with dense matrices of a short record. A dense matrix
 here is (K N, K N): channel by channel, then in time order or, on a WDM grid, in
@@ -13,13 +13,19 @@ from domania.wilson.grid import cells
 from domania.wilson.matrix import build_W
 from scipy.sparse import csr_array

+from conftest import white_covariance
 from enchilada import (
+    BlockState,
     BlockTridiagonalCovariance,
     Covariance,
+    FixedNoiseBlock,
     Grid,
+    L2Data,
     WDMGrid,
+    Wheel,
     transform,
 )
+from enchilada.testing import check_block

 N, FS = 256, 0.5
 SHAPES = [(8, 32), (32, 8), (2, 128)]
@@ -340,3 +346,109 @@ def test_from_bands_refuses_a_nan_off_the_diagonal(cell):
     matrix[cell] = np.nan
     with pytest.raises(ValueError, match="finite"):
         from_dense(matrix, (8, 32))
+
+
+# ---- in a campaign ------------------------------------------------------------
+
+NF, OTHER_NF = 8, 4  # home-grid rows for the 64-sample `observed`, and another's
+
+
+def noise_on(observed, nf=NF, level=1.0):
+    grid = transform(observed, "frequency").grid
+    c = level * spectra(3, observed.num_time_samples)
+    return BlockTridiagonalCovariance.stationary(
+        Covariance(c, channel_names=observed.channel_names, grid=grid),
+        num_frequency_divisions=nf,
+        cutoff=0.0,
+    )
+
+
+class Reader:
+    """A signal block that records the covariance it receives."""
+
+    role = "signal"
+
+    def __init__(self, name):
+        self.name, self.received = name, []
+
+    def state_from_parameters(self, parameters, reference_data):
+        return BlockState()
+
+    def initial_sample(self, conditional_residual, covariance, *, rng):
+        assert covariance.grid == conditional_residual.grid
+        self.received.append(covariance)
+        return BlockState()
+
+    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
+        return self.initial_sample(conditional_residual, covariance, rng=rng)
+
+
+def test_each_block_receives_the_noise_on_its_own_grid(observed):
+    noise, floor = noise_on(observed), white_covariance(observed, 0.5)
+    home = Reader("home")
+    other, frequency, time = Reader("other"), Reader("frequency"), Reader("time")
+    wheel = Wheel(observed, num_frequency_divisions=NF)
+    wheel.add(FixedNoiseBlock("coloured", noise), data_domain="wdm")
+    assert wheel.covariance is noise
+    wheel.add(FixedNoiseBlock("white", floor))
+    wheel.add(home, data_domain="wdm")
+    wheel.add(other, data_domain="wdm", num_frequency_divisions=OTHER_NF)
+    wheel.add(frequency, data_domain="frequency")
+    wheel.add(time, data_domain="time")
+    wheel.run(1)
+    total = noise + transform(floor, "wdm", num_frequency_divisions=NF)
+    np.testing.assert_allclose(dense(home.received[-1]), dense(total), rtol=1e-14)
+    moved = transform(total, "wdm", num_frequency_divisions=OTHER_NF)
+    np.testing.assert_allclose(dense(other.received[-1]), dense(moved), atol=1e-14)
+    for reader in (frequency, time):
+        expected = transform(total, reader.name)
+        assert type(reader.received[-1]) is Covariance
+        np.testing.assert_allclose(
+            reader.received[-1].blocks, expected.blocks, rtol=1e-12
+        )
+
+
+def test_a_noise_block_off_the_home_grid_is_translated_onto_it(observed):
+    noise = noise_on(observed, OTHER_NF)
+    wheel = Wheel(observed, num_frequency_divisions=NF)
+    with pytest.raises(ValueError, match="the block is registered on grid"):
+        wheel.add(FixedNoiseBlock("noise", noise))  # the observation's time grid
+    wheel.add(
+        FixedNoiseBlock("noise", noise),
+        data_domain="wdm",
+        num_frequency_divisions=OTHER_NF,
+    )
+    assert wheel.ledger["noise"].covariance is noise
+    assert_close(dense(wheel.covariance), dense(noise_on(observed)))
+
+
+def test_check_block_compares_a_rebuilt_one(observed):
+    class Drifting(FixedNoiseBlock):
+        rebuild = None
+
+        def state_from_parameters(self, parameters, reference_data):
+            return BlockState(covariance=self.rebuild)
+
+    home = transform(observed, "wdm", num_frequency_divisions=NF)
+    block = Drifting("noise", noise_on(observed))
+    block.rebuild = noise_on(observed)
+    check_block(block, home)
+    for wrong in (noise_on(observed, level=1.1), noise_on(observed).to_diagonal()):
+        block.rebuild = wrong
+        with pytest.raises(ValueError, match="must determine the covariance"):
+            check_block(block, home)
+
+
+def test_a_campaign_file_rebuilds_the_sum(observed, tmp_path):
+    path = tmp_path / "campaign.h5"
+    blocks = [
+        FixedNoiseBlock("home", noise_on(observed)),
+        FixedNoiseBlock("other", noise_on(observed, OTHER_NF)),
+    ]
+    with Wheel(observed, num_frequency_divisions=NF, output_path=path) as wheel:
+        wheel.add(blocks[0], data_domain="wdm")
+        wheel.add(blocks[1], data_domain="wdm", num_frequency_divisions=OTHER_NF)
+        wheel.run(1)
+        expected = dense(wheel.covariance)
+    with L2Data.open(path) as recorded:
+        np.testing.assert_array_equal(dense(recorded.covariance(1, blocks)), expected)
diff --git a/tests/test_typing.py b/tests/test_typing.py
index db105e3..6f49bd7 100644
--- a/tests/test_typing.py
+++ b/tests/test_typing.py
@@ -20,7 +20,7 @@ from dataclasses import dataclass
 import numpy as np
 from typing import Any, assert_type
 from enchilada import (
-    Block, L1Data, Covariance, BlockState, Wheel, WDMGrid, Grid,
+    AnyCovariance, Block, L1Data, Covariance, BlockState, Wheel, WDMGrid, Grid,
     FixedNoiseBlock, L2Data, transform,
 )
 from enchilada.testing import EchoBlock, check_block
@@ -72,7 +72,7 @@ class SampleOnly:

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -84,7 +84,7 @@ class RoleLess:

     def initial_sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None, *, rng: np.random.Generator,
+        covariance: AnyCovariance | None, *, rng: np.random.Generator,
     ) -> BlockState:
         return BlockState()

@@ -95,7 +95,7 @@ class RoleLess:

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -108,13 +108,13 @@ class NoRebuild:

     def initial_sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None, *, rng: np.random.Generator,
+        covariance: AnyCovariance | None, *, rng: np.random.Generator,
     ) -> BlockState:
         return BlockState()

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -128,7 +128,7 @@ class FrozenBlock:

     def initial_sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None, *, rng: np.random.Generator,
+        covariance: AnyCovariance | None, *, rng: np.random.Generator,
     ) -> BlockState:
         return BlockState()

@@ -139,7 +139,7 @@ class FrozenBlock:

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -155,7 +155,7 @@ class ExplicitBlock(Block):

     def initial_sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None, *, rng: np.random.Generator,
+        covariance: AnyCovariance | None, *, rng: np.random.Generator,
     ) -> BlockState:
         return BlockState()

@@ -166,7 +166,7 @@ class ExplicitBlock(Block):

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
````

- [ ] **Step 2: Accept either kind**

```bash
$PY $TMPDIR/take.py 2b
```

<!-- 2b: src/enchilada/_sum_tree.py src/enchilada/block.py src/enchilada/block_state.py src/enchilada/data.py src/enchilada/fixed_noise.py src/enchilada/l2.py src/enchilada/testing.py src/enchilada/wheel.py -->
````diff
diff --git a/src/enchilada/_sum_tree.py b/src/enchilada/_sum_tree.py
index d03c37a..9fd2715 100644
--- a/src/enchilada/_sum_tree.py
+++ b/src/enchilada/_sum_tree.py
@@ -11,10 +11,10 @@ from dataclasses import dataclass, field, replace

 import numpy as np

-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance

 Signal = dict[str, np.ndarray] | None
-Noise = Covariance | None
+Noise = AnyCovariance | None


 def _combine_signals(left: Signal, right: Signal) -> Signal:
@@ -135,8 +135,8 @@ class SignalSum:
 class NoiseSum:
     """A private aggregate of noise blocks' covariances by registration position.

-    Every leaf is a validated Covariance on one grid with one channel order;
-    Wheel guarantees that before storing one, so `Covariance.__add__` never
+    Every leaf is a validated covariance on one grid with one channel order;
+    Wheel guarantees that before storing one, so `+` never
     refuses a sum here for a grid or channel mismatch; only a non-finite total
     can.
     """
diff --git a/src/enchilada/block.py b/src/enchilada/block.py
index eb6852e..83c8a82 100644
--- a/src/enchilada/block.py
+++ b/src/enchilada/block.py
@@ -5,7 +5,7 @@ from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable
 import numpy as np

 from enchilada.block_state import BlockState
-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.data import L1Data

 Role = Literal["signal", "noise"]
@@ -33,14 +33,14 @@ class Block(Protocol):

     `conditional_residual` is the observed data minus every OTHER block's current
     signal; this block's signal is still present. The block does not perform
-    cross-block subtraction or add-back. `covariance` is a `Covariance` on the
-    same grid as `conditional_residual`, or None: for a signal block the sum
+    cross-block subtraction or add-back. `covariance` is a `Covariance` (or, on
+    a WDM grid when a noise block publishes one, a `BlockTridiagonalCovariance`)
+    on the same grid as `conditional_residual`, or None: for a signal block the sum
     over every noise block, for a noise block the sum over the other noise
     blocks (its own last publication is on `current_block_state.covariance`).
     Wheel keeps the campaign on a WDM home grid and brings these inputs to the
     block's grid: the data by exact transforms, the covariance by
-    `transform(covariance, ...)`, which treats every covariance as diagonal in
-    its grid index.
+    `transform(covariance, ...)`.

     Signal and noise blocks share this interface; `role` says which one a
     block is. A signal block publishes a template (None means zero
@@ -83,7 +83,7 @@ class Block(Protocol):
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -93,7 +93,7 @@ class Block(Protocol):
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
diff --git a/src/enchilada/block_state.py b/src/enchilada/block_state.py
index bad6665..f453a6c 100644
--- a/src/enchilada/block_state.py
+++ b/src/enchilada/block_state.py
@@ -5,7 +5,7 @@ from typing import Any

 import numpy as np

-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.domains import WDMGrid, check_wdm_coefficients


@@ -38,7 +38,7 @@ class BlockState:
     """

     template: dict[str, np.ndarray] | None = None
-    covariance: Covariance | None = None
+    covariance: AnyCovariance | None = None
     parameters: dict[str, Any] = field(default_factory=dict)

     def __post_init__(self) -> None:
@@ -60,12 +60,12 @@ class BlockState:
                         f"BlockState.template[{ch!r}] has "
                         f"dtype {arr.dtype}; a signal must be floating or complex"
                     )
-        if self.covariance is not None and not isinstance(self.covariance, Covariance):
+        if not isinstance(self.covariance, AnyCovariance | None):
             raise TypeError("BlockState.covariance must be a Covariance or None")
         if not isinstance(self.parameters, dict):
             raise TypeError("BlockState.parameters must be a dict")

-    def with_covariance(self, covariance: Covariance) -> "BlockState":
+    def with_covariance(self, covariance: AnyCovariance) -> "BlockState":
         """Return a shallow replacement with the supplied covariance.

         Other fields remain shared. Publication occurs only when Wheel adopts
diff --git a/src/enchilada/data.py b/src/enchilada/data.py
index 992a8a2..0f1f073 100644
--- a/src/enchilada/data.py
+++ b/src/enchilada/data.py
@@ -5,7 +5,7 @@ from typing import TYPE_CHECKING, Any, ClassVar, Never
 import numpy as np

 from enchilada.block_state import BlockState, check_on_grid, check_rfft_endpoints
-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.domains import DOMAINS, Grid, WDMGrid, check_wdm_coefficients
 from enchilada.orbits import Orbit

@@ -445,7 +445,7 @@ class L1Data:
         self,
         template: dict[str, np.ndarray] | None = None,
         *,
-        covariance: Covariance | None = None,
+        covariance: AnyCovariance | None = None,
         parameters: dict[str, Any] | None = None,
     ) -> BlockState:
         """Build a `BlockState` and validate its signal against this grid.
diff --git a/src/enchilada/fixed_noise.py b/src/enchilada/fixed_noise.py
index ec3a213..52aa88c 100644
--- a/src/enchilada/fixed_noise.py
+++ b/src/enchilada/fixed_noise.py
@@ -6,6 +6,7 @@ from typing import Any
 import numpy as np

 from enchilada.block_state import BlockState
+from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
 from enchilada.covariance import Covariance
 from enchilada.data import L1Data

@@ -25,15 +26,17 @@ class FixedNoiseBlock:

     role = "noise"

-    def __init__(self, name: str, covariance: Covariance) -> None:
-        if not isinstance(covariance, Covariance):
+    def __init__(self, name: str, covariance: AnyCovariance) -> None:
+        if isinstance(covariance, Covariance):
+            # Unbound call: copy without trusting a subclass's overridden methods.
+            covariance = Covariance.copy(covariance)
+        elif not isinstance(covariance, BlockTridiagonalCovariance):
             raise TypeError(
                 "FixedNoiseBlock covariance must be a Covariance, got "
                 f"{type(covariance).__name__}"
             )
         self.name = name
-        # Unbound call: copy without trusting a subclass's overridden methods.
-        self._covariance = Covariance.copy(covariance)
+        self._covariance = covariance

     def _publish(self) -> BlockState:
         # deepcopy restores a validated Covariance read-only without revalidating.
@@ -42,7 +45,7 @@ class FixedNoiseBlock:
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -58,7 +61,7 @@ class FixedNoiseBlock:
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
diff --git a/src/enchilada/l2.py b/src/enchilada/l2.py
index 8772a1a..90b8e1d 100644
--- a/src/enchilada/l2.py
+++ b/src/enchilada/l2.py
@@ -41,7 +41,7 @@ import numpy as np

 from enchilada.block import ROLES, Block, Role
 from enchilada.block_state import BlockState, check_on_grid
-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.data import L1Data
 from enchilada.domains import Grid, WDMGrid
 from enchilada.translation import _data_on_grid, _state_on_grid, transform
@@ -941,7 +941,7 @@ class L2Data:

     @staticmethod
     def _check_covariance(
-        label: str, covariance: Covariance, reference: L1Data, grid: Grid, step: int
+        label: str, covariance: AnyCovariance, reference: L1Data, grid: Grid, step: int
     ) -> None:
         """The Wheel's covariance checks: channel names and the block's grid."""
         if covariance.channel_names != tuple(reference.channel_names):
@@ -1015,7 +1015,7 @@ class L2Data:
             )
         return {name: named[name] for name in needed}

-    def covariance(self, step: int, blocks: Iterable[Block]) -> Covariance | None:
+    def covariance(self, step: int, blocks: Iterable[Block]) -> AnyCovariance | None:
         """The sum of the noise blocks' covariances at `step`, on the home grid.

         Each rebuilt covariance is translated onto the home grid with
@@ -1029,10 +1029,10 @@ class L2Data:
         self._check_known(named)
         needed = self._required("covariance", "noise", resolved, named)
         home_grid = self.home_grid
-        total: Covariance | None = None
+        total: AnyCovariance | None = None
         for name, state in self._rebuild(resolved, needed).items():
             # A noise rebuild always carries one: `_check_role` enforced it.
-            covariance = cast(Covariance, state.covariance)
+            covariance = cast(AnyCovariance, state.covariance)
             if covariance.grid != home_grid:
                 try:
                     covariance = transform(
diff --git a/src/enchilada/testing.py b/src/enchilada/testing.py
index 16cc795..23cd505 100644
--- a/src/enchilada/testing.py
+++ b/src/enchilada/testing.py
@@ -9,7 +9,7 @@ import numpy as np

 from enchilada.block import Block
 from enchilada.block_state import BlockState, check_on_grid
-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.data import L1Data
 from enchilada.domains import Grid
 from enchilada.l2 import STORED_DTYPES
@@ -43,7 +43,7 @@ class EchoBlock:
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -59,7 +59,7 @@ class EchoBlock:
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
@@ -204,7 +204,9 @@ def _check_round_trip(
                 f"{prefix}: grid {noise_again.grid} differs from the published "
                 f"{noise.grid}"
             )
-        if not _covariance_close(noise_again.blocks, noise.blocks):
+        if type(noise_again) is not type(noise) or not _covariance_close(
+            noise_again.to_diagonal().blocks, noise.to_diagonal().blocks
+        ):
             raise ValueError(f"{prefix}: parameters must determine the covariance")


diff --git a/src/enchilada/wheel.py b/src/enchilada/wheel.py
index 2d46861..cea9422 100644
--- a/src/enchilada/wheel.py
+++ b/src/enchilada/wheel.py
@@ -15,6 +15,7 @@ from enchilada.block import ROLES as ROLES
 from enchilada.block import Block
 from enchilada.block import Role as Role
 from enchilada.block_state import BlockState, check_on_grid
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.covariance import Covariance
 from enchilada.data import L1Data
 from enchilada.domains import Grid, resolve_wdm_grid
@@ -62,13 +63,15 @@ class Wheel:

     A block is served on the grid it asks for at `add`: its residual and
     current state by exact data transforms, the covariance it receives by
-    `transform(covariance, ...)`, which reads every covariance as a diagonal
+    `transform(covariance, ...)`, which reads a `Covariance` as a diagonal
     spectral model (see `transform`). A template it returns is transformed
     onto the home grid and a covariance it returns is translated onto the home
     grid before entering the sums; the ledger keeps the covariance as
     published. A block on the home grid pays no transform. The diagonal
     approximation behind the covariance translation is the user's to assess;
-    Wheel does not restrict grid choices on its account.
+    Wheel does not restrict grid choices on its account. Once a noise block
+    publishes a `BlockTridiagonalCovariance`, so is the noise sum; blocks share
+    it read-only.

     Registration calls the block's `initial_sample` with the residual of the
     blocks registered so far on the block's grid, the covariance its role
@@ -229,7 +232,7 @@ class Wheel:
         return self._on_grid(self._working_residual, self._arrival_data.grid)

     @property
-    def covariance(self) -> Covariance | None:
+    def covariance(self) -> AnyCovariance | None:
         """The sum over every noise block's covariance, on the home grid.

         An independent copy; None until a noise block has published.
@@ -237,8 +240,8 @@ class Wheel:
         total = self._noise_sum.total
         if total is None:
             return None
-        # Leaves were validated at adoption and sums were built by
-        # Covariance.__add__ through the constructor: restore unvalidated.
+        # Leaves were validated at adoption and sums were built through the
+        # constructor: restore unvalidated.
         return deepcopy(total)

     @property
@@ -406,7 +409,7 @@ class Wheel:

     def _block_inputs(
         self, block_name: str, block_grid: Grid, *, role: Role, registered: bool
-    ) -> tuple[L1Data, Covariance | None]:
+    ) -> tuple[L1Data, AnyCovariance | None]:
         """Conditional residual on the block's grid, and the covariance its role gets.

         A registered block's residual leaves its own signal in; a block being
@@ -645,9 +648,11 @@ class Wheel:
                     f"{block_name}.{source_method_name} must return a covariance "
                     f"because {block_name!r} declares role 'noise'"
                 )
-            # Revalidate: callers can edit arrays inside a frozen dataclass.
-            # Unbound call: copy without trusting a subclass's overridden methods.
-            candidate_covariance = Covariance.copy(candidate_block_state.covariance)
+            candidate_covariance = candidate_block_state.covariance
+            if isinstance(candidate_covariance, Covariance):
+                # Revalidate: callers can edit arrays inside a frozen dataclass.
+                # Unbound call: copy without trusting a subclass's overridden methods.
+                candidate_covariance = Covariance.copy(candidate_covariance)
             if candidate_covariance.channel_names != tuple(home.channel_names):
                 raise ValueError(
                     f"{block_name}.{source_method_name} covariance channel_names "
````

- [ ] **Step 3: The README and changelog**

```bash
$PY $TMPDIR/take.py 2c
```

<!-- 2c: README.md CHANGELOG.md -->
````diff
diff --git a/CHANGELOG.md b/CHANGELOG.md
index 144150c..227167d 100644
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -105,6 +105,10 @@ All notable changes to enchilada are documented here. The format follows
   on the home grid as in the ledger, the noise sum on the home grid as
   `wheel.covariance`, and the residual formed on the home grid and returned on
   the observation grid as `wheel.working_residual`.
+- `BlockTridiagonalCovariance`: sparse noise covariance on a WDM grid between
+  cells of the same or neighbouring frequency bands, for every pair of channels.
+  A noise block may publish one; it adds to a `Covariance`, and `transform` takes
+  it to other grids. `to_diagonal()` turns either kind into a `Covariance`.
 - The examples (`toy_fit.py` via `run_toy_fit(output_path=...)`,
   `noise_floor.py`, the Block authoring tutorial, `forge/wheel.ipynb`) record
   their campaigns and read chains back from the file;
@@ -118,6 +122,8 @@ All notable changes to enchilada are documented here. The format follows
   ('signal' or 'noise'), initial_sample(conditional_residual, covariance, *,
   rng), sample(conditional_residual, covariance, current_block_state, *, rng)
   and state_from_parameters(parameters, reference_data).`
+- **Breaking for static checkers:** a `Block` takes `covariance: AnyCovariance |
+  None`, so a block annotated `Covariance | None` no longer matches the protocol.
 - **Breaking:** h5py is a core dependency (the Wheel writes HDF5), so Mojito
   loading and `NumericOrbit.from_hdf5` need no extra.
 - **Breaking:** the core depends on `numpy>=2.1`, `scipy>=1.14.1` and
diff --git a/README.md b/README.md
index e9dd8fe..c56070e 100644
--- a/README.md
+++ b/README.md
@@ -181,7 +181,8 @@ Implement the `Block` protocol:
   operations. The simplest block ends `initial_sample` and `sample` by calling
   it. `check_block` and `L2Data` call it; the Wheel never does during sampling.

-`conditional_residual` is an `L1Data`; `covariance` is a `Covariance` on the same
+`conditional_residual` is an `L1Data`; `covariance` is a `Covariance` (or a
+[`BlockTridiagonalCovariance`](#block-tridiagonal-noise)) on the same
 grid as `conditional_residual`, or `None`: a signal block receives the sum over
 every noise block, a noise block the sum over the *other* noise blocks (its own
 last publication is on `current_block_state.covariance`); and
@@ -697,6 +698,51 @@ wheel.add(wdm_block, data_domain="wdm")  # served on the home grid itself
 The [translation notebook](examples/domain_translation.ipynb) walks through the
 same API with plots, round-trip checks, and blocks using different domains.

+## Block-tridiagonal noise
+
+A `Covariance` treats the cells of a WDM grid as independent of one another. A
+noise block registered on a WDM grid may publish a `BlockTridiagonalCovariance`
+instead, which also holds the covariance of any two cells in the same frequency
+band or in neighbouring ones, for every pair of channels. Stationary noise has
+exactly this form, complex cross terms included; slowly varying noise has it
+closely.
+
+```python
+from enchilada import BlockTridiagonalCovariance, FixedNoiseBlock
+
+# spectrum: a Covariance on a frequency grid
+noise = BlockTridiagonalCovariance.stationary(spectrum, num_frequency_divisions=32)
+wheel.add(FixedNoiseBlock("instrument", noise), data_domain="wdm")
+```
+
+For other noise, `BlockTridiagonalCovariance.from_bands` takes dense matrices one
+band at a time. The noise sum is block-tridiagonal as soon as one term is. Blocks
+on a WDM grid then receive a `BlockTridiagonalCovariance`, shared and read-only;
+`covariance.to_diagonal()` turns either kind into a `Covariance`. Blocks on a time
+or frequency grid always receive a `Covariance`. **A likelihood that uses the
+off-diagonal terms is yours to write.**
+
+Bands run from 0 (DC) to `Nf` (Nyquist). With band `m`'s coefficients listed
+channel by channel,
+
+```python
+cells = residual.wdm_grid.band_index(m)
+w_m = np.concatenate([residual.channel_data[ch][cells] for ch in noise.channel_names])
+```
+
+`noise.same_band[m]` is the covariance of `w_m` with itself and
+`noise.next_band[m]` that of `w_m` with `w_{m+1}`, as `scipy.sparse.csr_array`s.
+
+Correlations at or below `cutoff` (default 1e-8) are not stored. Too large a cutoff
+makes the matrix lose positive definiteness, which enchilada does not check, and
+gives a block on a frequency grid wrong variances at exact TDI nulls. At the default,
+stationary TDI 2.0 noise in X, Y, Z on 4096 x 256 cells takes 9 GB, against 39 GB
+dense.
+
+Register the noise block on the home grid. Anywhere else its covariance is
+translated at every publication, and a block off the home grid has the noise sum
+translated at every visit: one to two minutes at that size, or seconds to time.
+
 ## Conventions and consistency checking

 Cross-group runs fail through silently mismatched conventions, so enchilada
````

- [ ] **Step 4: Run the Verify command, then the full check.** Expected: 948 passed, 5 skipped.

- [ ] **Step 5: Commit**

```bash
git add tests/test_block_tridiagonal.py tests/test_typing.py src/enchilada/_sum_tree.py src/enchilada/block.py src/enchilada/block_state.py src/enchilada/data.py src/enchilada/fixed_noise.py src/enchilada/l2.py src/enchilada/testing.py src/enchilada/wheel.py README.md CHANGELOG.md
git commit -m "Noise blocks may publish a block-tridiagonal covariance" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
