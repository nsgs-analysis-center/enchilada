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
        """A_band at these bins, for the band's first `count` cells or for all.

        A_m(k, n) = phi(k - (m - 1) Nt/2) exp(-2 pi i k n / Nt)
        i^((m + n) mod 2) / (sqrt(P_m) dt), with P_m = `parities(m)`.
        """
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
        # Beyond the phases p and p' carry, columns 2j + p and 2j' + p' differ by
        # exp(2 pi i k 2(j - j') / Nt) over the bins: every second lag of a
        # length-Nt inverse FFT.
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

        same = with_band(p)
        # T C T^T is symmetric only to rounding, which a far stronger neighbouring
        # source band can push past from_bands' tolerance.
        same = 0.5 * (same + same.T)
        return same, with_band(p + 1) if p + 1 < new.num_bands else None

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
