"""Noise covariance between cells of neighbouring frequency bands on a WDM grid."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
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
    form on every WDM grid, and noise that varies slowly compared with a few WDM
    columns has it closely.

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
        generator, only two bands are dense at once. Each ``same_band[m]`` must
        be symmetric to 1e-10 of the standard deviations, and is made exactly
        symmetric before small correlations are dropped.
        """
        same_band: list[csr_array] = []
        next_band: list[csr_array] = []
        waiting, previous_sd = None, np.empty(0)
        for band, (same, following) in enumerate(bands):
            sd = np.sqrt(np.diag(same))
            if np.any(np.abs(same - same.T) > 1e-10 * np.outer(sd, sd)):
                raise ValueError(f"band {band}'s same-band matrix must be symmetric")
            symmetric = 0.5 * (same + same.T)
            same_band.append(_sparse(symmetric, cutoff * np.outer(sd, sd)))
            if waiting is not None:
                next_band.append(_sparse(waiting, cutoff * np.outer(previous_sd, sd)))
            waiting, previous_sd = following, sd
        if waiting is not None:
            raise ValueError("the last band's next-band matrix must be None")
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

    def __reduce__(self) -> tuple[Any, ...]:
        # Unpickled arrays are new and writeable: rebuild through the constructor.
        settings: dict[str, Any] = {
            "channel_names": self.channel_names,
            "grid": self.grid,
            "cutoff": self.cutoff,
        }
        return partial(type(self), **settings), (self.same_band, self.next_band)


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
