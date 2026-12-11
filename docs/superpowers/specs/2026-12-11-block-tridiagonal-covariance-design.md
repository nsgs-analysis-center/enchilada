# Block-tridiagonal noise covariances

**Date:** 2026-12-11
**Status:** approved 2026-12-11; amended for sparse storage, then cut down the
same day ("Try to make the changes minimal and maintainable"). Commit 62fb55b
holds the longer version of this spec and its plan.
**Builds on:** `docs/superpowers/specs/2026-11-21-wdm-home-grid-design.md`

## Summary

A noise block may publish one of two kinds of covariance:

- **Diagonal:** today's `Covariance`, one K x K channel matrix per grid point.
  Its code and its cost do not change.
- **Block-tridiagonal:** the new `BlockTridiagonalCovariance`, on a WDM grid. It
  holds the covariance of any two cells in the same frequency band or in
  neighbouring bands, for every pair of channels, as sparse matrices. Stationary
  noise has exactly this form, cross terms included; slowly varying noise has it
  closely.

enchilada holds, checks, adds and translates both. It computes no likelihood.

## User decisions

- "The explicit block-tridiagonal matrix with K x K cross-channel blocks for now."
- "Make sure we also handle the case of diagonal noise matrices explicitly,
  because the diagonal version should be MUCH faster and we want to support that."
- "Do not implement any likelihoods. These are implemented by the user."
- "We definitely need the cross terms to be possibly used in all scenarios."
- `scipy.sparse` storage, with a cutoff on correlations (1e-8 unless a noise block
  sets its own) and arithmetic one band at a time.
- Translation by the exact map between WDM grids; no check of positive
  definiteness. Gaps and masked cells come later.
- Slow translation is acceptable: "these options won't be used often."
- "Try to make the changes minimal and maintainable."

## The type

```python
@dataclass(frozen=True, eq=False)
class BlockTridiagonalCovariance:
    same_band: tuple[csr_array, ...]     # Nf + 1 matrices
    next_band: tuple[csr_array, ...]     # Nf matrices
    channel_names: tuple[str, ...]       # keyword only
    grid: Grid                           # keyword only, a WDM grid
    cutoff: float = 1e-8                 # keyword only
```

Band `m` runs from 0 (DC) to `Nf` (Nyquist) and has `n_m = Nt` cells, or `Nt / 2`
in the first and last. With `w_m` its coefficients listed channel by channel,
`same_band[m]` is E[w_m w_m^T] and `next_band[m]` is E[w_m w_{m+1}^T]. Units are
those of `Covariance` on a WDM grid. `WDMGrid.band_index(m)` says where band `m`
sits in a coefficient array.

- **Construction** checks shapes, finiteness, positive variances and symmetry,
  not positive definiteness. It keeps the arrays and makes them read-only;
  `deepcopy` returns the object, so nothing copies gigabytes.
- **`from_bands`** builds one from dense matrices, one band at a time. Each
  same-band matrix must be symmetric to 1e-10 of the standard deviations; a
  translation makes its own exactly symmetric first.
- **`stationary`** builds the exact one from a spectrum (a `Covariance` on a
  frequency grid).
- **`to_diagonal()`** gives the `Covariance` of each cell. `Covariance` has it too,
  returning itself.
- **`+`** works with either kind and gives a block-tridiagonal one, with the
  smaller cutoff.

The last two builders, and a translation to another WDM grid, drop every entry
whose correlation is at or below `cutoff`.

`AnyCovariance = Covariance | BlockTridiagonalCovariance` names the two in
annotations. They stay separate types: as a subclass of `Covariance`, a
block-tridiagonal one would silently turn diagonal wherever existing code copies
or rebuilds a `Covariance`.

## In a campaign

A noise block registered on a WDM grid may publish one. The noise sum on the home
grid is block-tridiagonal as soon as one term is, and then:

| Block's grid | Receives |
|---|---|
| home grid | the sum itself, shared read-only |
| another WDM grid | a `BlockTridiagonalCovariance`, by the exact map |
| frequency | a `Covariance`: the exact channel matrix at each bin, complex cross terms included |
| time | a `Covariance`: the translation of `to_diagonal()`, as for diagonal noise |

Translations are not kept: a block off the home grid pays for one at each visit,
and a noise block off it at each publication.

A block on a WDM grid that reads `.pair` or `.blocks` fails with `AttributeError`
once a noise block publishes the new kind; calling `to_diagonal()` first fixes
it. Under a static checker, a block annotated `Covariance | None` no longer
matches the `Block` protocol.

Campaign files do not change. `check_block` requires a rebuilt covariance to be of
the published kind and compares the channel matrix of each cell.

## Numerics

With `A_m` the rfft of band `m`'s atoms, `rfft(x)` is the sum of `A_m w_m`. `eta`
is 1 at DC and Nyquist and 2 at every other bin.

| Result | Formula |
|---|---|
| stationary, bands m and m' | `Re[A_m^H diag(eta c) A_m'] / N^2`, by FFT |
| another WDM grid | `T C T^T`, `T(p, m) = (dt / N) Re[A'_p^H diag(eta) A_m]`, cut to neighbouring bands |
| frequency bin k | `dt^2 * sum of [A_m C(m, m') A_m'^H](k, k)` |

In the first, the conjugate sits on the row's atoms. On the column's it gives the
covariance of the conjugate spectrum, a different matrix when cross terms are
complex.

Against dense matrices on small grids these agree to 1e-12, for stationary noise
and for slow gains. Earlier experiments gave errors of 2e-4 between WDM grids for
a gain of three cycles per record, and found noise whose delays drift by a full
column not to be block-tridiagonal.

## Cost

Stationary TDI 2.0 noise (equal arms), 3 channels, 2^20 samples, default cutoff:

| Grid | Dense | X, Y, Z | A, E, T |
|---|---|---|---|
| 4096 x 256 | 39 GB | 9.3 GB, built in 19 s | 3.6 GB, 7 s |
| 512 x 2048 | 309 GB | 13.4 GB, 23 s | 5.1 GB, 9 s |

From the first grid, X, Y, Z takes 100 s to twice the rows, 270 s to half the
rows, 85 s to frequency and 2 s to time (measured at fc673de).

The cutoff: the largest relative error in the variance of any combination of the
channels, 128 x 256 grid.

| Cutoff | X, Y, Z | A, E, T |
|---|---|---|
| 1e-6 | 5e-1 | 1e-1 |
| 1e-8 | 3e-3 | 1e-3 |
| 1e-10 | 2e-5 | 1e-5 |

X, Y, Z at 1e-4 is not positive definite at 0.1 and 0.5 mHz (4096 x 256 grid).

The cutoff is relative to whole bands, so single frequency bins at a TDI null
suffer: at 1e-8, X, Y, Z without a noise floor gave a bin 48 times off (4096 x
256) and a bin that is not positive definite (2^14 samples), which refuses a
frequency-grid block. In the cases tried, 1e-12 or A, E, T avoided it; 1e-12
took 2.6 to 3 times the storage of 1e-8 (128 x 256 and 512 x 256 grids).

## Out of scope

Likelihoods and solves; gaps and masked cells; a builder for time-varying noise;
replacing the home grid; keeping translations between visits; an exact
translation to time.
