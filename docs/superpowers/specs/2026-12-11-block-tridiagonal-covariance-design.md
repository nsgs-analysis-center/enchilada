# Block-tridiagonal noise covariances

**Date:** 2026-12-11
**Status:** approved design, spec awaiting review
**Builds on:** `docs/superpowers/specs/2026-11-21-wdm-home-grid-design.md` (PR #15, home grid and covariance translation)

## Summary

A noise block may publish one of two kinds of covariance:

- **Diagonal:** today's `Covariance`, one K x K channel matrix per grid point.
  Its code and its cost do not change.
- **Block-tridiagonal:** the new `BlockTridiagonalCovariance`, on a WDM grid.
  It holds the covariance between any two cells in the same frequency band or
  in neighbouring bands, for every pair of channels. Stationary noise has
  exactly this form on every WDM grid, cross terms included. Slowly varying
  noise has it closely: to rounding for slow gains on stationary noise, and
  less well as the variation gets faster (section 11).

enchilada holds, checks, sums and translates both kinds and hands them to
blocks. It computes no likelihood, solve or log-determinant.

This reverses one decision of the 2026-11-21 design: a covariance no longer has
to be diagonal in the grid index. The diagonal translation rule still applies
to every diagonal covariance.

## User decisions (already made)

- "The explicit block-tridiagonal matrix with K x K cross-channel blocks for
  now." A noise block fills in any entries it likes, stationary or
  time-varying.
- "Make sure we also handle the case of diagonal noise matrices explicitly,
  because the diagonal version should be MUCH faster and we want to support
  that."
- "Do not implement any likelihoods. These are implemented by the user."
- "We definitely need the cross terms to be possibly used in all scenarios."
- Gaps and masked cells come later.
- Approved 2026-12-11: translation by the exact map between WDM grids (section
  4) in place of reading a spectrum back, and no check of positive
  definiteness.

## 1. The new type

```python
@dataclass(frozen=True, eq=False)
class BlockTridiagonalCovariance:
    same_band: tuple[np.ndarray, ...]            # Nf + 1 arrays
    next_band: tuple[np.ndarray, ...]            # Nf arrays
    channel_names: tuple[str, ...]               # keyword only
    grid: Grid                                   # keyword only, a WDM grid
```

Band `m` runs from 0 (DC) to `Nf` (Nyquist). It has `n_m` cells, in order of
increasing column: `n_m = Nt`, except `Nt / 2` in bands 0 and `Nf`, which have
cells at even columns only.

| Array | Shape | Entry `[a, b, i, j]` |
|---|---|---|
| `same_band[m]` | `(K, K, n_m, n_m)` | E[x_a(band m, cell i) x_b(band m, cell j)] |
| `next_band[m]` | `(K, K, n_m, n_{m+1})` | E[x_a(band m, cell i) x_b(band m+1, cell j)] |

Channels `a`, `b` follow `channel_names`, as in `Covariance.blocks`. The entry
from band `m + 1` back to band `m` is not stored: it is
`next_band[m][b, a, j, i]`, with the channels swapped as well as the cells. For
`a != b` it is not the transpose of the pair's own `next_band[m][a, b]`. Any
two cells two or more bands apart have covariance zero.

Units are those of `Covariance` on a WDM grid: squared WDM coefficients, so
white noise of one-sided PSD `S` has variance `S / 2`.

### Cells in a data array

WDM data arrays are folded: row 0 holds the DC band in its even slots and the
Nyquist band in its odd slots. A new method maps a band to its cells:

```python
WDMGrid.band_index(band: int) -> tuple[int, slice]
```

`values[grid.wdm_grid.band_index(m)]` is band `m` of one channel's array, in
the order the covariance uses, and the same index assigns. It is
`(0, slice(0, None, 2))` for `m = 0`, `(0, slice(1, None, 2))` for `m = Nf`
and `(m, slice(None))` otherwise. A band outside `0..Nf` is a `ValueError`.

### Construction

The constructor checks, with `ValueError` unless noted:

- `grid` is a `Grid` (else `TypeError`) with `data_domain == "wdm"`;
- `channel_names` by the rule `Covariance` uses;
- `same_band` and `next_band` are tuples or lists of `Nf + 1` and `Nf` numpy
  arrays (else `TypeError`) of the shapes above;
- every array is `float64` (else `TypeError`) and finite;
- every variance is positive;
- `same_band[m]` is symmetric: `[a, b, i, j]` and `[b, a, j, i]` agree to
  1e-10 of the product of the two cells' standard deviations.

**It does not check positive definiteness.** That takes a factorisation of the
whole matrix, which costs as much as the factorisation in the user's
likelihood; the class docstring says so.

**It does not copy.** It marks the caller's own arrays read-only and keeps
them, so a later write raises. A write through some other view of the same
memory cannot be detected and is the caller's error: the Wheel may already
have used the old values. To change a covariance, build a new one.
`copy.copy` and `copy.deepcopy` return the object itself. Pickling restores read-only arrays without checking again, as
`Covariance` does. Equality is identity.

### Methods

- `to_diagonal() -> Covariance`: the K x K matrix at each cell, on the same
  grid. `Covariance` gains the same method returning itself, so a block that
  wants the diagonal kind writes `covariance = covariance.to_diagonal()`
  whichever it was given.
- `check_compatible(data)`: same channels and grid, as on `Covariance`.
- `stationary(...)`: the builder in section 5.

Reading an attribute the class lacks raises `AttributeError` with a pointer to
`to_diagonal()`, because that is what a block written for `Covariance` hits.

## 2. Sums

| Left + right | Result |
|---|---|
| `Covariance` + `Covariance` | `Covariance`, by today's code |
| block-tridiagonal + block-tridiagonal | block-tridiagonal |
| either mixture | block-tridiagonal: the diagonal one is added to the diagonals of `same_band`; `next_band` is shared, not copied |

Both operands need the same grid and channel order, with today's error
messages. A sum is checked for finite values only; symmetry and positive
variances carry over from the operands.

`Covariance.__add__` already returns `NotImplemented` for an unknown type, so
the new class supplies `__add__` and `__radd__` and `NoiseSum` needs no new
logic. A campaign whose noise is all diagonal runs none of the new code.

## 3. The Wheel

The Wheel keeps its WDM home grid, and the noise sum lives there.

**Publishing.** A noise block publishes either kind on its registered grid. A
block-tridiagonal covariance is WDM-only, so a block registered on a time or
frequency grid that publishes one meets today's "publish the covariance on the
grid of the data the block received" refusal. Off the home grid it is
translated onto it once, for the sum; the ledger keeps the original.

**Republishing costs nothing.** When a noise block returns the very object the
ledger already holds (its own last publication, for example
`current_block_state.covariance`), the Wheel skips the checks, the translation
and the sum. `FixedNoiseBlock` accepts either kind and gets this for free.

**What a block receives** when the sum is block-tridiagonal:

| Block's grid | Receives |
|---|---|
| home grid | the sum itself, shared read-only |
| another WDM grid | a `BlockTridiagonalCovariance` by the exact map |
| frequency | a `Covariance`: the exact K x K matrix at each bin, complex cross terms included |
| time | a `Covariance`: the exact K x K matrix at each sample |

When the sum is diagonal, every block receives what it does today. A block on
a time or frequency grid therefore never sees the new type.

On a time or frequency grid the variances are exact, but correlations between
different bins or samples are left out. For stationary noise there are none
between bins. For time-varying noise between bins, and for any coloured noise
between samples, there are, and judging that approximation is the block's job.

**Working only on change.** The Wheel caches each block-tridiagonal covariance
it hands out, by target grid and by which noise block is left out of the sum.
That covers translations, and also the left-out sums on the home grid, which
`NoiseSum.excluding` would otherwise rebuild on every visit. The cache is
emptied whenever the noise sum changes.

**Sharing.** Blocks otherwise receive independent copies; a block-tridiagonal
covariance is the exception. `wheel.covariance`, the ledger and the block
inputs all hand out the same read-only object.

## 4. Translation

`transform` accepts the new type. The source grid in and out returns the same
object. Otherwise, let `A_m` be the rfft of band `m`'s atoms, so that a record
`x` with WDM coefficients `w` has

    rfft(x) = sum over m of A_m w_m

and `A_m` is nonzero only on the bins `(m-1) Nt/2` to `(m+1) Nt/2`. Let `eta`
be 1 at DC and Nyquist and 2 at every other bin. Every result below is built
from these matrices, taken from the Meyer window domania's transforms use.

**To another WDM grid.** The coefficients on the two grids are related by an
orthogonal matrix `T`, whose block from source band `m` to target band `p` is

    T(p, m) = (dt / N) Re[ A'_p^H diag(eta) A_m ]

It vanishes unless the two bands overlap in frequency. The result is
`T C T^T`, keeping the blocks with target bands at most one apart.

- For stationary noise nothing is dropped and the result is exact.
- For time-varying noise the only error is what falls outside neighbouring
  bands, on the source grid (never published) or on the target grid (dropped).

**To frequency.** The K x K matrix at bin `k`, in `Covariance`'s units, is

    dt^2 * sum over bands m, m' of [ A_m C(m, m') A_m'^H ](k, k)

made exactly Hermitian, and real at DC and Nyquist. The array is real when
`K = 1` and complex otherwise.

**To time.** The matrix at each sample, from the full second moments of the
spectrum (both E[X X^H] and E[X X^T]), by one inverse FFT per channel pair.

A translated `Covariance` goes through `Covariance`'s constructor, so a result
that is not positive definite at some point raises `ValueError` there.

## 5. Building a stationary covariance

```python
BlockTridiagonalCovariance.stationary(
    spectrum: Covariance, *,
    num_frequency_divisions=None, num_time_divisions=None,
)
```

`spectrum` is a `Covariance` on a frequency grid, cross terms real or complex.
With its array `c` (shape `(K, K, bins)`), the block between bands `m` and
`m'` is

    (1 / N^2) Re[ A_m^H diag(eta c_ab) A_m' ]

The conjugate is on the row's atoms. Swapping it gives the covariance of the
conjugate spectrum, which is a different matrix for complex cross terms. The
division counts follow `resolve_wdm_grid`'s rules.

domania's builder is not used: it takes one real, non-negative spectrum.

## 6. Blocks and type hints

`AnyCovariance = Covariance | BlockTridiagonalCovariance` is exported next to
the class. `BlockState.covariance`, the `Block` protocol, `L1Data.block_state`,
`wheel.covariance`, `L2Data.covariance` and `FixedNoiseBlock` use it.

At run time, existing blocks behave as before in two cases: when all the noise
is diagonal, and when the block is on a time or frequency grid. A block on a
WDM grid that reads `.pair` or `.blocks` raises `AttributeError` once a noise
block publishes the new kind; calling `to_diagonal()` first is the fix. Under
a static type checker, any block that annotates its input `Covariance | None` no longer matches the
`Block` protocol and needs `AnyCovariance | None`. The repository's own blocks
are updated, and the changelog says so.

## 7. Campaign files

The file format does not change: files hold parameters, not covariances.
`L2Data.covariance` and `L2Data.states` work with both kinds through
`transform` and `+`. `check_block` compares a rebuilt block-tridiagonal
covariance to the published one at `check_block`'s tolerance (1e-9 of the two
cells' standard deviations).

## 8. Files

| File | Change |
|---|---|
| `src/enchilada/block_tridiagonal.py` | new: the class and `AnyCovariance` |
| `src/enchilada/_wdm_bands.py` | new, private: atoms, WDM-to-WDM map, per-bin and per-sample matrices, stationary builder |
| `domains.py` | `WDMGrid.band_index` |
| `covariance.py` | `Covariance.to_diagonal` |
| `translation.py` | `transform` overload |
| `wheel.py` | publication, republication, hand-out, cache |
| `_sum_tree.py`, `block.py`, `block_state.py`, `data.py`, `fixed_noise.py`, `l2.py` | type hints, error messages, docstrings |
| `testing.py` | comparison in `check_block` |
| `__init__.py` | exports |
| README, CHANGELOG | the second kind, the layout of one band's matrix, the cost table, the re-annotation note |

`examples/` blocks change annotations only.

## 9. Tests

Accuracy is checked against dense matrices on small grids (N <= 512, including
`Nf = 2` and `Nt = 8`), with K = 1, 2 and 3:

- the builder against `W C W^T` with real negative and complex cross spectra:
  1e-12;
- WDM to WDM, both directions: 1e-12 for stationary noise and for slow
  per-channel gains, against the truth; and against a dense `T C T^T` for
  noise that does not fit the form;
- to frequency and to time, against the truth: 1e-12;
- the sign of the cross terms, against a delayed copy of one channel that
  shares no code with the builder;
- controls that must fail: the conjugate on the column's atoms, and the lower
  block taken as the pair's own transpose.

Behaviour:

- every construction check; arrays not copied; a write to a caller's array
  afterwards raises; `deepcopy` returns the object; pickling round-trips;
- sums of every combination, in both orders, and the refusals;
- an all-diagonal campaign with the new numerics patched to raise: it runs, and
  the existing suite passes, with only type annotations edited;
- each row of section 3's tables;
- republishing the same object does no checks, translation or sum;
- two blocks on one grid share one translation, a left-out sum is formed once,
  and a new publication causes new ones;
- a failed publication leaves the campaign as it was;
- `check_block` and `L2Data` with a block-tridiagonal noise block;
- typing: the consumer test covers the new type and the re-annotated blocks.

## 10. Cost

Storage is 18 N Nt numbers for three channels and 2 N Nt for one:

| 2^20 samples | One channel | Three channels |
|---|---|---|
| Nf = 512, Nt = 2048 | 34 GB | 309 GB |
| Nf = 4096, Nt = 256 | 4.3 GB | 39 GB |

Measured with a prototype on matrices of 0.3 to 2.4 GB: building, 1 to 2 s per
GB; translating between WDM grids, 2 to 9 s per GB. At 39 GB that extrapolates
to one to six minutes per translation. Publishing on the home grid costs none.

That table is for one matrix. A campaign with one block-tridiagonal noise
block on the home grid holds one, because the ledger and the sum share it. It
holds another for each of these:

- publishing off the home grid (the original beside its translation);
- each other WDM grid a block asks for;
- each further block-tridiagonal noise block, plus the sums that combine them
  (a diagonal noise block adds only a new `same_band`, half a matrix).

While a new publication is being adopted, the old and the new are both held.

## 11. Evidence

Errors from the prototype, on records of 128 to 512 samples:

| Check | Error |
|---|---|
| builder vs dense | 4e-15 |
| to frequency and to time, stationary and slow gains | 1e-14 |

| WDM to WDM | Error in the blocks kept | Largest correlation left out |
|---|---|---|
| stationary with complex cross terms, K = 2 and 3 | 1e-14 | 2e-15 |
| slow gains (one cycle per record, 30 %) | 1e-14 | 2e-15 |
| fast gains (three cycles per record) | 2e-4 | 1e-4 |
| a delay drifting 0.1 column | 2e-4 | 6e-3 |
| a delay drifting one full column | up to 0.8 | 0.8: not block-tridiagonal |

"Left out" is what the true covariance has beyond neighbouring bands on either
grid. The second table is relative to the cells' standard deviations, the first
to the largest entry. LISA's own drift rates have not been measured.

## 12. Out of scope

- Likelihoods, solves, log-determinants, positive-definiteness checks.
- Gaps and masked cells.
- A builder for time-varying noise; the block fills in its own entries.
- Replacing the home grid.
- `float32` storage, compressed storage, writing covariances to campaign files.
- Deriving A, E, T from X, Y, Z for the new kind.
