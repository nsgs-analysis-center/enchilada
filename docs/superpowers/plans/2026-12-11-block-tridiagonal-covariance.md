# Block-Tridiagonal Covariance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:subagent-driven-development (recommended) or superpowers-extended-cc:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A noise block on a WDM grid may publish a `BlockTridiagonalCovariance` (the covariance of any two cells in the same or neighbouring frequency bands, for every pair of channels, stored sparse), which enchilada checks, sums, translates and hands to every block; today's `Covariance` keeps its code path and its cost.

**Architecture:** `block_tridiagonal.py` holds the class: one `scipy.sparse.csr_array` per band and per pair of neighbouring bands. `_wdm_bands.py` (private) holds the numerics, built on the rfft of the WDM atoms: the stationary builder, the exact map between WDM grids, and the exact channel matrix per bin or sample. The Wheel keeps its home grid; it shares these covariances read-only instead of copying them, skips a publication it already holds, and keeps each translation until the noise sum changes.

**Tech Stack:** Python 3.12+, NumPy, SciPy (`scipy.sparse`, already a core dependency), domania 3.0 (`sample_window`, `MEYER`); pytest, ruff, mypy. No dependency changes.

**User decisions (already made):**
- "The explicit block-tridiagonal matrix with K x K cross-channel blocks for now."
- "Make sure we also handle the case of diagonal noise matrices explicitly, because the diagonal version should be MUCH faster and we want to support that."
- "Do not implement any likelihoods. These are implemented by the user."
- "We definitely need the cross terms to be possibly used in all scenarios." Slowly time-varying noise counts as block-tridiagonal; nothing may refuse it or call it unsupported.
- Gaps and masked cells come later.
- Sparse storage approved: `scipy.sparse`, a cutoff on correlations of 1e-8 that each noise block may set for itself, arithmetic one band at a time.
- Translation by the exact map between WDM grids; no check of positive definiteness.

**Refinements of the spec recorded here (not open questions; reviewers compare against these):**
- **The conjugate sits on the row's atoms** in the stationary builder. On the column's it gives the covariance of the conjugate spectrum, a different matrix when cross terms are complex. `test_the_sign_of_a_delay` pins it without using any spectrum formula. Do not "fix" it.
- **`eta` is 1 at DC and Nyquist and 2 elsewhere**, because the rfft stores one bin of each conjugate pair.
- **Blocks are made exactly symmetric before the cutoff is applied.** Otherwise rounding can keep one of two mirrored entries and drop the other, and the symmetry check then fails.
- **The constructor wraps the caller's arrays in its own `csr_array`s** and marks both read-only, so rebinding an attribute of the caller's matrix changes nothing here.
- **`__getattr__` is hidden from type checkers** (`if not TYPE_CHECKING`). Visible, it would make every misspelled attribute pass mypy.
- **`transform` to the grid a block-tridiagonal covariance is on returns the object itself**; every other same-grid `transform` returns a copy.
- **Recognising a republished covariance is by identity.** `copy.deepcopy` returns a block-tridiagonal covariance itself, so identity survives the Wheel's snapshots. `FixedNoiseBlock` therefore keeps the object it was given.
- **The Wheel's cache holds results of a block-tridiagonal sum only.** An all-diagonal campaign never touches it, and a test makes the new code raise to prove that. A cached `Covariance` is still copied for each block.
- **`check_block` allows 1e-9 plus the larger cutoff**: two builds that differ by rounding may disagree about an entry at the cutoff.

**Spec:** `docs/superpowers/specs/2026-12-11-block-tridiagonal-covariance-design.md`. **Branch:** `block-tridiagonal`, in the worktree `/Users/aaron/Documents/lisa/enchilada/.claude/worktrees/block-tridiagonal`. Nothing is pushed by this plan. Commit trailer, every commit:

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

Every code block below was run in a copy of this branch. Each is preceded by a marker such as `<!-- 1a: tests/dense_wdm.py -->`. A `python` block is a whole new file; a `diff` block is a patch. Save this, then pass it the markers a step names. `$TMPDIR` can differ between sessions and subagents, so save it again wherever `$TMPDIR/take.py` is missing:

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

### Task 1: The covariance class

**Goal:** `BlockTridiagonalCovariance` exists: built from sparse matrices or from dense blocks one band at a time, checked, added to either kind, reduced to a `Covariance`, and shared rather than copied.

**Files:**
- Create: `src/enchilada/block_tridiagonal.py` (the class, `AnyCovariance`)
- Create: `src/enchilada/_wdm_bands.py` (only `Band` and `band_sizes` for now)
- Modify: `src/enchilada/domains.py` (`WDMGrid.band_index`)
- Modify: `src/enchilada/covariance.py` (`to_diagonal`; the layout checks both kinds share)
- Modify: `src/enchilada/__init__.py` (exports)
- Create: `tests/dense_wdm.py` (dense matrices to compare with), `tests/test_block_tridiagonal.py`
- Modify: `tests/test_typing.py` (the pinned list of exports)

**Acceptance Criteria:**
- [ ] Every check in section 1 of the spec raises the error the tests name; a matrix that is not positive definite is accepted
- [ ] `data`, `indices` and `indptr` are the caller's own arrays, read-only afterwards; `copy` and `deepcopy` return the object; pickling restores without checking
- [ ] `from_bands` holds the dense blocks of at most two bands at a time and drops exactly the entries at or below the cutoff
- [ ] Sums of every combination in both orders match dense sums; mismatched grids, channel orders and types are refused; `Covariance + Covariance` is unchanged
- [ ] `WDMGrid.band_index(m)` agrees with domania's cell layout for every band

**Verify:** `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl /Users/aaron/Documents/lisa/enchilada/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_block_tridiagonal.py tests/test_typing.py` → all pass

**Steps:**

- [ ] **Step 1: Write the tests**

```bash
$PY $TMPDIR/take.py 1a 1b 1c
```

<!-- 1a: tests/dense_wdm.py -->
```python
"""Dense covariance matrices of small records, to check the band-by-band code against.

A dense matrix here is (K N, K N): channel by channel, and within a channel in
time order or, on a WDM grid, in the order of the raveled coefficient array.
"""

import numpy as np
from domania.wilson.matrix import build_W

from enchilada import Grid, WDMGrid

FS = 0.5


def grid_of(num_frequency_divisions, num_time_divisions):
    return Grid(
        "wdm",
        num_frequency_divisions * num_time_divisions,
        FS,
        WDMGrid(
            num_frequency_divisions=num_frequency_divisions,
            num_time_divisions=num_time_divisions,
        ),
    )


def spectra(num_channels, num_time_samples):
    """Per-bin covariance blocks (K, K, bins) with complex cross terms."""
    f = np.linspace(0.0, 1.0, num_time_samples // 2 + 1)
    c = np.zeros((num_channels, num_channels, f.size), dtype=complex)
    for a in range(num_channels):
        c[a, a] = (1.0 + a) * (1.0 + 4.0 / (1.0 + (f / 0.15) ** 2))
    for a in range(num_channels):
        for b in range(a + 1, num_channels):
            level = 0.4 * np.sqrt(c[a, a] * c[b, b])
            c[a, b] = level * np.exp(1j * np.pi * (3 * a + 5 * b) * f * (1 - f))
            c[a, b] *= -1 if b == a + 1 else 1
            c[a, b, [0, -1]] = c[a, b, [0, -1]].real
            c[b, a] = c[a, b].conj()
    return c.real if num_channels == 1 else c


def stationary_in_time(c):
    """The (K N, K N) covariance of the samples of noise with per-bin blocks ``c``.

    X = dt * rfft(x) has E[X_k X_k^*] = c_k, so E[x(t) x(s)] is the inverse
    rfft of c / (N dt^2) at t - s.
    """
    num_channels = c.shape[0]
    n = 2 * (c.shape[-1] - 1)
    lags = np.fft.irfft(c, n=n, axis=-1) * FS**2 / n
    gap = (np.arange(n)[:, None] - np.arange(n)) % n
    return lags[..., gap].swapaxes(1, 2).reshape(num_channels * n, num_channels * n)


def with_gains(matrix, gains):
    """The covariance of x(t) * gain(t), gains of shape (K, N)."""
    return matrix * np.outer(gains.ravel(), gains.ravel())


def slow_gains(num_channels, num_time_samples):
    t = np.arange(num_time_samples) / num_time_samples
    return np.array(
        [1.0 + 0.3 * np.cos(2 * np.pi * t + a) for a in range(num_channels)]
    )


def wdm_matrix(grid, num_channels):
    """W with w = W x for every channel; W W^T is dt times the identity."""
    one = build_W(*grid.wdm_grid.array_shape, 1.0 / FS)
    return np.kron(np.eye(num_channels), one)


def to_wdm(matrix, grid, num_channels):
    """A time-sample covariance in the coefficients of ``grid``."""
    forward = wdm_matrix(grid, num_channels)
    return forward @ matrix @ forward.T


def band_cells(grid, num_channels):
    """For each band, the dense positions of its cells, channel by channel."""
    n = grid.num_time_samples
    position = np.arange(n).reshape(grid.wdm_grid.array_shape)
    cells = []
    for band in range(grid.wdm_grid.num_frequency_divisions + 1):
        one = position[grid.wdm_grid.band_index(band)]
        cells.append(np.concatenate([a * n + one for a in range(num_channels)]))
    return cells


def as_bands(matrix, grid, num_channels):
    """What ``BlockTridiagonalCovariance.from_bands`` takes, from a dense matrix."""
    cells = band_cells(grid, num_channels)

    def block(rows, columns):
        shape = (num_channels, rows.size // num_channels, num_channels, -1)
        return matrix[np.ix_(rows, columns)].reshape(shape).swapaxes(1, 2)

    return [
        (block(one, one), None if after is None else block(one, after))
        for one, after in zip(cells, [*cells[1:], None], strict=True)
    ]


def dense(covariance):
    """A BlockTridiagonalCovariance as one dense matrix, zeros included."""
    num_channels = len(covariance.channel_names)
    cells = band_cells(covariance.grid, num_channels)
    size = num_channels * covariance.grid.num_time_samples
    out = np.zeros((size, size))
    for rows, matrix in zip(cells, covariance.same_band, strict=True):
        out[np.ix_(rows, rows)] = matrix.toarray()
    for rows, columns, matrix in zip(
        cells, cells[1:], covariance.next_band, strict=False
    ):
        out[np.ix_(rows, columns)] = matrix.toarray()
        out[np.ix_(columns, rows)] = matrix.toarray().T
    return out


def error(actual, expected):
    """The largest difference, relative to the cells' standard deviations."""
    sd = np.sqrt(np.diag(expected))
    return np.max(np.abs(actual - expected) / np.outer(sd, sd))
```

<!-- 1b: tests/test_block_tridiagonal.py -->
```python
"""BlockTridiagonalCovariance: construction, sums and copies."""

import copy
import pickle
import weakref

import numpy as np
import pytest
from domania.wilson.grid import cells
from scipy.sparse import csr_array, csr_matrix

import enchilada.block_tridiagonal
from conftest import make_observed
from dense_wdm import FS, as_bands, dense, grid_of, spectra, stationary_in_time, to_wdm
from enchilada import (
    BlockTridiagonalCovariance,
    Covariance,
    Grid,
    WDMGrid,
    transform,
)

NF, NT = 4, 16
N = NF * NT
GRID = grid_of(NF, NT)
CHANNELS = ("A", "E")


def example(scale=1.0, cutoff=0.0):
    """Stationary noise in two channels, whole unless a cutoff is given."""
    matrix = to_wdm(stationary_in_time(scale * spectra(2, N)), GRID, 2)
    return BlockTridiagonalCovariance.from_bands(
        as_bands(matrix, GRID, 2), channel_names=CHANNELS, grid=GRID, cutoff=cutoff
    )


def settings(**changes):
    """The constructor's arguments for `example()`, on arrays of their own."""
    covariance = example()
    fields = {
        "same_band": [matrix.copy() for matrix in covariance.same_band],
        "next_band": [matrix.copy() for matrix in covariance.next_band],
        "channel_names": CHANNELS,
        "grid": GRID,
    }
    for matrix in (*fields["same_band"], *fields["next_band"]):
        matrix.data = matrix.data.copy()
    return {**fields, **changes}


def build(**changes):
    return BlockTridiagonalCovariance(**settings(**changes))


def wdm_data(rng, channel_names=CHANNELS, num_frequency_divisions=NF):
    observed = make_observed(
        rng, num_time_samples=N, channel_names=channel_names, sample_rate_hz=FS
    )
    return transform(observed, "wdm", num_frequency_divisions=num_frequency_divisions)


class TestBandIndex:
    def test_it_agrees_with_domanias_cells(self):
        wdm_grid = WDMGrid(num_frequency_divisions=NF, num_time_divisions=NT)
        band, column = cells(NF, NT)
        seen = np.zeros((NF, NT), dtype=int)
        for m in range(NF + 1):
            where = wdm_grid.band_index(m)
            assert np.all(band[where] == m)
            assert np.all(np.diff(column[where]) > 0)
            seen[where] += 1
        np.testing.assert_array_equal(seen, 1)

    @pytest.mark.parametrize("band", [-1, NF + 1, 1.0, True, "1"])
    def test_other_bands_are_refused(self, band):
        with pytest.raises(ValueError, match="band must be an integer from 0 to 4"):
            GRID.wdm_grid.band_index(band)


class TestConstruction:
    def test_the_layout(self):
        covariance = build()
        sizes = [NT, *[2 * NT] * (NF - 1), NT]  # two channels; half the end bands
        assert [m.shape for m in covariance.same_band] == [(n, n) for n in sizes]
        assert [m.shape for m in covariance.next_band] == [
            (NT, 2 * NT),
            (2 * NT, 2 * NT),
            (2 * NT, 2 * NT),
            (2 * NT, NT),
        ]
        assert isinstance(covariance.same_band, tuple)
        assert isinstance(covariance.next_band, tuple)
        assert covariance.channel_names == CHANNELS
        assert covariance.grid == GRID
        assert covariance.cutoff == 1e-8

    @pytest.mark.parametrize(
        "changes, kind, match",
        [
            ({"grid": "wdm"}, TypeError, "grid must be a Grid"),
            ({"grid": Grid("time", N, FS)}, ValueError, "needs a WDM grid"),
            ({"channel_names": ("A", "A")}, ValueError, "unique"),
            ({"channel_names": ("A",)}, ValueError, "same_band.0. must have shape"),
            ({"cutoff": "small"}, TypeError, "cutoff must be a real number"),
            ({"cutoff": True}, TypeError, "cutoff must be a real number"),
            ({"cutoff": 1.0}, ValueError, "cutoff must be at least 0 and below 1"),
            ({"cutoff": -0.1}, ValueError, "cutoff must be at least 0 and below 1"),
            ({"cutoff": np.nan}, ValueError, "cutoff must be at least 0 and below 1"),
            ({"same_band": iter(())}, TypeError, "same_band must be a tuple"),
            ({"next_band": []}, ValueError, "next_band must have 4 matrices, got 0"),
        ],
    )
    def test_wrong_settings_are_refused(self, changes, kind, match):
        with pytest.raises(kind, match=match):
            build(**changes)

    @pytest.mark.parametrize(
        "replacement, kind, match",
        [
            (lambda m: m.toarray(), TypeError, "must be a scipy.sparse.csr_array"),
            (lambda m: m.tocsc(), TypeError, "csr_array, got csc_array"),
            (lambda m: csr_matrix(m), TypeError, "csr_array, got csr_matrix"),
            (lambda m: m.astype(np.float32), TypeError, "must be float64, got float32"),
            (lambda m: m.astype(complex), TypeError, "must be float64, got complex"),
            (lambda m: m[:-1], ValueError, "must have shape"),
            (lambda m: np.nan * m, ValueError, "must be finite"),
        ],
    )
    @pytest.mark.parametrize("name", ["same_band", "next_band"])
    def test_wrong_matrices_are_refused(self, name, replacement, kind, match):
        fields = settings()
        fields[name][1] = replacement(fields[name][1])
        with pytest.raises(kind, match=rf"{name}\[1\].*{match}"):
            BlockTridiagonalCovariance(**fields)

    def test_unsorted_or_repeated_entries_are_refused(self):
        fields = settings()
        given = fields["same_band"][0]
        last = slice(given.indptr[-2], None)
        indices, data = given.indices.copy(), given.data.copy()
        indices[last], data[last] = indices[last][::-1], data[last][::-1]
        fields["same_band"][0] = csr_array(
            (data, indices, given.indptr), shape=given.shape
        )
        with pytest.raises(ValueError, match=r"call its sum_duplicates\(\) first"):
            BlockTridiagonalCovariance(**fields)

    @pytest.mark.parametrize("variance", [0.0, -1.0])
    def test_a_variance_must_be_positive(self, variance):
        fields = settings()
        fields["same_band"][2][3, 3] = variance
        with pytest.raises(ValueError, match=r"same_band\[2\].*positive variance"):
            BlockTridiagonalCovariance(**fields)

    def test_same_band_must_be_symmetric(self):
        fields = settings()
        fields["same_band"][2][3, 4] *= 1 + 1e-6
        with pytest.raises(ValueError, match=r"same_band\[2\] must be symmetric"):
            BlockTridiagonalCovariance(**fields)

    def test_positive_definiteness_is_not_checked(self):
        fields = settings()
        size = fields["same_band"][2].shape[0]
        fields["same_band"][2] = csr_array(2 * np.ones((size, size)) - np.eye(size))
        BlockTridiagonalCovariance(**fields)


class TestNotCopied:
    def test_the_arrays_are_kept_and_protected(self):
        fields = settings()
        given = fields["next_band"][1]
        covariance = BlockTridiagonalCovariance(**fields)
        kept = covariance.next_band[1]
        for name in ("data", "indices", "indptr"):
            assert np.shares_memory(getattr(kept, name), getattr(given, name))
            assert not getattr(kept, name).flags.writeable
            assert not getattr(given, name).flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            given.data[0] = 1.0
        with pytest.raises(ValueError, match="read-only"):
            kept[0, kept.indices[0]] = 1.0

    def test_the_callers_matrix_objects_are_not_kept(self):
        fields = settings()
        given = fields["same_band"][1]
        covariance = BlockTridiagonalCovariance(**fields)
        before = covariance.same_band[1].toarray()
        given.data = np.full_like(given.data, 7.0)
        np.testing.assert_array_equal(covariance.same_band[1].toarray(), before)

    def test_copies_are_the_object_itself(self):
        covariance = example()
        assert copy.copy(covariance) is covariance
        assert copy.deepcopy(covariance) is covariance
        assert copy.deepcopy([covariance])[0] is covariance

    def test_pickling_restores_it_without_checking_again(self, monkeypatch):
        covariance = example(cutoff=1e-6)

        def refuse(*args):
            raise AssertionError("checked again")

        monkeypatch.setattr(enchilada.block_tridiagonal, "_check_symmetric", refuse)
        restored = pickle.loads(pickle.dumps(covariance))
        assert type(restored) is BlockTridiagonalCovariance
        np.testing.assert_array_equal(dense(restored), dense(covariance))
        assert restored.channel_names == CHANNELS
        assert restored.grid == GRID
        assert restored.cutoff == 1e-6
        assert not restored.same_band[0].data.flags.writeable

    def test_equality_is_identity(self):
        covariance = example()
        assert covariance == covariance
        assert covariance != example()
        assert len({covariance, example()}) == 2


class TestFromBands:
    def bands(self):
        return as_bands(dense(example()), GRID, 2)

    def given(self, bands, **changes):
        fields = {"channel_names": CHANNELS, "grid": GRID, "cutoff": 0.0, **changes}
        return BlockTridiagonalCovariance.from_bands(bands, **fields)

    def test_dense_blocks_come_back(self):
        covariance = self.given(self.bands())
        np.testing.assert_allclose(dense(covariance), dense(example()), rtol=1e-15)
        assert covariance.cutoff == 0.0
        assert self.given(self.bands(), cutoff=1e-5).cutoff == 1e-5

    def test_only_two_bands_are_held_at_once(self):
        references, alive = [], []

        def one_at_a_time():
            for same, following in self.bands():
                same = same.copy()
                references.append(weakref.ref(same))
                alive.append(sum(r() is not None for r in references))
                yield same, following

        self.given(one_at_a_time())
        assert max(alive) <= 2

    def test_small_correlations_are_dropped_and_the_rest_kept(self):
        full = dense(example())
        sd = np.sqrt(np.diag(full))
        kept = dense(self.given(self.bands(), cutoff=0.05))
        large = np.abs(full) > 0.05 * np.outer(sd, sd)
        np.testing.assert_allclose(kept, np.where(large, full, 0.0), rtol=1e-15)
        assert not large.all()

    def test_rounding_in_the_symmetry_is_removed(self):
        bands = self.bands()
        bands[1][0][0, 1, 2, 3] *= 1 + 1e-12
        matrix = self.given(bands, cutoff=1e-8).same_band[1]
        np.testing.assert_array_equal(matrix.toarray(), matrix.toarray().T)

    @pytest.mark.parametrize(
        "change, kind, match",
        [
            (lambda b: b.pop(), ValueError, "must give 5 bands, got 4"),
            (lambda b: b.append(b[-1]), ValueError, "must give 5 bands, got more"),
            (
                lambda b: b.__setitem__(4, (b[4][0], b[4][0])),
                ValueError,
                "the last band has no next band",
            ),
            (
                lambda b: b.__setitem__(1, (b[1][0], None)),
                TypeError,
                "band 1's block with the next band must be a real floating",
            ),
            (
                lambda b: b.__setitem__(1, (b[1][0] + 0j, b[1][1])),
                TypeError,
                "band 1's own block must be a real floating",
            ),
            (
                lambda b: b.__setitem__(1, (b[1][0][:, :, 1:], b[1][1])),
                ValueError,
                "band 1's own block must have shape",
            ),
            (
                lambda b: b[1][1].__setitem__((0, 0, 0, 0), np.nan),
                ValueError,
                "band 1's block with the next band must be finite",
            ),
            (
                lambda b: b[1][0].__setitem__((0, 0, 3, 3), 0.0),
                ValueError,
                "band 1's own block must have a positive variance",
            ),
            (
                lambda b: b[1][0].__setitem__((0, 1, 3, 4), 0.5),
                ValueError,
                "band 1's own block must be symmetric",
            ),
        ],
    )
    def test_wrong_bands_are_refused(self, change, kind, match):
        bands = self.bands()
        change(bands)
        with pytest.raises(kind, match=match):
            self.given(bands)

    def test_settings_are_checked_before_any_band_is_built(self):
        def never():
            raise AssertionError("asked for a band")
            yield

        with pytest.raises(ValueError, match="cutoff"):
            self.given(never(), cutoff=2.0)
        with pytest.raises(ValueError, match="needs a WDM grid"):
            self.given(never(), grid=Grid("time", N, FS))


class TestUse:
    def test_to_diagonal_keeps_one_matrix_per_cell(self):
        covariance = example()
        diagonal = covariance.to_diagonal()
        assert type(diagonal) is Covariance
        assert diagonal.grid == GRID
        assert diagonal.channel_names == CHANNELS
        matrix = dense(covariance).reshape(2, N, 2, N)
        expected = np.einsum("apbp->abp", matrix).reshape(2, 2, NF, NT)
        np.testing.assert_array_equal(diagonal.blocks, expected)

    def test_a_diagonal_covariance_is_its_own_diagonal(self):
        diagonal = example().to_diagonal()
        assert diagonal.to_diagonal() is diagonal

    def test_check_compatible(self, rng):
        covariance = example()
        covariance.check_compatible(wdm_data(rng))
        with pytest.raises(ValueError, match="channel_names"):
            covariance.check_compatible(wdm_data(rng, ("E", "A")))
        with pytest.raises(ValueError, match="grid"):
            covariance.check_compatible(wdm_data(rng, num_frequency_divisions=8))

    @pytest.mark.parametrize("name", ["blocks", "pair", "A", "AE", "in_basis"])
    def test_what_only_a_covariance_has_points_to_to_diagonal(self, name):
        with pytest.raises(AttributeError, match=rf"{name}.*to_diagonal\(\)"):
            getattr(example(), name)
        assert not hasattr(example(), "_private")


class TestSums:
    def test_two_of_them(self):
        one, two = example(cutoff=1e-3), example(2.0, cutoff=1e-5)
        total = one + two
        assert type(total) is BlockTridiagonalCovariance
        np.testing.assert_allclose(dense(total), dense(one) + dense(two), rtol=1e-15)
        assert total.cutoff == 1e-5
        assert (two + one).cutoff == 1e-5

    @pytest.mark.parametrize("diagonal_first", [False, True])
    def test_with_a_diagonal_one(self, diagonal_first):
        one = example(cutoff=1e-3)
        diagonal = example(3.0).to_diagonal()
        total = diagonal + one if diagonal_first else one + diagonal
        assert type(total) is BlockTridiagonalCovariance
        added = np.zeros_like(dense(one)).reshape(2, N, 2, N)
        cell = np.arange(N)
        for a in range(2):
            for b in range(2):
                added[a, cell, b, cell] = diagonal.blocks[a, b].ravel()
        expected = dense(one) + added.reshape(2 * N, 2 * N)
        np.testing.assert_allclose(dense(total), expected, rtol=1e-15)
        assert total.cutoff == 1e-3
        assert total.next_band is one.next_band  # shared, not copied

    def test_two_diagonal_ones_stay_diagonal(self):
        diagonal = example().to_diagonal()
        assert type(diagonal + diagonal) is Covariance

    def test_a_sum_is_protected_and_passes_the_constructor(self):
        total = example() + example(2.0).to_diagonal() + example(0.5)
        assert not total.same_band[1].data.flags.writeable
        BlockTridiagonalCovariance(
            total.same_band,
            total.next_band,
            channel_names=total.channel_names,
            grid=total.grid,
        )

    @pytest.mark.parametrize("diagonal", [False, True])
    def test_another_grid_or_channel_order_is_refused(self, diagonal):
        def other(**changes):
            covariance = build(**changes)
            return covariance.to_diagonal() if diagonal else covariance

        fs_changed = Grid("wdm", N, 2 * FS, GRID.wdm_grid)
        with pytest.raises(ValueError, match="does not add across grids"):
            example() + other(grid=fs_changed)
        with pytest.raises(ValueError, match="cannot add .* channel_names"):
            example() + other(channel_names=("E", "A"))

    def test_other_types_are_refused(self):
        with pytest.raises(TypeError, match="unsupported operand"):
            example() + 1.0
        with pytest.raises(TypeError, match="unsupported operand"):
            1.0 + example()

    def test_a_sum_must_be_finite(self):
        matrices = example().same_band
        huge = build(same_band=[1e308 * (m / m.max()) for m in matrices])
        with pytest.raises(ValueError, match="must be finite"):
            huge + huge
```

<!-- 1c: tests/test_typing.py -->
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

- [ ] **Step 2: See them fail**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_block_tridiagonal.py
```

Expected: a collection error, `ModuleNotFoundError: No module named 'enchilada.block_tridiagonal'`.

- [ ] **Step 3: Write the class**

```bash
$PY $TMPDIR/take.py 1d 1e 1f 1g 1h
```

The sizes of the bands, which the next two tasks build on:

<!-- 1d: src/enchilada/_wdm_bands.py -->
```python
"""Numerics of block-tridiagonal WDM covariances, one frequency band at a time."""

import numpy as np

from enchilada.domains import WDMGrid

Band = tuple[np.ndarray, np.ndarray | None]
"""One band's dense blocks: with itself, and with the next band (None at Nyquist)."""


def band_sizes(wdm_grid: WDMGrid) -> list[int]:
    """The number of cells in each of the bands 0..Nf."""
    nf, nt = wdm_grid.array_shape
    return [nt // 2, *[nt] * (nf - 1), nt // 2]
```

The class:

<!-- 1e: src/enchilada/block_tridiagonal.py -->
```python
"""Noise covariance between cells of neighbouring frequency bands on a WDM grid."""

import numbers
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import chain, pairwise
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from scipy.sparse import csr_array

from enchilada._wdm_bands import Band, band_sizes
from enchilada.covariance import (
    Covariance,
    _check_describes,
    _check_same_layout,
    _validated_channel_names,
)
from enchilada.domains import Grid, WDMGrid

if TYPE_CHECKING:
    from enchilada.data import L1Data

DEFAULT_CUTOFF = 1e-8
"""Correlations at or below this are dropped when blocks are computed."""

_SYMMETRY = 1e-10  # of the product of the two cells' standard deviations


@dataclass(frozen=True, eq=False)
class BlockTridiagonalCovariance:
    """Noise covariance of a WDM record, block-tridiagonal in frequency band.

    Two cells may covary when they lie in the same band or in neighbouring
    ones, at any two times and in any two channels; cells two or more bands
    apart have covariance zero. Stationary noise has exactly this form on every
    WDM grid, and slowly varying noise has it closely.

    Band ``m`` runs from 0 (DC) to ``Nf`` (Nyquist) and has ``n_m`` cells:
    ``Nt``, or ``Nt / 2`` in the first and last band. For ``K`` channels, list
    band ``m``'s coefficients channel by channel::

        w_m = np.concatenate(
            [values[ch][wdm_grid.band_index(m)] for ch in channel_names]
        )

    Then ``same_band[m]`` is ``E[w_m w_m^T]`` and ``next_band[m]`` is
    ``E[w_m w_{m+1}^T]``, each one ``scipy.sparse.csr_array`` of float64: cell
    ``i`` of channel ``a`` is row ``a * n_m + i``. The block from band ``m + 1``
    back to ``m`` is ``next_band[m].T``. Units are those of `Covariance` on a
    WDM grid, squared WDM coefficients.

    Build one from the sparse matrices, from dense blocks with
    :meth:`from_bands`, or from a spectrum with :meth:`stationary`. The last
    two drop every entry whose correlation is at or below ``cutoff``, as does a
    translation to another WDM grid; the constructor keeps what it is given.

    Construction checks types, shapes, finiteness, positive variances and
    symmetry. It does NOT check that the matrix is positive definite, which
    costs a factorisation; too large a ``cutoff`` can break that. It does not
    copy: the arrays are kept and marked read-only, so a later write through
    them raises. Copying returns the object itself, and equality is identity.
    """

    same_band: tuple[csr_array, ...]
    next_band: tuple[csr_array, ...]
    channel_names: tuple[str, ...] = field(kw_only=True)
    grid: Grid = field(kw_only=True)
    cutoff: float = field(default=DEFAULT_CUTOFF, kw_only=True)

    # ---- construction -----------------------------------------------------

    def __post_init__(self) -> None:
        channels, wdm_grid, cutoff = _checked_settings(
            self.channel_names, self.grid, self.cutoff
        )
        sizes = [len(channels) * cells for cells in band_sizes(wdm_grid)]
        same_band = _checked_matrices(
            "same_band", self.same_band, [(size, size) for size in sizes]
        )
        next_band = _checked_matrices(
            "next_band", self.next_band, list(pairwise(sizes))
        )
        for band, matrix in enumerate(same_band):
            _check_symmetric(f"same_band[{band}]", matrix)
        # The caller's matrices share these arrays, so protect both views of them.
        for matrix in chain(self.same_band, self.next_band, same_band, next_band):
            _protect(matrix)
        object.__setattr__(self, "same_band", same_band)
        object.__setattr__(self, "next_band", next_band)
        object.__setattr__(self, "channel_names", channels)
        object.__setattr__(self, "cutoff", cutoff)

    @classmethod
    def from_bands(
        cls,
        bands: Iterable[Band],
        *,
        channel_names: tuple[str, ...],
        grid: Grid,
        cutoff: float = DEFAULT_CUTOFF,
    ) -> Self:
        """Build one from dense blocks, given one band at a time.

        ``bands`` yields a pair ``(same, next)`` for each band ``m = 0..Nf``,
        real arrays of shape ``(K, K, n_m, n_m)`` and ``(K, K, n_m, n_{m+1})``
        with ``[a, b, i, j]`` the covariance of cell ``i`` in channel ``a`` with
        cell ``j`` in channel ``b``; ``next`` is None in the last band. A
        generator keeps the dense blocks of only two bands in memory.

        Entries whose correlation is at or below ``cutoff`` are dropped, and so
        are exact zeros.
        """
        channels, wdm_grid, cutoff = _checked_settings(channel_names, grid, cutoff)
        count = len(channels)
        sizes = band_sizes(wdm_grid)
        same_band: list[csr_array] = []
        next_band: list[csr_array] = []
        waiting: np.ndarray | None = None
        previous_sd = np.empty(0)
        for band, (same, following) in enumerate(bands):
            if band == len(sizes):
                raise ValueError(f"bands must give {len(sizes)} bands, got more")
            block = _checked_block(
                f"band {band}'s own block", same, count, sizes[band], sizes[band]
            )
            sd = _standard_deviations(f"band {band}'s own block", block.diagonal())
            bound = sd[:, None] * sd
            if np.any(np.abs(block - block.T) > _SYMMETRY * bound):
                raise ValueError(f"band {band}'s own block must be symmetric")
            block = 0.5 * (block + block.T)
            same_band.append(_sparse(block, cutoff * bound))
            if waiting is not None:
                next_band.append(_sparse(waiting, cutoff * (previous_sd[:, None] * sd)))
            if band < len(sizes) - 1:
                waiting = _checked_block(
                    f"band {band}'s block with the next band",
                    following,
                    count,
                    sizes[band],
                    sizes[band + 1],
                )
            elif following is not None:
                raise ValueError("the last band has no next band; give None")
            previous_sd = sd
        if len(same_band) != len(sizes):
            raise ValueError(
                f"bands must give {len(sizes)} bands, got {len(same_band)}"
            )
        return cls(
            tuple(same_band),
            tuple(next_band),
            channel_names=channels,
            grid=grid,
            cutoff=cutoff,
        )

    # ---- use --------------------------------------------------------------

    def to_diagonal(self) -> Covariance:
        """The K x K matrix of every cell, without the covariances between cells."""
        count = len(self.channel_names)
        wdm_grid = _wdm_grid(self.grid)
        blocks = np.empty((count, count, *wdm_grid.array_shape))
        for band, matrix in enumerate(self.same_band):
            row, cells = wdm_grid.band_index(band)
            n = matrix.shape[0] // count
            for a in range(count):
                for b in range(a, count):
                    values = matrix.diagonal((b - a) * n)[a * n : (a + 1) * n]
                    blocks[a, b, row, cells] = values
                    blocks[b, a, row, cells] = values
        return Covariance(blocks, channel_names=self.channel_names, grid=self.grid)

    def check_compatible(self, data: "L1Data") -> None:
        """Require this covariance to describe ``data``: same channels, same grid."""
        _check_describes(self, data)

    def __add__(self, other: object) -> "BlockTridiagonalCovariance":
        """The sum with a covariance of either kind on the same grid.

        Every stored entry of either term is kept and the smaller ``cutoff``
        carries over. Only finiteness is checked.
        """
        if isinstance(other, BlockTridiagonalCovariance):
            _check_same_layout(self, other)
            same_band = _summed(self.same_band, other.same_band)
            next_band = _summed(self.next_band, other.next_band)
            cutoff = min(self.cutoff, other.cutoff)
        elif isinstance(other, Covariance):
            _check_same_layout(self, other)
            same_band = _summed(self.same_band, _cell_matrices(other))
            next_band = self.next_band
            cutoff = self.cutoff
        else:
            return NotImplemented
        for matrix in chain(same_band, next_band):
            if not np.isfinite(matrix.data).all():
                raise ValueError("a sum of covariances must be finite")
        return _restore(same_band, next_band, self.channel_names, self.grid, cutoff)

    __radd__ = __add__

    if not TYPE_CHECKING:
        # Hidden from type checkers, which would take it to mean that every
        # attribute exists. Only reached when normal lookup fails.
        def __getattr__(self, name):
            if name.startswith("_"):
                raise AttributeError(name)
            raise AttributeError(
                f"BlockTridiagonalCovariance has no attribute {name!r}; "
                "to_diagonal() gives a Covariance, which has .blocks, .pair() and "
                "channel attributes"
            )

    # ---- copies -----------------------------------------------------------

    def __copy__(self) -> Self:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        return self

    def __reduce__(
        self,
    ) -> tuple[Callable[..., "BlockTridiagonalCovariance"], tuple[Any, ...]]:
        # pickle restores without validating, like Covariance.
        fields = (self.same_band, self.next_band, self.channel_names, self.grid)
        return _restore, (*fields, self.cutoff)


AnyCovariance = Covariance | BlockTridiagonalCovariance
"""Either kind of noise covariance a block may publish or receive."""


def _restore(
    same_band: tuple[csr_array, ...],
    next_band: tuple[csr_array, ...],
    channel_names: tuple[str, ...],
    grid: Grid,
    cutoff: float,
) -> BlockTridiagonalCovariance:
    """Rebuild one from checked fields without checking them again."""
    restored = object.__new__(BlockTridiagonalCovariance)
    for matrix in chain(same_band, next_band):
        _protect(matrix)
    object.__setattr__(restored, "same_band", same_band)
    object.__setattr__(restored, "next_band", next_band)
    object.__setattr__(restored, "channel_names", channel_names)
    object.__setattr__(restored, "grid", grid)
    object.__setattr__(restored, "cutoff", cutoff)
    return restored


def _wdm_grid(grid: object) -> WDMGrid:
    if not isinstance(grid, Grid):
        raise TypeError("grid must be a Grid")
    if grid.wdm_grid is None:
        raise ValueError(
            "a block-tridiagonal covariance needs a WDM grid, got "
            f"data_domain={grid.data_domain!r}"
        )
    return grid.wdm_grid


def _checked_settings(
    channel_names: object, grid: object, cutoff: object
) -> tuple[tuple[str, ...], WDMGrid, float]:
    channels = _validated_channel_names(channel_names)
    wdm_grid = _wdm_grid(grid)
    if isinstance(cutoff, bool) or not isinstance(cutoff, numbers.Real):
        raise TypeError(f"cutoff must be a real number, got {cutoff!r}")
    if not 0 <= float(cutoff) < 1:
        raise ValueError(f"cutoff must be at least 0 and below 1, got {cutoff!r}")
    return channels, wdm_grid, float(cutoff)


def _checked_matrices(
    name: str, value: object, shapes: list[tuple[int, int]]
) -> tuple[csr_array, ...]:
    """The given matrices in wrappers of our own, which share their arrays."""
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} must be a tuple of scipy.sparse.csr_array")
    if len(value) != len(shapes):
        raise ValueError(f"{name} must have {len(shapes)} matrices, got {len(value)}")
    matrices = []
    for band, (given, shape) in enumerate(zip(value, shapes, strict=True)):
        label = f"{name}[{band}]"
        if not isinstance(given, csr_array):
            raise TypeError(
                f"{label} must be a scipy.sparse.csr_array, got {type(given).__name__}"
            )
        if given.dtype != np.float64:
            raise TypeError(f"{label} must be float64, got {given.dtype}")
        if given.shape != shape:
            raise ValueError(f"{label} must have shape {shape}, got {given.shape}")
        matrix = csr_array((given.data, given.indices, given.indptr), shape=shape)
        if not matrix.has_canonical_format:
            raise ValueError(
                f"{label} must have sorted column indices without duplicates; "
                "call its sum_duplicates() first"
            )
        if not np.isfinite(matrix.data).all():
            raise ValueError(f"{label} must be finite")
        matrices.append(matrix)
    return tuple(matrices)


def _protect(matrix: csr_array) -> None:
    for array in (matrix.data, matrix.indices, matrix.indptr):
        array.setflags(write=False)


def _standard_deviations(label: str, variance: np.ndarray) -> np.ndarray:
    if np.any(variance <= 0):
        raise ValueError(f"{label} must have a positive variance in every cell")
    return np.sqrt(variance)


def _check_symmetric(label: str, matrix: csr_array) -> None:
    sd = _standard_deviations(label, matrix.diagonal())
    difference = (matrix - matrix.T).tocoo()
    bound = _SYMMETRY * sd[difference.row] * sd[difference.col]
    if np.any(np.abs(difference.data) > bound):
        raise ValueError(f"{label} must be symmetric")


def _checked_block(
    label: str, value: object, count: int, rows: int, columns: int
) -> np.ndarray:
    """A dense block (K, K, n, n') as a float64 matrix (K n, K n')."""
    if not isinstance(value, np.ndarray) or value.dtype.kind != "f":
        raise TypeError(f"{label} must be a real floating numpy array")
    shape = (count, count, rows, columns)
    if value.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{label} must be finite")
    flat = value.swapaxes(1, 2).reshape(count * rows, count * columns)
    return flat.astype(np.float64, copy=False)


def _sparse(block: np.ndarray, bound: np.ndarray) -> csr_array:
    """The entries of a dense matrix that exceed ``bound`` in magnitude."""
    return csr_array(np.where(np.abs(block) > bound, block, 0.0))


def _summed(
    left: Iterable[csr_array], right: Iterable[csr_array]
) -> tuple[csr_array, ...]:
    with np.errstate(over="ignore"):
        return tuple(a + b for a, b in zip(left, right, strict=True))


def _cell_matrices(covariance: Covariance) -> Iterator[csr_array]:
    """A diagonal covariance on a WDM grid in the layout of ``same_band``."""
    wdm_grid = _wdm_grid(covariance.grid)
    count = len(covariance.channel_names)
    for band, n in enumerate(band_sizes(wdm_grid)):
        row, cells = wdm_grid.band_index(band)
        values = covariance.blocks[:, :, row, cells]
        data = values.swapaxes(1, 2).ravel()  # row a * n + i: every b at cell i
        cell = np.arange(n, dtype=np.int32)[:, None]
        columns = np.tile(cell + n * np.arange(count, dtype=np.int32), (count, 1))
        starts = np.arange(0, data.size + 1, count, dtype=np.int32)
        yield csr_array((data, columns.ravel(), starts), shape=(count * n, count * n))
```

One band's cells in a coefficient array:

<!-- 1f: src/enchilada/domains.py -->
````diff
diff --git a/src/enchilada/domains.py b/src/enchilada/domains.py
index 35b7e05..ff479e9 100644
--- a/src/enchilada/domains.py
+++ b/src/enchilada/domains.py
@@ -52,6 +52,28 @@ class WDMGrid:
         """Number of samples in the underlying real time series."""
         return self.num_frequency_divisions * self.num_time_divisions

+    def band_index(self, band: int) -> tuple[int, slice]:
+        """Where one band's cells sit in a coefficient array, in time order.
+
+        ``values[wdm_grid.band_index(m)]`` is band ``m`` of one channel's array,
+        for ``m`` from 0 (DC) to ``num_frequency_divisions`` (Nyquist); the
+        same index assigns.
+        """
+        if (
+            not isinstance(band, (int, np.integer))
+            or isinstance(band, bool)
+            or not 0 <= band <= self.num_frequency_divisions
+        ):
+            raise ValueError(
+                f"band must be an integer from 0 to {self.num_frequency_divisions}, "
+                f"got {band!r}"
+            )
+        if band == 0:
+            return 0, slice(0, None, 2)
+        if band == self.num_frequency_divisions:
+            return 0, slice(1, None, 2)
+        return int(band), slice(None)
+

 @dataclass(frozen=True)
 class Grid:
````

`Covariance` gains `to_diagonal`, and the checks of channels and grid become functions both kinds call, with their messages unchanged:

<!-- 1g: src/enchilada/covariance.py -->
````diff
diff --git a/src/enchilada/covariance.py b/src/enchilada/covariance.py
index 6bc2837..69c367d 100644
--- a/src/enchilada/covariance.py
+++ b/src/enchilada/covariance.py
@@ -9,6 +9,7 @@ import numpy as np
 from enchilada.domains import Grid

 if TYPE_CHECKING:
+    from enchilada.block_tridiagonal import AnyCovariance
     from enchilada.data import L1Data

 AET_FROM_XYZ = np.array(
@@ -62,6 +63,34 @@ def _validated_channel_names(names: object) -> tuple[str, ...]:
     return channels


+def _check_describes(covariance: "AnyCovariance", data: "L1Data") -> None:
+    """Require a covariance of either kind to have the data's channels and grid."""
+    if tuple(data.channel_names) != covariance.channel_names:
+        raise ValueError(
+            f"covariance channel_names {covariance.channel_names} do not match the "
+            f"data's {tuple(data.channel_names)}"
+        )
+    if data.grid != covariance.grid:
+        raise ValueError(
+            f"covariance grid {covariance.grid} does not match the data's grid "
+            f"{data.grid}"
+        )
+
+
+def _check_same_layout(left: "AnyCovariance", right: "AnyCovariance") -> None:
+    """Require two covariances of either kind to have one grid and channel order."""
+    if right.grid != left.grid:
+        raise ValueError(
+            f"cannot add a covariance on grid {right.grid} to one on grid "
+            f"{left.grid}; a covariance does not add across grids"
+        )
+    if right.channel_names != left.channel_names:
+        raise ValueError(
+            f"cannot add a covariance with channel_names {right.channel_names} "
+            f"to one with channel_names {left.channel_names}"
+        )
+
+
 def _restore(
     blocks: np.ndarray, channel_names: tuple[str, ...], grid: Grid
 ) -> "Covariance":
@@ -86,8 +115,9 @@ class Covariance:

     ``blocks[i, j]`` is ``E[x_i conj(x_j)]`` at every point of ``grid``, so
     ``blocks`` has shape ``(K, K) + grid.channel_shape`` for ``K`` channels and
-    ``blocks[j, i] == conj(blocks[i, j])``. There is one value per point; a
-    covariance between different points is out of scope.
+    ``blocks[j, i] == conj(blocks[i, j])``. There is one value per point; the
+    covariance between different cells of a WDM grid is
+    `BlockTridiagonalCovariance`'s.

     Build one from a mapping with :meth:`like`. Read it through channel
     attributes: ``cov.X`` is ``pair("X", "X")``, ``cov.XY`` is
@@ -362,16 +392,15 @@ class Covariance:

     def check_compatible(self, data: "L1Data") -> None:
         """Require this covariance to describe ``data``: same channels, same grid."""
-        if tuple(data.channel_names) != self.channel_names:
-            raise ValueError(
-                f"covariance channel_names {self.channel_names} do not match the "
-                f"data's {tuple(data.channel_names)}"
-            )
-        if data.grid != self.grid:
-            raise ValueError(
-                f"covariance grid {self.grid} does not match the data's grid "
-                f"{data.grid}"
-            )
+        _check_describes(self, data)
+
+    def to_diagonal(self) -> "Covariance":
+        """Itself: this covariance already holds one matrix per point.
+
+        `BlockTridiagonalCovariance.to_diagonal` gives a `Covariance`, so a
+        block that wants this kind can call it on whichever kind it received.
+        """
+        return self

     # ---- arithmetic -------------------------------------------------------

@@ -385,16 +414,7 @@ class Covariance:
         """
         if not isinstance(other, Covariance):
             return NotImplemented
-        if other.grid != self.grid:
-            raise ValueError(
-                f"cannot add a covariance on grid {other.grid} to one on grid "
-                f"{self.grid}; a covariance does not add across grids"
-            )
-        if other.channel_names != self.channel_names:
-            raise ValueError(
-                f"cannot add a covariance with channel_names {other.channel_names} "
-                f"to one with channel_names {self.channel_names}"
-            )
+        _check_same_layout(self, other)
         with np.errstate(over="ignore"):
             blocks = self.blocks + other.blocks
         return Covariance(blocks, channel_names=self.channel_names, grid=self.grid)
````

<!-- 1h: src/enchilada/__init__.py -->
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
````

- [ ] **Step 4: Run the new tests, then the full check**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_block_tridiagonal.py tests/test_typing.py
```

Expected: all pass. Then the full check: 943 passed, 5 skipped; ruff and mypy clean.

- [ ] **Step 5: Commit**

```bash
git branch --show-current   # block-tridiagonal
git add tests/dense_wdm.py tests/test_block_tridiagonal.py tests/test_typing.py src/enchilada/_wdm_bands.py src/enchilada/block_tridiagonal.py src/enchilada/domains.py src/enchilada/covariance.py src/enchilada/__init__.py
git commit -m "BlockTridiagonalCovariance: the covariance between cells of neighbouring WDM bands

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Building stationary noise

**Goal:** `BlockTridiagonalCovariance.stationary(spectrum, ...)` builds the exact covariance of stationary noise, complex cross terms included, without making anything dense.

**Files:**
- Modify: `src/enchilada/_wdm_bands.py` (the atoms and `stationary_matrices`)
- Modify: `src/enchilada/block_tridiagonal.py` (the `stationary` constructor)
- Create: `tests/test_wdm_bands.py`

**Acceptance Criteria:**
- [ ] For K = 1, 2, 3 and four grid shapes including `Nf = 2` and `Nt = 8`, the matrix equals the dense `W C W^T` to 1e-12 of the largest entry
- [ ] The sign of the cross terms matches a delayed copy of a channel, and the conjugate spectrum does not
- [ ] The entries kept are exactly those whose correlation exceeds the cutoff
- [ ] A spectrum that is not a `Covariance` on a frequency grid, and bad division counts or cutoffs, raise

**Verify:** `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl /Users/aaron/Documents/lisa/enchilada/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wdm_bands.py` → all pass

**Steps:**

- [ ] **Step 1: Write the tests**

```bash
$PY $TMPDIR/take.py 2a
```

<!-- 2a: tests/test_wdm_bands.py -->
```python
"""Block-tridiagonal numerics against dense matrices on small grids."""

import numpy as np
import pytest

from dense_wdm import (
    FS,
    dense,
    error,
    grid_of,
    spectra,
    stationary_in_time,
    to_wdm,
)
from enchilada import BlockTridiagonalCovariance, Covariance, Grid

N = 256
SHAPES = [(8, 32), (32, 8), (2, 128), (16, 16)]
CHANNELS = ("A", "E", "T")


def spectrum_of(c):
    return Covariance(
        c, channel_names=CHANNELS[: c.shape[0]], grid=Grid("frequency", N, FS)
    )


def stationary(c, shape, cutoff=0.0):
    return BlockTridiagonalCovariance.stationary(
        spectrum_of(c), num_frequency_divisions=shape[0], cutoff=cutoff
    )


@pytest.mark.parametrize("num_channels", [1, 2, 3])
@pytest.mark.parametrize("shape", SHAPES)
class TestStationary:
    def test_the_builder_is_exact(self, shape, num_channels):
        c = spectra(num_channels, N)
        truth = to_wdm(stationary_in_time(c), grid_of(*shape), num_channels)
        built = stationary(c, shape)
        assert built.grid == grid_of(*shape)
        assert error(dense(built), truth) < 1e-12


def test_the_sign_of_a_delay():
    """Channel E is A five samples late, built without any spectrum formula."""
    c = spectra(1, N)
    delay = 5
    both = stationary_in_time(c) + 0.1 * np.eye(N)
    late = np.roll(both, delay, axis=1)  # E[A(t) A(s - delay)]
    in_time = np.block([[both, late], [late.T, np.roll(late, delay, axis=0)]])
    in_time += 1e-3 * np.eye(2 * N)  # a copy of a channel is singular
    k = np.arange(N // 2 + 1)
    own = c[0, 0] + 0.1 * N / FS**2
    cross = own * np.exp(2j * np.pi * k * delay / N)
    cross[[0, -1]] = cross[[0, -1]].real
    extra = 1e-3 * N / FS**2
    blocks = np.array([[own + extra, cross], [cross.conj(), own + extra]])
    for shape in SHAPES:
        truth = to_wdm(in_time, grid_of(*shape), 2)
        assert error(dense(stationary(blocks, shape)), truth) < 1e-12
        # the conjugate spectrum is an advance, not a delay: the sign is tested
        assert error(dense(stationary(blocks.conj(), shape)), truth) > 0.05


class TestArguments:
    @pytest.mark.parametrize(
        "options, match",
        [
            ({}, "supply num_frequency_divisions"),
            ({"num_frequency_divisions": 5}, "positive even"),
            ({"num_frequency_divisions": 8, "cutoff": 2.0}, "cutoff"),
        ],
    )
    def test_the_builder_refuses_wrong_ones(self, options, match):
        with pytest.raises(ValueError, match=match):
            BlockTridiagonalCovariance.stationary(spectrum_of(spectra(2, N)), **options)

    def test_the_spectrum_must_be_a_covariance_on_a_frequency_grid(self):
        with pytest.raises(TypeError, match="must be a Covariance, got ndarray"):
            BlockTridiagonalCovariance.stationary(
                spectra(2, N), num_frequency_divisions=8
            )
        in_time = Covariance(
            np.ones((1, 1, N)), channel_names=("A",), grid=Grid("time", N, FS)
        )
        with pytest.raises(ValueError, match="must be on a frequency grid"):
            BlockTridiagonalCovariance.stationary(in_time, num_frequency_divisions=8)

    def test_either_division_count_will_do(self):
        by_columns = BlockTridiagonalCovariance.stationary(
            spectrum_of(spectra(2, N)), num_time_divisions=32, cutoff=0.0
        )
        expected = stationary(spectra(2, N), (8, 32))
        np.testing.assert_array_equal(dense(by_columns), dense(expected))


class TestCutoff:
    def test_the_builder_drops_exactly_the_small_correlations(self):
        c = spectra(3, N)
        full, cutoff = dense(stationary(c, (8, 32))), 1e-3
        kept = dense(stationary(c, (8, 32), cutoff=cutoff))
        sd = np.sqrt(np.diag(full))
        large = np.abs(full) > cutoff * np.outer(sd, sd)
        np.testing.assert_array_equal(kept, np.where(large, full, 0.0))
        assert 0.0 < large.mean() < 0.5
```

- [ ] **Step 2: See them fail**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_wdm_bands.py
```

Expected: every test fails with `AttributeError: type object 'BlockTridiagonalCovariance' has no attribute 'stationary'`.

- [ ] **Step 3: Write the builder**

```bash
$PY $TMPDIR/take.py 2b 2c
```

Two columns of one parity differ in the atoms' spectrum only by a phase that depends on their separation, so one inverse FFT per pair of parities gives every entry. The module's docstring states the two identities everything rests on.

<!-- 2b: src/enchilada/_wdm_bands.py -->
````diff
diff --git a/src/enchilada/_wdm_bands.py b/src/enchilada/_wdm_bands.py
index d33f875..a9897e0 100644
--- a/src/enchilada/_wdm_bands.py
+++ b/src/enchilada/_wdm_bands.py
@@ -1,8 +1,26 @@
-"""Numerics of block-tridiagonal WDM covariances, one frequency band at a time."""
+"""Numerics of block-tridiagonal WDM covariances, one frequency band at a time.
+
+Everything rests on the rfft of the WDM atoms. With A_m the rfft of band m's
+atoms, a real record x with coefficients w_m in band m has
+
+    rfft(x) = sum over m of A_m w_m,
+
+and A_m is nonzero only on the bins (m - 1) Nt/2 to (m + 1) Nt/2, so two bands
+meet only when they are neighbours. The inverse follows from the atoms being
+orthogonal: w_m = (dt / N) Re[A_m^H (eta * rfft(x))], where eta is 1 at DC and
+Nyquist and 2 at every other bin because the rfft stores one of each conjugate
+pair.
+
+A *block* here is a dense array of shape (K, K, n, n'): the covariance of the n
+cells of one band in channel a with the n' cells of another in channel b. Only
+the few blocks in use are ever dense.
+"""

 import numpy as np
+from domania.wilson.windows import MEYER, sample_window
+from scipy.sparse import coo_array, csr_array

-from enchilada.domains import WDMGrid
+from enchilada.domains import Grid, WDMGrid

 Band = tuple[np.ndarray, np.ndarray | None]
 """One band's dense blocks: with itself, and with the next band (None at Nyquist)."""
@@ -12,3 +30,125 @@ def band_sizes(wdm_grid: WDMGrid) -> list[int]:
     """The number of cells in each of the bands 0..Nf."""
     nf, nt = wdm_grid.array_shape
     return [nt // 2, *[nt] * (nf - 1), nt // 2]
+
+
+class _Atoms:
+    """The rfft of one WDM grid's atoms, band by band."""
+
+    def __init__(self, grid: Grid) -> None:
+        assert grid.wdm_grid is not None
+        nf, nt = grid.wdm_grid.array_shape
+        self.sample_interval_s = 1.0 / grid.sample_rate_hz
+        self.num_time_samples = nf * nt
+        self.num_bins = nf * nt // 2 + 1
+        self.num_bands = nf + 1
+        self.columns = nt
+        self.half = nt // 2
+        self.window = sample_window(MEYER, nf, nt, self.sample_interval_s)
+        index = np.arange(nt)
+        self.fourier = np.exp(-2j * np.pi * (np.outer(index, index) % nt) / nt)
+        self.eta = np.full(self.num_bins, 2.0)
+        self.eta[[0, -1]] = 1.0
+
+    def is_edge(self, band: int) -> bool:
+        """True for the DC and Nyquist bands, with cells at even columns only."""
+        return band in (0, self.num_bands - 1)
+
+    def bins(self, band: int) -> tuple[int, int]:
+        """The half-open range of rfft bins where the band's atoms are nonzero."""
+        first = (band - 1) * self.half
+        return max(first, 0), min(first + self.columns, self.num_bins)
+
+    def phase(self, band: int, column: np.ndarray) -> np.ndarray:
+        """The atoms' phase; it depends on a column only through its parity."""
+        turn = np.where((band + column) % 2 == 0, 1.0, 1j)
+        sign = 1.0 - 2.0 * (((band + 1) * column) % 2)
+        scale = 1.0 if self.is_edge(band) else np.sqrt(0.5)
+        return scale / self.sample_interval_s * turn * sign
+
+    def step(self, band: int) -> int:
+        """Cells per pair of columns: 1 in the DC and Nyquist bands, else 2."""
+        return 1 if self.is_edge(band) else 2
+
+    def cells(self, band: int) -> np.ndarray:
+        """The columns of the band's cells, in order."""
+        return np.arange(0, self.columns, 2 // self.step(band))
+
+    def spectra(
+        self, band: int, low: int, high: int, column: np.ndarray | None = None
+    ) -> np.ndarray:
+        """A_band on the bins low..high - 1 and the given columns, or all of them."""
+        if column is None:
+            column = self.cells(band)
+        sample = np.arange(low, high) - (band - 1) * self.half
+        fourier = self.fourier[np.ix_(sample, column)]
+        return self.window[sample, None] * fourier * self.phase(band, column)
+
+
+def _shared_bins(
+    first: _Atoms, band: int, second: _Atoms, other: int
+) -> tuple[int, int]:
+    (low, high), (other_low, other_high) = first.bins(band), second.bins(other)
+    return max(low, other_low), min(high, other_high)
+
+
+def stationary_matrices(
+    grid: Grid, spectrum: np.ndarray, cutoff: float
+) -> tuple[tuple[csr_array, ...], tuple[csr_array, ...]]:
+    """``same_band`` and ``next_band`` of stationary noise, exact up to ``cutoff``.
+
+    ``spectrum`` is the per-bin covariance c, (K, K, bins). The block of bands m
+    and m' is Re[A_m^H diag(eta c) A_m'] / N^2. The conjugate sits on the row's
+    atoms; on the column's it would give the covariance of the conjugate
+    spectrum.
+
+    Within a band, cell n = 2 j + parity (the DC and Nyquist bands have n = j).
+    An atom's spectrum depends on j through exp(-2 pi i k j / (Nt / 2)) alone, so
+    an entry depends on the two parities and on j - j' only, and one inverse
+    FFT gives all of them: nothing is ever dense.
+    """
+    atoms = _Atoms(grid)
+    half, num_channels = atoms.half, len(spectrum)
+    weighted = atoms.eta * spectrum / atoms.num_time_samples**2
+
+    def entries(band: int, other: int) -> np.ndarray:
+        """(K, parities, K, parities', j - j'), the covariances of two bands."""
+        low, high = _shared_bins(atoms, band, atoms, other)
+        rows, columns = (
+            atoms.spectra(m, low, high, atoms.cells(m)[: atoms.step(m)])
+            for m in (band, other)
+        )
+        values = np.einsum(
+            "ki,abk,kj->aibjk", rows.conj(), weighted[..., low:high], columns
+        )
+        folded = np.zeros(values.shape[:-1] + (half,), dtype=complex)
+        for start in range(0, high - low, half):
+            part = values[..., start : start + half]
+            folded[..., : part.shape[-1]] += part
+        return half * np.fft.ifft(folded, axis=-1).real
+
+    def matrix(band: int, other: int, values: np.ndarray) -> csr_array:
+        bound = cutoff * sd[band][..., None, None, None] * sd[other][..., None]
+        keep = np.abs(values) > bound
+        a, parity, b, other_parity, gap = (index[:, None] for index in np.nonzero(keep))
+        step, other_step = atoms.step(band), atoms.step(other)
+        j = np.arange(half)
+        rows = (a * half + j) * step + parity
+        columns = (b * half + (j - gap) % half) * other_step + other_parity
+        data = np.broadcast_to(values[keep][:, None], rows.shape)
+        shape = (num_channels * half * step, num_channels * half * other_step)
+        where = (rows.ravel().astype(np.int32), columns.ravel().astype(np.int32))
+        return coo_array((data.ravel(), where), shape=shape).tocsr()
+
+    sd: dict[int, np.ndarray] = {}
+    same_band, next_band = [], []
+    for band in range(atoms.num_bands):
+        values = entries(band, band)
+        mirrored = np.roll(values[..., ::-1], 1, axis=-1).transpose(2, 3, 0, 1, 4)
+        values = 0.5 * (values + mirrored)  # exactly symmetric, so the cutoff is
+        sd.pop(band - 2, None)
+        sd[band] = np.sqrt(np.einsum("aiai->ai", values[..., 0]))
+        same_band.append(matrix(band, band, values))
+        if band > 0:
+            next_band.append(matrix(band - 1, band, entries(band - 1, band)))
+    return tuple(same_band), tuple(next_band)
````

<!-- 2c: src/enchilada/block_tridiagonal.py -->
````diff
diff --git a/src/enchilada/block_tridiagonal.py b/src/enchilada/block_tridiagonal.py
index 07bd316..3edf3cd 100644
--- a/src/enchilada/block_tridiagonal.py
+++ b/src/enchilada/block_tridiagonal.py
@@ -9,14 +9,14 @@ from typing import TYPE_CHECKING, Any, Self
 import numpy as np
 from scipy.sparse import csr_array

-from enchilada._wdm_bands import Band, band_sizes
+from enchilada._wdm_bands import Band, band_sizes, stationary_matrices
 from enchilada.covariance import (
     Covariance,
     _check_describes,
     _check_same_layout,
     _validated_channel_names,
 )
-from enchilada.domains import Grid, WDMGrid
+from enchilada.domains import Grid, WDMGrid, resolve_wdm_grid

 if TYPE_CHECKING:
     from enchilada.data import L1Data
@@ -155,6 +155,47 @@ class BlockTridiagonalCovariance:
             cutoff=cutoff,
         )

+    @classmethod
+    def stationary(
+        cls,
+        spectrum: Covariance,
+        *,
+        num_frequency_divisions: int | None = None,
+        num_time_divisions: int | None = None,
+        cutoff: float = DEFAULT_CUTOFF,
+    ) -> Self:
+        """The exact covariance of stationary noise, from its spectrum.
+
+        ``spectrum`` is a `Covariance` on a frequency grid, with real or complex
+        cross terms. Give at least one division count of the WDM grid, as for
+        `transform`.
+        """
+        if not isinstance(spectrum, Covariance):
+            raise TypeError(
+                f"spectrum must be a Covariance, got {type(spectrum).__name__}"
+            )
+        source = spectrum.grid
+        if source.data_domain != "frequency":
+            raise ValueError(
+                "spectrum must be on a frequency grid, got "
+                f"data_domain={source.data_domain!r}"
+            )
+        grid = Grid(
+            "wdm",
+            source.num_time_samples,
+            source.sample_rate_hz,
+            resolve_wdm_grid(
+                source.num_time_samples,
+                num_frequency_divisions=num_frequency_divisions,
+                num_time_divisions=num_time_divisions,
+            ),
+        )
+        channels, _, cutoff = _checked_settings(spectrum.channel_names, grid, cutoff)
+        same_band, next_band = stationary_matrices(grid, spectrum.blocks, cutoff)
+        return cls(
+            same_band, next_band, channel_names=channels, grid=grid, cutoff=cutoff
+        )
+
     # ---- use --------------------------------------------------------------

     def to_diagonal(self) -> Covariance:
````

- [ ] **Step 4: Run the new tests, then the full check**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_wdm_bands.py
```

Expected: all pass. Then the full check: 962 passed, 5 skipped; ruff and mypy clean.

- [ ] **Step 5: Commit**

```bash
git branch --show-current   # block-tridiagonal
git add tests/test_wdm_bands.py src/enchilada/_wdm_bands.py src/enchilada/block_tridiagonal.py
git commit -m "Build the exact block-tridiagonal covariance of stationary noise

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Translation

**Goal:** `transform` takes a block-tridiagonal covariance to another WDM grid by the exact map, and to time or frequency as the exact channel matrix of each sample or bin.

**Files:**
- Modify: `src/enchilada/_wdm_bands.py` (`translated_bands`, `bin_covariance`, `sample_covariance`)
- Modify: `src/enchilada/translation.py` (the overload, the docstring)
- Modify: `tests/test_wdm_bands.py`, `tests/test_translation.py` (one error message)

**Acceptance Criteria:**
- [ ] Between every pair of four WDM grids and for K = 1, 2, 3, stationary noise and slow gains match the truth to 1e-12, and any block-tridiagonal matrix matches the dense `T C T^T` on the kept bands
- [ ] To frequency and to time, stationary and time-varying noise match the truth to 1e-12
- [ ] A translation between WDM grids applies its source's cutoff; a cutoff too large for the spectrum raises an error that names it
- [ ] The same grid in and out returns the same object; the channel order survives

**Verify:** `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl /Users/aaron/Documents/lisa/enchilada/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wdm_bands.py tests/test_translation.py` → all pass

**Steps:**

- [ ] **Step 1: Extend the tests**

```bash
$PY $TMPDIR/take.py 3a 3b
```

<!-- 3a: tests/test_wdm_bands.py -->
````diff
diff --git a/tests/test_wdm_bands.py b/tests/test_wdm_bands.py
index 6714e63..0a96fbf 100644
--- a/tests/test_wdm_bands.py
+++ b/tests/test_wdm_bands.py
@@ -5,14 +5,18 @@ import pytest

 from dense_wdm import (
     FS,
+    as_bands,
     dense,
     error,
     grid_of,
+    slow_gains,
     spectra,
     stationary_in_time,
     to_wdm,
+    wdm_matrix,
+    with_gains,
 )
-from enchilada import BlockTridiagonalCovariance, Covariance, Grid
+from enchilada import BlockTridiagonalCovariance, Covariance, Grid, transform

 N = 256
 SHAPES = [(8, 32), (32, 8), (2, 128), (16, 16)]
@@ -25,12 +29,26 @@ def spectrum_of(c):
     )


+def covariance_of(matrix, shape, num_channels, cutoff=0.0):
+    grid = grid_of(*shape)
+    return BlockTridiagonalCovariance.from_bands(
+        as_bands(matrix, grid, num_channels),
+        channel_names=CHANNELS[:num_channels],
+        grid=grid,
+        cutoff=cutoff,
+    )
+
+
 def stationary(c, shape, cutoff=0.0):
     return BlockTridiagonalCovariance.stationary(
         spectrum_of(c), num_frequency_divisions=shape[0], cutoff=cutoff
     )


+def on_wdm(covariance, shape):
+    return transform(covariance, "wdm", num_frequency_divisions=shape[0])
+
+
 @pytest.mark.parametrize("num_channels", [1, 2, 3])
 @pytest.mark.parametrize("shape", SHAPES)
 class TestStationary:
@@ -41,6 +59,82 @@ class TestStationary:
         assert built.grid == grid_of(*shape)
         assert error(dense(built), truth) < 1e-12

+    def test_frequency_and_back_is_exact(self, shape, num_channels):
+        c = spectra(num_channels, N)
+        back = transform(stationary(c, shape), "frequency")
+        assert type(back) is Covariance
+        assert back.grid == Grid("frequency", N, FS)
+        assert back.blocks.dtype == (float if num_channels == 1 else complex)
+        np.testing.assert_allclose(back.blocks, c, rtol=0, atol=1e-12 * abs(c).max())
+
+    def test_time_is_exact(self, shape, num_channels):
+        c = spectra(num_channels, N)
+        result = transform(stationary(c, shape), "time")
+        lag_zero = np.fft.irfft(c, n=N, axis=-1)[..., :1] * FS**2 / N
+        np.testing.assert_allclose(
+            result.blocks,
+            np.broadcast_to(lag_zero, result.blocks.shape),
+            rtol=0,
+            atol=1e-12 * abs(lag_zero).max(),
+        )
+
+
+@pytest.mark.parametrize("num_channels", [1, 3])
+@pytest.mark.parametrize("source", SHAPES)
+@pytest.mark.parametrize("target", SHAPES)
+class TestBetweenWDMGrids:
+    def test_stationary_noise_is_exact(self, source, target, num_channels):
+        c = spectra(num_channels, N)
+        moved = on_wdm(stationary(c, source), target)
+        assert moved.grid == grid_of(*target)
+        assert error(dense(moved), dense(stationary(c, target))) < 1e-12
+
+    def test_slow_gains_are_exact(self, source, target, num_channels):
+        in_time = with_gains(
+            stationary_in_time(spectra(num_channels, N)), slow_gains(num_channels, N)
+        )
+        truth = to_wdm(in_time, grid_of(*target), num_channels)
+        start = to_wdm(in_time, grid_of(*source), num_channels)
+        moved = on_wdm(covariance_of(start, source, num_channels), target)
+        kept = dense(covariance_of(truth, target, num_channels))
+        assert error(dense(moved), kept) < 1e-12
+
+    def test_any_block_tridiagonal_matrix_is_mapped_linearly(
+        self, source, target, num_channels
+    ):
+        """No approximation but the cut: T C T^T with a C of no physical origin."""
+        rng = np.random.default_rng(4)
+        size = num_channels * N
+        noise = rng.standard_normal((size, size)) / np.sqrt(size)
+        c = covariance_of(2.0 * np.eye(size) + noise + noise.T, source, num_channels)
+        inverse = wdm_matrix(grid_of(*source), num_channels).T * FS
+        truth = to_wdm(inverse @ dense(c) @ inverse.T, grid_of(*target), num_channels)
+        kept = dense(covariance_of(truth, target, num_channels))
+        assert error(dense(on_wdm(c, target)), kept) < 1e-12
+
+
+@pytest.mark.parametrize("shape", SHAPES)
+class TestToOneCovariancePerPoint:
+    def test_time_varying_noise_is_exact_at_each_bin_and_sample(self, shape):
+        in_time = with_gains(stationary_in_time(spectra(3, N)), slow_gains(3, N))
+        covariance = covariance_of(to_wdm(in_time, grid_of(*shape), 3), shape, 3)
+        blocks = in_time.reshape(3, N, 3, N).swapaxes(1, 2)
+        samples = np.einsum("abtt->abt", blocks)
+        np.testing.assert_allclose(
+            transform(covariance, "time").blocks,
+            samples,
+            rtol=0,
+            atol=1e-12 * abs(samples).max(),
+        )
+        rfft = np.fft.rfft(np.eye(N), axis=0) / FS
+        bins = np.einsum("kt,abts,ks->abk", rfft, blocks, rfft.conj())
+        np.testing.assert_allclose(
+            transform(covariance, "frequency").blocks,
+            bins,
+            rtol=0,
+            atol=1e-12 * abs(bins).max(),
+        )
+

 def test_the_sign_of_a_delay():
     """Channel E is A five samples late, built without any spectrum formula."""
@@ -104,3 +198,35 @@ class TestCutoff:
         large = np.abs(full) > cutoff * np.outer(sd, sd)
         np.testing.assert_array_equal(kept, np.where(large, full, 0.0))
         assert 0.0 < large.mean() < 0.5
+
+    def test_a_translation_drops_at_its_source_cutoff(self):
+        c = spectra(3, N)
+        source = stationary(c, (8, 32), cutoff=1e-4)
+        moved = on_wdm(source, (16, 16))
+        assert moved.cutoff == 1e-4
+        matrix = dense(moved)
+        sd = np.sqrt(np.diag(matrix))
+        stored = matrix[matrix != 0] / np.outer(sd, sd)[matrix != 0]
+        assert np.abs(stored).min() > 1e-4
+        assert error(matrix, dense(stationary(c, (16, 16)))) < 2e-3
+
+    def test_one_too_large_for_the_spectrum_is_named(self):
+        c = spectra(2, N)
+        c[0, 1] *= 2.49  # correlation 0.996
+        c[1, 0] = c[0, 1].conj()
+        whole = transform(stationary(c, (8, 32)), "frequency")
+        np.testing.assert_allclose(whole.blocks, c, rtol=1e-9)
+        with pytest.raises(ValueError, match="cutoff 0.2; a smaller cutoff"):
+            transform(stationary(c, (8, 32), cutoff=0.2), "frequency")
+
+
+class TestTransform:
+    def test_the_same_grid_gives_the_same_object(self):
+        covariance = stationary(spectra(2, N), (8, 32))
+        assert transform(covariance, "wdm") is covariance
+        assert transform(covariance, "wdm", num_time_divisions=32) is covariance
+
+    @pytest.mark.parametrize("domain", ["time", "frequency"])
+    def test_the_channel_order_survives(self, domain):
+        covariance = stationary(spectra(2, N), (8, 32))
+        assert transform(covariance, domain).channel_names == ("A", "E")
````

<!-- 3b: tests/test_translation.py -->
````diff
diff --git a/tests/test_translation.py b/tests/test_translation.py
index be02329..e8815d9 100644
--- a/tests/test_translation.py
+++ b/tests/test_translation.py
@@ -138,7 +138,7 @@ def test_transform_translates_a_covariance_and_refuses_other_types():
     np.testing.assert_allclose(cells.A, 2.0 / data.fs, rtol=1e-12)
     with pytest.raises(ValueError, match="division counts apply only"):
         transform(covariance, "frequency", num_frequency_divisions=8)
-    with pytest.raises(TypeError, match="expects L1Data, BlockState or Covariance"):
+    with pytest.raises(TypeError, match="expects L1Data, BlockState or a covariance"):
         transform({"A": np.zeros(4)}, "time")


````

- [ ] **Step 2: See them fail**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_wdm_bands.py tests/test_translation.py
```

Expected: the translation tests fail with `TypeError: transform expects L1Data, BlockState or Covariance`, and the edited message test fails on its `match`; the tests of Task 2 still pass.

- [ ] **Step 3: Write the translation**

```bash
$PY $TMPDIR/take.py 3c 3d
```

`translated_bands` is a generator: it yields a target band once no later source band reaches it, so `from_bands` can make it sparse before the next one is computed.

<!-- 3c: src/enchilada/_wdm_bands.py -->
````diff
diff --git a/src/enchilada/_wdm_bands.py b/src/enchilada/_wdm_bands.py
index a9897e0..23a6404 100644
--- a/src/enchilada/_wdm_bands.py
+++ b/src/enchilada/_wdm_bands.py
@@ -16,6 +16,8 @@ cells of one band in channel a with the n' cells of another in channel b. Only
 the few blocks in use are ever dense.
 """

+from collections.abc import Iterator
+
 import numpy as np
 from domania.wilson.windows import MEYER, sample_window
 from scipy.sparse import coo_array, csr_array
@@ -32,6 +34,13 @@ def band_sizes(wdm_grid: WDMGrid) -> list[int]:
     return [nt // 2, *[nt] * (nf - 1), nt // 2]


+def to_dense(matrix: csr_array, num_channels: int) -> np.ndarray:
+    """A stored matrix as a block (K, K, n, n')."""
+    rows, columns = (size // num_channels for size in matrix.shape)
+    flat = matrix.toarray().reshape(num_channels, rows, num_channels, columns)
+    return flat.swapaxes(1, 2)
+
+
 class _Atoms:
     """The rfft of one WDM grid's atoms, band by band."""

@@ -59,6 +68,11 @@ class _Atoms:
         first = (band - 1) * self.half
         return max(first, 0), min(first + self.columns, self.num_bins)

+    def bands_at(self, low: int, high: int) -> range:
+        """The bands whose bins meet the bins low..high - 1."""
+        last = min((high - 1) // self.half + 1, self.num_bands - 1)
+        return range(low // self.half, last + 1)
+
     def phase(self, band: int, column: np.ndarray) -> np.ndarray:
         """The atoms' phase; it depends on a column only through its parity."""
         turn = np.where((band + column) % 2 == 0, 1.0, 1j)
@@ -92,6 +106,20 @@ def _shared_bins(
     return max(low, other_low), min(high, other_high)


+def _row(
+    same_band: tuple[csr_array, ...],
+    next_band: tuple[csr_array, ...],
+    num_channels: int,
+    band: int,
+) -> Iterator[tuple[int, np.ndarray]]:
+    """The blocks of one band's rows: (other band, block), up to three of them."""
+    if band > 0:
+        yield band - 1, to_dense(next_band[band - 1].T, num_channels)
+    yield band, to_dense(same_band[band], num_channels)
+    if band < len(next_band):
+        yield band + 1, to_dense(next_band[band], num_channels)
+
+
 def stationary_matrices(
     grid: Grid, spectrum: np.ndarray, cutoff: float
 ) -> tuple[tuple[csr_array, ...], tuple[csr_array, ...]]:
@@ -152,3 +180,127 @@ def stationary_matrices(
         if band > 0:
             next_band.append(matrix(band - 1, band, entries(band - 1, band)))
     return tuple(same_band), tuple(next_band)
+
+
+def translated_bands(
+    source: Grid,
+    target: Grid,
+    same_band: tuple[csr_array, ...],
+    next_band: tuple[csr_array, ...],
+    num_channels: int,
+) -> Iterator[Band]:
+    """The covariance on another WDM grid, band by band.
+
+    The two grids' coefficients are related by an orthogonal matrix T with
+    blocks T(p, m) = (dt / N) Re[A'_p^H diag(eta) A_m]. This is T C T^T cut to
+    neighbouring target bands; a target band is yielded once no later source
+    band reaches it.
+    """
+    old, new = _Atoms(source), _Atoms(target)
+    maps: dict[int, dict[int, np.ndarray]] = {}
+    same: dict[int, np.ndarray] = {}
+    following: dict[int, np.ndarray] = {}
+
+    def maps_from(band: int) -> dict[int, np.ndarray]:
+        """T(p, band) for every target band p that shares bins with `band`."""
+        if band not in maps:
+            maps[band] = {}
+            for p in new.bands_at(*old.bins(band)):
+                low, high = _shared_bins(old, band, new, p)
+                weighted = old.eta[low:high, None] * old.spectra(band, low, high)
+                product = new.spectra(p, low, high).conj().T @ weighted
+                scale = old.sample_interval_s / old.num_time_samples
+                maps[band][p] = scale * product.real
+        return maps[band]
+
+    finished = 0
+    for band in range(old.num_bands):
+        maps.pop(band - 2, None)
+        for other, block in _row(same_band, next_band, num_channels, band):
+            for p, left in maps_from(band).items():
+                rights = {
+                    q: right for q, right in maps_from(other).items() if q in (p, p + 1)
+                }
+                if not rights:
+                    continue
+                half_done = left @ block
+                for q, right in rights.items():
+                    store = same if q == p else following
+                    store[p] = store.get(p, 0.0) + half_done @ right.T
+        last = band == old.num_bands - 1
+        first_open = new.num_bands if last else min(maps_from(band + 1))
+        while finished < first_open:
+            yield same.pop(finished), following.pop(finished, None)
+            finished += 1
+
+
+def bin_covariance(
+    grid: Grid,
+    same_band: tuple[csr_array, ...],
+    next_band: tuple[csr_array, ...],
+    num_channels: int,
+) -> np.ndarray:
+    """The K x K covariance at every rfft bin, in `Covariance`'s units.
+
+    dt^2 times the diagonal of sum over m, m' of A_m C(m, m') A_m'^H, made
+    exactly Hermitian, and real at DC and Nyquist.
+    """
+    atoms = _Atoms(grid)
+    out = np.zeros((num_channels, num_channels, atoms.num_bins), dtype=complex)
+    for band in range(atoms.num_bands):
+        for other, block in _row(same_band, next_band, num_channels, band):
+            low, high = _shared_bins(atoms, band, atoms, other)
+            left = atoms.spectra(band, low, high) @ block
+            right = atoms.spectra(other, low, high).conj()
+            out[..., low:high] += np.einsum("abkn,kn->abk", left, right)
+    out *= atoms.sample_interval_s**2
+    out = 0.5 * (out + out.conj().swapaxes(0, 1))
+    out[..., [0, -1]] = out[..., [0, -1]].real
+    return out.real if num_channels == 1 else out
+
+
+def sample_covariance(
+    grid: Grid,
+    same_band: tuple[csr_array, ...],
+    next_band: tuple[csr_array, ...],
+    num_channels: int,
+) -> np.ndarray:
+    """The K x K covariance at every time sample.
+
+    x(t) x(t) is a product of two spectra, so bins k and k' of E[X X^H] and
+    E[X X^T] feed the frequencies k - k' and k + k'; one inverse FFT per channel
+    pair then gives every sample.
+    """
+    atoms = _Atoms(grid)
+    n = atoms.num_time_samples
+    moments = np.zeros((num_channels, num_channels, n), dtype=complex)
+    for band in range(atoms.num_bands):
+        low, high = atoms.bins(band)
+        k = np.arange(low, high)
+        weighted = atoms.eta[low:high, None] * atoms.spectra(band, low, high)
+        for other, block in _row(same_band, next_band, num_channels, band):
+            other_low, other_high = atoms.bins(other)
+            other_k = np.arange(other_low, other_high)
+            right = atoms.eta[other_low:other_high, None] * atoms.spectra(
+                other, other_low, other_high
+            )
+            left = weighted @ block
+            for moment, frequency in (
+                (left @ right.conj().T, k[:, None] - other_k),
+                (left @ right.T, k[:, None] + other_k),
+            ):
+                # The pair reaches fewer than n frequencies: sum over those alone.
+                first = frequency.min()
+                where = (frequency - first).ravel()
+                reached = np.arange(first, frequency.max() + 1) % n
+                for a in range(num_channels):
+                    for b in range(a, num_channels):
+                        values = moment[a, b].ravel()
+                        moments[a, b, reached] += np.bincount(
+                            where, values.real
+                        ) + 1j * np.bincount(where, values.imag)
+    out = np.fft.ifft(moments, axis=-1).real / (2 * n)
+    for a in range(num_channels):
+        for b in range(a):
+            out[a, b] = out[b, a]
+    return out
````

<!-- 3d: src/enchilada/translation.py -->
````diff
diff --git a/src/enchilada/translation.py b/src/enchilada/translation.py
index c021ec4..5f03d34 100644
--- a/src/enchilada/translation.py
+++ b/src/enchilada/translation.py
@@ -6,7 +6,9 @@ from typing import overload

 from enchilada._spectral import translate_blocks
 from enchilada._transforms import transform_channels
+from enchilada._wdm_bands import bin_covariance, sample_covariance, translated_bands
 from enchilada.block_state import BlockState, check_on_grid
+from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
 from enchilada.covariance import Covariance
 from enchilada.data import L1Data
 from enchilada.domains import Grid, WDMGrid, resolve_wdm_grid
@@ -68,22 +70,32 @@ def transform(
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
         value: Object to translate. A BlockState with a template needs
             reference_data because its grid is intentionally external; its
-            covariance is deep-copied unchanged. A Covariance carries its own
-            grid and is translated through the diagonal spectral-model rule
-            (see below).
+            covariance is deep-copied unchanged. A covariance carries its own
+            grid; see below for how each kind is translated.
         target_domain: "time", "frequency", or "wdm".
         num_frequency_divisions: WDM frequency divisions (Nf, the row count).
             Specify this or num_time_divisions on first conversion into WDM.
@@ -104,7 +116,7 @@ def transform(
     frequency and, between time and WDM, its time weights across columns
     (WDM to frequency takes a plain column mean and WDM to WDM reads the
     source column at each target column centre), so the result is a
-    validated Covariance with the same channels. This treats every covariance
+    validated Covariance with the same channels. This treats every Covariance
     as diagonal in the grid index on every grid: white noise round-trips
     exactly, a coloured PSD comes back band-smoothed from WDM, a time-varying
     variance comes back column-smoothed, and time <-> frequency keeps only the
@@ -112,6 +124,16 @@ def transform(
     over a column and, the record being read as periodic, its two ends match;
     sharper variations are smoothed, and only the DC and Nyquist rows stay
     exact. The same grid in and out returns ``value.copy()``.
+
+    A BlockTridiagonalCovariance is translated without a spectral model. Onto
+    another WDM grid it gives a BlockTridiagonalCovariance by the exact linear
+    map between the two grids' coefficients, cut to neighbouring bands and to
+    correlations above its cutoff. That is exact, up to the cutoff, for
+    stationary noise; for other noise it is closer the slower the noise varies.
+    Onto time or frequency it gives a Covariance with the exact channel matrix
+    of every sample or bin, complex cross terms included, and without the
+    covariances between them. The same grid in and out returns ``value``
+    itself.
     """
     if target_domain not in L1Data.DOMAINS:
         raise ValueError(f"target_domain must be one of {L1Data.DOMAINS}")
@@ -181,7 +203,7 @@ def transform(
                 target_wdm_grid=grid,
             )
         return replace(source_state, template=signal)
-    if isinstance(value, Covariance):
+    if isinstance(value, Covariance | BlockTridiagonalCovariance):
         source_grid = value.grid
         target_grid = Grid(
             target_domain,
@@ -195,6 +217,8 @@ def transform(
                 num_time_divisions,
             ),
         )
+        if isinstance(value, BlockTridiagonalCovariance):
+            return _block_tridiagonal_on_grid(value, target_grid)
         if target_grid == source_grid:
             return value.copy()
         return Covariance(
@@ -202,7 +226,38 @@ def transform(
             channel_names=value.channel_names,
             grid=target_grid,
         )
-    raise TypeError("transform expects L1Data, BlockState or Covariance")
+    raise TypeError("transform expects L1Data, BlockState or a covariance")
+
+
+def _block_tridiagonal_on_grid(
+    covariance: BlockTridiagonalCovariance, grid: Grid
+) -> AnyCovariance:
+    """The covariance on `grid`: itself, the WDM map, or one matrix per point."""
+    source = covariance.grid
+    if grid == source:
+        return covariance
+    matrices = (covariance.same_band, covariance.next_band)
+    num_channels = len(covariance.channel_names)
+    if grid.data_domain == "wdm":
+        return BlockTridiagonalCovariance.from_bands(
+            translated_bands(source, grid, *matrices, num_channels),
+            channel_names=covariance.channel_names,
+            grid=grid,
+            cutoff=covariance.cutoff,
+        )
+    per_point = bin_covariance if grid.data_domain == "frequency" else sample_covariance
+    try:
+        return Covariance(
+            per_point(source, *matrices, num_channels),
+            channel_names=covariance.channel_names,
+            grid=grid,
+        )
+    except ValueError as error:
+        raise ValueError(
+            f"{error} (in the {grid.data_domain} domain, from a block-tridiagonal "
+            f"covariance with cutoff {covariance.cutoff:g}; a smaller cutoff may be "
+            "needed)"
+        ) from error


 def _data_on_grid(data: L1Data, grid: Grid) -> L1Data:
````

- [ ] **Step 4: Run the new tests, then the full check**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_wdm_bands.py tests/test_translation.py
```

Expected: all pass. Then the full check: 1091 passed, 5 skipped; ruff and mypy clean.

- [ ] **Step 5: Commit**

```bash
git branch --show-current   # block-tridiagonal
git add tests/test_wdm_bands.py tests/test_translation.py src/enchilada/_wdm_bands.py src/enchilada/translation.py
git commit -m "Translate block-tridiagonal covariances exactly

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: In a campaign

**Goal:** A noise block may publish either kind; the Wheel sums them, hands each block the sum on its own grid and works only when something changes; campaign files and `check_block` follow.

**Files:**
- Modify: `src/enchilada/wheel.py` (publication, hand-out, cache)
- Modify: `src/enchilada/testing.py` (how `check_block` compares covariances)
- Modify: `src/enchilada/fixed_noise.py`, `block_state.py`, `block.py`, `data.py`, `_sum_tree.py`, `l2.py` (types, messages, docstrings)
- Create: `tests/test_wheel_block_tridiagonal.py`
- Modify: `tests/test_fixed_noise.py`, `tests/test_typing.py`

**Acceptance Criteria:**
- [ ] Each row of the spec's section 3 table holds: the sum itself on the home grid, the exact map on another WDM grid, a `Covariance` on time and frequency grids
- [ ] Publishing the object the ledger holds does no check, translation or sum; blocks on one grid share one translation; a left-out sum is formed once; a new publication causes new ones
- [ ] A failed publication leaves the sum, the ledger and the cached translations as they were
- [ ] With every piece of the new code patched to raise, an all-diagonal campaign runs on all three domains
- [ ] `check_block` and `L2Data` work with a block-tridiagonal noise block; a rebuild that differs, or is of the other kind, is refused

**Verify:** `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl /Users/aaron/Documents/lisa/enchilada/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wheel_block_tridiagonal.py tests/test_fixed_noise.py tests/test_typing.py` → all pass

**Steps:**

This is one task because the type hints tie it together: mypy fails in between.

- [ ] **Step 1: Write the tests**

```bash
$PY $TMPDIR/take.py 4a 4b 4c
```

<!-- 4a: tests/test_wheel_block_tridiagonal.py -->
```python
"""Block-tridiagonal noise in a campaign: publishing, summing, handing out."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
from scipy.sparse import csr_array

import enchilada.block_tridiagonal
import enchilada.translation
from conftest import white_covariance
from dense_wdm import dense, spectra
from enchilada import (
    BlockState,
    BlockTridiagonalCovariance,
    Covariance,
    FixedNoiseBlock,
    L2Data,
    Wheel,
    transform,
)
from enchilada.testing import check_block

NF = 8  # home-grid rows for the 64-sample fixture
OTHER_NF = 4


def tridiagonal(data, level=1.0, num_frequency_divisions=NF, cutoff=0.0):
    """Stationary noise with complex cross terms on a WDM grid of data's record."""
    reference = transform(data, "frequency")
    spectrum = Covariance(
        level * spectra(3, data.num_time_samples),
        channel_names=data.channel_names,
        grid=reference.grid,
    )
    return BlockTridiagonalCovariance.stationary(
        spectrum, num_frequency_divisions=num_frequency_divisions, cutoff=cutoff
    )


class Noise:
    """Publishes `make()` on every call and records the covariance it receives."""

    role = "noise"

    def __init__(self, name, make):
        self.name = name
        self.make = make
        self.received = []

    def state_from_parameters(self, parameters, reference_data):
        return BlockState(covariance=self.make())

    def initial_sample(self, conditional_residual, covariance, *, rng):
        self.received.append(covariance)
        return BlockState(covariance=self.make())

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        self.received.append(covariance)
        return BlockState(covariance=self.make())


class Reader:
    """A signal block that only records the covariance it receives."""

    role = "signal"

    def __init__(self, name):
        self.name = name
        self.received = []

    def state_from_parameters(self, parameters, reference_data):
        return BlockState()

    def initial_sample(self, conditional_residual, covariance, *, rng):
        if covariance is not None:
            covariance.check_compatible(conditional_residual)
        self.received.append(covariance)
        return BlockState()

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        return self.initial_sample(conditional_residual, covariance, rng=rng)


def count_calls(monkeypatch, owner, name):
    """Record every call of `owner.name`, which still runs."""
    calls = []
    original = getattr(owner, name)

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, counted)
    return calls


@pytest.fixture
def wheel(observed):
    return Wheel(observed, num_frequency_divisions=NF, random_seed=1)


class TestPublishing:
    def test_on_the_home_grid_one_object_is_shared(self, observed, wheel):
        covariance = tridiagonal(observed)
        block, reader = Noise("noise", lambda: covariance), Reader("reader")
        wheel.add(block, data_domain="wdm")
        wheel.add(reader, data_domain="wdm")
        wheel.run(2)
        assert wheel.covariance is covariance
        assert wheel.ledger["noise"].covariance is covariance
        assert all(received is covariance for received in reader.received)
        assert len(reader.received) == 3
        assert block.received == [None, None, None]

    def test_off_the_home_grid_the_ledger_keeps_the_original(self, observed, wheel):
        covariance = tridiagonal(observed, num_frequency_divisions=OTHER_NF)
        wheel.add(
            Noise("noise", lambda: covariance),
            data_domain="wdm",
            num_frequency_divisions=OTHER_NF,
        )
        assert wheel.ledger["noise"].covariance is covariance
        assert wheel.covariance.grid == wheel.home_grid
        np.testing.assert_allclose(
            dense(wheel.covariance), dense(tridiagonal(observed)), atol=1e-12
        )

    @pytest.mark.parametrize("domain", [None, "frequency"])
    def test_a_block_off_the_wdm_domain_may_not_publish_one(
        self, observed, wheel, domain
    ):
        block = Noise("noise", lambda: tridiagonal(observed))
        with pytest.raises(ValueError, match="noise.initial_sample covariance is on"):
            wheel.add(block, data_domain=domain)
        assert wheel.covariance is None
        assert "noise" not in wheel.ledger

    def test_the_wrong_channel_order_is_refused(self, observed, wheel):
        covariance = tridiagonal(observed)
        renamed = BlockTridiagonalCovariance(
            covariance.same_band,
            covariance.next_band,
            channel_names=("T", "E", "A"),
            grid=covariance.grid,
        )
        with pytest.raises(ValueError, match="covariance channel_names"):
            wheel.add(Noise("noise", lambda: renamed), data_domain="wdm")

    def test_a_failed_publication_leaves_the_campaign_as_it_was(self, observed, wheel):
        good = tridiagonal(observed)
        published = [good]
        block, reader = Noise("noise", lambda: published[-1]), Reader("reader")
        wheel.add(block, data_domain="wdm")
        wheel.add(reader, data_domain="wdm", num_frequency_divisions=OTHER_NF)
        translated = reader.received[-1]
        matrices = [matrix.copy() for matrix in good.same_band]
        bad = BlockTridiagonalCovariance(
            tuple(matrices),
            good.next_band,
            channel_names=good.channel_names,
            grid=good.grid,
        )
        matrices[2].data.setflags(write=True)
        matrices[2].data[0] *= -1.0
        published.append(bad)
        with pytest.raises(ValueError, match="positive variance"):
            wheel.run(1)
        assert wheel.covariance is good
        assert wheel.ledger["noise"].covariance is good
        published.append(good)
        wheel.run(1)
        assert reader.received[-1] is translated


def test_a_block_state_carries_one(observed):
    covariance = tridiagonal(observed)
    state = BlockState(covariance=covariance)
    assert deepcopy(state).covariance is covariance
    with pytest.raises(TypeError, match="BlockTridiagonalCovariance or None"):
        BlockState(covariance=covariance.same_band)


class TestHandingOut:
    def test_another_wdm_grid_gets_the_exact_map(self, observed, wheel):
        reader = Reader("reader")
        wheel.add(Noise("noise", lambda: tridiagonal(observed)), data_domain="wdm")
        wheel.add(reader, data_domain="wdm", num_frequency_divisions=OTHER_NF)
        (received,) = reader.received
        assert type(received) is BlockTridiagonalCovariance
        expected = tridiagonal(observed, num_frequency_divisions=OTHER_NF)
        np.testing.assert_allclose(dense(received), dense(expected), atol=1e-12)

    @pytest.mark.parametrize("domain", ["time", "frequency"])
    def test_time_and_frequency_get_a_diagonal_covariance(
        self, observed, wheel, domain
    ):
        covariance = tridiagonal(observed)
        reader = Reader("reader")
        wheel.add(Noise("noise", lambda: covariance), data_domain="wdm")
        wheel.add(reader, data_domain=domain)
        wheel.run(2)
        expected = transform(covariance, domain).blocks
        for received in reader.received:
            assert type(received) is Covariance
            np.testing.assert_array_equal(received.blocks, expected)
        for one, other in combinations(reader.received, 2):
            assert not np.shares_memory(one.blocks, other.blocks)

    def test_blocks_on_several_grids_each_get_their_own(self, observed, wheel):
        wheel.add(Noise("noise", lambda: tridiagonal(observed)), data_domain="wdm")
        for options in (
            {"data_domain": "wdm"},
            {"data_domain": "wdm", "num_frequency_divisions": OTHER_NF},
            {"data_domain": "frequency"},
            {"data_domain": "time"},
        ):
            wheel.add(Reader(str(options)), **options)  # checks what it receives
        wheel.run(1)

    def test_a_mixture_is_block_tridiagonal_and_each_block_gets_the_others(
        self, observed, wheel
    ):
        home = transform(observed, "wdm", num_frequency_divisions=NF)
        covariance, floor = tridiagonal(observed), white_covariance(home, 0.5)
        coloured, white = (
            Noise("coloured", lambda: covariance),
            Noise("white", lambda: floor),
        )
        reader = Reader("reader")
        for block in (coloured, white, reader):
            wheel.add(block, data_domain="wdm")
        wheel.run(1)
        expected = dense(covariance + floor)
        np.testing.assert_array_equal(dense(wheel.covariance), expected)
        np.testing.assert_array_equal(dense(reader.received[-1]), expected)
        assert type(coloured.received[-1]) is Covariance
        np.testing.assert_array_equal(coloured.received[-1].blocks, floor.blocks)
        assert white.received[-1] is covariance


class TestWorkingOnlyOnChange:
    def test_republishing_the_same_object_costs_nothing(
        self, observed, wheel, monkeypatch
    ):
        home_block = FixedNoiseBlock("home", tridiagonal(observed))
        other_block = FixedNoiseBlock(
            "other", tridiagonal(observed, num_frequency_divisions=OTHER_NF)
        )
        wheel.add(home_block, data_domain="wdm")
        wheel.add(other_block, data_domain="wdm", num_frequency_divisions=OTHER_NF)
        wheel.run(1)  # forms what each noise block receives
        before = wheel.covariance
        checks = count_calls(
            monkeypatch, enchilada.block_tridiagonal, "_check_symmetric"
        )
        maps = count_calls(monkeypatch, enchilada.translation, "translated_bands")
        sums = count_calls(monkeypatch, BlockTridiagonalCovariance, "__add__")
        wheel.run(3)
        assert (checks, maps, sums) == ([], [], [])
        assert wheel.covariance is before

    def test_a_block_may_return_what_the_ledger_holds(
        self, observed, wheel, monkeypatch
    ):
        class Keeper(Noise):
            def sample(
                self, conditional_residual, covariance, current_block_state, *, rng
            ):
                return current_block_state

        wheel.add(Keeper("noise", lambda: tridiagonal(observed)), data_domain="wdm")
        held = wheel.covariance
        checks = count_calls(
            monkeypatch, enchilada.block_tridiagonal, "_check_symmetric"
        )
        wheel.run(2)
        assert checks == []
        assert wheel.covariance is held

    def test_blocks_on_one_grid_share_a_translation_until_the_sum_changes(
        self, observed, wheel, monkeypatch
    ):
        published = [tridiagonal(observed)]
        readers = [Reader("one"), Reader("two")]
        wheel.add(Noise("noise", lambda: published[-1]), data_domain="wdm")
        maps = count_calls(monkeypatch, enchilada.translation, "translated_bands")
        for reader in readers:
            wheel.add(reader, data_domain="wdm", num_frequency_divisions=OTHER_NF)
        wheel.run(2)
        assert len(maps) == 1
        assert readers[0].received[-1] is readers[1].received[-1]
        published.append(tridiagonal(observed, level=2.0))
        wheel.run(2)
        assert len(maps) == 2
        np.testing.assert_allclose(
            dense(readers[0].received[-1]),
            2.0 * dense(readers[0].received[0]),
            rtol=1e-12,
            atol=1e-15,
        )

    def test_a_left_out_sum_is_formed_once(self, observed, wheel, monkeypatch):
        blocks = [
            FixedNoiseBlock(str(i), tridiagonal(observed, 1.0 + i)) for i in range(3)
        ]
        for block in blocks:
            wheel.add(block, data_domain="wdm")
        sums = count_calls(monkeypatch, BlockTridiagonalCovariance, "__add__")
        wheel.run(1)
        formed = len(sums)
        assert formed > 0
        wheel.run(3)
        assert len(sums) == formed


def test_an_all_diagonal_campaign_uses_none_of_this(observed, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("block-tridiagonal code ran")

    monkeypatch.setattr(BlockTridiagonalCovariance, "__post_init__", refuse)
    monkeypatch.setattr(BlockTridiagonalCovariance, "__add__", refuse)
    monkeypatch.setattr(BlockTridiagonalCovariance, "__radd__", refuse)
    monkeypatch.setattr(enchilada.block_tridiagonal, "_restore", refuse)
    for name in ("translated_bands", "bin_covariance", "sample_covariance"):
        monkeypatch.setattr(enchilada.translation, name, refuse)
    wheel = Wheel(observed, num_frequency_divisions=NF)
    wheel.add(FixedNoiseBlock("one", white_covariance(observed, 1.0)))
    wheel.add(FixedNoiseBlock("two", white_covariance(observed, 2.0)))
    for domain in ("time", "frequency", "wdm"):
        wheel.add(Reader(domain), data_domain=domain)
    wheel.run(2)
    assert type(wheel.covariance) is Covariance
    assert wheel._handed_out == {}


class TestCheckBlock:
    def home(self, observed):
        return transform(observed, "wdm", num_frequency_divisions=NF)

    def test_a_block_tridiagonal_noise_block_passes(self, observed):
        data = self.home(observed)
        check_block(Noise("noise", lambda: tridiagonal(observed)), data)
        check_block(FixedNoiseBlock("fixed", tridiagonal(observed)), data)

    @pytest.mark.parametrize(
        "rebuilt",
        [
            lambda observed: tridiagonal(observed, 1.0 + 1e-6),
            lambda observed: tridiagonal(observed).to_diagonal(),
        ],
    )
    def test_a_rebuild_that_differs_fails(self, observed, rebuilt):
        class Drifting(Noise):
            def state_from_parameters(self, parameters, reference_data):
                return BlockState(covariance=rebuilt(observed))

        with pytest.raises(ValueError, match="must determine the covariance"):
            check_block(
                Drifting("noise", lambda: tridiagonal(observed)), self.home(observed)
            )

    def test_a_diagonal_block_may_not_rebuild_a_block_tridiagonal_one(self, observed):
        class Drifting(Noise):
            def state_from_parameters(self, parameters, reference_data):
                return BlockState(covariance=tridiagonal(observed))

        with pytest.raises(ValueError, match="must determine the covariance"):
            check_block(
                Drifting("noise", lambda: tridiagonal(observed).to_diagonal()),
                self.home(observed),
            )

    def test_an_entry_at_the_cutoff_may_be_kept_or_dropped(self, observed):
        covariance = tridiagonal(observed, cutoff=1e-8)

        def with_correlation(value):
            same_band = list(covariance.same_band)
            matrix = same_band[2].toarray()
            sd = np.sqrt(np.diag(matrix))
            matrix[1, 2] = matrix[2, 1] = value * sd[1] * sd[2]
            same_band[2] = csr_array(matrix)
            return BlockTridiagonalCovariance(
                same_band,
                covariance.next_band,
                channel_names=covariance.channel_names,
                grid=covariance.grid,
                cutoff=covariance.cutoff,
            )

        class Borderline(Noise):
            def state_from_parameters(self, parameters, reference_data):
                return BlockState(covariance=with_correlation(0.0))

        home = self.home(observed)
        check_block(Borderline("noise", lambda: with_correlation(1e-8)), home)
        with pytest.raises(ValueError, match="must determine the covariance"):
            check_block(Borderline("noise", lambda: with_correlation(2e-8)), home)


def test_a_campaign_file_rebuilds_the_sum(observed, tmp_path):
    path = tmp_path / "campaign.h5"
    home = transform(observed, "wdm", num_frequency_divisions=NF)
    blocks = [
        FixedNoiseBlock("coloured", tridiagonal(observed)),
        FixedNoiseBlock("white", white_covariance(home, 0.5)),
    ]
    elsewhere = FixedNoiseBlock(
        "elsewhere", tridiagonal(observed, num_frequency_divisions=OTHER_NF)
    )
    with Wheel(observed, num_frequency_divisions=NF, output_path=path) as wheel:
        for block in blocks:
            wheel.add(block, data_domain="wdm")
        wheel.add(elsewhere, data_domain="wdm", num_frequency_divisions=OTHER_NF)
        wheel.run(1)
        expected = dense(wheel.covariance)
    with L2Data.open(path) as recorded:
        given = [*blocks, elsewhere]
        total = recorded.covariance(1, given)
        states = recorded.states(1, given)
    assert type(total) is BlockTridiagonalCovariance
    np.testing.assert_allclose(dense(total), expected, rtol=1e-12, atol=1e-18)
    assert states["elsewhere"].covariance.grid.wdm_grid.num_frequency_divisions == 4
```

<!-- 4b: tests/test_fixed_noise.py -->
````diff
diff --git a/tests/test_fixed_noise.py b/tests/test_fixed_noise.py
index 2326ba0..4775176 100644
--- a/tests/test_fixed_noise.py
+++ b/tests/test_fixed_noise.py
@@ -74,9 +74,9 @@ def test_the_configured_covariance_is_revalidated_through_the_base_class(observe


 def test_anything_but_a_covariance_is_refused():
-    with pytest.raises(TypeError, match="must be a Covariance, got dict"):
+    with pytest.raises(TypeError, match="must be a Covariance or .*, got dict"):
         FixedNoiseBlock("floor", {"A": np.ones(4)})
-    with pytest.raises(TypeError, match="must be a Covariance, got NoneType"):
+    with pytest.raises(TypeError, match="must be a Covariance or .*, got NoneType"):
         FixedNoiseBlock("floor", None)


````

<!-- 4c: tests/test_typing.py -->
````diff
diff --git a/tests/test_typing.py b/tests/test_typing.py
index db105e3..68e2da6 100644
--- a/tests/test_typing.py
+++ b/tests/test_typing.py
@@ -20,8 +20,8 @@ from dataclasses import dataclass
 import numpy as np
 from typing import Any, assert_type
 from enchilada import (
-    Block, L1Data, Covariance, BlockState, Wheel, WDMGrid, Grid,
-    FixedNoiseBlock, L2Data, transform,
+    AnyCovariance, Block, BlockTridiagonalCovariance, L1Data, Covariance,
+    BlockState, Wheel, WDMGrid, Grid, FixedNoiseBlock, L2Data, transform,
 )
 from enchilada.testing import EchoBlock, check_block

@@ -45,6 +45,12 @@ assert_type(transform(r, "wdm", num_frequency_divisions=2).wdm_grid, WDMGrid | N
 noise = Covariance.like(r, {"A": np.ones(8)})
 assert_type(noise.copy(), Covariance)
 assert_type(transform(noise, "wdm", num_frequency_divisions=2), Covariance)
+assert_type(noise.to_diagonal(), Covariance)
+tridiagonal = BlockTridiagonalCovariance.stationary(noise, num_frequency_divisions=2)
+assert_type(tridiagonal, BlockTridiagonalCovariance)
+assert_type(tridiagonal.to_diagonal(), Covariance)
+assert_type(transform(tridiagonal, "frequency"), AnyCovariance)
+tridiagonal.blocks   # only a Covariance has this: static error
 assert_type(transform(BlockState(), "time"), BlockState)
 recorded = Wheel(r, num_frequency_divisions=2, output_path="campaign.h5")
 live = recorded.l2
@@ -57,7 +63,9 @@ with L2Data.open("campaign.h5", observed_data=r) as reader:
     assert_type(reader.chain("noise", "x"), np.ndarray)
 recorded.close()
 wheel = Wheel(r, num_frequency_divisions=2)
+assert_type(wheel.covariance, AnyCovariance | None)
 wheel.add(FixedNoiseBlock("noise", noise))
+wheel.add(FixedNoiseBlock("tridiagonal", tridiagonal))
 wheel.add(EchoBlock("wdm"), data_domain="wdm", num_time_divisions=2)
 wheel.add(EchoBlock("plain"))
 check_block(EchoBlock("checked"), r, num_frequency_divisions=2)
@@ -72,7 +80,7 @@ class SampleOnly:

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -84,7 +92,7 @@ class RoleLess:

     def initial_sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None, *, rng: np.random.Generator,
+        covariance: AnyCovariance | None, *, rng: np.random.Generator,
     ) -> BlockState:
         return BlockState()

@@ -95,7 +103,7 @@ class RoleLess:

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -108,13 +116,13 @@ class NoRebuild:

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
@@ -128,7 +136,7 @@ class FrozenBlock:

     def initial_sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None, *, rng: np.random.Generator,
+        covariance: AnyCovariance | None, *, rng: np.random.Generator,
     ) -> BlockState:
         return BlockState()

@@ -139,7 +147,7 @@ class FrozenBlock:

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -155,7 +163,7 @@ class ExplicitBlock(Block):

     def initial_sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None, *, rng: np.random.Generator,
+        covariance: AnyCovariance | None, *, rng: np.random.Generator,
     ) -> BlockState:
         return BlockState()

@@ -166,7 +174,7 @@ class ExplicitBlock(Block):

     def sample(
         self, conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState, *, rng: np.random.Generator,
     ) -> BlockState:
         return current_block_state
@@ -191,10 +199,12 @@ def test_consumer_typos_are_static_errors(tmp_path):
     out = proc.stdout + proc.stderr
     assert 'has no attribute "Tobbs"' in out, out
     assert 'has no attribute "T_obs"' in out, out
-    # exactly the two typos plus the removed NoiseOverwrittenWarning import --
+    # a block-tridiagonal covariance's runtime hint does not hide a typo either
+    assert '"BlockTridiagonalCovariance" has no attribute "blocks"' in out, out
+    # exactly the three typos plus the removed NoiseOverwrittenWarning import --
     # the correct `r.Tobs` on the preceding line must not be flagged (an
     # over-broad ban would break legitimate access)
-    assert out.count("[attr-defined]") == 3, out
+    assert out.count("[attr-defined]") == 4, out
     # ... and a class without initial_sample is not a Block
     assert (
         'Incompatible types in assignment (expression has type "SampleOnly", '
@@ -212,7 +222,7 @@ def test_consumer_typos_are_static_errors(tmp_path):
     ) in out, out
     # ... and the removed warning class is not importable
     assert 'has no attribute "NoiseOverwrittenWarning"' in out, out
-    assert out.count("error:") == 6, out
+    assert out.count("error:") == 7, out


 @pytest.mark.skipif(
````

- [ ] **Step 2: See them fail**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_wheel_block_tridiagonal.py tests/test_fixed_noise.py tests/test_typing.py
```

Expected: most new tests fail with `TypeError: BlockState.covariance must be a Covariance or None`; `test_fixed_noise` fails on its `match`, `test_typing` on its count of errors.

- [ ] **Step 3: Accept either kind**

```bash
$PY $TMPDIR/take.py 4d
```

Types, error messages and docstrings, and `FixedNoiseBlock` keeping a block-tridiagonal covariance as it is:

<!-- 4d: src/enchilada/_sum_tree.py src/enchilada/block.py src/enchilada/block_state.py src/enchilada/data.py src/enchilada/fixed_noise.py src/enchilada/l2.py -->
````diff
diff --git a/src/enchilada/_sum_tree.py b/src/enchilada/_sum_tree.py
index d03c37a..00fb491 100644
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
@@ -135,10 +135,10 @@ class SignalSum:
 class NoiseSum:
     """A private aggregate of noise blocks' covariances by registration position.

-    Every leaf is a validated Covariance on one grid with one channel order;
-    Wheel guarantees that before storing one, so `Covariance.__add__` never
+    Every leaf is a validated covariance, of either kind, on one grid with one
+    channel order; Wheel guarantees that before storing one, so `+` never
     refuses a sum here for a grid or channel mismatch; only a non-finite total
-    can.
+    can. A sum with a block-tridiagonal term is block-tridiagonal.
     """

     _tree: _SumTree[Noise] = field(
diff --git a/src/enchilada/block.py b/src/enchilada/block.py
index eb6852e..97e68fc 100644
--- a/src/enchilada/block.py
+++ b/src/enchilada/block.py
@@ -5,7 +5,7 @@ from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable
 import numpy as np

 from enchilada.block_state import BlockState
-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.data import L1Data

 Role = Literal["signal", "noise"]
@@ -33,14 +33,17 @@ class Block(Protocol):

     `conditional_residual` is the observed data minus every OTHER block's current
     signal; this block's signal is still present. The block does not perform
-    cross-block subtraction or add-back. `covariance` is a `Covariance` on the
-    same grid as `conditional_residual`, or None: for a signal block the sum
-    over every noise block, for a noise block the sum over the other noise
-    blocks (its own last publication is on `current_block_state.covariance`).
-    Wheel keeps the campaign on a WDM home grid and brings these inputs to the
-    block's grid: the data by exact transforms, the covariance by
-    `transform(covariance, ...)`, which treats every covariance as diagonal in
-    its grid index.
+    cross-block subtraction or add-back. `covariance` is on the same grid as
+    `conditional_residual`, or None: for a signal block the sum over every
+    noise block, for a noise block the sum over the other noise blocks (its own
+    last publication is on `current_block_state.covariance`). It is a
+    `Covariance`, one channel matrix per grid point, unless the block is on a
+    WDM grid and some noise block publishes a `BlockTridiagonalCovariance`; a
+    block that wants the first kind whatever it receives calls
+    `covariance.to_diagonal()`. Wheel keeps the campaign on a WDM home grid and
+    brings these inputs to the block's grid: the data by exact transforms, the
+    covariance by `transform(covariance, ...)`, whose docstring says what each
+    kind loses on the way.

     Signal and noise blocks share this interface; `role` says which one a
     block is. A signal block publishes a template (None means zero
@@ -51,7 +54,8 @@ class Block(Protocol):
     joint model is two blocks.

     Each call, `initial_sample` included, receives independent snapshots of the
-    conditional residual, covariance, and current state. Use the supplied RNG;
+    conditional residual, covariance, and current state; a block-tridiagonal
+    covariance is shared instead, and read-only. Use the supplied RNG;
     Wheel commits its progress with the state. Treat the shared orbit as
     immutable.
     Wheel does not copy or roll back block-local state; blocks manage their own
@@ -83,7 +87,7 @@ class Block(Protocol):
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -93,7 +97,7 @@ class Block(Protocol):
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
diff --git a/src/enchilada/block_state.py b/src/enchilada/block_state.py
index bad6665..8f691fb 100644
--- a/src/enchilada/block_state.py
+++ b/src/enchilada/block_state.py
@@ -5,7 +5,7 @@ from typing import Any

 import numpy as np

-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance
 from enchilada.domains import WDMGrid, check_wdm_coefficients


@@ -32,13 +32,14 @@ class BlockState:
     `covariance` is this block's contribution to the noise sum: a noise block
     supplies its complete covariance on every call, on the grid of the data it
     received, and Wheel adds the noise blocks' covariances; a signal block
-    leaves it None. A noise block's state carries no signal arrays.
+    leaves it None. It is a `Covariance` or, on a WDM grid, a
+    `BlockTridiagonalCovariance`. A noise block's state carries no signal arrays.
     Data conventions and orbit stay with L1Data.
     Construction checks the container; Wheel checks the grid and finiteness.
     """

     template: dict[str, np.ndarray] | None = None
-    covariance: Covariance | None = None
+    covariance: AnyCovariance | None = None
     parameters: dict[str, Any] = field(default_factory=dict)

     def __post_init__(self) -> None:
@@ -60,12 +61,17 @@ class BlockState:
                         f"BlockState.template[{ch!r}] has "
                         f"dtype {arr.dtype}; a signal must be floating or complex"
                     )
-        if self.covariance is not None and not isinstance(self.covariance, Covariance):
-            raise TypeError("BlockState.covariance must be a Covariance or None")
+        if self.covariance is not None and not isinstance(
+            self.covariance, AnyCovariance
+        ):
+            raise TypeError(
+                "BlockState.covariance must be a Covariance, a "
+                "BlockTridiagonalCovariance or None"
+            )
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
index ec3a213..a07a2ff 100644
--- a/src/enchilada/fixed_noise.py
+++ b/src/enchilada/fixed_noise.py
@@ -6,6 +6,7 @@ from typing import Any
 import numpy as np

 from enchilada.block_state import BlockState
+from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
 from enchilada.covariance import Covariance
 from enchilada.data import L1Data

@@ -20,29 +21,38 @@ class FixedNoiseBlock:
     (``data_domain`` at ``add``), like any noise publication; Wheel translates
     it onto the home grid for the sum. ``initial_sample`` and ``sample``
     ignore their inputs and draw nothing. The constructor keeps an
-    independent, revalidated copy.
+    independent, revalidated copy of a `Covariance`; a
+    `BlockTridiagonalCovariance` is kept as it is, so Wheel checks, translates
+    and adds it once.
     """

     role = "noise"

-    def __init__(self, name: str, covariance: Covariance) -> None:
-        if not isinstance(covariance, Covariance):
+    def __init__(self, name: str, covariance: AnyCovariance) -> None:
+        if not isinstance(covariance, AnyCovariance):
             raise TypeError(
-                "FixedNoiseBlock covariance must be a Covariance, got "
+                "FixedNoiseBlock covariance must be a Covariance or a "
+                "BlockTridiagonalCovariance, got "
                 f"{type(covariance).__name__}"
             )
         self.name = name
-        # Unbound call: copy without trusting a subclass's overridden methods.
-        self._covariance = Covariance.copy(covariance)
+        self._covariance: AnyCovariance
+        if isinstance(covariance, BlockTridiagonalCovariance):
+            # Shared and read-only; Wheel recognises it when it comes back.
+            self._covariance = covariance
+        else:
+            # Unbound: copy without trusting a subclass's overridden methods.
+            self._covariance = Covariance.copy(covariance)

     def _publish(self) -> BlockState:
-        # deepcopy restores a validated Covariance read-only without revalidating.
+        # deepcopy restores a validated Covariance read-only without revalidating,
+        # and returns a block-tridiagonal one itself.
         return BlockState(covariance=deepcopy(self._covariance))

     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -58,7 +68,7 @@ class FixedNoiseBlock:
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
````

- [ ] **Step 4: The Wheel**

```bash
$PY $TMPDIR/take.py 4e
```

`_checked_publication` gathers what `_adopt` did to a covariance and adds the second kind. `_covariance_for` gathers what `_block_inputs` did and adds the cache, which `_adopt` empties when, and only when, it commits a new noise sum.

<!-- 4e: src/enchilada/wheel.py -->
````diff
diff --git a/src/enchilada/wheel.py b/src/enchilada/wheel.py
index 2d46861..5378298 100644
--- a/src/enchilada/wheel.py
+++ b/src/enchilada/wheel.py
@@ -15,6 +15,7 @@ from enchilada.block import ROLES as ROLES
 from enchilada.block import Block
 from enchilada.block import Role as Role
 from enchilada.block_state import BlockState, check_on_grid
+from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
 from enchilada.covariance import Covariance
 from enchilada.data import L1Data
 from enchilada.domains import Grid, resolve_wdm_grid
@@ -62,13 +63,20 @@ class Wheel:

     A block is served on the grid it asks for at `add`: its residual and
     current state by exact data transforms, the covariance it receives by
-    `transform(covariance, ...)`, which reads every covariance as a diagonal
-    spectral model (see `transform`). A template it returns is transformed
+    `transform(covariance, ...)`, whose docstring says what each kind of
+    covariance loses on the way. A template it returns is transformed
     onto the home grid and a covariance it returns is translated onto the home
     grid before entering the sums; the ledger keeps the covariance as
-    published. A block on the home grid pays no transform. The diagonal
-    approximation behind the covariance translation is the user's to assess;
-    Wheel does not restrict grid choices on its account.
+    published. A block on the home grid pays no transform. The approximation
+    behind the covariance translation is the user's to assess; Wheel does not
+    restrict grid choices on its account.
+
+    A noise block on a WDM grid may publish a `BlockTridiagonalCovariance`. The
+    noise sum is then block-tridiagonal: blocks on a WDM grid receive it as
+    one, blocks on a time or frequency grid as a `Covariance`. These objects
+    are shared, read-only, rather than copied, and Wheel works on them only when
+    something changes: a block that publishes the object the ledger already
+    holds costs nothing, and each translation is kept until the sum changes.

     Registration calls the block's `initial_sample` with the residual of the
     blocks registered so far on the block's grid, the covariance its role
@@ -180,6 +188,9 @@ class Wheel:
         self._roles: dict[str, Role] = {}
         self._signal_sum = SignalSum()
         self._noise_sum = NoiseSum()
+        # Block-tridiagonal covariances handed to blocks, by the noise block left
+        # out of the sum (None: no block) and the grid; emptied with each new sum.
+        self._handed_out: dict[tuple[int | None, Grid], AnyCovariance] = {}
         self._rng = np.random.default_rng(random_seed)
         self._recorder: _Recorder | None = None
         self._l2: L2Data | None = None
@@ -229,16 +240,17 @@ class Wheel:
         return self._on_grid(self._working_residual, self._arrival_data.grid)

     @property
-    def covariance(self) -> Covariance | None:
+    def covariance(self) -> AnyCovariance | None:
         """The sum over every noise block's covariance, on the home grid.

-        An independent copy; None until a noise block has published.
+        None until a noise block has published. A `Covariance` comes as an
+        independent copy; a `BlockTridiagonalCovariance` is shared and read-only.
         """
         total = self._noise_sum.total
         if total is None:
             return None
-        # Leaves were validated at adoption and sums were built by
-        # Covariance.__add__ through the constructor: restore unvalidated.
+        # Leaves were validated at adoption and sums checked as they were added:
+        # restore unvalidated.
         return deepcopy(total)

     @property
@@ -406,7 +418,7 @@ class Wheel:

     def _block_inputs(
         self, block_name: str, block_grid: Grid, *, role: Role, registered: bool
-    ) -> tuple[L1Data, Covariance | None]:
+    ) -> tuple[L1Data, AnyCovariance | None]:
         """Conditional residual on the block's grid, and the covariance its role gets.

         A registered block's residual leaves its own signal in; a block being
@@ -425,17 +437,33 @@ class Wheel:
             else self._working_residual
         )
         conditional_residual = self._on_grid(residual_on_home, block_grid)
-        if role == "noise" and registered:
-            total = self._noise_sum.excluding(self._block_indices[block_name])
-        else:
-            total = self._noise_sum.total
+        left_out = (
+            self._block_indices[block_name] if role == "noise" and registered else None
+        )
+        return conditional_residual, self._covariance_for(
+            block_name, block_grid, left_out
+        )
+
+    def _covariance_for(
+        self, block_name: str, block_grid: Grid, left_out: int | None
+    ) -> AnyCovariance | None:
+        """The noise sum on a block's grid, without the block at index `left_out`.
+
+        A block-tridiagonal sum and its translations are kept until the sum
+        changes: forming one again costs far more than holding it.
+        """
+        key = (left_out, block_grid)
+        if key in self._handed_out:
+            return deepcopy(self._handed_out[key])
+        total = (
+            self._noise_sum.total
+            if left_out is None
+            else self._noise_sum.excluding(left_out)
+        )
         if total is None:
-            covariance = None
-        elif block_grid == self._home_data.grid:
-            # Stored covariances were validated when published or summed:
-            # restore an independent read-only copy without revalidating.
-            covariance = deepcopy(total)
-        else:
+            return None
+        covariance: AnyCovariance = total
+        if block_grid != self._home_data.grid:
             try:
                 covariance = transform(
                     total,
@@ -447,7 +475,13 @@ class Wheel:
                     f"covariance for block {block_name!r} does not translate onto "
                     f"its grid {block_grid}: {error}"
                 ) from error
-        return conditional_residual, covariance
+        if isinstance(total, BlockTridiagonalCovariance):
+            self._handed_out[key] = covariance
+        elif covariance is not total:
+            return covariance  # fresh from transform: already independent
+        # Stored covariances were validated when published or summed: restore an
+        # independent read-only copy without revalidating.
+        return deepcopy(covariance)

     def run(
         self,
@@ -645,43 +679,21 @@ class Wheel:
                     f"{block_name}.{source_method_name} must return a covariance "
                     f"because {block_name!r} declares role 'noise'"
                 )
-            # Revalidate: callers can edit arrays inside a frozen dataclass.
-            # Unbound call: copy without trusting a subclass's overridden methods.
-            candidate_covariance = Covariance.copy(candidate_block_state.covariance)
-            if candidate_covariance.channel_names != tuple(home.channel_names):
-                raise ValueError(
-                    f"{block_name}.{source_method_name} covariance channel_names "
-                    f"{candidate_covariance.channel_names} do not match the data's "
-                    f"{tuple(home.channel_names)}"
-                )
-            if candidate_covariance.grid != block_grid:
-                raise ValueError(
-                    f"{block_name}.{source_method_name} covariance is on grid "
-                    f"{candidate_covariance.grid} but the block is registered on "
-                    f"grid {block_grid}; publish the covariance on the grid of the "
-                    "data the block received"
-                )
-            if block_grid == home.grid:
-                home_covariance = candidate_covariance
-            else:
-                try:
-                    home_covariance = transform(
-                        candidate_covariance,
-                        "wdm",
-                        num_frequency_divisions=self._frequency_divisions(home.grid),
-                    )
-                except ValueError as error:
-                    raise ValueError(
-                        f"{block_name}.{source_method_name} covariance does not "
-                        f"translate onto the home grid {home.grid}: {error}"
-                    ) from error
+            candidate_covariance, home_covariance = self._checked_publication(
+                block_name,
+                source_method_name,
+                candidate_block_state.covariance,
+                block_grid=block_grid,
+                registering=block_to_register is not None,
+            )
             # The ledger keeps the publication as made; the sum takes it on home.
             candidate_block_state = replace(
                 candidate_block_state, covariance=candidate_covariance
             )
-            candidate_noise_sum = self._noise_sum.with_covariance(
-                block_index, home_covariance
-            )
+            if home_covariance is not None:
+                candidate_noise_sum = self._noise_sum.with_covariance(
+                    block_index, home_covariance
+                )
         if signal is not None and block_grid != home.grid:
             signal = transform_channels(
                 signal,
@@ -731,6 +743,8 @@ class Wheel:
         self._ledger._states_by_block_name = candidate_block_states
         self._working_residual = candidate_residual
         self._signal_sum = candidate_signal_sum
+        if candidate_noise_sum is not self._noise_sum:
+            self._handed_out = {}
         self._noise_sum = candidate_noise_sum
         self._block_indices = candidate_block_indices
         self._block_domains = candidate_block_domains
@@ -746,6 +760,60 @@ class Wheel:
             registering=block_to_register is not None,
         )

+    def _checked_publication(
+        self,
+        block_name: str,
+        source_method_name: str,
+        published: AnyCovariance,
+        *,
+        block_grid: Grid,
+        registering: bool,
+    ) -> tuple[AnyCovariance, AnyCovariance | None]:
+        """A noise block's covariance as the ledger keeps it, and on the home grid.
+
+        The second is None when the block published the very object the ledger
+        already holds (only a block-tridiagonal covariance survives the copies
+        in between): the sum then stands as it is.
+        """
+        covariance: AnyCovariance
+        if isinstance(published, BlockTridiagonalCovariance):
+            if not registering:
+                held = self._ledger._states_by_block_name[block_name].covariance
+                if published is held:
+                    return published, None
+            # Revalidate in place: the arrays are shared, not copied.
+            BlockTridiagonalCovariance.__post_init__(published)
+            covariance = published
+        else:
+            # Revalidate: callers can edit arrays inside a frozen dataclass.
+            # Unbound call: copy without trusting a subclass's overridden methods.
+            covariance = Covariance.copy(published)
+        home = self._home_data
+        label = f"{block_name}.{source_method_name} covariance"
+        if covariance.channel_names != tuple(home.channel_names):
+            raise ValueError(
+                f"{label} channel_names {covariance.channel_names} do not match "
+                f"the data's {tuple(home.channel_names)}"
+            )
+        if covariance.grid != block_grid:
+            raise ValueError(
+                f"{label} is on grid {covariance.grid} but the block is registered "
+                f"on grid {block_grid}; publish the covariance on the grid of the "
+                "data the block received"
+            )
+        if block_grid == home.grid:
+            return covariance, covariance
+        try:
+            return covariance, transform(
+                covariance,
+                "wdm",
+                num_frequency_divisions=self._frequency_divisions(home.grid),
+            )
+        except ValueError as error:
+            raise ValueError(
+                f"{label} does not translate onto the home grid {home.grid}: {error}"
+            ) from error
+
     def _encode_for_file(
         self,
         block_name: str,
````

- [ ] **Step 5: `check_block`**

```bash
$PY $TMPDIR/take.py 4f
```

<!-- 4f: src/enchilada/testing.py -->
````diff
diff --git a/src/enchilada/testing.py b/src/enchilada/testing.py
index 16cc795..56e0500 100644
--- a/src/enchilada/testing.py
+++ b/src/enchilada/testing.py
@@ -9,7 +9,7 @@ import numpy as np

 from enchilada.block import Block
 from enchilada.block_state import BlockState, check_on_grid
-from enchilada.covariance import Covariance
+from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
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
@@ -90,7 +90,44 @@ def _close_enough(actual: np.ndarray, expected: np.ndarray) -> bool:
     return bool(np.allclose(actual, expected, rtol=1e-9, atol=1e-9 * scale))


-def _covariance_close(actual: np.ndarray, expected: np.ndarray) -> bool:
+def _covariance_close(actual: AnyCovariance, expected: AnyCovariance) -> bool:
+    """Agreement of two covariances on one grid, kind by kind; see the helpers."""
+    if isinstance(expected, BlockTridiagonalCovariance):
+        return isinstance(
+            actual, BlockTridiagonalCovariance
+        ) and _block_tridiagonal_close(actual, expected)
+    return not isinstance(actual, BlockTridiagonalCovariance) and _blocks_close(
+        actual.blocks, expected.blocks
+    )
+
+
+def _block_tridiagonal_close(
+    actual: BlockTridiagonalCovariance, expected: BlockTridiagonalCovariance
+) -> bool:
+    """Entry by entry, to 1e-9 of the cells' standard deviations plus the cutoff.
+
+    Two builds that differ by rounding may drop different entries at the
+    cutoff, so a difference of that size says nothing.
+    """
+    tolerance = 1e-9 + max(actual.cutoff, expected.cutoff)
+    sds = [np.sqrt(matrix.diagonal()) for matrix in expected.same_band]
+    rows = [*sds, *sds[:-1]]
+    columns = [*sds, *sds[1:]]
+    for one, other, row_sd, column_sd in zip(
+        (*actual.same_band, *actual.next_band),
+        (*expected.same_band, *expected.next_band),
+        rows,
+        columns,
+        strict=True,
+    ):
+        difference = (one - other).tocoo()
+        bound = tolerance * row_sd[difference.row] * column_sd[difference.col]
+        if np.any(np.abs(difference.data) > bound):
+            return False
+    return True
+
+
+def _blocks_close(actual: np.ndarray, expected: np.ndarray) -> bool:
     """Pointwise agreement to 1e-9 of the Cauchy-Schwarz bound sqrt(C_ii C_jj).

     One scale for the whole array would let a quiet channel or a quiet band
@@ -204,7 +241,7 @@ def _check_round_trip(
                 f"{prefix}: grid {noise_again.grid} differs from the published "
                 f"{noise.grid}"
             )
-        if not _covariance_close(noise_again.blocks, noise.blocks):
+        if not _covariance_close(noise_again, noise):
             raise ValueError(f"{prefix}: parameters must determine the covariance")


@@ -233,12 +270,13 @@ def check_block(
     orbit, this one keeps the data's), so a rebuild that reads channel values
     fails. It requires the result, its template moved onto the home grid as the
     Wheel moves a published one, to reproduce the ledger entry's template and
-    covariance to a relative 1e-9. After the run it rebuilds the step-0 entry
-    once more, so a rebuild that depends on the block's own sampling state fails
-    too. It raises ``TypeError`` for a result that is not a ``BlockState`` or a
-    template of the wrong kind, and otherwise ``ValueError`` naming the block,
-    the step and (for a template) the channel: the published parameters must
-    determine the published state.
+    covariance to a relative 1e-9 (plus the cutoff of a block-tridiagonal
+    covariance, where two builds may differ by rounding). After the run it
+    rebuilds the step-0 entry once more, so a rebuild that depends on the
+    block's own sampling state fails too. It raises ``TypeError`` for a result
+    that is not a ``BlockState`` or a template of the wrong kind, and otherwise
+    ``ValueError`` naming the block, the step and (for a template) the channel:
+    the published parameters must determine the published state.

     Args:
         block_under_test: Configured block whose exchange contract is checked.
````

- [ ] **Step 6: Run the new tests, then the full check**

```bash
$PY -m pytest -q -p no:cacheprovider tests/test_wheel_block_tridiagonal.py tests/test_fixed_noise.py tests/test_typing.py
```

Expected: all pass. Then the full check: 1114 passed, 5 skipped; ruff and mypy clean.

- [ ] **Step 7: Commit**

```bash
git branch --show-current   # block-tridiagonal
git add tests/test_wheel_block_tridiagonal.py tests/test_fixed_noise.py tests/test_typing.py src/enchilada/_sum_tree.py src/enchilada/block.py src/enchilada/block_state.py src/enchilada/data.py src/enchilada/fixed_noise.py src/enchilada/l2.py src/enchilada/testing.py src/enchilada/wheel.py
git commit -m "The Wheel sums, translates and hands out block-tridiagonal noise

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Documentation and examples

**Goal:** The README and changelog describe the second kind, its layout, cutoff and cost, and the repository's own blocks match the `Block` protocol again.

**Files:**
- Modify: `README.md`, `CHANGELOG.md`
- Modify: `examples/toy_fit.py`, `examples/gb_model.py`, `examples/noise_floor.py`, `examples/create_block.ipynb`, `forge/block.py`

**Acceptance Criteria:**
- [ ] The README says what a block receives on each grid, how one band's matrix is laid out, what the cutoff does, what it costs, and that the likelihood is the user's
- [ ] No README statement about translation or copying that now holds for `Covariance` alone is left unqualified
- [ ] Every block in `examples/` and `forge/` annotates its input `AnyCovariance | None` and calls `to_diagonal()` before reading variances; its numbers do not change
- [ ] The full check passes

**Verify:** `PYTHONPATH=$PWD/src MYPYPATH=$PWD/src MPLBACKEND=Agg MPLCONFIGDIR=$TMPDIR/mpl /Users/aaron/Documents/lisa/enchilada/.venv/bin/python -m pytest -q -p no:cacheprovider --cov=enchilada` → 1118 passed, 5 skipped; coverage above 95 %

**Steps:**

- [ ] **Step 1: The README and changelog**

```bash
$PY $TMPDIR/take.py 5a 5b
```

<!-- 5a: README.md -->
````diff
diff --git a/README.md b/README.md
index e9dd8fe..9cccc47 100644
--- a/README.md
+++ b/README.md
@@ -182,7 +182,9 @@ Implement the `Block` protocol:
   it. `check_block` and `L2Data` call it; the Wheel never does during sampling.

 `conditional_residual` is an `L1Data`; `covariance` is a `Covariance` on the same
-grid as `conditional_residual`, or `None`: a signal block receives the sum over
+grid as `conditional_residual` (on a WDM grid, a
+[`BlockTridiagonalCovariance`](#block-tridiagonal-noise) if some noise block
+publishes one), or `None`: a signal block receives the sum over
 every noise block, a noise block the sum over the *other* noise blocks (its own
 last publication is on `current_block_state.covariance`); and
 `current_block_state` is that block's previous accepted `BlockState`.
@@ -219,7 +221,7 @@ A `BlockState` publishes exactly three fields:
 | Field | Contents |
 | --- | --- |
 | `template` | Optional dictionary of channel arrays containing the **sum** of this block's modeled signals. `None` means zero signal; a noise block leaves it `None`. |
-| `covariance` | A noise block's complete covariance, which Wheel adds into the campaign covariance; a signal block leaves it `None`. |
+| `covariance` | A noise block's complete covariance, which Wheel adds into the campaign covariance: a `Covariance` or, on a WDM grid, a `BlockTridiagonalCovariance`. A signal block leaves it `None`. |
 | `parameters` | Physical model values, such as amplitudes, source counts, or noise levels; defaults to an empty dictionary. |

 Each return replaces the block's previous published snapshot. A missing template
@@ -403,7 +405,8 @@ Wheel uses descriptive arguments at each entry point:
 | Check a block | `check_block(block_under_test, observed_data, num_cycles=2, *, noise_blocks=(), random_seed=0, num_frequency_divisions=None, num_time_divisions=None)` |
 | A known noise model | `FixedNoiseBlock(name, covariance)`, a block with `role = "noise"` |
 | Add two covariances | `noise_a + noise_b` (same grid and channel order) |
-| Translate a covariance | `transform(noise, target_domain, *, num_frequency_divisions=None, num_time_divisions=None)` (the diagonal spectral-model rule below) |
+| Translate a covariance | `transform(noise, target_domain, *, num_frequency_divisions=None, num_time_divisions=None)` (the diagonal spectral-model rule below; the exact map for [block-tridiagonal noise](#block-tridiagonal-noise)) |
+| Build block-tridiagonal noise | `BlockTridiagonalCovariance.stationary(spectrum, *, num_frequency_divisions=None, num_time_divisions=None, cutoff=1e-8)`, or `from_bands(bands, *, channel_names, grid, cutoff=1e-8)` |
 | Close the campaign file | `close()`; `with Wheel(...) as wheel:` closes on exit |
 | Open the campaign file | `wheel.l2` live; `L2Data.open(path, *, observed_data=None)` afterwards |
 | Read recorded values | `parameters(name, step=-1)`, `chain(name, key)`, `entries(name, key)` |
@@ -632,8 +635,9 @@ containing a template, supply its source grid:
 Physical parameters are copied without reinterpretation; block-local sampler
 state does not pass through translation.

-A covariance translates between representations through a diagonal spectral
-model. `transform(noise, "wdm", num_frequency_divisions=8)` reads every stored
+A `Covariance` translates between representations through a diagonal spectral
+model ([block-tridiagonal noise](#block-tridiagonal-noise) translates by an exact
+map instead). `transform(noise, "wdm", num_frequency_divisions=8)` reads every stored
 variance as a piecewise-constant one-sided spectral model S(f, t) and writes
 the target grid's variances as weighted means of it (`noise.copy()` makes an
 independent copy; a block state's covariance passes through `transform`
@@ -697,6 +701,79 @@ wheel.add(wdm_block, data_domain="wdm")  # served on the home grid itself
 The [translation notebook](examples/domain_translation.ipynb) walks through the
 same API with plots, round-trip checks, and blocks using different domains.

+## Block-tridiagonal noise
+
+A `Covariance` treats the cells of a WDM grid as independent of one another. A
+noise block registered on a WDM grid may publish a `BlockTridiagonalCovariance`
+instead, which also holds the covariance of any two cells in the same frequency
+band or in neighbouring ones, at any two times and for every pair of channels.
+Stationary noise has exactly this form on every WDM grid, complex cross terms
+included; slowly varying noise has it closely.
+
+```python
+from enchilada import BlockTridiagonalCovariance, FixedNoiseBlock
+
+# spectrum: a Covariance on a frequency grid, cross terms included
+instrument = BlockTridiagonalCovariance.stationary(
+    spectrum, num_frequency_divisions=32
+)
+wheel.add(FixedNoiseBlock("instrument", instrument), data_domain="wdm")
+```
+
+For noise that is not stationary, `BlockTridiagonalCovariance.from_bands` takes
+dense blocks from a generator, one band at a time. enchilada checks, adds,
+translates and hands over these covariances. **The likelihood that uses one is
+yours to write.**
+
+**Layout.** Bands run from 0 (DC) to `Nf` (Nyquist). List band `m`'s
+coefficients channel by channel:
+
+```python
+cells = residual.wdm_grid.band_index(m)
+w_m = np.concatenate([residual.channel_data[ch][cells] for ch in noise.channel_names])
+```
+
+Then `noise.same_band[m]` is the covariance of `w_m` with itself,
+`noise.next_band[m]` that of `w_m` with `w_{m+1}`, and `noise.next_band[m].T`
+that of `w_{m+1}` with `w_m`. Bands further apart are independent. Each one is a
+`scipy.sparse.csr_array` with read-only arrays, which scipy's products and
+solvers accept.
+
+**Cutoff.** For LISA noise most of these entries are negligible but few
+are exactly zero, so entries with a correlation at or below `cutoff` (1e-8 unless
+you set it) are dropped. Too large a cutoff makes the matrix lose positive
+definiteness, which enchilada does not check because it costs a factorisation.
+On equal-arm TDI 2.0 noise in X, Y and Z, whose T combination is a small
+difference of large numbers, 1e-4 does that, 1e-6 can put a channel
+combination's variance off by half, and 1e-8 kept it within 0.3 %.
+
+**What a block receives** when a noise block publishes one of these:
+
+| Block's grid | Receives |
+| --- | --- |
+| home grid | the sum itself, a `BlockTridiagonalCovariance` shared read-only |
+| another WDM grid | a `BlockTridiagonalCovariance`, by the exact map between the grids |
+| frequency | a `Covariance`: the exact channel matrix of each bin, complex cross terms included |
+| time | a `Covariance`: the exact channel matrix of each sample |
+
+On time and frequency grids the covariances between samples or bins are left
+out. A block on a WDM grid that wants one channel matrix per cell writes
+`covariance = covariance.to_diagonal()`, which works on either kind. Adding the
+two kinds gives a `BlockTridiagonalCovariance`.
+
+**Cost**, for 3 channels of 2^20 samples at the default cutoff:
+
+| Grid | Dense | X, Y, Z | A, E, T |
+| --- | --- | --- | --- |
+| 4096 rows x 256 columns | 39 GB | 9.3 GB, built in 16 s | 3.6 GB, 7 s |
+| 512 rows x 2048 columns | 309 GB | 13 GB, 24 s | 5.1 GB, 9 s |
+
+Translating is slower, because it makes one band at a time dense. From the first
+grid, X, Y, Z takes 72 s to another WDM grid, 72 s to frequency and 4.4 minutes
+to time. Wheel keeps each translation until the noise changes, and a noise block that
+publishes the same object again (a `FixedNoiseBlock` does) costs nothing. A
+noise block on the home grid needs no translation.
+
 ## Conventions and consistency checking

 Cross-group runs fail through silently mismatched conventions, so enchilada
@@ -944,11 +1021,12 @@ oversights:
   num_time_divisions` with both counts even: an odd record, or a length not
   divisible by four, cannot carry a campaign; trim or pad before constructing
   one.
-- **Covariance translation is diagonal.** A covariance translated between grids
+- **Translating a `Covariance` is diagonal.** One translated between grids
   is read as diagonal on both; the smoothings listed under
   [Time, frequency, and WDM translation](#time-frequency-and-wdm-translation)
   are the price, and Wheel does not check how good that reading is for your
-  noise.
+  noise. [Block-tridiagonal noise](#block-tridiagonal-noise) has no such limit
+  between WDM grids.
 - **The home grid's band width limits coloured noise off it.** A block on the
   frequency grid receives the noise sum averaged over home-grid bands of width
   fs / (2 · num_frequency_divisions), so the row count sets how coarsely a
@@ -956,7 +1034,8 @@ oversights:
   frequency-grid block 59 times too large at 1 mHz with 64 rows at 0.4 Hz
   (1.5 times with 128; see the [forge README](forge/README.md)). Choose the
   rows for the narrowest spectral feature such a block must see; white noise
-  is exact at any row count.
+  is exact at any row count, and so is block-tridiagonal noise that is
+  stationary, up to its cutoff.
 - **No restart.** The campaign file records every block's parameters per step,
   not the blocks' sampler states or the Wheel RNG, so a campaign cannot resume
   from it and `Wheel(output_path=...)` refuses an existing file. Restarting
@@ -979,7 +1058,9 @@ noise publication is revalidated on every call, an unchanged `FixedNoiseBlock`
 one included, and re-adds the O(log B) partial sums on its path through the
 noise-sum tree, each through the validating constructor (at most one batched
 Cholesky per tree level); a noise block's input, the sum over the other noise
-blocks, is assembled the same way.
+blocks, is assembled the same way. All of that is for `Covariance`s; a
+[block-tridiagonal covariance](#block-tridiagonal-noise) is shared rather than
+copied, and worked on only when it changes.

 The home grid puts the remaining cost on the blocks off it. A block on the
 home grid (`data_domain="wdm"` without counts) pays no transform and no
````

<!-- 5b: CHANGELOG.md -->
````diff
diff --git a/CHANGELOG.md b/CHANGELOG.md
index 144150c..d678a60 100644
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -105,6 +105,22 @@ All notable changes to enchilada are documented here. The format follows
   on the home grid as in the ledger, the noise sum on the home grid as
   `wheel.covariance`, and the residual formed on the home grid and returned on
   the observation grid as `wheel.working_residual`.
+- `BlockTridiagonalCovariance`: noise covariance on a WDM grid between any two
+  cells in the same or neighbouring frequency bands, for every pair of
+  channels, stored as `scipy.sparse` matrices. `stationary(spectrum, ...)`
+  builds the exact one of stationary noise, complex cross terms included;
+  `from_bands` takes dense blocks one band at a time; both drop entries whose
+  correlation is at or below `cutoff` (default 1e-8). A noise block on a WDM
+  grid may publish one, it adds to a `Covariance` in either order, and
+  `transform` takes it to another WDM grid by the exact linear map, or to a
+  `Covariance` with the exact channel matrix of every bin or sample. Wheel
+  shares it read-only, keeps each translation until the noise changes and
+  skips a publication it already holds. enchilada computes no likelihood with
+  it and does not check that it is positive definite.
+- `Covariance.to_diagonal()` (itself) and
+  `BlockTridiagonalCovariance.to_diagonal()`: one channel matrix per cell,
+  whichever kind a block received. `WDMGrid.band_index(band)`: one band's cells
+  in a coefficient array. `AnyCovariance`: the two kinds, for annotations.
 - The examples (`toy_fit.py` via `run_toy_fit(output_path=...)`,
   `noise_floor.py`, the Block authoring tutorial, `forge/wheel.ipynb`) record
   their campaigns and read chains back from the file;
@@ -118,6 +134,10 @@ All notable changes to enchilada are documented here. The format follows
   ('signal' or 'noise'), initial_sample(conditional_residual, covariance, *,
   rng), sample(conditional_residual, covariance, current_block_state, *, rng)
   and state_from_parameters(parameters, reference_data).`
+- **Breaking for static checkers:** `Block.initial_sample` and `Block.sample`
+  take `covariance: AnyCovariance | None`. A block annotated `Covariance | None`
+  still runs, but no longer matches the `Block` protocol; a block on a WDM grid
+  that needs the diagonal kind calls `covariance.to_diagonal()` first.
 - **Breaking:** h5py is a core dependency (the Wheel writes HDF5), so Mojito
   loading and `NumericOrbit.from_hdf5` need no extra.
 - **Breaking:** the core depends on `numpy>=2.1`, `scipy>=1.14.1` and
````

- [ ] **Step 2: The examples and the forge**

```bash
$PY $TMPDIR/take.py 5c
```

`create_block.ipynb` is edited as text, three lines; never run a formatter on a notebook.

<!-- 5c: examples/create_block.ipynb examples/gb_model.py examples/noise_floor.py examples/toy_fit.py forge/block.py -->
````diff
diff --git a/examples/create_block.ipynb b/examples/create_block.ipynb
index a582b05..fd4d90c 100644
--- a/examples/create_block.ipynb
+++ b/examples/create_block.ipynb
@@ -66,6 +66,7 @@
     "import numpy as np\n",
     "\n",
     "from enchilada import (\n",
+    "    AnyCovariance,\n",
     "    Block,\n",
     "    BlockState,\n",
     "    Covariance,\n",
@@ -365,7 +366,7 @@
     "    def initial_sample(\n",
     "        self,\n",
     "        conditional_residual: L1Data,\n",
-    "        covariance: Covariance | None,\n",
+    "        covariance: AnyCovariance | None,\n",
     "        *,\n",
     "        rng: np.random.Generator,\n",
     "    ) -> BlockState:\n",
@@ -379,7 +380,7 @@
     "    def sample(\n",
     "        self,\n",
     "        conditional_residual: L1Data,\n",
-    "        covariance: Covariance | None,\n",
+    "        covariance: AnyCovariance | None,\n",
     "        current_block_state: BlockState,\n",
     "        *,\n",
     "        rng: np.random.Generator,\n",
@@ -390,7 +391,7 @@
     "                \"This sampler needs a noise covariance; register a noise block first\"\n",
     "            )\n",
     "        covariance.check_compatible(conditional_residual)\n",
-    "        variance = covariance.A\n",
+    "        variance = covariance.to_diagonal().A\n",
     "        precision_basis = basis / variance\n",
     "        precision_data = conditional_residual.channel_data[\"A\"] / variance\n",
     "        posterior_precision = 1 / self.prior_std**2 + float(basis @ precision_basis)\n",
diff --git a/examples/gb_model.py b/examples/gb_model.py
index 1532491..b6f7110 100644
--- a/examples/gb_model.py
+++ b/examples/gb_model.py
@@ -12,7 +12,7 @@ from dataclasses import dataclass, field

 import numpy as np

-from enchilada import BlockState, Covariance, L1Data
+from enchilada import AnyCovariance, BlockState, L1Data


 # ---------------------------------------------------------------- noise model
@@ -186,7 +186,7 @@ class GBBlock:
     def _context(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
     ):
         if conditional_residual.data_domain != "frequency":
             raise ValueError(f"{self.name}: GBBlock requires frequency-domain data")
@@ -206,6 +206,7 @@ class GBBlock:
                 f"{self.name}: this narrowband likelihood requires a "
                 "frequency-domain covariance on the data grid"
             ) from exc
+        covariance = covariance.to_diagonal()
         channels = conditional_residual.channel_names
         if any(
             np.any(covariance.pair(first, second))
@@ -265,7 +266,7 @@ class GBBlock:
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -294,7 +295,7 @@ class GBBlock:
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
diff --git a/examples/noise_floor.py b/examples/noise_floor.py
index 9403c29..a896de3 100644
--- a/examples/noise_floor.py
+++ b/examples/noise_floor.py
@@ -30,7 +30,15 @@ from typing import Any

 import numpy as np

-from enchilada import BlockState, Covariance, FixedNoiseBlock, L1Data, Wheel, transform
+from enchilada import (
+    AnyCovariance,
+    BlockState,
+    Covariance,
+    FixedNoiseBlock,
+    L1Data,
+    Wheel,
+    transform,
+)

 TRUTH = {"floor": 0.25, "excess": 0.75}

@@ -112,12 +120,13 @@ class ExcessNoiseBlock:
         return value

     @staticmethod
-    def _require_floor(covariance: Covariance | None) -> Covariance:
+    def _require_floor(covariance: AnyCovariance | None) -> Covariance:
         if covariance is None:
             raise ValueError(
                 "ExcessNoiseBlock adds to another noise block's covariance; "
                 "register the floor (for instance a FixedNoiseBlock) first"
             )
+        covariance = covariance.to_diagonal()
         channels = covariance.channel_names
         if any(
             np.any(covariance.pair(first, second) != 0)
@@ -131,7 +140,7 @@ class ExcessNoiseBlock:
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -145,7 +154,7 @@ class ExcessNoiseBlock:
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
diff --git a/examples/toy_fit.py b/examples/toy_fit.py
index 9e0bf9d..d2de25f 100644
--- a/examples/toy_fit.py
+++ b/examples/toy_fit.py
@@ -25,7 +25,7 @@ from typing import Any

 import numpy as np

-from enchilada import BlockState, Covariance, L1Data, Wheel
+from enchilada import AnyCovariance, BlockState, Covariance, L1Data, Wheel


 class SineBlock:
@@ -66,7 +66,7 @@ class SineBlock:
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -78,7 +78,7 @@ class SineBlock:
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
@@ -91,6 +91,7 @@ class SineBlock:
             raise ValueError(
                 "SineBlock requires time-domain white noise on the data grid"
             ) from exc
+        covariance = covariance.to_diagonal()
         channels = conditional_residual.channel_names
         if any(
             np.any(covariance.pair(first, second))
@@ -129,7 +130,7 @@ class WhiteNoiseBlock:
             )
         self.name, self.shape, self.scale = name, shape, scale

-    def _require_alone(self, covariance: Covariance | None) -> None:
+    def _require_alone(self, covariance: AnyCovariance | None) -> None:
         if covariance is not None:
             raise ValueError(
                 "WhiteNoiseBlock models the whole noise; "
@@ -157,7 +158,7 @@ class WhiteNoiseBlock:
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -171,7 +172,7 @@ class WhiteNoiseBlock:
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
diff --git a/forge/block.py b/forge/block.py
index ee0ca93..a8d1a57 100644
--- a/forge/block.py
+++ b/forge/block.py
@@ -19,7 +19,7 @@ from typing import Any

 import numpy as np

-from enchilada import BlockState, Covariance, L1Data
+from enchilada import AnyCovariance, BlockState, Covariance, L1Data


 def rfft_weights(num_time_samples: int) -> np.ndarray:
@@ -118,7 +118,7 @@ class ForgeBlock:
             )

     def _check_covariance(
-        self, conditional_residual: L1Data, covariance: Covariance | None
+        self, conditional_residual: L1Data, covariance: AnyCovariance | None
     ) -> Covariance:
         # EDIT: what your likelihood needs from the noise model.
         if covariance is None:
@@ -127,6 +127,7 @@ class ForgeBlock:
                 "noise block (a FixedNoiseBlock for a known PSD) before this block"
             )
         covariance.check_compatible(conditional_residual)
+        covariance = covariance.to_diagonal()
         channels = conditional_residual.channel_names
         if any(
             np.any(covariance.pair(first, second))
@@ -172,7 +173,7 @@ class ForgeBlock:
     def initial_sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         *,
         rng: np.random.Generator,
     ) -> BlockState:
@@ -187,7 +188,7 @@ class ForgeBlock:
     def sample(
         self,
         conditional_residual: L1Data,
-        covariance: Covariance | None,
+        covariance: AnyCovariance | None,
         current_block_state: BlockState,
         *,
         rng: np.random.Generator,
````

- [ ] **Step 3: The full check**

Expected: 1118 passed, 5 skipped; coverage above 95 %; ruff and mypy clean.

- [ ] **Step 4: Commit**

```bash
git branch --show-current   # block-tridiagonal
git add README.md CHANGELOG.md examples/create_block.ipynb examples/gb_model.py examples/noise_floor.py examples/toy_fit.py forge/block.py
git commit -m "Document block-tridiagonal noise; the examples accept either kind

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
