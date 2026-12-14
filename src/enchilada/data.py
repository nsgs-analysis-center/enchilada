import numbers
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Never, cast

import numpy as np
import pandas as pd
import pyarrow as pa

from enchilada._l2_format import (
    _METADATA,
    _grid_from_json,
    _read_json,
    _read_stream,
    _values,
)
from enchilada.block_state import (
    BlockState,
    Role,
    _check_covariance,
    _check_role,
    check_on_grid,
    check_rfft_endpoints,
)
from enchilada.block_tridiagonal import AnyCovariance
from enchilada.domains import DOMAINS, Grid, WDMGrid, check_wdm_coefficients
from enchilada.orbits import Orbit

if TYPE_CHECKING:  # block.py imports this module
    from enchilada.block import Block


@dataclass(frozen=True, eq=False, init=False)
class L1Data:
    """Observations or residuals with their sampling grid and physical conventions.

    Construction validates channel names, array shapes and dtypes, conventions,
    and any orbit's declared time bounds. Wheel supplies each block with a
    conditional residual and accepts a `BlockState` in return.
    Only `channel_data` may be positional; all settings are keyword-only.

    Fields:
        channel_data: Channel name -> real or complex floating-point array, with
            keys matching `channel_names`. Time arrays contain `num_time_samples`
            real values.
            Frequency arrays contain `num_time_samples // 2 + 1` complex values
            with normalization ``dt * rfft(x)``; DC and even-length Nyquist are
            real. WDM arrays contain real coefficients shaped
            ``(num_frequency_divisions, num_time_divisions)`` in domania's
            folded layout: slot ``(i, j)`` with ``i >= 1`` is band ``i`` at time
            ``j``; row 0 holds band 0 (DC) at time ``j`` in its even slots and
            the Nyquist band at time ``j - 1`` in its odd slots. Both axes are
            even, so a transposed coefficient array is accepted as a grid with
            swapped divisions; a template checked against a known grid
            (`check_on_grid`) still fails on shape when the two division counts
            differ; a square grid cannot detect a transposition.
        sample_rate_hz: Samples per second, in Hz.
        num_time_samples: Underlying time sample count per channel in every
            domain. When omitted, derived from time or WDM array shapes.
            Required for frequency input because an rfft length is ambiguous
            between even and odd time sample counts.
        channel_names: Ordered TDI channel names, e.g. ("A", "E", "T"). Omitted
            or None uses `channel_data` key order. An explicit order overrides
            dictionary order and is the channel order a `Covariance` uses.
        tdi_generation: TDI generation string, e.g. "1.5" or "2.0".
        physical_observable: Data meaning, typically "fractional_frequency"
            (dnu/nu), "phase" (radians), or "strain". Custom strings are allowed.
        data_domain: "time" (default), "frequency", or "wdm". Returned block
            signals must match their input residual's representation and grid.
        wdm_grid: Read-only metadata derived from WDM array shapes; None in
            other domains. Managed automatically, not a constructor argument.
            Sample rate and epoch still refer to the time series.
        start_time_gps: Seconds at sample index zero on the data's clock (GPS by
            convention; a loader may document another, e.g. TCB for Mojito
            files); defaults to 0.0.
            Defines sample times ``start_time_gps + n*dt``. Alias: `t0`.
        orbit_ephemeris: Optional `Orbit`, shared by reference with blocks and
            treated as immutable. Declared `time_range_gps` must cover all sample
            times. Blocks requiring an orbit must supply one or reject its absence.

    Fields are frozen, but the supplied arrays and dictionary are retained without
    copying. Wheel makes its own snapshots. Covariance is supplied separately as
    a `Covariance` or None. See :meth:`aliases` for
    scientific shorthand. Equality compares identity; compare arrays explicitly
    for numerical equality.
    """

    channel_data: dict[str, np.ndarray]
    sample_rate_hz: float
    channel_names: tuple[str, ...]
    tdi_generation: str
    physical_observable: str
    num_time_samples: int = 0
    start_time_gps: float = 0.0
    data_domain: str = "time"
    orbit_ephemeris: Orbit | None = None
    wdm_grid: WDMGrid | None = field(default=None, init=False)

    DOMAINS: ClassVar[tuple[str, ...]] = DOMAINS
    """Valid values for `data_domain`; the same tuple as `enchilada.domains.DOMAINS`."""

    RECOMMENDED_OBSERVABLES: ClassVar[tuple[str, ...]] = (
        "fractional_frequency",
        "phase",
        "strain",
    )
    """Common `physical_observable` values; campaign-specific strings are allowed."""

    def __init__(
        self,
        channel_data: dict[str, np.ndarray],
        *,
        sample_rate_hz: float,
        tdi_generation: str,
        physical_observable: str,
        channel_names: tuple[str, ...] | None = None,
        num_time_samples: int = 0,
        start_time_gps: float = 0.0,
        data_domain: str = "time",
        orbit_ephemeris: Orbit | None = None,
    ) -> None:
        # Accept optional names at construction while exposing a resolved tuple.
        object.__setattr__(self, "channel_data", channel_data)
        object.__setattr__(self, "sample_rate_hz", sample_rate_hz)
        object.__setattr__(self, "channel_names", channel_names)
        object.__setattr__(self, "tdi_generation", tdi_generation)
        object.__setattr__(self, "physical_observable", physical_observable)
        object.__setattr__(self, "num_time_samples", num_time_samples)
        object.__setattr__(self, "start_time_gps", start_time_gps)
        object.__setattr__(self, "data_domain", data_domain)
        object.__setattr__(self, "orbit_ephemeris", orbit_ephemeris)
        self.__post_init__()

    # ---- consistency validation ------------------------------------------

    def __post_init__(self) -> None:
        """Validate the data contract; runs on every construction/replace.

        Ordered by dependency: conventions first (so `data_domain` is known),
        then the channel arrays (so an array length can be read), then
        `num_time_samples` (derived from that length, or required), then the
        length and orbit checks that need it.
        """
        self._validate_conventions()
        self._validate_channel_data_structure()
        self._resolve_and_check_num_time_samples()
        self._validate_channel_data_lengths()
        self._validate_orbit_span()

    def _validate_conventions(self) -> None:
        """Scalar run settings: rates, epoch, and convention strings."""
        rate = self.sample_rate_hz
        if isinstance(rate, bool) or not isinstance(rate, numbers.Real):
            raise TypeError(f"sample_rate_hz must be a real number, got {rate!r}")
        if not np.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError(
                f"sample_rate_hz must be a positive finite number in Hz, "
                f"got {self.sample_rate_hz!r}"
            )
        if not np.isfinite(self.start_time_gps):
            raise ValueError(
                f"start_time_gps must be a finite number of seconds, "
                f"got {self.start_time_gps!r}"
            )
        if not isinstance(self.tdi_generation, str) or not self.tdi_generation:
            raise ValueError(
                f"tdi_generation must be a non-empty string, "
                f"got {self.tdi_generation!r}"
            )
        if (
            not isinstance(self.physical_observable, str)
            or not self.physical_observable
        ):
            raise ValueError(
                f"physical_observable must be a non-empty string saying what "
                f"the TDI samples physically are, got {self.physical_observable!r}; "
                f"recommended values: "
                f"{', '.join(self.RECOMMENDED_OBSERVABLES)}"
            )
        if self.data_domain not in self.DOMAINS:
            raise ValueError(
                f"data_domain must be one of {self.DOMAINS}, got {self.data_domain!r}"
            )

    def _validate_channel_data_structure(self) -> None:
        """Require channel arrays with the rank of the declared representation."""
        if not isinstance(self.channel_data, dict):
            raise TypeError(
                f"channel_data must be a dict of channel -> array, "
                f"got {type(self.channel_data).__name__}"
            )
        if self.channel_names is None:
            object.__setattr__(self, "channel_names", tuple(self.channel_data))
        if isinstance(self.channel_names, (list, tuple)) and not isinstance(
            self.channel_names, tuple
        ):
            # Store channel names as an immutable sequence for grid comparisons.
            object.__setattr__(self, "channel_names", tuple(self.channel_names))
        if not isinstance(self.channel_names, tuple):
            raise TypeError(
                f"channel_names must be a tuple of channel names, "
                f"got {type(self.channel_names).__name__}"
            )
        if not self.channel_names:
            raise ValueError("channel_names must be a non-empty tuple of channel names")
        if len(set(self.channel_names)) != len(self.channel_names):
            raise ValueError(f"channel_names contains duplicates: {self.channel_names}")
        if set(self.channel_data) != set(self.channel_names):
            missing = sorted(set(self.channel_names) - set(self.channel_data))
            extra = sorted(set(self.channel_data) - set(self.channel_names))
            raise ValueError(
                f"channel_data keys must match channel_names exactly; "
                f"missing {missing}, unexpected {extra}"
            )
        for ch in self.channel_names:
            arr = self.channel_data[ch]
            expected_ndim = 2 if self.data_domain == "wdm" else 1
            if not isinstance(arr, np.ndarray) or arr.ndim != expected_ndim:
                raise TypeError(
                    f"channel_data[{ch!r}] must be a {expected_ndim}-D numpy array, "
                    f"got {type(arr).__name__}"
                )

    def _resolve_and_check_num_time_samples(self) -> None:
        """Derive WDM metadata and fill in the time sample count where exact.

        Time domain: read it off the arrays.
        WDM domain: coefficient shape fixes the grid and its division product.
        Frequency domain: it cannot be recovered from the data (see the
        `num_time_samples` field docstring for why), so it must have been stated.
        Also validates an explicitly supplied value.
        """
        first = self.channel_data[self.channel_names[0]]
        grid = None
        if self.data_domain == "wdm":
            grid = WDMGrid(
                num_frequency_divisions=first.shape[0],
                num_time_divisions=first.shape[1],
            )
        object.__setattr__(self, "wdm_grid", grid)
        if self.num_time_samples == 0:  # sentinel: not supplied
            if self.data_domain == "time":
                object.__setattr__(self, "num_time_samples", int(first.shape[0]))
            elif self.data_domain == "wdm":
                assert self.wdm_grid is not None
                object.__setattr__(
                    self, "num_time_samples", self.wdm_grid.num_time_samples
                )
            else:
                n_bins = int(first.shape[0])
                raise ValueError(
                    f"num_time_samples must be given when data_domain='frequency': the "
                    f"{n_bins}-bin rfft grid does not determine it (it is "
                    f"consistent with num_time_samples={2 * (n_bins - 1)} and "
                    f"={2 * n_bins - 1}, which imply different Tobs and df). "
                    f"Pass the number of time-domain samples the spectrum came "
                    f"from."
                )
        if (
            not isinstance(self.num_time_samples, (int, np.integer))
            or isinstance(self.num_time_samples, bool)  # True would pass as 1
            or self.num_time_samples <= 0
        ):
            raise ValueError(
                f"num_time_samples must be a positive integer, "
                f"got {self.num_time_samples!r}"
            )
        if (
            self.wdm_grid is not None
            and self.num_time_samples != self.wdm_grid.num_time_samples
        ):
            raise ValueError(
                "num_time_samples must equal the WDM grid division product"
            )

    def _validate_channel_data_lengths(self) -> None:
        """Check each array's length and dtype against the data domain's grid."""
        if self.data_domain == "wdm":
            assert self.wdm_grid is not None
            check_wdm_coefficients(self.channel_data, self.wdm_grid, "channel_data")
            return
        expected = (
            self.num_time_samples
            if self.data_domain == "time"
            else self.num_time_samples // 2 + 1
        )
        for ch in self.channel_names:
            arr = self.channel_data[ch]
            if arr.shape[0] != expected:
                raise ValueError(
                    f"channel_data[{ch!r}] has length {arr.shape[0]}, "
                    f"expected {expected} for data_domain={self.data_domain!r} "
                    f"with num_time_samples={self.num_time_samples} "
                    f"(num_time_samples always counts time-domain samples; "
                    f"frequency-domain "
                    f"arrays live on the rfft grid of length num_time_samples // 2 + 1)"
                )
            if self.data_domain == "time" and np.iscomplexobj(arr):
                raise TypeError(
                    f"channel_data[{ch!r}] is complex but data_domain='time'; "
                    f"time-domain TDI is real (did you mean data_domain='frequency'?)"
                )
            if self.data_domain == "frequency" and not np.iscomplexobj(arr):
                raise TypeError(
                    f"channel_data[{ch!r}] is real but data_domain='frequency'; "
                    f"a one-sided spectrum is complex. Accepting a real array "
                    f"here would let "
                    f"a block return `spectrum.real` and be silently credited "
                    f"with the whole imaginary part as its model."
                )
            # dtype is part of the contract too: integer or object arrays would
            # otherwise be accepted here and then fail deep inside the Wheel's
            # ledger arithmetic with a raw numpy casting error.
            if not np.issubdtype(arr.dtype, np.inexact):
                raise TypeError(
                    f"channel_data[{ch!r}] has dtype {arr.dtype}; "
                    f"TDI must be floating or complex (an integer or object array "
                    f"cannot carry a residual "
                    f"-- convert with .astype(float) first)"
                )
        if self.data_domain == "frequency":
            check_rfft_endpoints(
                self.channel_data,
                num_time_samples=self.num_time_samples,
                context_label="channel_data",
            )

    def _validate_orbit_span(self) -> None:
        """Check that a tabulated orbit (one exposing time_range_gps) covers the data
        span."""
        if self.orbit_ephemeris is None:
            return
        time_range_gps = getattr(self.orbit_ephemeris, "time_range_gps", None)
        if time_range_gps is None:
            return
        orbit_start_time_gps, orbit_end_time_gps = (
            float(time_range_gps[0]),
            float(time_range_gps[1]),
        )
        # The samples sit at start_time_gps + n*dt for n in [0, N-1], so the last
        # one is at start_time_gps + (N-1)*dt, one sample before start_time_gps + Tobs.
        # Requiring that extra sample would reject an orbit tabulated on the
        # data's own sample grid.
        #
        # Multiply `sample_interval_s` exactly as every grid builder here does
        # (`start_time_gps + arange(n) * dt`, see NumericOrbit.from_hdf5) rather than
        # dividing by sample_rate_hz: the two differ by an ulp for rates whose dt
        # is not exactly representable, and this is an exact float comparison,
        # so the mismatch would spuriously reject a data-grid orbit.
        #
        # This is a coarse check for gross epoch mismatches, not a guarantee: a
        # block applying TDI light-travel delays evaluates retarded times
        # slightly outside [start_time_gps, last_sample_time_gps] and needs margin (and
        # NumericOrbit.positions raises if asked beyond its table).
        last_sample_time_gps = (
            self.start_time_gps + (self.num_time_samples - 1) * self.sample_interval_s
        )
        if (
            orbit_start_time_gps > self.start_time_gps
            or orbit_end_time_gps < last_sample_time_gps
        ):
            raise ValueError(
                f"orbit_ephemeris spans "
                f"[{orbit_start_time_gps}, {orbit_end_time_gps}] s "
                f"but the data samples span "
                f"[{self.start_time_gps}, {last_sample_time_gps}] s; "
                f"every block would "
                f"need spacecraft positions outside the tabulated ephemeris "
                f"(mismatched epoch conventions? GPS vs zero-based times?)"
            )

    # ---- descriptive (long) names ---------------------------------------

    @property
    def observation_duration_s(self) -> float:
        """Total observation duration in seconds. Alias: `Tobs`."""
        return self.num_time_samples / self.sample_rate_hz

    @property
    def sample_interval_s(self) -> float:
        """Seconds between consecutive samples. Alias: `dt`."""
        return 1.0 / self.sample_rate_hz

    @property
    def frequency_resolution_hz(self) -> float:
        """Width of a Fourier bin, in Hz. Alias: `df`."""
        return 1.0 / self.observation_duration_s

    @property
    def nyquist_frequency_hz(self) -> float:
        """Nyquist frequency, in Hz. Alias: `fny`."""
        return self.sample_rate_hz / 2.0

    @property
    def grid(self) -> Grid:
        """The channel array layout: domain, sample count, rate and WDM grid."""
        return Grid(
            self.data_domain, self.num_time_samples, self.sample_rate_hz, self.wdm_grid
        )

    # ---- conventional short-name aliases --------------------------------

    @property
    def Tobs(self) -> float:
        """LISA shorthand for `observation_duration_s` (seconds)."""
        return self.observation_duration_s

    @property
    def fs(self) -> float:
        """LISA shorthand for `sample_rate_hz` (Hz)."""
        return self.sample_rate_hz

    @property
    def dt(self) -> float:
        """LISA shorthand for `sample_interval_s` (seconds)."""
        return self.sample_interval_s

    @property
    def N(self) -> int:
        """LISA shorthand for `num_time_samples`."""
        return self.num_time_samples

    @property
    def df(self) -> float:
        """LISA shorthand for `frequency_resolution_hz` (Hz)."""
        return self.frequency_resolution_hz

    @property
    def fny(self) -> float:
        """LISA shorthand for `nyquist_frequency_hz` (Hz)."""
        return self.nyquist_frequency_hz

    @property
    def t0(self) -> float:
        """LISA shorthand for `start_time_gps` (seconds on the data's clock)."""
        return self.start_time_gps

    # ---- domain transforms (fixing the campaign's FFT convention) ------

    def to_frequency(self) -> "L1Data":
        """Return a frequency representation from time, frequency, or WDM data.

        Uses ``X = dt * rfft(x)`` and preserves `num_time_samples`. Delegates to
        :func:`enchilada.transform`, revalidating the source and copying channel
        arrays even when already in the frequency domain.
        """
        from enchilada.translation import transform

        return transform(self, "frequency")

    def to_time(self) -> "L1Data":
        """Return a time representation from time, frequency, or WDM data.

        Fourier input uses ``irfft(X / dt, n=num_time_samples)``, preserving even
        and odd lengths. Delegates to :func:`enchilada.transform`, revalidating
        the source and copying channel arrays even when already in the time domain.
        """
        from enchilada.translation import transform

        return transform(self, "time")

    # ---- block states ------------------------------------------------------

    def block_state(
        self,
        template: dict[str, np.ndarray] | None = None,
        *,
        covariance: AnyCovariance | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> BlockState:
        """Build a `BlockState` and validate its signal against this grid.

        The summed TDI signal must match this object's channels, shape, and
        real/complex representation. None means zero contribution, replacing
        any prior signal. Optional `covariance` is the block's own noise term: a
        block registered as noise publishes it (and no template) and Wheel adds
        it into the campaign's noise sum; its compatibility is checked by Wheel,
        not this helper.

        Physical parameters follow the `BlockState` contract.
        Supplied arrays and dictionaries are retained without copying; Wheel
        copies the state when adopting it (a `BlockTridiagonalCovariance` is kept,
        read-only).
        """
        state = BlockState(
            template=template,
            covariance=covariance,
            parameters={} if parameters is None else parameters,
        )
        if state.template is not None:
            check_on_grid(
                state.template,
                channel_names=self.channel_names,
                num_time_samples=self.num_time_samples,
                data_domain=self.data_domain,
                context_label="template",
                wdm_grid=self.wdm_grid,
            )
        return state

    def zero_block_state(
        self,
        *,
        parameters: dict[str, Any] | None = None,
    ) -> BlockState:
        """A `BlockState` with a zero signal on this grid, for a signal block.

        Use this when a signal block has nothing to subtract this call. It
        allocates fresh zero arrays matching each channel's shape and dtype. A
        source-free signal block can instead return `BlockState(parameters=...)`
        without allocating, and a noise block returns `BlockState(covariance=...)`
        with no template:

            return BlockState(parameters={"sources": []})
            return BlockState(covariance=covariance)
        """
        return self.block_state(
            {ch: np.zeros_like(arr) for ch, arr in self.channel_data.items()},
            parameters=parameters,
        )

    # ---- discoverability ------------------------------------------------

    ALIASES: ClassVar[dict[str, str]] = {
        "observation_duration_s": "Tobs",
        "sample_rate_hz": "fs",
        "sample_interval_s": "dt",
        "num_time_samples": "N",
        "frequency_resolution_hz": "df",
        "nyquist_frequency_hz": "fny",
        "start_time_gps": "t0",
    }
    """Long-name -> short-name table. Both spellings are valid attributes
    on every `L1Data` instance and return the same value."""

    @classmethod
    def aliases(cls) -> dict[str, str]:
        """Return a copy of the long-name -> short-name table.

        Useful for users learning the convention:

            >>> for long, short in L1Data.aliases().items():
            ...     print(f"{long:24s} = {short}")
        """
        return dict(cls.ALIASES)

    # ---- typo catcher ---------------------------------------------------

    _TYPOS: ClassVar[dict[str, str]] = {
        "T_obs": "Tobs",
        "t_obs": "Tobs",
        "Tobservation": "Tobs",
        "f_s": "fs",
        "F_s": "fs",
        "d_t": "dt",
        "D_t": "dt",
        "N_samples": "num_time_samples",
        "n_Samples": "num_time_samples",
        "Nsamples": "num_time_samples",
        "d_f": "df",
        "f_ny": "fny",
        "F_ny": "fny",
        "f_nyquist": "nyquist_frequency_hz",
        "nyquist": "nyquist_frequency_hz",
        "t_0": "t0",
        "T_0": "t0",
    }

    # Hidden from type checkers on purpose. This class ships py.typed, so its
    # annotations are load-bearing for consumers -- and *any* __getattr__ tells
    # a checker that every attribute name exists, which would statically
    # legitimise the very typos the runtime table below catches. Annotating it
    # `-> Never` does not help: `Never` is the bottom type, assignable to
    # everything, so `x: int = residual.Tobbs` type-checks clean. With the
    # method invisible at type-check time, mypy reports
    #   "L1Data" has no attribute "Tobbs"; maybe "Tobs"?
    # i.e. statically what the runtime does dynamically, while `hasattr` and
    # ordinary attribute access keep working at runtime.
    if not TYPE_CHECKING:  # pragma: no branch - always true at runtime

        def __getattr__(self, name: str) -> Never:
            # Only fires when normal attribute lookup fails, so this catches
            # common misspellings of the long/short names above.
            if name.startswith("_"):
                raise AttributeError(name)
            suggestion = self._TYPOS.get(name)
            if suggestion is not None:
                raise AttributeError(
                    f"{type(self).__name__} has no attribute {name!r}; "
                    f"did you mean {suggestion!r}? "
                    f"See {type(self).__name__}.aliases() for the full table."
                )
            # Not a known typo either -- still point at the alias table, so an
            # unfamiliar spelling leads somewhere instead of dead-ending.
            raise AttributeError(
                f"{type(self).__name__} has no attribute {name!r}; "
                f"see {type(self).__name__}.aliases() for the derived quantities "
                f"(and their LISA short names)."
            )


def _read_only(data: L1Data) -> L1Data:
    """`data` with read-only views of its channels, so a rebuild cannot edit it."""
    views = {}
    for name, values in data.channel_data.items():
        view = values.view()
        view.flags.writeable = False
        views[name] = view
    return replace(data, channel_data=views)


@dataclass(frozen=True)
class _Block:
    """A recorded block: its metadata entry and its rows up to `num_steps`."""

    entry: Mapping[str, Any]
    table: pa.Table

    @property
    def first_step(self) -> int:
        return int(self.entry["first_step"])

    @property
    def role(self) -> Role:
        role = self.entry["role"]
        if role not in ("signal", "noise"):
            raise ValueError(
                f"block {self.entry['name']!r} has an unknown role {role!r} in the "
                "campaign metadata"
            )
        return cast(Role, role)

    def layout(self, key: str) -> tuple[str, tuple[int, ...]]:
        for recorded, kind, shape in self.entry["parameters"]:
            if recorded == key:
                return kind, tuple(shape)
        raise ValueError(
            f"block {self.entry['name']!r} has no parameter {key!r}; recorded: "
            f"{[recorded for recorded, _, _ in self.entry['parameters']]}"
        )

    def column(self, key: str, start: int = 0, length: int | None = None) -> np.ndarray:
        kind, shape = self.layout(key)
        rows = self.table.slice(start, length)
        return _values(rows.column(key), kind, shape)


class L2Data:
    """A read-only view of a campaign folder: chains, parameters and rebuilt states.

    `wheel.l2` is this view while a campaign runs, showing what has been
    written; `L2Data.open(path)` reads a finished folder. Steps are global:
    step 0 holds the starts of the blocks added before the first `run`, step s
    the state after the s-th complete cycle; a block added later has
    `first_step(name) > 0`. Negative steps count from the latest, so -1 is the
    current state.

    The folder holds parameters, not templates. `states`, `covariance` and
    `residual` take the block instances and rebuild through their
    `state_from_parameters` on each block's grid, then combine the results on
    the home grid as the Wheel does, so they compare directly with
    `wheel.ledger`, `wheel.covariance` and `wheel.working_residual`.
    `residual` needs the observation: attach it with `observed_data` (it also
    carries the orbit blocks may need); `wheel.l2` has the Wheel's.
    """

    def __init__(
        self, path: str | os.PathLike[str], *, observed_data: L1Data | None = None
    ) -> None:
        self._folder = Path(path)
        self._cache: dict[str, tuple[tuple[int, int], Any]] = {}
        self._metadata()
        self._observed: L1Data | None = None
        self._observed_on_home: L1Data | None = None
        if observed_data is not None:
            self._attach(observed_data)

    @classmethod
    def open(
        cls, path: str | os.PathLike[str], *, observed_data: L1Data | None = None
    ) -> "L2Data":
        """Read a campaign folder, optionally attaching the observation."""
        return cls(path, observed_data=observed_data)

    def _attach(self, observed_data: L1Data) -> None:
        observation = self._metadata()["observation"]
        if tuple(observed_data.channel_names) != self.channel_names:
            raise ValueError(
                f"observed_data channel names {tuple(observed_data.channel_names)} "
                f"do not match the campaign's {self.channel_names}"
            )
        if observed_data.grid != self.observation_grid:
            raise ValueError(
                f"observed_data grid {observed_data.grid} does not match the "
                f"campaign's observation grid {self.observation_grid}"
            )
        for name in ("start_time_gps", "tdi_generation", "physical_observable"):
            found, expected = getattr(observed_data, name), observation[name]
            if found != expected:
                raise ValueError(
                    f"observed_data {name} {found!r} does not match the "
                    f"campaign's {expected!r}"
                )
        self._observed = observed_data

    # ---- files -----------------------------------------------------------------

    def _cached[T](self, relative: str, read: Callable[[Path], T]) -> T:
        """`read(path)`, reread only when the file has changed."""
        path = self._folder / relative
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        hit = self._cache.get(relative)
        if hit is None or hit[0] != key:
            hit = (key, read(path))
            self._cache[relative] = hit
        return cast(T, hit[1])

    def _metadata(self) -> dict[str, Any]:
        if not (self._folder / _METADATA).is_file():
            raise ValueError(f"{self._folder} is not an enchilada campaign folder")
        return self._cached(_METADATA, _read_json)

    def _recorded(self) -> list[_Block]:
        """Every block with at least one row, in registration order, unbounded."""
        found = []
        for index, entry in enumerate(self._metadata()["blocks"]):
            table = self._cached(f"blocks/{index}.arrows", _read_stream)
            if table is not None and table.num_rows:
                found.append(_Block(entry, table))
        return found

    def _blocks(self) -> dict[str, _Block]:
        """The recorded blocks, each cut to the steps every block has written.

        A block registered after that step is left out: an earlier block lost
        rows the later one has.
        """
        recorded = self._recorded()
        num_steps = self._num_steps(recorded)
        return {
            block.entry["name"]: replace(
                block, table=block.table.slice(0, num_steps - block.first_step + 1)
            )
            for block in recorded
            if block.first_step <= num_steps
        }

    @staticmethod
    def _num_steps(recorded: list[_Block]) -> int:
        if not recorded:
            return 0
        return min(block.first_step + block.table.num_rows - 1 for block in recorded)

    def _block(self, name: str) -> _Block:
        blocks = self._blocks()
        if name not in blocks:
            raise ValueError(f"unknown block {name!r}; recorded: {list(blocks)}")
        return blocks[name]

    # ---- metadata --------------------------------------------------------------

    @property
    def num_steps(self) -> int:
        """The last step every block has written; the output holds 0 to num_steps."""
        return self._num_steps(self._recorded())

    @property
    def block_names(self) -> tuple[str, ...]:
        """Recorded blocks in registration order."""
        return tuple(self._blocks())

    @property
    def observation_grid(self) -> Grid:
        """The grid of the observation the campaign ran on."""
        observation = self._metadata()["observation"]
        return _grid_from_json(observation["grid"], observation)

    @property
    def home_grid(self) -> Grid:
        """The Wheel's home grid; rebuilt templates and the noise sum are on it."""
        metadata = self._metadata()
        return _grid_from_json(metadata["home_grid"], metadata["observation"])

    @property
    def channel_names(self) -> tuple[str, ...]:
        """The observation's channel names, in order."""
        return tuple(self._metadata()["observation"]["channel_names"])

    def role(self, name: str) -> Role:
        """`"signal"` or `"noise"`."""
        return self._block(name).role

    def first_step(self, name: str) -> int:
        """The step at which the block was registered; its first row is that state."""
        return self._block(name).first_step

    def block_grid(self, name: str) -> Grid:
        """The grid the block was registered on and rebuilds on."""
        entry = self._block(name).entry
        return _grid_from_json(entry["grid"], self._metadata()["observation"])

    # ---- parameters ------------------------------------------------------------

    def _resolve_step(self, step: int) -> int:
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
            raise TypeError(f"step must be an integer, got {step!r}")
        num_steps = self.num_steps
        resolved = int(step) + (num_steps + 1 if step < 0 else 0)
        if not 0 <= resolved <= num_steps:
            raise IndexError(
                f"step {step} is out of range; the output holds steps 0 to "
                f"{num_steps} (or {-(num_steps + 1)} to -1)"
            )
        return resolved

    @staticmethod
    def _row(name: str, block: _Block, resolved_step: int) -> int:
        if resolved_step < block.first_step:
            raise ValueError(
                f"block {name!r} was registered at step {block.first_step}; it has "
                f"no state at step {resolved_step}"
            )
        return resolved_step - block.first_step

    def table(self, name: str) -> pd.DataFrame:
        """A block's parameters as a DataFrame indexed by step.

        One column per parameter; a cell of an array parameter holds the array.
        """
        block = self._block(name)
        steps = block.table.column("step").to_numpy()
        columns = {}
        for key, _, _ in block.entry["parameters"]:
            values = block.column(key)
            columns[key] = values if values.ndim == 1 else list(values)
        return pd.DataFrame(columns, index=pd.Index(steps, name="step"))

    def chain(self, name: str, key: str) -> np.ndarray:
        """One parameter's values as an array `(rows, *shape)`.

        Row i is step `first_step(name) + i`, so a late block's rows do not
        line up with an earlier block's.
        """
        return self._block(name).column(key)

    def parameters(self, name: str, step: int = -1) -> dict[str, Any]:
        """A block's parameters at `step`, a fresh dict in the recorded key order.

        Scalar keys are numpy scalars, the rest arrays of their recorded shape.
        """
        resolved = self._resolve_step(step)
        block = self._block(name)
        return self._parameters_at(block, self._row(name, block, resolved))

    @staticmethod
    def _parameters_at(block: _Block, row: int) -> dict[str, Any]:
        return {
            key: block.column(key, row, 1)[0] for key, _, _ in block.entry["parameters"]
        }

    # ---- rebuilding ------------------------------------------------------------

    def _home_observation(self, home_grid: Grid) -> L1Data:
        """The attached observation on the home grid, transformed once per reader.

        Callers check that an observation is attached.
        """
        from enchilada.translation import _data_on_grid  # translation imports data

        if self._observed_on_home is None:
            observed = cast(L1Data, self._observed)
            self._observed_on_home = _data_on_grid(observed, home_grid)
        return self._observed_on_home

    def _zero_reference(self, grid: Grid) -> L1Data:
        """A reference on `grid`: zero-valued channels, the campaign's metadata."""
        observation = self._metadata()["observation"]
        dtype = np.complex128 if grid.data_domain == "frequency" else np.float64
        return L1Data(
            {name: np.zeros(grid.channel_shape, dtype) for name in self.channel_names},
            sample_rate_hz=grid.sample_rate_hz,
            tdi_generation=observation["tdi_generation"],
            physical_observable=observation["physical_observable"],
            channel_names=self.channel_names,
            num_time_samples=grid.num_time_samples,
            start_time_gps=observation["start_time_gps"],
            data_domain=grid.data_domain,
        )

    def _named(self, blocks: Iterable["Block"], caller: str) -> dict[str, "Block"]:
        named: dict[str, Block] = {}
        for block in blocks:
            if isinstance(block, str):
                raise TypeError(
                    f"{caller} takes Block objects, not names: each block's "
                    "state_from_parameters rebuilds its state"
                )
            if block.name in named:
                raise ValueError(f"blocks have repeated names: {block.name!r}")
            named[block.name] = block
        recorded = self.block_names
        unknown = [name for name in named if name not in recorded]
        if unknown:
            raise ValueError(f"unknown blocks {unknown}; recorded: {list(recorded)}")
        return named

    def _rebuild(
        self, resolved: int, named: dict[str, "Block"]
    ) -> dict[str, BlockState]:
        """Rebuild each block's state at the resolved step, in the order given.

        Templates come back on the home grid; covariances on their block's grid.
        """
        from enchilada.translation import _data_on_grid, _state_on_grid

        home_grid = self.home_grid
        observation = self._metadata()["observation"]
        blocks = self._blocks()
        # Resolve every block before rebuilding any: a late block fails first.
        rows = {name: self._row(name, blocks[name], resolved) for name in named}
        references: dict[Grid, L1Data] = {}
        result: dict[str, BlockState] = {}
        for name, block in named.items():
            grid = _grid_from_json(blocks[name].entry["grid"], observation)
            if grid not in references:
                if self._observed is None:
                    references[grid] = self._zero_reference(grid)
                elif grid == home_grid:
                    references[grid] = self._home_observation(home_grid)
                else:
                    references[grid] = _data_on_grid(self._observed, grid)
            reference = _read_only(references[grid])
            parameters = self._parameters_at(blocks[name], rows[name])
            try:
                rebuilt = block.state_from_parameters(parameters, reference)
            except Exception as error:
                hint = (
                    "; attach observed_data if the block needs the orbit"
                    if self._observed is None
                    else ""
                )
                error.add_note(
                    f"while L2Data rebuilt {name!r} at step {resolved}{hint}"
                )
                raise
            label = f"{name}.state_from_parameters"
            if not isinstance(rebuilt, BlockState):
                raise TypeError(
                    f"{label} must return a BlockState, got {type(rebuilt).__name__}"
                )
            note = f" (rebuilding step {resolved})"
            _check_role(
                rebuilt,
                blocks[name].role,
                label=label,
                name=name,
                how="was recorded with",
                note=note,
            )
            if rebuilt.covariance is not None:
                _check_covariance(
                    rebuilt.covariance,
                    reference.channel_names,
                    grid,
                    label=label,
                    note=note,
                )
            if rebuilt.template is not None:
                check_on_grid(
                    rebuilt.template,
                    channel_names=reference.channel_names,
                    num_time_samples=reference.num_time_samples,
                    data_domain=reference.data_domain,
                    wdm_grid=reference.wdm_grid,
                    context_label=f"{label} template",
                )
            result[name] = _state_on_grid(rebuilt, home_grid, reference_data=reference)
        return result

    def states(self, step: int, blocks: Iterable["Block"]) -> dict[str, BlockState]:
        """Each given block's state at `step`, keyed by name in the order given.

        Templates are on the home grid, where the Wheel's ledger keeps them, and
        covariances on the grid they were published on, as in the ledger. Every
        block in `blocks` must be recorded at `step`.
        """
        resolved = self._resolve_step(step)
        return self._rebuild(resolved, self._named(blocks, "states"))

    def _required(
        self, what: str, role: Role, resolved: int, named: dict[str, "Block"]
    ) -> dict[str, "Block"]:
        """The given blocks of `role` recorded at the step; all of them are needed."""
        needed = [
            name
            for name, block in self._blocks().items()
            if block.role == role and block.first_step <= resolved
        ]
        missing = [name for name in needed if name not in named]
        if missing:
            raise ValueError(
                f"{what} at step {resolved} needs every {role} block recorded "
                f"there; missing {missing}"
            )
        return {name: named[name] for name in needed}

    def covariance(self, step: int, blocks: Iterable["Block"]) -> AnyCovariance | None:
        """The sum of the noise blocks' covariances at `step`, on the home grid.

        Each rebuilt covariance is translated onto the home grid, as the
        Wheel's noise sum takes it, then summed. Every noise block recorded at
        `step` must be in `blocks`; other blocks are ignored. None when no noise
        block is recorded at `step`.
        """
        from enchilada.translation import transform

        resolved = self._resolve_step(step)
        named = self._named(blocks, "covariance")
        needed = self._required("covariance", "noise", resolved, named)
        home_grid = self.home_grid
        rows = (
            None
            if home_grid.wdm_grid is None
            else home_grid.wdm_grid.num_frequency_divisions
        )
        total: AnyCovariance | None = None
        for name, state in self._rebuild(resolved, needed).items():
            # A noise rebuild always carries one: `_check_role` enforced it.
            covariance = cast(AnyCovariance, state.covariance)
            if covariance.grid != home_grid:
                try:
                    covariance = transform(
                        covariance, home_grid.data_domain, num_frequency_divisions=rows
                    )
                except ValueError as error:
                    raise ValueError(
                        f"{name}.state_from_parameters covariance does not "
                        f"translate onto the home grid {home_grid}: {error} "
                        f"(rebuilding step {resolved})"
                    ) from error
            total = covariance if total is None else total + covariance
        return total

    def residual(self, step: int, blocks: Iterable["Block"]) -> L1Data:
        """The observation minus every signal block's rebuilt template at `step`.

        Formed on the home grid as the Wheel forms it, then returned on the
        observation grid, as `wheel.working_residual` is. Needs
        `observed_data`. Every signal block recorded at `step` must be in
        `blocks`; other blocks are ignored.
        """
        if self._observed is None:
            raise ValueError(
                "no observed data attached; pass observed_data to L2Data.open"
            )
        from enchilada.translation import _data_on_grid

        resolved = self._resolve_step(step)
        named = self._named(blocks, "residual")
        needed = self._required("residual", "signal", resolved, named)
        observed = self._home_observation(self.home_grid)
        channel_data = {
            name: array.copy() for name, array in observed.channel_data.items()
        }
        for state in self._rebuild(resolved, needed).values():
            if state.template is None:
                continue
            for name in channel_data:
                channel_data[name] = channel_data[name] - state.template[name]
        return _data_on_grid(
            replace(observed, channel_data=channel_data), self.observation_grid
        )
