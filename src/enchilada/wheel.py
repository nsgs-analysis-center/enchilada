"""Orchestrator-owned data, accepted physical estimates, and the two sums."""

import contextlib
import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from enchilada._sum_tree import NoiseSum, Signal, SignalSum
from enchilada._transforms import transform_channels
from enchilada.block import ROLES as ROLES
from enchilada.block import Block, _check_covariance, _check_role
from enchilada.block import Role as Role
from enchilada.block_state import BlockState, check_on_grid
from enchilada.block_tridiagonal import AnyCovariance
from enchilada.covariance import Covariance
from enchilada.data import L1Data
from enchilada.domains import Grid
from enchilada.l2 import L2Data, _Encoded, _Recorder
from enchilada.ledger import Ledger
from enchilada.translation import _data_on_grid, _state_on_grid, _target_grid, transform

_PROTOCOL = (
    "a Block needs name, role ('signal' or 'noise'), "
    "initial_sample(conditional_residual, covariance, *, rng), "
    "sample(conditional_residual, covariance, current_block_state, *, rng) and "
    "state_from_parameters(parameters, reference_data)."
)


@dataclass(frozen=True)
class _Registered:
    """A registered block: its role, grid, slot in the two sums and whether fixed."""

    block: Block
    role: Role
    grid: Grid
    index: int
    fixed: bool


def _signal_on(
    signal: dict[str, np.ndarray], source: Grid, target: Grid
) -> dict[str, np.ndarray]:
    """A template moved from `source` to `target` by one exact transform."""
    return transform_channels(
        signal,
        source_domain=source.data_domain,
        target_domain=target.data_domain,
        num_time_samples=source.num_time_samples,
        sample_rate_hz=source.sample_rate_hz,
        source_wdm_grid=source.wdm_grid,
        target_wdm_grid=target.wdm_grid,
    )


def _covariance_on(
    covariance: AnyCovariance, grid: Grid, refusal: str
) -> AnyCovariance:
    """`covariance` translated onto `grid`; a refused translation names `refusal`."""
    rows = None if grid.wdm_grid is None else grid.wdm_grid.num_frequency_divisions
    try:
        return transform(covariance, grid.data_domain, num_frequency_divisions=rows)
    except ValueError as error:
        raise ValueError(f"{refusal}: {error}") from error


class Wheel:
    """Run blocks in Gibbs cycles, owning the data, the ledger and the two sums.

    The campaign lives on one WDM grid, the home grid, chosen at construction.
    Each block declares a role (see `Block`): a signal block publishes a
    template and receives the sum over every noise block's covariance; a noise
    block publishes a covariance and receives the sum over the other noise
    blocks' (None when there are none). Block i receives d - sum(j != i, T_j),
    so its own signal stays in its input.

    A block works on the grid it asks for at `add`. Wheel brings its inputs to
    that grid (the data exactly, the covariance by `transform`) and what it
    publishes back to the home grid; the ledger keeps a covariance as
    published. `observed_data`, `working_residual`, `residual` and
    `contribution` are on the observation's grid, `covariance` on the home grid.
    Inputs and views are independent copies, except a
    `BlockTridiagonalCovariance`, which is read-only and shared.

    A state is adopted with the RNG only if every check passes, so a failed
    `add` or update changes nothing (earlier updates in the cycle stay). Blocks
    own their sampler state, which Wheel neither copies nor rolls back. With
    `output_path` the campaign is recorded (README, "Campaign output").
    """

    def __init__(
        self,
        observed_data: L1Data,
        *,
        num_frequency_divisions: int | None = None,
        num_time_divisions: int | None = None,
        random_seed: int | None = None,
        output_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Start a campaign on a WDM home grid.

        Args:
            observed_data: The observations as read, a time series (or its
                Fourier transform); the Wheel keeps its own copies.
            num_frequency_divisions: Row count of the home grid; this or
                num_time_divisions is required.
            num_time_divisions: Column count of the home grid; the missing
                count follows from the sample count.
            random_seed: Seed for the campaign's NumPy generator; None for a
                nondeterministic start.
            output_path: A new HDF5 file to record the campaign in (an
                existing file raises FileExistsError); None records nothing.

        The campaign has no covariance until a noise block publishes one; a
        known noise model is a FixedNoiseBlock.
        """
        if not isinstance(observed_data, L1Data):
            raise TypeError("observed_data must be L1Data")
        for ch in observed_data.channel_names:
            if not np.isfinite(observed_data.channel_data[ch]).all():
                raise ValueError(
                    f"observed_data.channel_data[{ch!r}] has non-finite samples; "
                    "enchilada has no data-quality mask for gaps; "
                    "fill or trim them first"
                )
        if observed_data.data_domain == "wdm":
            raise ValueError(
                "observed_data is on data_domain='wdm'; pass the time series and "
                "choose the WDM home grid with num_frequency_divisions or "
                "num_time_divisions"
            )
        if num_frequency_divisions is None and num_time_divisions is None:
            raise ValueError(
                f"observed_data is on data_domain={observed_data.data_domain!r}; "
                "the campaign lives on a WDM home grid, so pass "
                "num_frequency_divisions or num_time_divisions to choose it"
            )
        arrival = self._copy_data(observed_data)
        home = transform(
            arrival,
            "wdm",
            num_frequency_divisions=num_frequency_divisions,
            num_time_divisions=num_time_divisions,
        )
        self._arrival_data = arrival
        self._home_data = home
        self._working_residual = self._copy_data(home)
        self._ledger = Ledger()
        self._registered: dict[str, _Registered] = {}
        self._signal_sum = SignalSum()
        self._noise_sum = NoiseSum()
        self._rng = np.random.default_rng(random_seed)
        self._recorder: _Recorder | None = None
        self._l2: L2Data | None = None
        if output_path is not None:
            recorder = _Recorder.create(output_path, arrival, home_grid=home.grid)
            try:
                self._l2 = L2Data(recorder.file, observed_data=arrival, owns_file=False)
            except BaseException:
                recorder.close()
                with contextlib.suppress(OSError):
                    os.remove(output_path)
                raise
            self._recorder = recorder

    @staticmethod
    def _copy_data(data_to_copy: L1Data) -> L1Data:
        """Copy channel arrays, preserving immutable orbit data."""
        return replace(
            data_to_copy,
            channel_data={
                ch: arr.copy() for ch, arr in data_to_copy.channel_data.items()
            },
        )

    @property
    def home_grid(self) -> Grid:
        """The WDM grid the campaign lives on."""
        return self._home_data.grid

    @property
    def observed_data(self) -> L1Data:
        """A copy of the observation, as it arrived."""
        return self._copy_data(self._arrival_data)

    @property
    def working_residual(self) -> L1Data:
        """A copy of the current full residual on the observation's grid."""
        return self._on_grid(self._working_residual, self._arrival_data.grid)

    @property
    def covariance(self) -> AnyCovariance | None:
        """The sum over every noise block's covariance on the home grid, or None."""
        total = self._noise_sum.total
        # Validated when published or summed: restore a copy unvalidated.
        return None if total is None else deepcopy(total)

    @property
    def ledger(self) -> Ledger:
        """Live state store; indexing copies entries, snapshot() copies all entries."""
        return self._ledger

    @property
    def l2(self) -> L2Data | None:
        """The live view of the campaign file, or None when no output_path was given."""
        return self._l2

    def close(self) -> None:
        """Close the campaign file; afterwards `add` and `run` raise ValueError."""
        if self._recorder is not None:
            self._recorder.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _require_recordable(self) -> None:
        if self._recorder is not None:
            self._recorder.check_appendable(len(self._registered))

    def _on_grid(self, home_data: L1Data, grid: Grid) -> L1Data:
        """Home-grid data on `grid`: an independent copy or one exact transform."""
        if grid == self.home_grid:
            return self._copy_data(home_data)
        return _data_on_grid(home_data, grid)

    def add(
        self,
        block_to_register: Block,
        *,
        data_domain: str | None = None,
        num_frequency_divisions: int | None = None,
        num_time_divisions: int | None = None,
        fixed: bool = False,
    ) -> None:
        """Register a block and adopt the state its initial_sample returns.

        The block needs a unique `name`, a `role` ("signal" or "noise") and the
        methods initial_sample, sample and state_from_parameters.
        initial_sample receives what sample would, without a current state:
        the residual after the blocks registered so far and the covariance its
        role receives, so register noise blocks first. Its return is checked
        and adopted like a sample return.

        data_domain picks the block's grid: None for the observation's grid,
        "wdm" for the home grid (or, with division counts, another WDM grid),
        "time" or "frequency".

        A fixed block keeps that state: `run` never samples it, and records it
        unchanged at every step.
        """
        self._require_recordable()
        grid = self._block_grid(
            data_domain, num_frequency_divisions, num_time_divisions
        )
        name, role = self._name_and_role(block_to_register)
        entry = _Registered(block_to_register, role, grid, len(self._registered), fixed)
        conditional_residual, covariance = self._block_inputs(name, entry)
        rng = deepcopy(self._rng)
        returned = block_to_register.initial_sample(
            conditional_residual=conditional_residual, covariance=covariance, rng=rng
        )
        encoded = self._adopt(name, returned, "initial_sample", rng, entry)
        if self._recorder is not None and encoded is not None:
            self._recorder.add_block(
                name, role=role, index=entry.index, grid=grid, encoded=encoded
            )

    def _block_grid(
        self,
        data_domain: str | None,
        num_frequency_divisions: int | None,
        num_time_divisions: int | None,
    ) -> Grid:
        """The grid a block asks for: the observation's, or one on the home record."""
        if data_domain is None:
            if num_frequency_divisions is not None or num_time_divisions is not None:
                raise ValueError("WDM division counts require data_domain='wdm'")
            return self._arrival_data.grid
        home = self.home_grid
        wdm_grid = _target_grid(
            data_domain,
            home.num_time_samples,
            home.wdm_grid,
            num_frequency_divisions,
            num_time_divisions,
        )
        return Grid(data_domain, home.num_time_samples, home.sample_rate_hz, wdm_grid)

    def _name_and_role(self, block: Block) -> tuple[str, Role]:
        """The block's name and role, refusing a block that breaks the protocol."""
        name = getattr(block, "name", None)
        if not isinstance(name, str) or not name:
            raise ValueError(f"block name must be a non-empty string, got {name!r}")
        if self._recorder is not None:
            self._recorder.check_block_name(name)
        if name in self._ledger:
            raise ValueError(f"block name {name!r} already registered")
        for method in ("sample", "initial_sample", "state_from_parameters"):
            if not callable(getattr(block, method, None)):
                raise TypeError(
                    f"block {name!r} does not implement {method}; {_PROTOCOL}"
                )
        role = getattr(block, "role", None)
        if role is None:
            raise TypeError(f"block {name!r} declares no role; {_PROTOCOL}")
        if role not in ROLES:
            raise ValueError(
                f"block {name!r} declares role {role!r}; a role is 'signal' or 'noise'"
            )
        return name, ("signal" if role == "signal" else "noise")

    def _block_inputs(
        self, name: str, entry: _Registered
    ) -> tuple[L1Data, AnyCovariance | None]:
        """The conditional residual and covariance a block receives, on its grid.

        The residual keeps the block's own signal and a noise block's
        covariance leaves out its own; a block still registering has neither.
        """
        registered = name in self._registered
        if registered:
            residual = self._form_residual(self._signal_sum.excluding(entry.index))
        else:
            residual = self._working_residual
        conditional_residual = self._on_grid(residual, entry.grid)
        if registered and entry.role == "noise":
            noise = self._noise_sum.excluding(entry.index)
        else:
            noise = self._noise_sum.total
        if noise is None:
            return conditional_residual, None
        if entry.grid == self.home_grid:
            # Validated when published or summed: restore a copy unvalidated (a
            # BlockTridiagonalCovariance is read-only and returned itself).
            return conditional_residual, deepcopy(noise)
        return conditional_residual, _covariance_on(
            noise,
            entry.grid,
            f"covariance for block {name!r} does not translate onto its grid "
            f"{entry.grid}",
        )

    def run(
        self,
        num_cycles: int,
        on_cycle_complete: Callable[[int, "Wheel"], None] | None = None,
    ) -> None:
        """Run complete cycles, visiting blocks in registration order.

        Args:
            num_cycles: Non-negative number of cycles. Later calls continue the
                ledger and the RNG; run(0) does nothing (a closed recording
                still refuses).
            on_cycle_complete: Called as (cycle_index, wheel) after each
                complete cycle, once it is committed and recorded. Indices
                start at zero on every call.
        """
        if (
            not isinstance(num_cycles, (int, np.integer))
            or isinstance(num_cycles, bool)
            or num_cycles < 0
        ):
            raise ValueError(
                f"num_cycles must be a non-negative integer, got {num_cycles!r}"
            )
        self._require_recordable()
        for cycle_index in range(num_cycles):
            self._require_recordable()
            # A partial cycle records nothing: entries wait for the whole cycle.
            pending: dict[str, _Encoded] = {}
            for name, entry in self._registered.items():
                if entry.fixed:
                    if self._recorder is not None:
                        parameters = self._ledger._states_by_block_name[name].parameters
                        pending[name] = self._recorder.encode(
                            name, "initial_sample", parameters, registering=False
                        )
                    continue
                conditional_residual, covariance = self._block_inputs(name, entry)
                current_block_state = _state_on_grid(
                    self._ledger[name], entry.grid, reference_data=self._home_data
                )
                rng = deepcopy(self._rng)
                returned = entry.block.sample(
                    conditional_residual=conditional_residual,
                    covariance=covariance,
                    current_block_state=current_block_state,
                    rng=rng,
                )
                encoded = self._adopt(name, returned, "sample", rng, entry)
                if encoded is not None:
                    pending[name] = encoded
            if self._recorder is not None:
                self._recorder.append_step(pending)
            if on_cycle_complete is not None:
                on_cycle_complete(cycle_index, self)

    def _form_residual(self, signal_sum: Signal) -> L1Data:
        """Subtract an aggregate signal from the home-grid observations."""
        channel_data = {}
        for ch, observed_channel_values in self._home_data.channel_data.items():
            if signal_sum is None:
                residual_channel_values = observed_channel_values.copy()
            else:
                with np.errstate(over="ignore", invalid="ignore"):
                    residual_channel_values = observed_channel_values - signal_sum[ch]
            if not np.isfinite(residual_channel_values).all():
                raise ValueError(f"residual in channel {ch!r} became non-finite")
            channel_data[ch] = residual_channel_values
        return replace(self._home_data, channel_data=channel_data)

    def residual(self, exclude_block_name: str | None = None) -> L1Data:
        """A copy of the residual on the observation's grid.

        exclude_block_name names a registered block whose signal is left in;
        None subtracts every block's signal.
        """
        if exclude_block_name is None:
            return self.working_residual
        self._require_block_name(exclude_block_name)
        index = self._registered[exclude_block_name].index
        return self._on_grid(
            self._form_residual(self._signal_sum.excluding(index)),
            self._arrival_data.grid,
        )

    def contribution(self, block_name: str) -> dict[str, np.ndarray]:
        """A copy of a registered block's template on the observation's grid.

        A block without a template contributes fresh zero arrays.
        """
        self._require_block_name(block_name)
        signal = self._ledger._states_by_block_name[block_name].template
        arrival = self._arrival_data
        if signal is None:
            return {ch: np.zeros_like(arr) for ch, arr in arrival.channel_data.items()}
        return _signal_on(signal, self.home_grid, arrival.grid)

    def _require_block_name(self, block_name: str) -> None:
        if block_name not in self._ledger:
            raise ValueError(
                f"unknown block {block_name!r}; registered: {sorted(self._ledger)}"
            )

    def _adopt(
        self,
        name: str,
        returned: object,
        method: str,
        rng: np.random.Generator,
        entry: _Registered,
    ) -> _Encoded | None:
        """Check a block's returned state, then commit it together with `rng`.

        Nothing changes unless every check passes. A template must be finite
        and on the block's grid, the fields must suit the role, and a
        covariance must be on the block's grid and translate onto the home
        grid. The template is stored on the home grid; the ledger keeps a
        covariance as published. Returns the parameters encoded for the file
        (None when not recording), which the caller writes after the commit.
        """
        label = f"{name}.{method}"
        if not isinstance(returned, BlockState):
            raise TypeError(
                f"{label} must return a BlockState, got {type(returned).__name__}"
            )
        # Snapshot before validating, so only owned state is touched afterwards.
        state = deepcopy(returned)
        state.__post_init__()
        home = self._home_data
        signal = state.template
        if signal is not None:
            check_on_grid(
                signal,
                channel_names=home.channel_names,
                num_time_samples=home.num_time_samples,
                data_domain=entry.grid.data_domain,
                wdm_grid=entry.grid.wdm_grid,
                context_label=f"{label} template",
            )
            for ch, arr in signal.items():
                if not np.isfinite(arr).all():
                    raise ValueError(
                        f"{label} returned non-finite samples in channel {ch!r}"
                    )
        _check_role(state, entry.role, label=label, name=name)
        noise_sum = self._noise_sum
        covariance = state.covariance
        if covariance is not None:
            # Revalidate: arrays inside a frozen Covariance can be edited. The
            # unbound call does not trust a subclass's methods. A
            # BlockTridiagonalCovariance is read-only and kept as it is.
            if isinstance(covariance, Covariance):
                covariance = Covariance.copy(covariance)
            _check_covariance(covariance, home.channel_names, entry.grid, label=label)
            if entry.grid == home.grid:
                on_home = covariance
            else:
                on_home = _covariance_on(
                    covariance,
                    home.grid,
                    f"{label} covariance does not translate onto the home grid "
                    f"{home.grid}",
                )
            state = replace(state, covariance=covariance)
            noise_sum = noise_sum.with_covariance(entry.index, on_home)
        if signal is not None and entry.grid != home.grid:
            signal = _signal_on(signal, entry.grid, home.grid)
            state = replace(state, template=signal)
        registering = name not in self._registered
        encoded = None
        if self._recorder is not None:
            encoded = self._recorder.encode(
                name, method, state.parameters, registering=registering
            )
        signal_sum = self._signal_sum.with_signal(entry.index, signal)
        residual = self._form_residual(signal_sum.total)
        # The block may keep `rng`; the campaign continues from a copy.
        next_rng = deepcopy(rng)
        # Every check passed: commit. A file write after this that fails
        # leaves memory one record ahead and latches the recorder.
        self._ledger._states_by_block_name = {
            **self._ledger._states_by_block_name,
            name: state,
        }
        if registering:
            self._registered = {**self._registered, name: entry}
        self._working_residual = residual
        self._signal_sum = signal_sum
        self._noise_sum = noise_sum
        self._rng = next_rng
        return encoded
