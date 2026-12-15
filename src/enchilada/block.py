"""The boundary between a model's local state and its published estimates."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

from enchilada.block_state import BlockState
from enchilada.block_tridiagonal import AnyCovariance
from enchilada.data import L1Data
from enchilada.domains import Grid

Role = Literal["signal", "noise"]
ROLES: tuple[Role, ...] = ("signal", "noise")


@runtime_checkable
class Block(Protocol):
    """A model that publishes physical estimates while owning its sampler state.

    Keep sampler continuation and diagnostics in a block-owned State object.
    BlockState contains only template, covariance, and physical parameters.
    A block declares what it publishes in its `role` attribute, "signal" or
    "noise", usually one class-level line (`role = "noise"`); `Wheel.add`
    reads it once at registration. `add` calls `initial_sample` once with the
    block's starting inputs and adopts the returned state; `sample` then
    advances the latest accepted `current_block_state` and returns a complete
    new state. Both receive the conditional residual on the block's registered
    grid, the covariance the block's role receives, and the campaign RNG. A
    block that starts at a known point takes that point in its constructor and
    returns it from `initial_sample`; a block that starts from its prior draws
    from `rng`.
    `state_from_parameters` rebuilds the published state from its parameters
    alone, so the campaign output can store parameters only.

    `conditional_residual` is the observed data minus every OTHER block's current
    signal; this block's signal is still present. The block does not perform
    cross-block subtraction or add-back. `covariance` is a `Covariance` (or, on
    a WDM grid when a noise block publishes one, a `BlockTridiagonalCovariance`)
    on the same grid as `conditional_residual`, or None: for a signal block the sum
    over every noise block, for a noise block the sum over the other noise
    blocks (its own last publication is on `current_block_state.covariance`).
    Wheel keeps the campaign on a WDM home grid and brings these inputs to the
    block's grid: the data by exact transforms, the covariance by
    `transform(covariance, ...)`.

    Signal and noise blocks share this interface; `role` says which one a
    block is. A signal block publishes a template (None means zero
    contribution, replacing any previous signal) and never a covariance. A
    noise block publishes its complete covariance on every call, on the grid
    of the data it received, and never a template; Wheel adds the noise
    blocks' covariances, so each block publishes only its own component. A
    joint model is two blocks.

    Each call, `initial_sample` included, receives independent snapshots of the
    conditional residual, covariance, and current state; a
    `BlockTridiagonalCovariance` is shared read-only instead. Use the supplied
    RNG; Wheel commits its progress with the state. Treat the shared orbit as
    immutable.
    Wheel does not copy or roll back block-local state; blocks manage their own
    failure recovery. Use separate block instances for independent campaigns.
    Register a preferred data_domain with Wheel.add to receive matching inputs.
    Validate unsupported conventions explicitly.

    Static type checkers validate signatures; runtime protocol checks only test
    member presence. Neither establishes statistical correctness.
    """

    if TYPE_CHECKING:

        @property
        def name(self) -> str:
            """Stable registration name; immutable configurations are supported."""
            ...

        @property
        def role(self) -> str:
            """``"signal"`` or ``"noise"``: what this block publishes."""
            ...
    else:
        # Avoid an inherited property setter blocking dataclass construction
        # when an implementation explicitly subclasses this protocol.
        name: str
        role: str

    def initial_sample(
        self,
        conditional_residual: L1Data,
        covariance: AnyCovariance | None,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        """Draw or construct this block's starting physical state on the input grid."""
        ...

    def sample(
        self,
        conditional_residual: L1Data,
        covariance: AnyCovariance | None,
        current_block_state: BlockState,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        """Advance the supplied state and return the complete new block state."""
        ...

    def state_from_parameters(
        self, parameters: dict[str, Any], reference_data: L1Data
    ) -> BlockState:
        """Rebuild this block's complete physical state from one parameter set.

        Return the template (signal block) or covariance (noise block) these
        parameters describe, with `parameters` on the result. Compute it from
        `parameters`, the block's constructor configuration and
        `reference_data`'s grid metadata only (domain, sample count, rate,
        start time, channel names, WDM grid and orbit); never from
        `reference_data`'s channel values, a random stream or state that
        `sample` changes. `reference_data` is on the block's registered grid,
        the grid `sample` receives. Read back from the campaign output, a float
        arrives as `np.float64`, an int as `np.int64`, a bool as `np.bool_` and
        a list as an ndarray, so avoid list operations and `isinstance(x, int)`
        or `isinstance(x, bool)`. The simplest way to meet
        `check_block`'s 1e-9 round trip is for `initial_sample` and `sample` to
        end by calling this method. `L2Data` uses it to turn recorded
        parameters back into states and residuals; the Wheel never calls it
        during sampling.
        """
        ...


def _check_role(
    state: BlockState,
    role: Role,
    *,
    label: str,
    name: str,
    how: str = "declares",
    note: str = "",
) -> None:
    """Refuse a state that carries a field its block's role forbids or lacks."""
    if role == "signal":
        if state.covariance is not None:
            raise ValueError(
                f"{label} returned a covariance but {name!r} {how} role 'signal'{note}"
            )
    elif state.template is not None:
        raise ValueError(
            f"{label} returned a template but {name!r} {how} role 'noise'{note}"
        )
    elif state.covariance is None:
        raise ValueError(
            f"{label} must return a covariance because {name!r} {how} role "
            f"'noise'{note}"
        )


def _check_covariance(
    covariance: AnyCovariance,
    channel_names: Sequence[str],
    grid: Grid,
    *,
    label: str,
    note: str = "",
) -> None:
    """Refuse a covariance on other channels or another grid than its block's."""
    if covariance.channel_names != tuple(channel_names):
        raise ValueError(
            f"{label} covariance channel_names {covariance.channel_names} do not "
            f"match the data's {tuple(channel_names)}{note}"
        )
    if covariance.grid != grid:
        raise ValueError(
            f"{label} covariance is on grid {covariance.grid} but the block is "
            f"registered on grid {grid}; publish the covariance on the grid of "
            f"the data the block received{note}"
        )


class Injection:
    """`block` held at chosen `parameters`, to inject a known signal.

    ``wheel.add(Injection(block, parameters))`` registers `block`'s name and
    role with ``block.state_from_parameters(parameters, ...)`` on the block's
    grid; `sample` keeps that state, so the values never move.
    """

    def __init__(self, block: Block, parameters: dict[str, Any]) -> None:
        self.block, self.parameters = block, parameters
        self.name, self.role = block.name, block.role

    def initial_sample(
        self,
        conditional_residual: L1Data,
        covariance: AnyCovariance | None,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        """The block's state at the chosen parameters, on the residual's grid."""
        return self.block.state_from_parameters(self.parameters, conditional_residual)

    def sample(
        self,
        conditional_residual: L1Data,
        covariance: AnyCovariance | None,
        current_block_state: BlockState,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        """The current state, unchanged."""
        return current_block_state

    def state_from_parameters(
        self, parameters: dict[str, Any], reference_data: L1Data
    ) -> BlockState:
        """The wrapped block's state at `parameters`."""
        return self.block.state_from_parameters(parameters, reference_data)
