"""A noise block that publishes one fixed covariance on every call."""

from copy import deepcopy
from typing import Any

import numpy as np

from enchilada.block_state import BlockState
from enchilada.block_tridiagonal import AnyCovariance, BlockTridiagonalCovariance
from enchilada.covariance import Covariance
from enchilada.data import L1Data


class FixedNoiseBlock:
    """Publish a known covariance as a noise block; nothing is sampled.

    ``wheel.add(FixedNoiseBlock("floor", covariance))`` adds ``covariance`` to
    the campaign's noise sum at registration and republishes it every cycle,
    so signal blocks receive it and other noise blocks add their own models on
    top. The covariance must be on the grid the block is registered on
    (``data_domain`` at ``add``), like any noise publication; Wheel translates
    it onto the home grid for the sum. ``initial_sample`` and ``sample``
    ignore their inputs and draw nothing. The constructor keeps an
    independent, revalidated copy of a `Covariance`, and a
    `BlockTridiagonalCovariance` itself (it is read-only).
    """

    role = "noise"

    def __init__(self, name: str, covariance: AnyCovariance) -> None:
        if isinstance(covariance, Covariance):
            # Unbound call: copy without trusting a subclass's overridden methods.
            covariance = Covariance.copy(covariance)
        elif not isinstance(covariance, BlockTridiagonalCovariance):
            raise TypeError(
                "FixedNoiseBlock covariance must be a Covariance or a "
                "BlockTridiagonalCovariance, got "
                f"{type(covariance).__name__}"
            )
        self.name = name
        self._covariance = covariance

    def _publish(self) -> BlockState:
        # deepcopy restores a validated Covariance without revalidating, and
        # returns a BlockTridiagonalCovariance itself.
        return BlockState(covariance=deepcopy(self._covariance))

    def initial_sample(
        self,
        conditional_residual: L1Data,
        covariance: AnyCovariance | None,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        """Publish the configured covariance; the inputs and ``rng`` are unused."""
        return self._publish()

    def state_from_parameters(
        self, parameters: dict[str, Any], reference_data: L1Data
    ) -> BlockState:
        """Publish the configured covariance; the block has no parameters."""
        return self._publish()

    def sample(
        self,
        conditional_residual: L1Data,
        covariance: AnyCovariance | None,
        current_block_state: BlockState,
        *,
        rng: np.random.Generator,
    ) -> BlockState:
        """Publish the configured covariance again; inputs and ``rng`` are unused."""
        return self._publish()
