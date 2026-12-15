"""Ledger snapshots expose stable, independently owned estimate collections."""

import numpy as np

from _campaign import fresh_output_path
from enchilada import BlockState, Wheel


class AmplitudeUpdate:
    role = "signal"
    name = "amplitudes"

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return BlockState(parameters={"amplitudes": np.array([1.0])})

    def state_from_parameters(self, parameters, reference_data):
        return BlockState(
            parameters={"amplitudes": np.array(parameters["amplitudes"], dtype=float)}
        )

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        current_block_state.parameters["amplitudes"] += 1
        return current_block_state


def test_snapshots_and_reads_are_independent_copies(observed):
    wheel = Wheel(observed, num_frequency_divisions=8, output_path=fresh_output_path())
    assert wheel.ledger.snapshot() == {}
    wheel.add(AmplitudeUpdate())
    snapshot = wheel.ledger.snapshot()
    assert list(snapshot) == list(wheel.ledger) == ["amplitudes"]
    snapshot["amplitudes"].parameters["amplitudes"][:] = 100
    wheel.ledger["amplitudes"].parameters["amplitudes"][:] = 200
    wheel.run(1)
    np.testing.assert_array_equal(
        wheel.ledger["amplitudes"].parameters["amplitudes"], [2]
    )
