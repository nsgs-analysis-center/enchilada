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


def test_ledger_identity_is_reflexive_and_snapshots_are_stable(observed):
    wheel = Wheel(observed, num_frequency_divisions=8, output_path=fresh_output_path())
    wheel.add(AmplitudeUpdate())
    assert wheel.ledger == wheel.ledger
    snapshot = wheel.ledger.snapshot()
    entry = snapshot["amplitudes"]
    assert ("amplitudes", entry) in snapshot.items()
    wheel.run(1)
    np.testing.assert_array_equal(entry.parameters["amplitudes"], [1])
    entry.parameters["amplitudes"][:] = 100
    snapshot.clear()
    np.testing.assert_array_equal(
        wheel.ledger["amplitudes"].parameters["amplitudes"], [2]
    )


def test_empty_and_populated_snapshot_names_follow_registration(observed):
    wheel = Wheel(observed, num_frequency_divisions=8, output_path=fresh_output_path())
    assert wheel.ledger.snapshot() == {}
    wheel.add(AmplitudeUpdate())
    assert list(wheel.ledger.snapshot()) == list(wheel.ledger) == ["amplitudes"]
