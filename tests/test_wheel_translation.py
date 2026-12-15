"""Wheel serves each block on its own grid from a WDM home grid.

Templates are kept on the home grid and the views come back on the arrival grid
to rounding; what a block returns is checked on the grid it registered on.
(tests/test_wheel_home_grid.py covers the noise sum across grids.)
"""

import re
from dataclasses import dataclass, replace

import numpy as np
import pytest

from _campaign import fresh_output_path
from conftest import starting_at, white_covariance
from enchilada import (
    BlockState,
    FixedNoiseBlock,
    L1Data,
    Wheel,
    transform,
)


def observations():
    return L1Data(
        channel_data={name: np.full(64, 5.0) for name in ("A", "E")},
        channel_names=("A", "E"),
        sample_rate_hz=0.4,
        tdi_generation="2.0",
        physical_observable="fractional_frequency",
        start_time_gps=12.0,
    )


class ConstantSignal:
    role = "signal"

    @dataclass
    class State:
        updates: int = 0

    def __init__(self, name, amplitude, expected_domain):
        self.name = name
        self.amplitude = amplitude
        self.expected_domain = expected_domain
        self.state = self.State()

    def _render(self, residual):
        assert residual.data_domain == self.expected_domain
        time_data = transform(residual, "time")
        result = time_data.block_state(
            {
                name: np.full_like(values, self.amplitude)
                for name, values in time_data.channel_data.items()
            },
            parameters={"amplitude": self.amplitude},
        )
        grid_options = (
            {}
            if residual.wdm_grid is None
            else {"num_frequency_divisions": residual.wdm_grid.num_frequency_divisions}
        )
        return transform(
            result, residual.data_domain, reference_data=time_data, **grid_options
        )

    def initial_sample(self, conditional_residual, covariance, *, rng):
        return self._render(conditional_residual)

    def state_from_parameters(self, parameters, reference_data):
        return self._render(reference_data)

    def sample(self, conditional_residual, covariance, current_block_state, *, rng):
        previous = transform(
            current_block_state, "time", reference_data=conditional_residual
        )
        np.testing.assert_allclose(previous.template["A"], self.amplitude, atol=1e-13)
        residual = transform(conditional_residual, "time")
        np.testing.assert_allclose(
            residual.channel_data["A"], 1.5 + self.amplitude, atol=1e-12
        )
        self.state.updates += 1
        return self._render(conditional_residual)


def test_mixed_blocks_receive_matching_inputs_and_report_on_the_arrival_grid():
    # A spectrum arrives; test_wheel_home_grid.py covers a time series.
    data = observations()
    arrival = data.to_frequency()
    wheel = Wheel(
        arrival,
        num_frequency_divisions=8,
        random_seed=42,
        output_path=fresh_output_path(),
    )
    domains = ("time", "frequency", "wdm")
    blocks = {}
    for name, amplitude, domain in zip(
        ("one", "two", "half"), (1.0, 2.0, 0.5), domains, strict=True
    ):
        options = {"num_time_divisions": 4} if domain == "wdm" else {}
        block = ConstantSignal(name, amplitude, domain)
        blocks[name] = block
        wheel.add(block, data_domain=domain, **options)
    wheel.run(3)
    assert wheel.working_residual.data_domain == "frequency"
    restored = transform(wheel.residual(), "time")
    np.testing.assert_allclose(restored.channel_data["A"], 1.5, atol=1e-12)
    for name in ("one", "two", "half"):
        assert blocks[name].state.updates == 3
        assert wheel.contribution(name)["A"].shape == arrival.channel_data["A"].shape


def test_invalid_domain_selection_does_not_register_or_sample():
    class NeverCalled:
        role = "signal"
        name = "unregistered"

        def initial_sample(self, conditional_residual, covariance, *, rng):
            raise AssertionError("registration must fail on the domain first")

        def state_from_parameters(self, parameters, reference_data):
            # Stub: no test rebuilds this block's state.
            return BlockState(parameters=dict(parameters))

        def sample(self, conditional_residual, covariance, current_block_state, *, rng):
            raise AssertionError

    wheel = Wheel(
        observations(), num_frequency_divisions=8, output_path=fresh_output_path()
    )
    with pytest.raises(ValueError, match="data_domain|target_domain"):
        wheel.add(NeverCalled(), data_domain="unknown")
    with pytest.raises(ValueError, match="data_domain|wdm"):
        wheel.add(NeverCalled(), num_time_divisions=8)
    assert len(wheel.ledger) == 0


def test_a_start_on_the_wrong_wdm_grid_is_refused(monkeypatch):
    # add serves the residual on the block's (4, 16) grid before initial_sample
    # runs; the wrong template is then caught by the grid check on that grid,
    # before any translation of the template onto the home grid, so domania
    # never sees it. The patch is installed from inside initial_sample because
    # add legitimately uses domania to build the residual first.
    data = observations()
    wheel = Wheel(data, num_frequency_divisions=8, output_path=fresh_output_path())
    # Both grids represent 64 samples, but the selected (Nf, Nt) = (4, 16)
    # requires shape (4, 16), not the (8, 8) coefficients of an (8, 8) grid.
    wrong = BlockState(template={name: np.zeros((8, 8)) for name in data.channel_names})

    def unexpected_transform(*args, **kwargs):
        raise AssertionError("the wrong template must not reach domania")

    class WrongGrid(ConstantSignal):
        def initial_sample(self, conditional_residual, covariance, *, rng):
            assert conditional_residual.data_domain == "wdm"  # add's transform is done
            monkeypatch.setattr(
                "enchilada._transforms._wdm_transform", unexpected_transform
            )
            return wrong

    with pytest.raises(ValueError, match="shape"):
        wheel.add(
            WrongGrid("wrong_grid", 1.0, "wdm"),
            data_domain="wdm",
            num_frequency_divisions=4,
        )
    assert len(wheel.ledger) == 0
    monkeypatch.undo()  # the view below is an inverse WDM transform
    for name in data.channel_names:
        np.testing.assert_allclose(
            wheel.residual().channel_data[name], data.channel_data[name], rtol=1e-12
        )


def test_explicit_domain_revalidates_mutated_start_arrays():
    data = observations()
    wheel = Wheel(data, num_frequency_divisions=8, output_path=fresh_output_path())
    start = data.zero_block_state()
    start.template["A"] = start.template["A"].tolist()
    with pytest.raises(TypeError, match="numpy array"):
        wheel.add(
            starting_at(ConstantSignal("invalid_array", 1.0, "time"), start),
            data_domain="time",
        )
    assert len(wheel.ledger) == 0


def test_wheel_refuses_a_covariance_with_reordered_channel_names():
    data = observations()
    reordered = replace(data, channel_names=("E", "A"))
    wheel = Wheel(data, num_frequency_divisions=8, output_path=fresh_output_path())
    with pytest.raises(
        ValueError,
        match=re.escape(
            "noise.initial_sample covariance channel_names ('E', 'A') do not match "
            "the data's ('A', 'E')"
        ),
    ):
        wheel.add(FixedNoiseBlock("noise", white_covariance(reordered, 1.0)))
    assert len(wheel.ledger) == 0
    assert wheel.covariance is None
