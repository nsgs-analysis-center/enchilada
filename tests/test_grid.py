"""Grid: the four numbers that fix a channel array's layout, and L1Data.grid."""

from dataclasses import replace

import numpy as np
import pytest

from conftest import make_observed
from enchilada import Grid, WDMGrid


class TestMembers:
    def test_time_and_wdm_channel_shapes(self):
        time = Grid("time", 64, 0.5)
        assert time.channel_shape == (64,)
        assert time.observation_duration_s == 128.0
        assert time.wdm_grid is None
        wdm = WDMGrid(num_frequency_divisions=8, num_time_divisions=8)
        grid = Grid("wdm", 64, 1.0, wdm)
        assert grid.channel_shape == (8, 8)
        assert grid.wdm_grid is wdm

    @pytest.mark.parametrize(("n", "bins"), [(63, 32), (64, 33), (1, 1)])
    def test_frequency_grid(self, n, bins):
        grid = Grid("frequency", n, 1.0)
        assert grid.channel_shape == (bins,)

    def test_counts_and_rates_are_normalised(self):
        grid = Grid("time", np.int64(64), np.float32(0.5))
        assert type(grid.num_time_samples) is int
        assert type(grid.sample_rate_hz) is float
        assert grid == Grid("time", 64, 0.5)

    def test_equality_and_same_record(self):
        time = Grid("time", 64, 0.5)
        frequency = Grid("frequency", 64, 0.5)
        assert time != frequency
        assert time.same_record(frequency)
        assert not time.same_record(Grid("time", 32, 0.5))
        assert not time.same_record(Grid("time", 64, 1.0))
        assert hash(time) == hash(Grid("time", 64, 0.5))


class TestValidation:
    @pytest.mark.parametrize(
        ("args", "error", "match"),
        [
            (("wavelet", 64, 1.0), ValueError, "data_domain"),
            (("time", 0, 1.0), ValueError, "num_time_samples"),
            (("time", True, 1.0), ValueError, "num_time_samples"),
            (("time", 64.0, 1.0), ValueError, "num_time_samples"),
            (("time", 64, 0.0), ValueError, "sample_rate_hz"),
            (("time", 64, float("inf")), ValueError, "sample_rate_hz"),
            (("time", 64, "1.0"), TypeError, "sample_rate_hz"),
            (("time", 64, True), TypeError, "sample_rate_hz"),
            (("wdm", 64, 1.0), TypeError, "wdm_grid"),
            (
                (
                    "wdm",
                    32,
                    1.0,
                    WDMGrid(num_frequency_divisions=8, num_time_divisions=8),
                ),
                ValueError,
                "num_time_samples",
            ),
            (
                (
                    "time",
                    64,
                    1.0,
                    WDMGrid(num_frequency_divisions=8, num_time_divisions=8),
                ),
                ValueError,
                "wdm_grid",
            ),
        ],
    )
    def test_rejects(self, args, error, match):
        with pytest.raises(error, match=match):
            Grid(*args)


def test_l1data_grid_in_every_domain(rng):
    data = make_observed(rng)
    assert data.grid == Grid("time", 64, 0.5)
    spectrum = data.to_frequency()
    assert spectrum.grid == Grid("frequency", 64, 0.5)
    assert spectrum.grid.channel_shape == spectrum.channel_data["A"].shape
    wdm = WDMGrid(num_frequency_divisions=4, num_time_divisions=16)
    coefficients = replace(
        data,
        data_domain="wdm",
        channel_data={ch: np.zeros(wdm.array_shape) for ch in data.channel_names},
    )
    assert coefficients.grid == Grid("wdm", 64, 0.5, wdm)
    assert coefficients.grid.wdm_grid is coefficients.wdm_grid
