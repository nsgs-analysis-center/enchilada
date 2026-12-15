"""WDM grids describe domania's folded coefficient layout without a transform."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest


def test_wdm_grid_is_keyword_only_and_immutable():
    from enchilada.domains import WDMGrid

    with pytest.raises(TypeError):
        WDMGrid(4, 8)
    grid = WDMGrid(num_frequency_divisions=4, num_time_divisions=8)
    with pytest.raises(FrozenInstanceError):
        grid.num_frequency_divisions = 8
    assert grid.array_shape == (4, 8)
    assert grid.num_time_samples == 32


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_frequency_divisions", 0),
        ("num_frequency_divisions", 3),
        ("num_frequency_divisions", True),
        ("num_frequency_divisions", 4.0),
        ("num_time_divisions", -2),
    ],
)
def test_wdm_grid_rejects_invalid_divisions(name, value):
    from enchilada.domains import WDMGrid

    arguments = {"num_frequency_divisions": 4, "num_time_divisions": 8, name: value}
    with pytest.raises(ValueError, match=name):
        WDMGrid(**arguments)


def test_numpy_integer_grid_counts_are_normalised():
    from enchilada.domains import WDMGrid

    grid = WDMGrid(num_frequency_divisions=np.int64(4), num_time_divisions=np.int32(8))
    assert type(grid.num_frequency_divisions) is int
    assert type(grid.num_time_divisions) is int
    assert grid.array_shape == (4, 8)


def test_resolve_wdm_grid_derives_only_the_missing_division():
    from enchilada.domains import WDMGrid, resolve_wdm_grid

    expected = WDMGrid(num_frequency_divisions=4, num_time_divisions=8)
    assert resolve_wdm_grid(32, num_frequency_divisions=4) == expected
    assert resolve_wdm_grid(32, num_time_divisions=8) == expected
    assert (
        resolve_wdm_grid(32, num_frequency_divisions=4, num_time_divisions=8)
        == expected
    )


@pytest.mark.parametrize(
    "num_time_samples,arguments",
    [
        (32, {}),
        (32, {"num_frequency_divisions": 4, "num_time_divisions": 4}),
        (32, {"num_frequency_divisions": 6}),
        (12, {"num_frequency_divisions": 4}),
        (32, {"num_frequency_divisions": True}),
        (32, {"num_time_divisions": 4.0}),
        (0, {"num_frequency_divisions": 4}),
        (True, {"num_frequency_divisions": 4}),
        (32.0, {"num_frequency_divisions": 4}),
    ],
)
def test_resolve_wdm_grid_rejects_ambiguous_or_incompatible_counts(
    num_time_samples, arguments
):
    from enchilada.domains import resolve_wdm_grid

    with pytest.raises(ValueError):
        resolve_wdm_grid(num_time_samples, **arguments)


def test_wdm_coefficients_keep_values_and_input_buffers():
    from enchilada.domains import WDMGrid, check_wdm_coefficients

    grid = WDMGrid(num_frequency_divisions=4, num_time_divisions=8)
    coefficients = np.arange(grid.num_time_samples, dtype=np.float32).reshape(
        grid.array_shape
    )
    original = coefficients.copy()
    check_wdm_coefficients({"A": coefficients}, grid, "data")
    np.testing.assert_array_equal(coefficients, original)


@pytest.mark.parametrize(
    "coefficients,error,match",
    [
        (np.zeros((2, 16)), ValueError, "shape"),  # well formed, but not this grid
        (np.zeros(32), ValueError, "shape"),
        (np.zeros((4, 8), complex), TypeError, "real"),
        ([[0.0] * 8] * 4, TypeError, "numpy array"),
    ],
)
def test_wdm_coefficients_reject_data_off_the_grid(coefficients, error, match):
    from enchilada.domains import WDMGrid, check_wdm_coefficients

    grid = WDMGrid(num_frequency_divisions=4, num_time_divisions=8)
    with pytest.raises(error, match=match):
        check_wdm_coefficients({"A": coefficients}, grid, "data")
