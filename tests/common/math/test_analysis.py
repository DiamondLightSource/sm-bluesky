import numpy as np
import pytest
from lmfit.model import ModelResult

from sm_bluesky.common.math.analysis import (
    DerivativeResult,
    calculate_com,
    calculate_derivatives,
    fit_gaussian,
    monotonic_segments,
)


def _gaussian_curve(
    x: np.ndarray,
    x0: float,
    sigma: float,
    amplitude: float,
    intercept: float,
    slope: float = 0.0,
) -> np.ndarray:
    return (
        intercept
        + slope * x
        + (amplitude / (sigma * np.sqrt(2 * np.pi)))
        * np.exp(-((x - x0) ** 2) / (2 * sigma**2))
    )


@pytest.mark.parametrize(
    "x0, sigma, amplitude, intercept, slope",
    [
        (12.4, 1.8, 150.0, 10.0, 0.0),
        (11.2, 1.5, -120.0, 50.0, 0.0),
        (12.0, 1.6, 140.0, 5.0, 0.5),
    ],
    ids=["positive_peak", "negative_peak", "sloped_background"],
)
def test_fit_gaussian_peaks(
    x0: float, sigma: float, amplitude: float, intercept: float, slope: float
) -> None:
    x = np.linspace(5, 20, 151)
    y = _gaussian_curve(x, x0, sigma, amplitude, intercept, slope)
    expected_fwhm = 2.354820045 * sigma

    res = fit_gaussian(x, y)

    assert isinstance(res, ModelResult)
    assert res.success is True
    assert res.best_values["center"] == pytest.approx(x0, abs=1e-2)
    assert res.best_values["sigma"] == pytest.approx(sigma, abs=1e-2)
    assert res.best_values["amplitude"] == pytest.approx(amplitude, abs=0.1)
    assert res.params["fwhm"].value == pytest.approx(expected_fwhm, abs=1e-2)
    assert res.best_values["intercept"] == pytest.approx(intercept, abs=0.1)
    assert res.best_values["slope"] == pytest.approx(slope, abs=1e-2)


@pytest.mark.parametrize(
    "guess",
    [
        (90.0, 4.2, 1.0, 4.0),
        (90.0, 4.2, 1.0, 4.0, 0.1),
        {
            "amplitude": 90.0,
            "center": 4.2,
            "sigma": 1.0,
            "intercept": 4.0,
            "slope": 0.1,
        },
    ],
    ids=["tuple_4", "tuple_5", "dict"],
)
def test_fit_gaussian_custom_guess(guess: tuple | dict[str, float]) -> None:
    x0, sigma, amp, intercept = 5.0, 1.2, 80.0, 5.0
    x = np.linspace(0, 10, 101)
    y = _gaussian_curve(x, x0, sigma, amp, intercept)

    res = fit_gaussian(x, y, guess=guess)

    assert res.success is True
    assert res.best_values["intercept"] == pytest.approx(intercept, abs=1e-2)
    assert res.best_values["center"] == pytest.approx(x0, abs=1e-2)
    assert res.best_values["sigma"] == pytest.approx(sigma, abs=1e-2)


def test_fit_gaussian_noisy_data() -> None:
    rng = np.random.default_rng(42)
    x = np.linspace(0, 20, 101)
    clean_y = 10.0 + 80.0 * np.exp(-((x - 10.0) ** 2) / (2 * 2.0**2))
    y = clean_y + rng.normal(0, 1.5, size=x.shape)

    res = fit_gaussian(x, y)

    assert res.success is True
    assert res.best_values["center"] == pytest.approx(10.0, abs=0.15)
    assert res.best_values["sigma"] == pytest.approx(2.0, abs=0.2)


@pytest.mark.parametrize(
    "x, y",
    [
        ([1.0, 2.0, 3.0], [10.0, 20.0, 10.0]),
        ([1.0, 2.0, 3.0, 4.0, 5.0], [5.0, 5.0, 5.0, 5.0, 5.0]),
    ],
    ids=["too_few_points", "flat_data"],
)
def test_fit_gaussian_insufficient_or_flat_points(
    x: list[float], y: list[float]
) -> None:
    res = fit_gaussian(x, y)

    assert res.success is False
    assert res.best_fit.size == 0
    assert np.isnan(res.best_values["center"])


@pytest.mark.parametrize(
    "fn",
    [fit_gaussian, calculate_com, calculate_derivatives],
    ids=["fit_gaussian", "calculate_com", "calculate_derivatives"],
)
def test_dimension_mismatch_raises(fn) -> None:
    with pytest.raises(ValueError, match="x, y array must be same length"):
        fn([1.0, 2.0, 3.0], [1.0, 2.0])


@pytest.mark.parametrize(
    "start, stop, n_pts, x0, sigma, height, baseline, tol",
    [
        (-5.0, 5.0, 101, 0.0, 1.0, 1.0, 0.0, 1e-4),
        (0.0, 20.0, 201, 7.5, 1.5, 10.0, 0.0, 0.05),
        (0.0, 10.0, 101, 4.0, 0.8, 25.0, 50.0, 0.05),
        (0.0, 10.0, 101, 3.5, 0.8, -25.0, 50.0, 0.05),
    ],
    ids=["symmetric", "shifted", "positive_with_baseline", "negative_peak"],
)
def test_calculate_com_peaks(
    start: float,
    stop: float,
    n_pts: int,
    x0: float,
    sigma: float,
    height: float,
    baseline: float,
    tol: float,
) -> None:
    x = np.linspace(start, stop, n_pts)
    y = baseline + height * np.exp(-((x - x0) ** 2) / (2 * sigma**2))

    assert calculate_com(x, y) == pytest.approx(x0, abs=tol)


def test_calculate_com_without_baseline_subtraction_is_biased() -> None:
    x = np.linspace(0, 10, 101)
    y = 50.0 + 25.0 * np.exp(-((x - 4.0) ** 2) / (2 * 0.8**2))

    com_sub = calculate_com(x, y, subtract_baseline=True)
    com_raw = calculate_com(x, y, subtract_baseline=False)
    assert abs(com_raw - 4.0) > abs(com_sub - 4.0)


def test_calculate_com_uneven_spacing() -> None:
    x = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
    y = np.array([0.0, 10.0, 10.0, 0.0, 0.0])

    assert calculate_com(x, y, subtract_baseline=True) == pytest.approx(1.5, abs=1e-4)


@pytest.mark.parametrize(
    "x, y",
    [
        ([], []),
        ([1.0], [10.0]),
        (np.linspace(0, 10, 20), np.full(20, 5.0)),
    ],
    ids=["empty", "single_point", "flat"],
)
def test_calculate_com_invalid_returns_nan(
    x: list[float] | np.ndarray, y: list[float] | np.ndarray
) -> None:
    assert np.isnan(calculate_com(x, y))


@pytest.mark.parametrize("zero_crossing", [0, 3, -0.55])
def test_derivatives_polynomial(zero_crossing: float) -> None:
    x = np.linspace(-5, 5, 101)
    y = (x - zero_crossing) ** 2

    res = calculate_derivatives(x, y)

    assert isinstance(res, DerivativeResult)
    assert res.d1[1:-1] == pytest.approx(2 * (x[1:-1] - zero_crossing), abs=0.05)
    assert res.d2[2:-2] == pytest.approx(np.full_like(x[2:-2], 2.0), abs=0.05)
    assert any(
        zc == pytest.approx(zero_crossing, abs=0.15) for zc in res.zero_crossings
    )


def test_derivatives_non_uniform_grid() -> None:
    x = np.array([0.0, 1.0, 3.0, 7.0, 15.0, 30.0])
    y = 3.0 * x + 1.0

    res = calculate_derivatives(x, y)

    assert res.d1 == pytest.approx(np.full_like(x, 3.0), abs=1e-3)
    assert res.d2 == pytest.approx(np.zeros_like(x), abs=1e-3)


@pytest.mark.parametrize(
    "sign, attr",
    [(1.0, "max_slope_x"), (-1.0, "min_slope_x")],
    ids=["rising", "falling"],
)
def test_derivatives_step_function(sign: float, attr: str) -> None:
    x = np.linspace(0, 10, 201)
    y = 1.0 / (1.0 + np.exp(-10.0 * sign * (x - 4.5)))

    res = calculate_derivatives(x, y)

    assert getattr(res, attr) == pytest.approx(4.5, abs=0.05)


def test_derivatives_insufficient_points_returns_empty() -> None:
    res = calculate_derivatives([1.0], [5.0])

    assert res.d1.size == 0
    assert res.d2.size == 0
    assert np.isnan(res.max_slope_x)
    assert np.isnan(res.min_slope_x)
    assert res.zero_crossings == []


def test_derivatives_log_transmission_edge() -> None:
    x = np.linspace(0, 10, 201)
    mu = 3.0 / (1.0 + np.exp(-10.0 * (x - 4.5)))
    y_transmission = np.exp(-mu)

    res = calculate_derivatives(x, y_transmission, log=True)

    assert res.min_slope_x == pytest.approx(4.5, abs=0.05)


@pytest.mark.parametrize(
    "y",
    [[1.0, 0.0, 2.0], [1.0, -1.0, 2.0]],
    ids=["zero", "negative"],
)
def test_derivatives_log_non_positive_returns_empty(y: list[float]) -> None:
    res = calculate_derivatives([1.0, 2.0, 3.0], y, log=True)

    assert res.d1.size == 0
    assert np.isnan(res.max_slope_x)


def test_derivatives_multiple_peaks_zero_crossings() -> None:
    x = np.linspace(0, 10, 501)
    y = np.exp(-((x - 3.0) ** 2) / 0.5) + np.exp(-((x - 7.0) ** 2) / 0.5)

    res = calculate_derivatives(x, y)

    assert len(res.zero_crossings) == 3
    assert res.zero_crossings == pytest.approx([3.0, 5.0, 7.0], abs=0.05)


@pytest.mark.parametrize(
    "x, expected",
    [
        ([0.0, 1.0, 2.0, 3.0], [slice(0, 4)]),
        ([3.0, 2.0, 1.0], [slice(0, 3)]),
        ([0.0, 1.0, 2.0, 1.0, 0.0], [slice(0, 3), slice(3, 5)]),
        ([3.0, 2.0, 1.0, 2.0, 3.0], [slice(0, 3), slice(3, 5)]),
        (
            [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0],
            [slice(0, 3), slice(3, 5), slice(5, 7)],
        ),
        ([0.0, 1.0, 1.0, 2.0], [slice(0, 4)]),
        ([0.0, 2.0, 1.0, 3.0], [slice(0, 4)]),
        ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.8, 4.6, 4.4], [slice(0, 6), slice(6, 9)]),
        ([1.0, 1.0, 1.0], [slice(0, 3)]),
        ([5.0], [slice(0, 1)]),
        ([], [slice(0, 0)]),
    ],
    ids=[
        "ascending",
        "descending",
        "up_then_down",
        "down_then_up",
        "multiple_reversals",
        "repeated_point",
        "dip_at_threshold_boundary",
        "gradual_cumulative_reversal",
        "constant",
        "single_point",
        "empty",
    ],
)
def test_monotonic_segments(x: list[float], expected: list[slice]) -> None:
    assert monotonic_segments(x) == expected


@pytest.mark.parametrize(
    "tolerance, expected",
    [(0.5, [slice(0, 5)]), (0.01, [slice(0, 3), slice(3, 4), slice(4, 5)])],
)
def test_monotonic_segments_tolerance(tolerance: float, expected: list[slice]) -> None:
    assert monotonic_segments([0.0, 1.0, 2.0, 1.9, 3.0], tolerance) == expected


def test_derivatives_loop_scan_split_by_direction() -> None:
    forward = np.linspace(-5, 5, 11)
    x = np.concatenate([forward, forward[-2::-1]])
    y = 2.0 * x

    res = calculate_derivatives(x, y)

    assert res.d1 == pytest.approx(np.full_like(x, 2.0))
    assert res.d2 == pytest.approx(np.zeros_like(x), abs=1e-9)


def test_derivatives_loop_scan_zero_crossings_per_segment() -> None:
    forward = np.linspace(-5, 5, 101)
    x = np.concatenate([forward, forward[-2::-1]])
    y = np.exp(-((x - 1.0) ** 2) / 2.0)

    res = calculate_derivatives(x, y)

    assert res.zero_crossings == pytest.approx([1.0, 1.0], abs=0.1)


def test_derivatives_loop_scan_zero_crossing_near_turning_point() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    y = -((x - 3.25) ** 2)

    assert calculate_derivatives(x, y).zero_crossings == pytest.approx([3.5, 3.5])


def test_derivatives_repeated_turning_point_slopes() -> None:
    x = np.array([0.0, 1.0, 2.0, 2.0, 1.0, 0.0])
    res = calculate_derivatives(x, x**2)

    assert res.d1 == pytest.approx([1.0, 2.0, 3.0, 3.0, 2.0, 1.0])


@pytest.mark.parametrize("field", ["d1", "d2"])
def test_derivatives_repeated_turning_point_has_no_nan(field: str) -> None:
    x = np.array([0.0, 1.0, 2.0, 2.0, 1.0, 0.0])
    res = calculate_derivatives(x, x**2)

    assert not np.any(np.isnan(getattr(res, field)))


def test_derivatives_no_zero_crossing_across_turning_point() -> None:
    forward = np.arange(6.0)
    x = np.concatenate([forward, forward[-2::-1]])
    y = np.concatenate([forward, 10.0 - forward[-2::-1]])

    assert calculate_derivatives(x, y).zero_crossings == []


@pytest.mark.parametrize(
    "x, nan_idx",
    [
        ([0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0], []),
        ([0.0, 1.0, 2.0, 3.0, 2.0, 1.0], []),
        ([0.0, 1.0, 2.0, 3.0, 2.0], [4]),
    ],
    ids=["return_of_three", "return_of_two_plus_apex", "return_of_one_plus_apex"],
)
def test_derivatives_short_segment_is_nan(x: list[float], nan_idx: list[int]) -> None:
    res = calculate_derivatives(x, x)
    assert [i for i, v in enumerate(res.d1) if np.isnan(v)] == nan_idx


@pytest.mark.parametrize(
    "x, idx, expected",
    [
        pytest.param(
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 2.0, 0.0],
            [9, 10],
            [4.0, 2.0],
            id="coarse_return_sweep",
        ),
        pytest.param(
            [0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            [5],
            [6.0],
            id="first_return_point_central",
        ),
        pytest.param(
            [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0],
            [3, 4, 5, 6],
            [2.0, 1.0, 2.0, 3.0],
            id="zigzag_later_sweeps",
        ),
    ],
)
def test_derivatives_later_sweeps_include_turning_point(
    x: list[float], idx: list[int], expected: list[float]
) -> None:
    x_arr = np.asarray(x)
    res = calculate_derivatives(x_arr, x_arr**2)
    assert res.d1[idx] == pytest.approx(expected)


def test_derivatives_all_segments_too_short_returns_empty() -> None:
    res = calculate_derivatives([0.0, 1.0, 0.0, 1.0], [1.0, 2.0, 1.0, 2.0])

    assert res.d1.size == 0
    assert np.isnan(res.max_slope_x)


def test_derivatives_readback_jitter_has_no_nan() -> None:
    x = [0.0, 1.0, 2.0, 1.999, 3.0, 4.0, 5.0, 4.9999, 6.0]
    res = calculate_derivatives(x, [2.0 * v for v in x])

    assert not np.any(np.isnan(res.d1))


REPEATED_X_CASES = [
    pytest.param(
        [1.0, 2.0, 3.0, 3.0, 4.0, 5.0],
        [1.0, 2.0, 3.0, 3.0, 4.0, 5.0],
        [2, 3],
        (1.0, 1.0),
        id="middle_zero_over_zero",
    ),
    pytest.param(
        [1.0, 2.0, 3.0, 3.0, 4.0, 5.0],
        [0.0, 2.0, 4.0, 10.0, 11.0, 12.0],
        [2, 3],
        (1.0, 4.0),
        id="middle_nonzero_over_zero",
    ),
    pytest.param(
        [1.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0, 1],
        (2.0, 2.0),
        id="start_of_sweep",
    ),
    pytest.param(
        [0.0, 1.0, 2.0, 3.0, 3.0],
        [0.0, 2.0, 3.0, 3.5, 9.0],
        [3, 4],
        (0.0, 2.0),
        id="end_of_sweep",
    ),
]


@pytest.mark.parametrize("field", ["d1", "d2"])
@pytest.mark.parametrize("x, y, nan_idx, slopes", REPEATED_X_CASES)
def test_derivatives_repeated_x_has_no_inf(
    x: list[float],
    y: list[float],
    nan_idx: list[int],
    slopes: tuple[float, float],
    field: str,
) -> None:
    assert not np.any(np.isinf(getattr(calculate_derivatives(x, y), field)))


@pytest.mark.parametrize("x, y, nan_idx, slopes", REPEATED_X_CASES)
def test_derivatives_repeated_x_marks_undefined_points_nan(
    x: list[float], y: list[float], nan_idx: list[int], slopes: tuple[float, float]
) -> None:
    res = calculate_derivatives(x, y)
    assert [i for i, v in enumerate(res.d1) if np.isnan(v)] == nan_idx


@pytest.mark.parametrize("x, y, nan_idx, slopes", REPEATED_X_CASES)
def test_derivatives_repeated_x_slopes_ignore_undefined_points(
    x: list[float], y: list[float], nan_idx: list[int], slopes: tuple[float, float]
) -> None:
    res = calculate_derivatives(x, y)
    assert (res.max_slope_x, res.min_slope_x) == slopes
