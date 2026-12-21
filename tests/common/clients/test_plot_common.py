from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from sm_bluesky.common.clients.plot_common import (
    FitCurve,
    LinePlan,
    PlotMode,
    active_fields,
    analysis_signature,
    contour_points,
    derivative_axis_label,
    fit_curve_label,
    fit_curve_xy,
    fit_metrics,
    format_fit_line,
    has_positive_number,
    latest_scan,
    n_points,
    ordered_scans,
    parse_mode,
    plan_lines,
    positive_range,
    resolve_2d_fields,
    title_notes,
    x_values,
)
from sm_bluesky.common.clients.scan_models import (
    POINT_NUMBER,
    FitSummary,
    ScanMeta,
    ScanRecord,
)

NAN = float("nan")
ALL_ON = dict.fromkeys(FitCurve, True)
ALL_OFF = dict.fromkeys(FitCurve, False)
AXIS_META = ScanMeta(start={"hints": {"dimensions": [[["m"], "primary"]]}})


def _summary(y: str = "det", x: str = "m", **changes: Any) -> FitSummary:
    base = FitSummary(
        x=x,
        y=y,
        gaussian=[3.0, 1.0, 2.0],
        d1=[0.5, 0.0, -0.5],
        d2=[-1.0, -1.0, -1.0],
        centre=1.0,
        fwhm=2.0,
        height=3.0,
        amplitude=4.0,
        sigma=0.8,
        com=1.1,
        zero_crossing=[1.0],
        max_slope_x=0.0,
        min_slope_x=2.0,
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("1d", PlotMode.LINE_1D),
        ("line", PlotMode.LINE_1D),
        ("2D", PlotMode.GRID_2D),
        ("grid", PlotMode.GRID_2D),
        ("heatmap", PlotMode.GRID_2D),
        ("contour", PlotMode.CONTOUR_2D),
        ("2D Contour", PlotMode.CONTOUR_2D),
        (PlotMode.GRID_2D, PlotMode.GRID_2D),
    ],
)
def test_parse_mode(mode: str, expected: PlotMode):
    assert parse_mode(mode) is expected


def test_parse_mode_unknown_raises():
    with pytest.raises(
        ValueError, match=r"Unknown plot mode '3d'; choose from '1d', .*'1D Line'"
    ):
        parse_mode("3d")


@pytest.mark.parametrize(
    "values, expected",
    [
        (True, False),
        (3, True),
        (-1.0, False),
        (np.float32(2.0), True),
        ([0, [-1, (2,)]], True),
        (np.array([-1.0, 0.0]), False),
        ("5", False),
    ],
)
def test_has_positive_number(values: Any, expected: bool):
    assert has_positive_number(values) is expected


@pytest.mark.parametrize(
    "data, expected", [({}, 0), ({"a": [1, 2]}, 2), ({"": [1]}, 0)]
)
def test_n_points(data: dict, expected: int):
    assert n_points(data) == expected


@pytest.mark.parametrize(
    "x_field, expected",
    [("m", [5, 6]), ("missing", [1, 2]), (POINT_NUMBER, [1, 2])],
)
def test_x_values(x_field: str, expected: list):
    assert list(x_values({"m": [5, 6], "det": [1, 2]}, x_field)) == expected


@pytest.mark.parametrize(
    "fields, chosen, expected",
    [
        ([], ("a", "b", "c"), (None, None, None)),
        (["a", "b", "c"], (None, None, None), ("a", "b", "c")),
        (["a", "b"], (None, None, None), ("a", "b", "b")),
        ([POINT_NUMBER, "a"], (None, None, None), ("a", "a", "a")),
        ([POINT_NUMBER], (None, None, None), (POINT_NUMBER,) * 3),
        (["a", "b", "c"], ("c", "x", "a"), ("c", "b", "a")),
    ],
)
def test_resolve_2d_fields(fields: list[str], chosen: tuple, expected: tuple):
    assert resolve_2d_fields(fields, *chosen) == expected


GRID_DIMS = {"hints": {"dimensions": [[["y"], "primary"], [["x"], "primary"]]}}


NO_PICKS = (None, None, None)


@pytest.mark.parametrize(
    "fields, start, picks, expected",
    [
        pytest.param(
            ["det", "x", "y"], GRID_DIMS, NO_PICKS, ("x", "y", "det"), id="hinted_dims"
        ),
        pytest.param(
            ["det", "x-user_readback", "y-user_readback"],
            {"motors": ["y", "x"]},
            NO_PICKS,
            ("det", "x-user_readback", "y-user_readback"),
            id="motors_without_dimensions_positional",
        ),
        pytest.param(
            ["mon", "det", "x", "y"],
            {**GRID_DIMS, "detectors": ["det"]},
            NO_PICKS,
            ("x", "y", "det"),
            id="z_prefers_detector",
        ),
        pytest.param(
            ["det", "x", "y"],
            {"hints": {"dimensions": [[["x"], "primary"]]}},
            NO_PICKS,
            ("det", "x", "y"),
            id="one_axis_positional",
        ),
        pytest.param(
            ["det", "x", "y"], {}, NO_PICKS, ("det", "x", "y"), id="no_metadata"
        ),
        pytest.param(["x", "y"], GRID_DIMS, NO_PICKS, ("x", "y", "y"), id="no_z_left"),
        pytest.param(
            ["det", "x", "y"],
            GRID_DIMS,
            ("y", None, None),
            ("y", "x", "det"),
            id="x_pick_takes_y_default",
        ),
        pytest.param(
            ["det", "x", "y"],
            GRID_DIMS,
            (None, "x", None),
            ("y", "x", "det"),
            id="y_pick_takes_x_default",
        ),
        pytest.param(
            ["det", "x", "y"],
            GRID_DIMS,
            (None, None, "x"),
            ("y", "det", "x"),
            id="z_pick_takes_x_default",
        ),
        pytest.param(
            ["a", "b", "c"], {}, ("b", None, None), ("b", "a", "c"), id="positional_x"
        ),
        pytest.param(
            ["a", "b", "c"], {}, (None, "a", None), ("b", "a", "c"), id="positional_y"
        ),
        pytest.param(
            ["a", "b", "c"], {}, (None, None, "a"), ("b", "c", "a"), id="positional_z"
        ),
    ],
)
def test_resolve_2d_fields_from_scan_metadata(
    fields: list[str],
    start: dict,
    picks: tuple[str | None, str | None, str | None],
    expected: tuple,
):
    record = ScanRecord(data={f: [] for f in fields}, meta=ScanMeta(start=start))
    x, y, z = picks
    assert resolve_2d_fields(fields, x, y, z, record) == expected


@pytest.mark.parametrize(
    "kind, log_df, expected",
    [
        (FitCurve.GAUSSIAN, False, "Gaussian fit of det"),
        (FitCurve.GAUSSIAN, True, "Gaussian fit of det"),
        (FitCurve.D1, False, "d/dx of det"),
        (FitCurve.D2, False, "d²/dx² of det"),
        (FitCurve.D1, True, "d ln(det)/dx"),
        (FitCurve.D2, True, "d² ln(det)/dx²"),
    ],
)
def test_fit_curve_label(kind: FitCurve, log_df: bool, expected: str):
    assert fit_curve_label(kind, _summary(log_df=log_df)) == expected


@pytest.mark.parametrize(
    "kind, summary, x_vals, expected",
    [
        pytest.param(
            FitCurve.GAUSSIAN,
            _summary(),
            [2, 0, 1, 9],
            ([0.0, 1.0, 2.0], [1.0, 2.0, 3.0]),
            id="gaussian_sorted_by_x",
        ),
        pytest.param(
            FitCurve.D1, _summary(), [2, 0], ([2, 0], [0.5, 0.0]), id="derivative_order"
        ),
        pytest.param(FitCurve.D2, _summary(d2=[]), [1, 2], None, id="empty_curve"),
    ],
)
def test_fit_curve_xy(
    kind: FitCurve, summary: FitSummary, x_vals: list[float], expected: Any
):
    xy = fit_curve_xy(kind, summary, x_vals)
    assert (None if xy is None else (list(xy[0]), list(xy[1]))) == expected


@pytest.mark.parametrize(
    "log_dfs, shown, expected",
    [
        ([False], [FitCurve.D1], "d/d(m)"),
        ([False], [FitCurve.D1, FitCurve.D2], "d/d(m), d²/d(m)²"),
        ([True, True], [FitCurve.D2], "d² ln(y)/d(m)²"),
        ([True, False], [FitCurve.D1, FitCurve.D2], "derivatives (see legend)"),
        ([], [FitCurve.D1], "d/d(m)"),
    ],
)
def test_derivative_axis_label(
    log_dfs: list[bool], shown: list[FitCurve], expected: str
):
    fits = [_summary(log_df=flag) for flag in log_dfs]
    assert derivative_axis_label("m", fits, shown) == expected


@pytest.mark.parametrize(
    "states, summary, expected",
    [
        pytest.param(ALL_OFF, _summary(), "Scan 1, det vs m\n  COM=1.1", id="com_only"),
        pytest.param(
            {FitCurve.GAUSSIAN: True},
            _summary(),
            "Scan 1, det vs m\n  centre=1, FWHM=2, height=3, amplitude=4\n  COM=1.1",
            id="gaussian",
        ),
        pytest.param(
            {FitCurve.D2: True},
            _summary(),
            "Scan 1, det vs m\n  max_slope_x=0, min_slope_x=2\n  COM=1.1",
            id="derivative",
        ),
        pytest.param(ALL_ON, _summary(com=NAN, d1=[], d2=[], gaussian=[]), None),
    ],
)
def test_format_fit_line(
    states: dict[FitCurve, bool], summary: FitSummary, expected: str | None
):
    assert format_fit_line("1", summary, states) == expected


@pytest.mark.parametrize(
    "n_fits, expected_len, last",
    [
        (3, 3, "Scan 2, det vs m\n  COM=1.1"),
        (5, 4, "+2 more (see scans[...].analysis)"),
    ],
)
def test_fit_metrics_capped(n_fits: int, expected_len: int, last: str):
    lines = fit_metrics([(str(i), _summary()) for i in range(n_fits)], ALL_OFF)
    assert (len(lines), lines[-1]) == (expected_len, last)


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({}, ""),
        (
            {"missing_x_scans": ["1", "2"]},
            f" (scan 1, 2 missing 'm'; using {POINT_NUMBER})",
        ),
        ({"other_fit_xs": {"t"}}, " (select X 't' to show fits)"),
        ({"other_fit_xs": {"u", "t"}}, " (fits use different X axes: t, u)"),
        ({"failed_gaussians": ["1 det"]}, " (Gaussian fit failed: 1 det)"),
        (
            {"failed_gaussians": ["1 det", "2 det"]},
            " (Gaussian fit failed for 2 channels)",
        ),
    ],
)
def test_title_notes(changes: dict, expected: str):
    plan = replace(LinePlan(selected_x="m", x_choice="m"), **changes)
    assert title_notes(plan) == expected


def test_title_notes_custom_hint():
    plan = LinePlan(selected_x="m", x_choice="m", other_fit_xs={"t"})
    assert title_notes(plan, "x={x}") == " (x=t)"


@pytest.mark.parametrize(
    "zs, expected",
    [
        ([-1.0, 0.0], None),
        ([2.0, -1.0, 8.0], (2.0, 8.0)),
        ([5.0, 5.0], (4.5, 5.5)),
    ],
)
def test_positive_range(zs: list[float], expected: tuple | None):
    assert positive_range(zs) == pytest.approx(expected)


@pytest.mark.parametrize(
    "zs, positive_only, expected_len",
    [
        ([1.0, 2.0, 3.0], False, 3),
        ([1.0, 1.0, 1.0], False, None),
        ([1.0, 2.0], False, None),
        ([-1.0, 2.0, 3.0, 4.0], True, 3),
        ([-1.0, 2.0, 3.0], True, None),
    ],
)
def test_contour_points(zs: list[float], positive_only: bool, expected_len: Any):
    xs = [float(i) for i in range(len(zs))]
    pts = contour_points(xs, list(xs), zs, positive_only)
    assert (None if pts is None else len(pts[2])) == expected_len


@pytest.fixture
def line_scans() -> dict[str, ScanRecord]:
    return {
        "1": ScanRecord(
            data={"m": [1.0, 2.0, 3.0], "det": [0.0, -1.0, 0.0]},
            analysis={"det": _summary(gaussian=[])},
        ),
        "2": ScanRecord(
            data={"t": [1.0, 2.0], "det": [4.0, 5.0, 6.0]},
            analysis={"det": _summary(x="t")},
        ),
    }


def test_plan_lines_falls_back_to_point_number(line_scans: dict[str, ScanRecord]):
    plan = plan_lines(line_scans, ["1", "2"], ["det"], "m", ALL_OFF)
    assert (plan.x_choice, plan.missing_x_scans) == (POINT_NUMBER, ["2"])


def test_plan_lines_ignores_scans_without_data(line_scans: dict[str, ScanRecord]):
    line_scans["3"] = ScanRecord()
    plan = plan_lines(line_scans, ["1", "3"], ["det"], "m", ALL_OFF)
    assert (plan.x_choice, plan.missing_x_scans) == ("m", [])


def test_plan_lines_truncates_to_shortest(line_scans: dict[str, ScanRecord]):
    plan = plan_lines(line_scans, ["2"], ["det"], "t", ALL_OFF)
    assert (list(plan.series[0].x), list(plan.series[0].y)) == ([1.0, 2.0], [4, 5])


@pytest.mark.parametrize(
    "states, x, expected",
    [
        pytest.param(ALL_OFF, "m", ([], set(), []), id="fits_off"),
        pytest.param(ALL_ON, "m", ([], {"m", "t"}, []), id="missing_x"),
        pytest.param(
            {FitCurve.GAUSSIAN: True}, POINT_NUMBER, ([], {"m", "t"}, []), id="other"
        ),
    ],
)
def test_plan_lines_fit_matching(
    line_scans: dict[str, ScanRecord],
    states: dict[FitCurve, bool],
    x: str,
    expected: tuple,
):
    plan = plan_lines(line_scans, ["1", "2"], ["det"], x, states)
    assert (plan.fitted, plan.other_fit_xs, plan.failed_gaussians) == expected


def test_plan_lines_attaches_matching_fit(line_scans: dict[str, ScanRecord]):
    plan = plan_lines(line_scans, ["1"], ["det", "missing"], "m", ALL_ON)
    assert (
        plan.series[0].summary,
        plan.fitted,
        plan.failed_gaussians,
        plan.y_labels,
    ) == (
        line_scans["1"].analysis["det"],
        [("1", line_scans["1"].analysis["det"])],
        ["1 det"],
        ["det"],
    )


def test_plan_lines_failed_gaussian_only_is_not_fitted(
    line_scans: dict[str, ScanRecord],
):
    plan = plan_lines(line_scans, ["1"], ["det"], "m", {FitCurve.GAUSSIAN: True})
    assert (plan.fitted, plan.failed_gaussians) == ([], ["1 det"])


@pytest.mark.parametrize(
    "scan_ids, log_scale, expected",
    [(["1"], True, False), (["1", "2"], True, True), (["2"], False, False)],
)
def test_plan_lines_has_positive(
    line_scans: dict[str, ScanRecord],
    scan_ids: list[str],
    log_scale: bool,
    expected: bool,
):
    plan = plan_lines(line_scans, scan_ids, ["det"], POINT_NUMBER, ALL_OFF, log_scale)
    assert plan.has_positive is expected


SCAN_IDS = [str(i) for i in range(12)]


@pytest.mark.parametrize(
    "active, expected",
    [(set(), None), ({"3", "1"}, "3"), ({"1", "gone"}, "gone")],
)
def test_latest_scan(active: set[str], expected: str | None):
    assert latest_scan(SCAN_IDS, active) == expected


def test_ordered_scans():
    assert ordered_scans(SCAN_IDS, {"5", "2"}) == ["2", "5"]


def test_active_fields(line_scans: dict[str, ScanRecord]):
    assert active_fields(line_scans, ["1", "2"]) == ["det", "m", "t"]


def test_analysis_signature(line_scans: dict[str, ScanRecord]):
    assert analysis_signature(line_scans, ["2"]) == (
        ("2", "det", line_scans["2"].analysis["det"]),
    )
