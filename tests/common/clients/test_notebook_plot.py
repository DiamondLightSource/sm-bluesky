import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, cast
from unittest.mock import ANY, MagicMock, call, patch

import numpy as np
import plotly.graph_objects as go
import pytest

from sm_bluesky.common.clients.notebook_plot import (
    PLOT_CONFIG,
    PLOTLY_MIME,
    NotebookPlot,
    _colourbar,
    default_x,
    figure_bundle,
    parse_fits,
    scan_label,
)
from sm_bluesky.common.clients.plot_common import FitCurve
from sm_bluesky.common.clients.scan_models import (
    POINT_NUMBER,
    FitSummary,
    ScanMeta,
    ScanRecord,
)

X = [-2.0, -1.0, 0.0, 1.0, 2.0]
DET = [1.0, 5.0, 20.0, 5.0, 1.0]
STEP_META = ScanMeta(
    start={
        "plan_name": "step_scan",
        "detectors": ["det"],
        "hints": {"dimensions": [[["m"], "primary"]]},
    }
)
AXIS_META = ScanMeta(start={"hints": {"dimensions": [[["m"], "primary"]]}})
GRID_X = [0.0, 1.0, 2.0] * 3
GRID_Y = [0.0] * 3 + [1.0] * 3 + [2.0] * 3
GRID_Z = [float(i + 1) for i in range(9)]
GRID_DATA = {"x": GRID_X, "y": GRID_Y, "z": [1.0, 10.0, 100.0] * 3}
SCATTERED_DATA = {"x": [0.0, 0.3, 0.7], "y": [0.1, 0.5, 0.9], "z": [1.0, 10.0, 100.0]}


def _summary(**changes: Any) -> FitSummary:
    base = FitSummary(
        x="m",
        y="det",
        gaussian=[v + 0.5 for v in DET],
        d1=[1.0] * 5,
        d2=[0.0] * 5,
        centre=0.0,
        fwhm=1.5,
        height=19.0,
        amplitude=30.0,
        sigma=0.64,
        com=0.1,
        zero_crossing=[0.0],
        max_slope_x=-1.0,
        min_slope_x=1.0,
    )
    return replace(base, **changes)


def _line_record(**analysis: FitSummary) -> ScanRecord:
    return ScanRecord(
        data={"m": list(X), "det": list(DET), "mon": [3.0] * 5},
        analysis=dict(analysis),
        meta=STEP_META,
    )


@pytest.fixture
def scans() -> dict[str, ScanRecord]:
    return {"1": _line_record(det=_summary()), "2": _line_record(det=_summary())}


@pytest.fixture
def grid_scans() -> dict[str, ScanRecord]:
    return {
        "g": ScanRecord(
            data={"x": list(GRID_X), "y": list(GRID_Y), "det": list(GRID_Z)},
            meta=ScanMeta(start={"plan_name": "grid_scan"}),
        )
    }


@pytest.fixture
def mock_display() -> Iterator[MagicMock]:
    with patch("IPython.display.display") as display:
        yield display


@pytest.fixture
def mock_secho() -> Iterator[MagicMock]:
    with patch("sm_bluesky.common.clients.notebook_plot.click.secho") as secho:
        yield secho


def _plot(source: dict[str, ScanRecord], *args: Any, **kwargs: Any) -> NotebookPlot:
    return NotebookPlot(source, *args, show=False, **kwargs)


def _traces(fig: go.Figure) -> list[Any]:
    return list(cast(Any, fig).data)


def _data_traces(fig: go.Figure) -> list[Any]:
    return [t for t in _traces(fig) if t.uid.count("|") == 1]


def _trace(fig: go.Figure, uid: str) -> Any:
    return next(t for t in _traces(fig) if t.uid == uid)


def test_follows_latest_scan_by_default(scans: dict[str, ScanRecord]):
    fig = _plot(scans).build_figure()
    assert [t.uid for t in _data_traces(fig)] == ["2|det"]


@pytest.mark.parametrize(
    "requested, expected",
    [
        pytest.param(1, ["1"], id="int_id_matches_str_key"),
        pytest.param(["2", "1"], ["1", "2"], id="scan_order"),
        pytest.param(("1",), ["1"], id="tuple"),
        pytest.param({"1": None}.keys(), ["1"], id="dict_keys"),
        pytest.param(np.array([2, 1]), ["1", "2"], id="ndarray"),
        pytest.param(np.int64(2), ["2"], id="numpy_int"),
        pytest.param((s for s in ["1", "2"]), ["1", "2"], id="generator"),
    ],
)
def test_explicit_scans(
    scans: dict[str, ScanRecord], requested: Any, expected: list[str]
):
    assert _plot(scans, requested).displayed_scans() == expected


def test_missing_scans_warn(scans: dict[str, ScanRecord], mock_secho: MagicMock):
    plot = _plot(scans, ["1", "9", "10"])
    assert (plot.displayed_scans(), mock_secho.call_args_list) == (
        ["1"],
        [call("Scan(s) not found: 9, 10", fg="red")],
    )


def test_legend_groups_name_scan_and_plan(scans: dict[str, ScanRecord]):
    trace = _trace(_plot(scans, "1").build_figure(), "1|det")
    assert (trace.legendgroup, trace.legendgrouptitle.text, trace.name) == (
        "1",
        "Scan 1 (step_scan)",
        "det",
    )


@pytest.mark.parametrize(
    "x, expected_x",
    [
        pytest.param(None, "m", id="auto_uses_fit_x"),
        pytest.param("mon", "mon", id="explicit"),
        pytest.param(POINT_NUMBER, POINT_NUMBER, id="point_number"),
    ],
)
def test_x_axis_choice(scans: dict[str, ScanRecord], x: str | None, expected_x: str):
    fig = _plot(scans, x=x).build_figure()
    assert fig.layout.xaxis.title.text == expected_x


def test_missing_x_falls_back_to_point_number(scans: dict[str, ScanRecord]):
    scans["3"] = ScanRecord(data={"det": [1.0, 2.0]})
    fig = _plot(scans, ["1", "3"], x="m").build_figure()
    assert (
        fig.layout.xaxis.title.text,
        list(_trace(fig, "3|det").x),
        fig.layout.title.text,
    ) == (POINT_NUMBER, [1, 2], f"Live Plot (scan 3 missing 'm'; using {POINT_NUMBER})")


@pytest.mark.parametrize(
    "y, expected_uids, ylabel, title",
    [
        pytest.param(None, ["1|det"], "det", "Live Plot", id="default_y"),
        pytest.param("mon", ["1|mon"], "mon", "Live Plot", id="single"),
        pytest.param(
            ["det", "mon"], ["1|det", "1|mon"], "det, mon", "Live Plot", id="multi"
        ),
        pytest.param(["dett"], [], "", "Live Plot (no data for 'dett')", id="absent"),
        pytest.param(
            ["a", "b"], [], "", "Live Plot (no data for 'a', 'b')", id="all_absent"
        ),
        pytest.param(["det", "a"], ["1|det"], "det", "Live Plot", id="one_absent"),
    ],
)
def test_y_channels(
    scans: dict[str, ScanRecord],
    y: Any,
    expected_uids: list[str],
    ylabel: str,
    title: str,
):
    fig = _plot(scans, "1", y=y).build_figure()
    assert (
        [t.uid for t in _data_traces(fig)],
        fig.layout.yaxis.title.text,
        fig.layout.title.text,
    ) == (expected_uids, ylabel, title)


@pytest.mark.parametrize(
    "x, y",
    [(None, None), ("m", "det"), ("missing", ["absent"])],
)
def test_waiting_for_first_point(x: str | None, y: Any):
    source = {"1": ScanRecord(meta=STEP_META)}
    fig = _plot(source, x=x, y=y).build_figure()
    assert fig.layout.title.text == "Scan 1 (step_scan): waiting for data"


def test_no_scans_gives_empty_figure():
    fig = _plot({}).build_figure()
    assert (len(_traces(fig)), fig.layout.title.text) == (0, "Live Plot")


@pytest.mark.parametrize(
    "fits, expected_visible",
    [
        pytest.param(None, set(), id="all_hidden"),
        pytest.param(True, set(FitCurve), id="all_shown"),
        pytest.param("d1", {FitCurve.D1}, id="one_shown"),
    ],
)
def test_fit_traces_toggle_from_legend(
    scans: dict[str, ScanRecord], fits: Any, expected_visible: set[FitCurve]
):
    fig = _plot(scans, "1", fits=fits).build_figure()
    visible = {kind: _trace(fig, f"1|det|{kind.name}").visible for kind in FitCurve}
    assert visible == {
        kind: True if kind in expected_visible else "legendonly" for kind in FitCurve
    }


@pytest.mark.parametrize(
    "kind, yaxis, dash",
    [
        (FitCurve.GAUSSIAN, "y", "dash"),
        (FitCurve.D1, "y2", "dot"),
        (FitCurve.D2, "y2", "dashdot"),
    ],
)
def test_fit_trace_style(
    scans: dict[str, ScanRecord], kind: FitCurve, yaxis: str, dash: str
):
    fig = _plot(scans, "1").build_figure()
    data, fit = _trace(fig, "1|det"), _trace(fig, f"1|det|{kind.name}")
    assert (fit.yaxis, fit.line.dash, fit.line.color) == (yaxis, dash, data.line.color)


def test_derivative_axis_title(scans: dict[str, ScanRecord]):
    layout = _plot(scans, "1").build_figure().layout
    assert (layout.yaxis2.title.text, layout.yaxis2.overlaying) == (
        "d/d(m), d²/d(m)²",
        "y",
    )


@pytest.mark.parametrize(
    "fits, expected",
    [
        pytest.param(None, (False, None), id="derivatives_hidden"),
        pytest.param("gaussian", (False, None), id="gaussian_only"),
        pytest.param("d2", (True, 1.1), id="derivative_shown"),
    ],
)
def test_derivative_axis_shown_with_visible_derivative(
    scans: dict[str, ScanRecord], fits: Any, expected: tuple
):
    layout = _plot(scans, "1", fits=fits).build_figure().layout
    assert (layout.yaxis2.visible, layout.legend.x) == expected


def test_no_derivative_axis_without_derivatives(scans: dict[str, ScanRecord]):
    scans["1"].analysis["det"] = _summary(d1=[], d2=[])
    layout = _plot(scans, "1").build_figure().to_dict()["layout"]
    assert ("yaxis2" in layout, "x" in layout["legend"]) == (False, False)


def test_fit_metrics_in_legend_title(scans: dict[str, ScanRecord]):
    title = _plot(scans, "1").build_figure().layout.legend.title.text
    assert title == (
        "Scan 1, det vs m<br>&nbsp;&nbsp;centre=0, FWHM=1.5, height=19, "
        "amplitude=30<br>&nbsp;&nbsp;max_slope_x=-1, min_slope_x=1"
        "<br>&nbsp;&nbsp;COM=0.1"
    )


def test_fits_hidden_on_other_x_with_hint(scans: dict[str, ScanRecord]):
    fig = _plot(scans, "1", x="mon").build_figure()
    assert ([t.uid for t in _traces(fig)], fig.layout.title.text) == (
        ["1|det"],
        "Live Plot (use plot(x='m') to show fits)",
    )


@pytest.mark.parametrize(
    "fits, expected_title",
    [
        (None, "Live Plot"),
        ("d1", "Live Plot"),
        ("gaussian", "Live Plot (Gaussian fit failed: 1 det)"),
    ],
)
def test_failed_gaussian_noted_when_requested(
    scans: dict[str, ScanRecord], fits: Any, expected_title: str
):
    scans["1"].analysis["det"] = _summary(gaussian=[])
    fig = _plot(scans, "1", fits=fits).build_figure()
    assert fig.layout.title.text == expected_title


@pytest.mark.parametrize(
    "log, values, expected",
    [
        (False, DET, "linear"),
        (True, DET, "log"),
        (True, [0.0, -1.0, 0.0, -2.0, 0.0], "linear"),
    ],
)
def test_log_y_axis(log: bool, values: list[float], expected: str):
    source = {"1": ScanRecord(data={"m": list(X), "det": list(values)})}
    fig = _plot(source, y="det", log=log).build_figure()
    assert fig.layout.yaxis.type == expected


@pytest.mark.parametrize(
    "scan_ids, x, y, expected",
    [
        (None, None, None, "1D Line|m|det|2"),
        (["1", "2"], "mon", None, "1D Line|mon|det|1,2"),
        (None, None, ["mon", "det"], "1D Line|m|mon,det|2"),
    ],
)
def test_uirevision_tracks_scans_axes_and_channels(
    scans: dict[str, ScanRecord], scan_ids: Any, x: Any, y: Any, expected: str
):
    fig = _plot(scans, scan_ids, x=x, y=y).build_figure()
    assert fig.layout.uirevision == expected


def test_2d_without_scans():
    fig = _plot({}, mode="2d").build_figure()
    assert (fig.layout.title.text, len(_traces(fig))) == (
        "2D Grid: no scan selected",
        0,
    )


def test_2d_waiting_for_data():
    fig = _plot({"g": ScanRecord(data={"x": [], "y": [], "z": []})}, mode="2d")
    assert fig.build_figure().layout.title.text == "Scan g: waiting for data"


@pytest.mark.parametrize(
    "mode, trace_type",
    [("grid", go.Heatmap), ("contour", go.Contour)],
)
def test_2d_traces(grid_scans: dict[str, ScanRecord], mode: str, trace_type: type):
    fig = _plot(grid_scans, mode=mode, x="x", y=["y"], z="det").build_figure()
    (trace,) = _traces(fig)
    assert (
        type(trace),
        fig.layout.title.text,
        fig.layout.xaxis.title.text,
        fig.layout.yaxis.title.text,
        trace.colorbar.title.text,
    ) == (trace_type, "Scan g (grid_scan): det", "x", "y", "det")


@pytest.mark.parametrize(
    "fields, expected_title",
    [
        pytest.param(
            {"x": "xx"}, "Scan g (grid_scan): det (no 'xx'; showing 'x')", id="x"
        ),
        pytest.param(
            {"y": ["yy"]}, "Scan g (grid_scan): det (no 'yy'; showing 'y')", id="y"
        ),
        pytest.param(
            {"z": "dett"},
            "Scan g (grid_scan): det (no 'dett'; showing 'det')",
            id="z",
        ),
        pytest.param(
            {"x": "xx", "z": "dett"},
            "Scan g (grid_scan): det (no 'xx'; showing 'x') (no 'dett'; showing 'det')",
            id="x_and_z",
        ),
        pytest.param(
            {"x": "x", "y": "y", "z": "det"}, "Scan g (grid_scan): det", id="valid"
        ),
    ],
)
def test_2d_notes_substituted_channels(
    grid_scans: dict[str, ScanRecord], fields: dict[str, Any], expected_title: str
):
    fig = _plot(grid_scans, mode="2d", **fields).build_figure()
    assert fig.layout.title.text == expected_title


def test_2d_waiting_for_data_notes_substituted_channel():
    record = ScanRecord(data={"x": [], "y": [], "z": []})
    fig = _plot({"g": record}, mode="2d", z="zz").build_figure()
    assert fig.layout.title.text == "Scan g: waiting for data (no 'zz'; showing 'z')"


@pytest.mark.parametrize("mode", ["grid", "contour"])
def test_2d_defaults_follow_scan_axes_with_detector_first(mode: str):
    record = ScanRecord(
        data={"det": list(GRID_Z), "x": list(GRID_X), "y": list(GRID_Y)},
        meta=ScanMeta(
            start={
                "plan_name": "grid_scan",
                "hints": {"dimensions": [[["y"], "primary"], [["x"], "primary"]]},
            }
        ),
    )
    fig = _plot({"g": record}, mode=mode).build_figure()
    assert (
        fig.layout.xaxis.title.text,
        fig.layout.yaxis.title.text,
        fig.layout.title.text,
    ) == ("x", "y", "Scan g (grid_scan): det")


def test_2d_defaults_and_uirevision(grid_scans: dict[str, ScanRecord]):
    layout = _plot(grid_scans, mode="2d").build_figure().layout
    assert layout.uirevision == "2D Grid|g|x|y|det"


def test_heatmap_uses_cell_edges(grid_scans: dict[str, ScanRecord]):
    (trace,) = _traces(_plot(grid_scans, mode="2d", z="det").build_figure())
    assert (list(trace.x), list(trace.y), trace.z[2][2]) == (
        [-0.5, 0.5, 1.5, 2.5],
        [-0.5, 0.5, 1.5, 2.5],
        9.0,
    )


@pytest.mark.parametrize("mode", ["grid", "contour"])
def test_2d_log_colour_bar_labels_powers_of_ten(
    grid_scans: dict[str, ScanRecord], mode: str
):
    grid_scans["g"].data["det"] = [1.0, 10.0, -1.0, 100.0, 1.0, 10.0, 100.0, 1.0, 10.0]
    (trace,) = _traces(_plot(grid_scans, mode=mode, z="det", log=True).build_figure())
    assert (
        trace.colorbar.title.text,
        list(trace.colorbar.tickvals),
        list(trace.colorbar.ticktext),
    ) == ("det", [0, 1, 2], ["10<sup>0</sup>", "10<sup>1</sup>", "10<sup>2</sup>"])


def test_heatmap_log_values(grid_scans: dict[str, ScanRecord]):
    grid_scans["g"].data["det"] = [10.0, 100.0, -1.0] * 3
    (trace,) = _traces(_plot(grid_scans, mode="2d", z="det", log=True).build_figure())
    first_row = list(trace.z[0])
    assert (first_row[:2], math.isnan(first_row[2])) == ([1.0, 2.0], True)


@pytest.mark.parametrize(
    "mode, data, max_value",
    [
        pytest.param("grid", GRID_DATA, 100.0, id="heatmap"),
        pytest.param("contour", GRID_DATA, 100.0, id="contour"),
        pytest.param("grid", SCATTERED_DATA, 100.0, id="scatter_fallback"),
    ],
)
def test_log_hover_shows_real_values(
    mode: str, data: dict[str, list[float]], max_value: float
):
    plot = _plot({"s": ScanRecord(data=data)}, mode=mode, x="x", y="y", z="z", log=True)
    (trace,) = _traces(plot.build_figure())
    assert (
        trace.hovertemplate,
        pytest.approx(float(np.nanmax(np.asarray(trace.customdata)))),
    ) == (
        "x: %{x}<br>y: %{y}<br>z: %{customdata:.4g}<extra></extra>",
        max_value,
    )


@pytest.mark.parametrize(
    "mode, expected_type",
    [
        pytest.param("grid", "heatmap", id="heatmap_positive_overwritten"),
        pytest.param("contour", "scatter", id="contour_single_positive"),
    ],
)
def test_log_2d_without_finite_cells_builds(mode: str, expected_type: str):
    data = {"x": [0, 0, 1, 1], "y": [0, 0, 0, 0], "z": [1, -1, -1, -1]}
    plot = _plot({"s": ScanRecord(data=data)}, mode=mode, x="x", y="y", z="z", log=True)
    (trace,) = _traces(plot.build_figure())
    assert trace.type == expected_type


@pytest.mark.parametrize(
    "values, log, expected_ticks",
    [
        pytest.param([np.nan, np.nan], True, None, id="log_all_nan"),
        pytest.param([0.2, 1.7], True, (0, 1, 2), id="log"),
        pytest.param([0.2, 1.7], False, None, id="linear"),
    ],
)
def test_colourbar_ticks(values: list[float], log: bool, expected_ticks: Any):
    assert _colourbar("z", np.asarray(values), log).get("tickvals") == (
        None if expected_ticks is None else list(expected_ticks)
    )


@pytest.mark.parametrize("mode", ["grid", "contour"])
def test_linear_hover_is_default(mode: str):
    plot = _plot({"s": ScanRecord(data=GRID_DATA)}, mode=mode, x="x", y="y", z="z")
    (trace,) = _traces(plot.build_figure())
    assert (trace.hovertemplate, trace.customdata) == (None, None)


@pytest.mark.parametrize(
    "mode, data",
    [
        pytest.param(
            "grid",
            {"x": [0.0, 0.3, 0.7], "y": [0.1, 0.5, 0.9], "z": [1.0, 2.0, 3.0]},
            id="ungridded_heatmap",
        ),
        pytest.param(
            "contour",
            {"x": [0.0, 1.0], "y": [0.0, 1.0], "z": [1.0, 2.0]},
            id="too_few_points",
        ),
        pytest.param(
            "contour",
            {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0], "z": [1.0, 2.0, 3.0]},
            id="collinear",
        ),
    ],
)
def test_2d_scatter_fallback(mode: str, data: dict[str, list[float]]):
    plot = _plot({"s": ScanRecord(data=data)}, mode=mode, x="x", y="y", z="z")
    (trace,) = _traces(plot.build_figure())
    assert (trace.type, trace.mode, list(trace.marker.color)) == (
        "scatter",
        "markers",
        data["z"],
    )


def test_scatter_fallback_log_colours():
    data = {"x": [0.0, 0.3, 0.7], "y": [0.1, 0.5, 0.9], "z": [1.0, 10.0, 100.0]}
    plot = _plot({"s": ScanRecord(data=data)}, mode="2d", z="z", log=True)
    (trace,) = _traces(plot.build_figure())
    assert list(trace.marker.color) == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    "cmap, expected",
    [("plasma", "plasma"), ("viridis_r", "viridis_r")],
)
def test_colour_scale(mock_secho: MagicMock, cmap: str, expected: str):
    assert _plot({}, cmap=cmap).cmap == expected


def test_unknown_colour_scale_warns(mock_secho: MagicMock):
    _plot({}, cmap="nope")
    mock_secho.assert_called_once_with(
        "Unknown colour map 'nope', falling back to 'viridis'.", fg="yellow"
    )


@pytest.mark.parametrize(
    "mode, y, warned",
    [
        ("2d", ["y", "det"], True),
        ("contour", ["y", "det"], True),
        ("2d", ["y"], False),
        ("1d", ["y", "det"], False),
    ],
)
def test_2d_with_several_y_warns(
    mock_secho: MagicMock, mode: str, y: list[str], warned: bool
):
    _plot({}, mode=mode, y=y)
    assert mock_secho.call_args_list == (
        [call("2D plots use one Y channel; using 'y'.", fg="yellow")] if warned else []
    )


def test_show_publishes_bundle_with_display_id(
    scans: dict[str, ScanRecord], mock_display: MagicMock
):
    NotebookPlot(scans)
    (bundle,), kwargs = mock_display.call_args
    assert (kwargs, bundle[PLOTLY_MIME]["layout"]["uirevision"]) == (
        {"raw": True, "display_id": True},
        "1D Line|m|det|2",
    )


def test_data_arriving_during_show_is_drawn_on_next_update(
    scans: dict[str, ScanRecord], mock_display: MagicMock
):
    plot = _plot(scans)
    build_figure = plot.build_figure

    def build_then_receive_point() -> go.Figure:
        fig = build_figure()
        scans["2"].data["det"].append(9.0)
        return fig

    with patch.object(plot, "build_figure", side_effect=build_then_receive_point):
        plot.show()
    plot.update_plot()
    mock_display.return_value.update.assert_called_once()


def test_figure_bundle(scans: dict[str, ScanRecord]):
    bundle = figure_bundle(_plot(scans).build_figure())
    payload = bundle[PLOTLY_MIME]
    assert (payload["config"], payload["data"][0]["uid"], bundle["text/plain"]) == (
        PLOT_CONFIG,
        "2|det",
        "<Plotly figure: Live Plot>",
    )


def test_figure_bundle_untitled():
    assert figure_bundle(go.Figure())["text/plain"] == "<Plotly figure: Live plot>"


@pytest.fixture
def shown(
    scans: dict[str, ScanRecord], mock_display: MagicMock
) -> tuple[NotebookPlot, MagicMock]:
    plot = NotebookPlot(scans)
    return plot, mock_display.return_value


def test_update_skipped_when_unchanged(shown: tuple[NotebookPlot, MagicMock]):
    plot, handle = shown
    plot.update_plot()
    handle.update.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda s, p: s["2"].data["det"].append(2.0), id="new_point"),
        pytest.param(lambda s, p: s["2"].data.update(new=[1.0]), id="new_field"),
        pytest.param(lambda s, p: s.update({"3": _line_record()}), id="new_scan"),
        pytest.param(lambda s, p: s["2"].analysis.clear(), id="analysis"),
        pytest.param(lambda s, p: setattr(p, "log", True), id="setting"),
    ],
)
def test_update_pushes_on_change(
    shown: tuple[NotebookPlot, MagicMock],
    scans: dict[str, ScanRecord],
    change: Any,
):
    plot, handle = shown
    change(scans, plot)
    plot.update_plot()
    plot.update_plot()
    assert handle.update.call_args_list == [call(ANY, raw=True)]


def test_follow_mode_switches_to_new_scan(
    shown: tuple[NotebookPlot, MagicMock], scans: dict[str, ScanRecord]
):
    plot, handle = shown
    scans["3"] = _line_record()
    plot.update_plot()
    (bundle,) = handle.update.call_args.args
    assert [t["uid"] for t in bundle[PLOTLY_MIME]["data"]] == ["3|det"]


def test_closed_plot_not_updated(
    shown: tuple[NotebookPlot, MagicMock], scans: dict[str, ScanRecord]
):
    plot, handle = shown
    plot.close()
    scans["2"].data["det"].append(2.0)
    plot.update_plot()
    assert (plot.is_open(), handle.update.call_count) == (False, 0)


def test_unshown_plot_not_updated(
    scans: dict[str, ScanRecord], mock_display: MagicMock
):
    plot = _plot(scans)
    scans["2"].data["det"].append(2.0)
    plot.update_plot()
    assert (mock_display.call_count, mock_display.return_value.update.call_count) == (
        0,
        0,
    )


def test_flush_is_a_no_op(shown: tuple[NotebookPlot, MagicMock]):
    plot, handle = shown
    plot.flush()
    assert handle.mock_calls == []


@pytest.mark.parametrize(
    "fits, expected_on",
    [
        (None, set()),
        (False, set()),
        (True, set(FitCurve)),
        ("gaussian", {FitCurve.GAUSSIAN}),
        (["d1", "D2"], {FitCurve.D1, FitCurve.D2}),
        (("Gaussian fit", "d/dx"), {FitCurve.GAUSSIAN, FitCurve.D1}),
    ],
)
def test_parse_fits(fits: Any, expected_on: set[FitCurve]):
    assert {k for k, on in parse_fits(fits).items() if on} == expected_on


def test_parse_fits_unknown_raises():
    with pytest.raises(ValueError, match="Unknown fit curve 'lorentz'"):
        parse_fits(["gaussian", "lorentz"])


@pytest.mark.parametrize(
    "start, expected",
    [
        ({"plan_name": "step_scan"}, "Scan 7 (step_scan)"),
        ({}, "Scan 7"),
    ],
)
def test_scan_label(start: dict, expected: str):
    assert scan_label("7", ScanRecord(meta=ScanMeta(start=start))) == expected


@pytest.mark.parametrize(
    "analyses, metas, expected",
    [
        pytest.param([{"det": _summary(x="t")}], [ScanMeta()], "t", id="fit_x"),
        pytest.param(
            [{"det": _summary(x="t")}, {"det": _summary(x="u")}],
            [AXIS_META, AXIS_META],
            "m",
            id="conflicting_fits_use_scan_axis",
        ),
        pytest.param([{}], [AXIS_META], "m", id="scan_axis"),
        pytest.param(
            [{}, {}],
            [AXIS_META, ScanMeta()],
            "m",
            id="axis_from_one_scan_present_in_all",
        ),
        pytest.param([{}], [ScanMeta()], POINT_NUMBER, id="point_number"),
        pytest.param(
            [{}],
            [
                ScanMeta(
                    start={
                        "hints": {
                            "dimensions": [[["s"], "primary"], [["m"], "primary"]]
                        }
                    }
                )
            ],
            "m",
            id="fast_dimension_first",
        ),
        pytest.param(
            [{}],
            [ScanMeta(start={"motors": ["s", "m"]})],
            "s",
            id="motors_in_given_order",
        ),
    ],
)
def test_default_x(analyses: list[dict], metas: list[ScanMeta], expected: str):
    scans = {
        str(i): ScanRecord(data={"m": [1], "s": [1], "det": [2]}, analysis=a, meta=m)
        for i, (a, m) in enumerate(zip(analyses, metas, strict=True))
    }
    assert default_x(scans, list(scans), ["det"]) == expected


def test_default_x_skips_axis_missing_from_a_scan():
    scans = {
        "1": ScanRecord(data={"m": [1]}, meta=AXIS_META),
        "2": ScanRecord(data={"n": [1]}),
    }
    assert default_x(scans, ["1", "2"], []) == POINT_NUMBER
