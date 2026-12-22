from dataclasses import replace
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import LogNorm
from matplotlib.tri import TriContourSet

from sm_bluesky.common.clients.interactive_plot import (
    DEFAULT_CMAP,
    FitCurve,
    InteractivePlotWindow,
    PlotMode,
)
from sm_bluesky.common.clients.scan_models import (
    POINT_NUMBER,
    FitSummary,
    ScanMeta,
    ScanRecord,
)

matplotlib.use("Agg")

FIT_X = [-2.0, -1.0, 0.0, 1.0, 2.0, 1.0, 0.0, -1.0, -2.0]
FIT_Y = [1.0, 5.0, 20.0, 5.0, 1.0, 5.0, 20.0, 5.0, 1.0]
NAN = float("nan")


@pytest.fixture(autouse=True)
def mock_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    monkeypatch.setattr(plt, "pause", lambda *args, **kwargs: None)
    yield
    plt.close("all")


@pytest.fixture
def sample_data() -> dict[str, ScanRecord]:
    return {
        "scan1": ScanRecord(data={"motor1": [0.1, 0.2], "det1": [10, 20]}),
        "scan2": ScanRecord(data={"motor2": [0.5], "det1": [15]}),
    }


@pytest.fixture
def window(sample_data: dict[str, ScanRecord]) -> InteractivePlotWindow:
    return InteractivePlotWindow(sample_data, initial_scan_id="scan1")


@pytest.fixture
def grid_data() -> dict[str, ScanRecord]:
    xs = [0.0, 1.0, 2.0] * 3
    ys = [0.0] * 3 + [1.0] * 3 + [2.0] * 3
    return {
        "grid": ScanRecord(
            data={"x_motor": xs, "y_motor": ys, "det": [float(i + 1) for i in range(9)]}
        ),
        "other": ScanRecord(data={"x_motor": [0.0], "y_motor": [0.0], "det": [1.0]}),
    }


def _window_in_mode(grid_data: dict[str, ScanRecord], mode: PlotMode, **kwargs):
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid", **kwargs)
    win.on_mode_change(mode)
    return win


def _summary(y: str = "det", x: str = "field", **changes) -> FitSummary:
    base = FitSummary(
        x=x,
        y=y,
        gaussian=[v + 0.5 for v in FIT_Y],
        d1=[1.0] * len(FIT_Y),
        d2=[0.0] * len(FIT_Y),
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


FAILED_GAUSSIAN = {
    "gaussian": [],
    "centre": NAN,
    "fwhm": NAN,
    "height": NAN,
    "amplitude": NAN,
    "sigma": NAN,
}


@pytest.fixture
def fit_data() -> dict[str, ScanRecord]:
    return {
        s_id: ScanRecord(
            data={"det": list(FIT_Y), "mon": [3.0] * 9, "field": list(FIT_X)},
            analysis={"det": _summary()},
        )
        for s_id in ("47", "48")
    }


@pytest.fixture
def fit_window(fit_data: dict[str, ScanRecord]) -> InteractivePlotWindow:
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.draw_plot()
    return win


def _legend_labels(win: InteractivePlotWindow) -> list[str]:
    legend = win.ax.get_legend()
    return [t.get_text() for t in legend.get_texts()] if legend else []


def _fit_metrics(win: InteractivePlotWindow) -> str:
    legend = win.ax.get_legend()
    return legend.get_title().get_text() if legend else ""


def _select_radio(radio, label: str) -> None:
    labels = [t.get_text() for t in radio.labels]
    radio.set_active(labels.index(label))


@pytest.mark.parametrize(
    "cmap, expected",
    [("plasma", "plasma"), ("not_a_colormap", DEFAULT_CMAP)],
    ids=["valid", "invalid_falls_back"],
)
def test_cmap_reaches_2d_plot(
    grid_data: dict[str, ScanRecord], cmap: str, expected: str
):
    win = _window_in_mode(grid_data, PlotMode.GRID_2D, cmap=cmap)
    assert win.ax.collections[0].get_cmap().name == expected


@pytest.mark.parametrize(
    "text, expected_added",
    [("scan2", True), ("scan_missing", False), ("", False)],
    ids=["known", "unknown", "empty"],
)
def test_submit_scan(window: InteractivePlotWindow, text: str, expected_added: bool):
    window.submit_scan(text)
    assert ("scan2" in window.active_scans) is expected_added


def test_opens_latest_scan_by_default(sample_data: dict[str, ScanRecord]):
    assert InteractivePlotWindow(sample_data).active_scans == {"scan2"}


def test_scan_list_caps_at_ten():
    data = {f"scan{i}": ScanRecord(data={"d": [1]}) for i in range(15)}
    assert len(InteractivePlotWindow(data).get_visible_scans()) == 10


@pytest.mark.parametrize(
    "labels, expected_active",
    [(["scan2"], True), (["scan2", "scan2"], False), ([None], False)],
    ids=["adds", "removes", "none_ignored"],
)
def test_on_scan_toggle(
    window: InteractivePlotWindow, labels: list[str | None], expected_active: bool
):
    for label in labels:
        window.on_scan_toggle(label)
    assert ("scan2" in window.active_scans) is expected_active


@pytest.mark.parametrize("label", [PlotMode.LINE_1D, "junk"], ids=["same", "junk"])
def test_on_mode_change_ignores_same_or_unknown(
    window: InteractivePlotWindow, label: str
):
    window.on_mode_change(label)
    assert window.mode == PlotMode.LINE_1D


def test_on_fit_toggle_ignores_unknown(window: InteractivePlotWindow):
    window.on_fit_toggle("junk")
    assert not any(window.active_fit_states.values())


def test_1d_x_selection_labels_axis(window: InteractivePlotWindow):
    _select_radio(window.widgets["radio_x"], "motor1")
    assert window.ax.get_xlabel() == "motor1"


def test_1d_missing_x_falls_back_to_point_number(window: InteractivePlotWindow):
    _select_radio(window.widgets["radio_x"], "motor1")
    window.active_scans.add("scan2")
    window.draw_plot()
    assert "scan scan2 missing 'motor1'" in window.ax.get_title()


@pytest.mark.parametrize(
    "y_vals, expected_scale",
    [
        ([-5, 0], "linear"),
        (["Open", "Closed"], "linear"),
        ([[1.0, 2.0], [3.0, 4.0]], "log"),
        ([True, False], "linear"),
    ],
    ids=["non_positive", "string_enum", "waveform_2d", "bool"],
)
def test_1d_log_scale_only_for_positive_numbers(y_vals: list, expected_scale: str):
    win = InteractivePlotWindow({"1": ScanRecord(data={"y": y_vals})}, "1")
    win.on_log_toggle("Log Scale")
    assert win.ax.get_yscale() == expected_scale


@pytest.mark.parametrize(
    "channels, expected",
    [
        (["det"], "det"),
        (["det", "mon"], "det, mon"),
        (["det", "mon", "field"], "Multiple channels"),
        ([], ""),
    ],
    ids=["one", "two", "many", "none"],
)
def test_1d_ylabel_names_channels(
    fit_window: InteractivePlotWindow, channels: list[str], expected: str
):
    fit_window.active_y_states = {f: f in channels for f in ("det", "field", "mon")}
    fit_window.draw_plot()
    assert fit_window.ax.get_ylabel() == expected


@pytest.mark.parametrize(
    "analysis, meta, expected_y",
    [
        pytest.param(
            {"det": _summary(**FAILED_GAUSSIAN), "fluo": _summary(y="fluo")},
            ScanMeta(),
            "fluo",
            id="successful_fit_over_failed_fit",
        ),
        pytest.param(
            {},
            ScanMeta(
                start={"motors": ["a-motor"]},
                descriptors={"primary": {"hints": {"d": {"fields": ["fluo"]}}}},
            ),
            "fluo",
            id="hinted_detector",
        ),
        pytest.param({}, ScanMeta(), "a-motor", id="fallback_first"),
    ],
)
def test_default_y(analysis: dict, meta: ScanMeta, expected_y: str):
    data = {"a-motor": list(FIT_X), "det": list(FIT_Y), "fluo": list(FIT_Y)}
    scans = {"1": ScanRecord(data=data, analysis=analysis, meta=meta)}
    win = InteractivePlotWindow(scans, initial_scan_id="1")
    assert [f for f, on in win.active_y_states.items() if on] == [expected_y]


def _add_scan(scans: dict[str, ScanRecord]) -> None:
    scans["scan3"] = ScanRecord(data={"d": [1]})


def _append_point(scans: dict[str, ScanRecord]) -> None:
    for col in scans["scan1"].data.values():
        col.append(30)


@pytest.mark.parametrize(
    "change, rebuilds",
    [
        pytest.param(_add_scan, True, id="new_scan"),
        pytest.param(_append_point, False, id="new_point"),
    ],
)
def test_update_plot_redraws_on_new_data(
    window: InteractivePlotWindow, change, rebuilds: bool
):
    window.update_plot()
    change(window.scans_source)
    with (
        patch.object(window, "build_ui", wraps=window.build_ui) as spy_build,
        patch.object(window, "draw_plot", wraps=window.draw_plot) as spy_draw,
    ):
        window.update_plot()
    assert (spy_draw.called, spy_build.called) == (True, rebuilds)


def test_update_plot_closed_figure_noops(window: InteractivePlotWindow):
    plt.close(window.fig)
    with patch.object(window, "draw_plot") as mock_draw:
        window.update_plot()
    mock_draw.assert_not_called()


@pytest.mark.parametrize(
    "manual_toggle, expected_det_active",
    [(False, True), (True, False)],
    ids=["auto_switches_to_fitted_y", "manual_selection_preserved"],
)
def test_update_plot_on_analysis_arrival(
    manual_toggle: bool, expected_det_active: bool
):
    scans = {"47": ScanRecord(data={"a_motor": list(FIT_X), "det": list(FIT_Y)})}
    win = InteractivePlotWindow(scans, initial_scan_id="47")
    win.on_fit_toggle(FitCurve.GAUSSIAN)
    if manual_toggle:
        win.on_y_toggle("det")
        win.on_y_toggle("det")
    scans["47"].analysis["det"] = _summary(x="a_motor")
    win.update_plot()
    assert win.active_y_states["det"] is expected_det_active


def test_auto_fit_arrival_switches_x_when_fits_shown():
    scans = {"47": ScanRecord(data={"a_motor": list(FIT_X), "det": list(FIT_Y)})}
    win = InteractivePlotWindow(scans, initial_scan_id="47")
    win.on_fit_toggle(FitCurve.GAUSSIAN)
    scans["47"].analysis["det"] = _summary(x="a_motor")
    win.update_plot()
    assert win.widgets["radio_x"].value_selected == "a_motor"


def test_refit_twice_between_polls_redraws(fit_window: InteractivePlotWindow):
    analysis = fit_window.scans_source["47"].analysis
    fit_window.update_plot()
    missed = 0
    for i in range(20):
        for centre in (i + 0.25, i + 0.5):
            analysis["det"] = replace(analysis["det"], centre=centre)
        with patch.object(fit_window, "draw_plot") as mock_draw:
            fit_window.update_plot()
        missed += not mock_draw.called
    assert missed == 0


@pytest.mark.parametrize(
    "mode, expected_cls",
    [(PlotMode.GRID_2D, QuadMesh), (PlotMode.CONTOUR_2D, TriContourSet)],
    ids=["grid", "contour"],
)
def test_2d_mode_renders(
    grid_data: dict[str, ScanRecord], mode: PlotMode, expected_cls: type
):
    win = _window_in_mode(grid_data, mode)
    labels = (win.ax.get_xlabel(), win.ax.get_ylabel(), win.ax_cbar.get_ylabel())
    assert isinstance(win.ax.collections[0], expected_cls)
    assert labels == ("x_motor", "y_motor", "det")


INCREASING = [float(i + 1) for i in range(9)]


@pytest.mark.parametrize(
    "mode, zs, expect_lognorm",
    [
        (PlotMode.GRID_2D, INCREASING, True),
        (PlotMode.CONTOUR_2D, INCREASING, True),
        (PlotMode.GRID_2D, [5.0] * 9, True),
        (PlotMode.GRID_2D, [0.0, -1.0] * 4 + [0.0], False),
    ],
    ids=["grid", "contour", "uniform", "non_positive"],
)
def test_2d_log_scale_norm(
    grid_data: dict[str, ScanRecord], mode, zs: list[float], expect_lognorm: bool
):
    grid_data["grid"].data["det"] = zs
    win = _window_in_mode(grid_data, mode)
    win.on_log_toggle("Log Scale")
    assert isinstance(win.ax.collections[0].norm, LogNorm) is expect_lognorm


NON_GRID = ([float(i) for i in range(10)], [i * 0.37 for i in range(10)])
COLLINEAR = ([0.0, 1.0, 2.0], [0.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "mode, xs, ys, log",
    [
        (PlotMode.GRID_2D, *NON_GRID, False),
        (PlotMode.CONTOUR_2D, *COLLINEAR, False),
        (PlotMode.CONTOUR_2D, *COLLINEAR, True),
    ],
    ids=["non_grid_heatmap", "collinear_contour", "collinear_contour_log"],
)
def test_2d_falls_back_to_scatter(
    mode: PlotMode, xs: list[float], ys: list[float], log: bool
):
    data = {
        "s": ScanRecord(
            data={"x": xs, "y": ys, "det": [1.0 + i for i in range(len(xs))]}
        )
    }
    win = InteractivePlotWindow(data, initial_scan_id="s")
    win.on_mode_change(mode)
    if log:
        win.on_log_toggle("Log Scale")
    assert isinstance(win.ax.collections[0], PathCollection)


@pytest.mark.parametrize(
    "handler, attr, value",
    [
        ("on_x_change", "x_field", "y_motor"),
        ("on_y_change", "y_field", "x_motor"),
        ("on_z_change", "z_field", "x_motor"),
    ],
)
def test_2d_axis_change_sets_field(
    grid_data: dict[str, ScanRecord], handler: str, attr: str, value: str
):
    win = _window_in_mode(grid_data, PlotMode.GRID_2D)
    getattr(win, handler)(value)
    assert getattr(win, attr) == value


def test_2d_waiting_for_data(grid_data: dict[str, ScanRecord]):
    grid_data["grid"].data = {"x_motor": [], "y_motor": [], "det": []}
    win = _window_in_mode(grid_data, PlotMode.GRID_2D)
    assert "waiting for data" in win.ax.get_title()


def test_2d_no_scan_selected(grid_data: dict[str, ScanRecord]):
    win = _window_in_mode(grid_data, PlotMode.GRID_2D)
    win.unselect_all(None)
    assert "no scan selected" in win.ax.get_title()


def test_2d_uses_most_recent_active_scan(grid_data: dict[str, ScanRecord]):
    win = _window_in_mode(grid_data, PlotMode.GRID_2D)
    win.active_scans.add("other")
    win.draw_plot()
    assert win.ax.get_title() == "Scan other: det"


def test_return_to_1d_restores_1d_layout(grid_data: dict[str, ScanRecord]):
    win = _window_in_mode(grid_data, PlotMode.GRID_2D)
    win.on_mode_change(PlotMode.LINE_1D)
    assert "check_y" in win.widgets
    assert (win.ax_z.get_visible(), win.ax_cbar.get_visible()) == (False, False)


def test_2d_hides_fit_controls(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.D1)
    fit_window.on_mode_change(PlotMode.GRID_2D)
    assert (fit_window.ax_deriv.get_visible(), fit_window.ax_fit.get_visible()) == (
        False,
        False,
    )


def test_fit_toggle_selects_fit_x(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert fit_window.widgets["radio_x"].value_selected == "field"


def test_fit_drawn_sorted_by_x(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert np.asarray(fit_window.ax.lines[1].get_xdata()).tolist() == sorted(FIT_X)


def test_fit_hidden_when_other_x_selected(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    _select_radio(fit_window.widgets["radio_x"], POINT_NUMBER)
    assert "select X 'field' to show fits" in fit_window.ax.get_title()


@pytest.mark.parametrize(
    "kind, log_df, expected_legend",
    [
        (FitCurve.GAUSSIAN, False, "Scan 47: Gaussian fit of det"),
        (FitCurve.D1, False, "Scan 47: d/dx of det"),
        (FitCurve.D1, True, "Scan 47: d ln(det)/dx"),
    ],
    ids=["gaussian", "d1", "d1_log"],
)
def test_fit_curve_legend(
    fit_window: InteractivePlotWindow, kind: FitCurve, log_df: bool, expected_legend
):
    fit_window.scans_source["47"].analysis["det"] = _summary(log_df=log_df)
    fit_window.on_fit_toggle(kind)
    assert _legend_labels(fit_window) == ["Scan 47: det", expected_legend]


@pytest.mark.parametrize(
    "kinds, log_df, extra_plain_scan, expected",
    [
        ([FitCurve.D1], False, False, "d/d(field)"),
        ([FitCurve.D2], False, False, "d²/d(field)²"),
        ([FitCurve.D1], True, False, "d ln(y)/d(field)"),
        ([FitCurve.D1, FitCurve.D2], True, True, "derivatives (see legend)"),
    ],
    ids=["d1", "d2", "d1_log", "mixed_plain_and_log"],
)
def test_derivative_axis_label(
    fit_window: InteractivePlotWindow,
    kinds: list[FitCurve],
    log_df: bool,
    extra_plain_scan: bool,
    expected: str,
):
    fit_window.scans_source["47"].analysis["det"] = _summary(log_df=log_df)
    if extra_plain_scan:
        fit_window.active_scans.add("48")
    for kind in kinds:
        fit_window.on_fit_toggle(kind)
    assert fit_window.ax_deriv.get_ylabel() == expected


@pytest.mark.parametrize(
    "changes, expected",
    [
        pytest.param(
            {},
            "Scan 47, det vs field\n"
            "  centre=0, FWHM=1.5, height=19, amplitude=30\n"
            "  max_slope_x=-1, min_slope_x=1\n"
            "  COM=0.1",
            id="all_metrics",
        ),
        pytest.param(
            FAILED_GAUSSIAN,
            "Scan 47, det vs field\n  max_slope_x=-1, min_slope_x=1\n  COM=0.1",
            id="failed_gaussian_omitted",
        ),
        pytest.param(
            {**FAILED_GAUSSIAN, "com": NAN, "max_slope_x": NAN, "min_slope_x": NAN},
            "",
            id="all_nan_omitted",
        ),
    ],
)
def test_fit_metrics(fit_window: InteractivePlotWindow, changes: dict, expected: str):
    fit_window.scans_source["47"].analysis["det"] = _summary(**changes)
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    fit_window.on_fit_toggle(FitCurve.D1)
    assert _fit_metrics(fit_window) == expected


def test_fit_metrics_capped(fit_data: dict[str, ScanRecord]):
    record = fit_data["47"]
    for name in ("a", "b", "c", "d"):
        record.data[name] = list(FIT_Y)
        record.analysis[name] = _summary(y=name)
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.active_y_states = {f: f in "abcd" for f in win.active_y_states}
    win.on_fit_toggle(FitCurve.GAUSSIAN)
    assert _fit_metrics(win).endswith("+1 more (see scans[...].analysis)")


@pytest.mark.parametrize(
    "failed, expected",
    [
        (["47"], "Gaussian fit failed: 47 det"),
        (["47", "48"], "Gaussian fit failed for 2 channels"),
    ],
    ids=["one", "several"],
)
def test_failed_gaussian_reported_in_title(
    fit_window: InteractivePlotWindow, failed: list[str], expected: str
):
    fit_window.active_scans.add("48")
    for s_id in failed:
        fit_window.scans_source[s_id].analysis["det"] = _summary(**FAILED_GAUSSIAN)
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert expected in fit_window.ax.get_title()


def test_multi_scan_fits_labelled_per_scan(fit_window: InteractivePlotWindow):
    fit_window.active_scans.add("48")
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert _legend_labels(fit_window) == [
        "Scan 47: det",
        "Scan 47: Gaussian fit of det",
        "Scan 48: det",
        "Scan 48: Gaussian fit of det",
    ]


def test_fits_on_different_x_explained(fit_window: InteractivePlotWindow):
    fit_window.active_scans.add("48")
    fit_window.scans_source["48"] = ScanRecord(
        data={"det": list(FIT_Y), "temp": list(FIT_X)},
        analysis={"det": _summary(x="temp")},
    )
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    _select_radio(fit_window.widgets["radio_x"], POINT_NUMBER)
    assert "fits use different X axes: field, temp" in fit_window.ax.get_title()


@pytest.mark.parametrize("method", ["on_scan_toggle", "submit_scan"])
def test_switching_scan_with_fit_enabled_selects_new_fit_x(
    fit_window: InteractivePlotWindow, method: str
):
    fit_window.scans_source["48"] = ScanRecord(
        data={"det": list(FIT_Y), "temp": list(FIT_X)},
        analysis={"det": _summary(x="temp")},
    )
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    fit_window.on_scan_toggle("47")
    getattr(fit_window, method)("48")
    assert fit_window.widgets["radio_x"].value_selected == "temp"


@pytest.fixture
def manual_x_window(fit_window: InteractivePlotWindow) -> InteractivePlotWindow:
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    _select_radio(fit_window.widgets["radio_x"], POINT_NUMBER)
    return fit_window


def _arrive_fit(win: InteractivePlotWindow) -> None:
    win.scans_source["47"].analysis["det"] = _summary(centre=2.0)
    win.update_plot()


@pytest.mark.parametrize(
    "trigger",
    [
        pytest.param(_arrive_fit, id="fit_arrives"),
        pytest.param(lambda w: w.on_scan_toggle("48"), id="scan_toggled"),
        pytest.param(lambda w: w.on_y_toggle("mon"), id="y_toggled"),
    ],
)
def test_manual_x_kept(manual_x_window: InteractivePlotWindow, trigger) -> None:
    trigger(manual_x_window)
    assert manual_x_window.widgets["radio_x"].value_selected == POINT_NUMBER


def test_fit_toggle_overrides_manual_x(manual_x_window: InteractivePlotWindow) -> None:
    manual_x_window.on_fit_toggle(FitCurve.D1)
    assert manual_x_window.widgets["radio_x"].value_selected == "field"


def test_manual_x_cleared_when_missing_from_active_scans(
    fit_window: InteractivePlotWindow,
) -> None:
    fit_window.scans_source["48"] = ScanRecord(
        data={"det": list(FIT_Y), "temp": list(FIT_X)},
        analysis={"det": _summary(x="temp")},
    )
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    _select_radio(fit_window.widgets["radio_x"], "mon")
    fit_window.on_scan_toggle("47")
    fit_window.on_scan_toggle("48")
    assert fit_window.widgets["radio_x"].value_selected == "temp"


def test_close_marks_window_closed(window: InteractivePlotWindow):
    assert window.is_open() is True
    window.close()
    assert window.is_open() is False


def test_flush_processes_gui_events(window: InteractivePlotWindow):
    with patch.object(window.fig.canvas, "flush_events") as flush_events:
        window.flush()
    flush_events.assert_called_once()


Y_SLOW = ScanMeta(
    start={"hints": {"dimensions": [[["y"], "primary"], [["x"], "primary"]]}}
)
X_SLOW = ScanMeta(
    start={"hints": {"dimensions": [[["x"], "primary"], [["y"], "primary"]]}}
)
GRID_POINTS = {
    "det": [float(i + 1) for i in range(9)],
    "x": [0.0, 1.0, 2.0] * 3,
    "y": [0.0] * 3 + [1.0] * 3 + [2.0] * 3,
}


def _radio_2d(win: InteractivePlotWindow) -> tuple[str, ...]:
    return tuple(win.widgets[f"radio_{a}"].value_selected for a in "xyz")


@pytest.mark.parametrize("mode", [PlotMode.GRID_2D, PlotMode.CONTOUR_2D])
def test_2d_defaults_use_scan_axes_with_detector_first(mode: PlotMode):
    scans = {"g": ScanRecord(data=dict(GRID_POINTS), meta=Y_SLOW)}
    win = InteractivePlotWindow(scans, initial_scan_id="g")
    win.on_mode_change(mode)
    assert _radio_2d(win) == ("x", "y", "det")


@pytest.mark.parametrize(
    "old_meta, new_meta, expected",
    [
        pytest.param(ScanMeta(), Y_SLOW, ("x", "y", "det"), id="start_then_event"),
        pytest.param(Y_SLOW, X_SLOW, ("y", "x", "det"), id="new_scan_swapped_axes"),
    ],
)
def test_2d_auto_axes_follow_new_scan(
    old_meta: ScanMeta, new_meta: ScanMeta, expected: tuple[str, ...]
):
    scans = {"old": ScanRecord(data=dict(GRID_POINTS), meta=old_meta)}
    win = InteractivePlotWindow(scans, initial_scan_id="old")
    win.on_mode_change(PlotMode.GRID_2D)
    scans["new"] = ScanRecord(meta=new_meta)  # start document, no data yet
    win.update_plot()
    waiting = (win.x_field, win.y_field, win.z_field)
    scans["new"].data.update({"det": [1.0], "x": [0.0], "y": [0.0]})  # first event
    win.update_plot()
    assert (waiting, _radio_2d(win), win.ax.get_title()) == (
        (None, None, None),
        expected,
        f"Scan new: {expected[2]}",
    )


@pytest.mark.parametrize(
    "handler, expected",
    [
        ("on_x_change", ("mon", "x", "det")),
        ("on_y_change", ("y", "mon", "det")),
        ("on_z_change", ("y", "x", "mon")),
    ],
)
def test_2d_manual_pick_survives_new_scan(handler: str, expected: tuple[str, ...]):
    data = {**GRID_POINTS, "mon": [1.0] * 9}
    scans = {"old": ScanRecord(data=data, meta=Y_SLOW)}
    win = InteractivePlotWindow(scans, initial_scan_id="old")
    win.on_mode_change(PlotMode.GRID_2D)
    getattr(win, handler)("mon")
    scans["new"] = ScanRecord(meta=X_SLOW)
    win.update_plot()
    scans["new"].data.update({"det": [1.0], "x": [0.0], "y": [0.0], "mon": [1.0]})
    win.update_plot()
    assert (win.x_field, win.y_field, win.z_field) == expected
