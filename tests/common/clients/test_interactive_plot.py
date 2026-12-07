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
    NO_FIELDS,
    FitCurve,
    InteractivePlotWindow,
    PlotMode,
    _has_positive_number,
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


@pytest.fixture(autouse=True)
def mock_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    monkeypatch.setattr(plt, "pause", lambda *args, **kwargs: None)
    yield
    plt.close("all")


@pytest.fixture
def sample_data() -> dict[str, ScanRecord]:
    return {
        "scan1": ScanRecord(
            data={"Point number": [1, 2], "motor1": [0.1, 0.2], "det1": [10, 20]}
        ),
        "scan2": ScanRecord(data={"Point number": [1], "motor2": [0.5], "det1": [15]}),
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
            data={
                "x_motor": xs,
                "y_motor": ys,
                "det": [float(i + 1) for i in range(9)],
            }
        ),
        "other": ScanRecord(data={"x_motor": [0.0], "y_motor": [0.0], "det": [1.0]}),
    }


@pytest.fixture
def grid_window(grid_data: dict[str, ScanRecord]) -> InteractivePlotWindow:
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.GRID_2D)
    return win


def _summary(y: str = "det", x: str = "field", log_df: bool = False) -> FitSummary:
    return FitSummary(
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
        log_df=log_df,
    )


@pytest.fixture
def fit_data() -> dict[str, ScanRecord]:
    return {
        "47": ScanRecord(
            data={"det": list(FIT_Y), "mon": [3.0] * 9, "field": list(FIT_X)}
        ),
        "48": ScanRecord(
            data={"det": list(FIT_Y), "mon": [3.0] * 9, "field": list(FIT_X)}
        ),
    }


@pytest.fixture
def fit_window(fit_data: dict[str, ScanRecord]) -> InteractivePlotWindow:
    fit_data["47"].analysis["det"] = _summary()
    fit_data["48"].analysis["det"] = _summary()
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.active_y_states = {"det": True, "field": False, "mon": False}
    win.draw_plot()
    return win


def _legend_labels(win: InteractivePlotWindow) -> list[str]:
    top = win.ax_deriv if win.ax_deriv.get_visible() else win.ax
    legend = top.get_legend()
    return [t.get_text() for t in legend.get_texts()] if legend else []


def _select_radio(radio, label: str) -> None:
    labels = [t.get_text() for t in radio.labels]
    radio.set_active(labels.index(label))


def test_init_defaults(window: InteractivePlotWindow):
    assert window.active_scans == {"scan1"}
    assert window.mode == PlotMode.LINE_1D
    assert window.log_scale is False
    assert not window.ax_cbar.get_visible()
    assert not window.ax_z.get_visible()
    assert not window.ax_deriv.get_visible()
    assert {
        "text_box",
        "unselect_btn",
        "mode_radio",
        "scan_check",
        "check_log",
        "radio_x",
        "check_y",
        "check_fit",
    } <= set(window.widgets)


@pytest.mark.parametrize(
    "cmap, expected",
    [("plasma", "plasma"), ("not_a_colormap", DEFAULT_CMAP)],
    ids=["valid_cmap", "invalid_falls_back"],
)
def test_cmap_selection(grid_data: dict[str, ScanRecord], cmap: str, expected: str):
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid", cmap=cmap)
    assert win.cmap == expected


def test_get_active_fields(window: InteractivePlotWindow):
    assert window.get_active_fields() == ["Point number", "det1", "motor1"]


def test_get_visible_scans():
    large_data = {f"scan{i}": ScanRecord(data={"Point number": [1]}) for i in range(15)}
    win = InteractivePlotWindow(large_data)
    win.active_scans.update({"scan1", "scan10"})

    vis = win.get_visible_scans()
    assert len(vis) == 10
    assert {"scan1", "scan10", "scan14"} <= set(vis)


def test_unselect_all(window: InteractivePlotWindow):
    window.unselect_all(None)
    assert window.active_scans == set()


@pytest.mark.parametrize(
    "text, expected_added",
    [
        ("scan2", True),
        ("scan_missing", False),
        ("", False),
        ("Not found: 123", False),
    ],
    ids=["valid", "unknown", "empty", "error_banner"],
)
def test_submit_scan(window: InteractivePlotWindow, text: str, expected_added: bool):
    window.submit_scan(text)
    assert ("scan2" in window.active_scans) is expected_added


def test_on_scan_toggle(window: InteractivePlotWindow):
    window.on_scan_toggle("scan2")
    assert "scan2" in window.active_scans
    window.on_scan_toggle("scan2")
    assert "scan2" not in window.active_scans
    window.on_scan_toggle(None)


def test_1d_x_selection_and_missing_scan_fallback(window: InteractivePlotWindow):
    _select_radio(window.widgets["radio_x"], "motor1")
    assert window.ax.get_xlabel() == "motor1"
    assert window.x_field is None

    window.active_scans.add("scan2")
    window.draw_plot()
    assert window.ax.get_xlabel() == POINT_NUMBER
    assert "scan scan2 missing 'motor1'" in window.ax.get_title()


def test_on_y_toggle(window: InteractivePlotWindow):
    window.active_y_states["det1"] = False
    window.on_y_toggle("det1")
    assert window.active_y_states["det1"] is True
    window.on_y_toggle("det1")
    assert window.active_y_states["det1"] is False
    window.on_y_toggle(None)


def test_on_log_toggle(window: InteractivePlotWindow):
    window.on_log_toggle("Log Scale")
    assert window.log_scale is True
    assert window.ax.get_yscale() == "log"

    window.on_log_toggle("Other")
    assert window.log_scale is True

    window.on_log_toggle("Log Scale")
    assert window.log_scale is False
    assert window.ax.get_yscale() == "linear"


@pytest.mark.parametrize(
    "values, expected",
    [
        (True, False),
        ([True, False], False),
        ([-3, 0, -0.5], False),
        (["Open", None], False),
        ([0, 2.5], True),
        (np.array([[-1.0, 0.0], [0.0, 3.0]]), True),
    ],
    ids=[
        "bool_scalar",
        "bool_list",
        "non_positive",
        "non_numeric",
        "positive",
        "2d_array",
    ],
)
def test_has_positive_number(values, expected: bool):
    assert _has_positive_number(values) is expected


@pytest.mark.parametrize(
    "y_vals, expected_scale",
    [
        ([-5, 0], "linear"),
        (["Open", "Closed"], "linear"),
        ([[1.0, 2.0], [3.0, 4.0]], "log"),
    ],
    ids=["non_positive", "string_enum", "waveform_2d"],
)
def test_1d_non_scalar_and_log_scale_channels(y_vals: list, expected_scale: str):
    win = InteractivePlotWindow(
        {"1": ScanRecord(data={"y": y_vals})}, initial_scan_id="1"
    )
    assert len(win.ax.lines) >= 1
    win.on_log_toggle("Log Scale")
    assert win.ax.get_yscale() == expected_scale


def test_update_plot_tracks_scans_fields_and_points(window: InteractivePlotWindow):
    window.scans_source["scan3"] = ScanRecord(data={"Point number": [1]})
    with (
        patch.object(window, "build_ui", wraps=window.build_ui) as spy_build,
        patch.object(window, "draw_plot", wraps=window.draw_plot) as spy_draw,
    ):
        window.update_plot()
        spy_build.assert_called_once()
        spy_draw.assert_called_once()

    assert "scan3" in window.active_scans

    # New point only redraws, without rebuilding widgets
    window.scans_source["scan3"].data["Point number"].append(2)
    with (
        patch.object(window, "build_ui") as mock_build,
        patch.object(window, "draw_plot") as mock_draw,
    ):
        window.update_plot()
        mock_build.assert_not_called()
        mock_draw.assert_called_once()

    # New field triggers a single UI rebuild on the change tick only
    window.scans_source["scan1"].data["new_det"] = [5, 10]
    window.update_plot()
    assert "new_det" in window.active_y_states
    with patch.object(window, "build_ui") as mock_build:
        window.update_plot()
        mock_build.assert_not_called()


def test_update_plot_closed_figure_noops(window: InteractivePlotWindow):
    plt.close(window.fig)
    with patch.object(window, "draw_plot") as mock_draw:
        window.update_plot()
        mock_draw.assert_not_called()


@pytest.mark.parametrize(
    "mode, expected_cls",
    [
        (PlotMode.GRID_2D, QuadMesh),
        (PlotMode.CONTOUR_2D, TriContourSet),
    ],
    ids=["grid_2d", "contour_2d"],
)
def test_2d_modes_build_controls_and_render(
    grid_data: dict[str, ScanRecord], mode: PlotMode, expected_cls: type
):
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(mode)

    assert win.mode == mode
    assert {"radio_x", "radio_y", "radio_z"} <= set(win.widgets)
    assert "check_y" not in win.widgets
    assert win.ax_z.get_visible()
    assert win.ax_cbar.get_visible()
    assert (win.x_field, win.y_field, win.z_field) == ("x_motor", "y_motor", "det")
    assert isinstance(win.ax.collections[0], expected_cls)
    assert win.ax.get_xlabel() == "x_motor"
    assert win.ax.get_ylabel() == "y_motor"
    assert win.ax_cbar.get_ylabel() == "det"


@pytest.mark.parametrize(
    "mode, xs, ys",
    [
        (
            PlotMode.GRID_2D,
            [float(i) for i in range(10)],
            [i * 0.37 for i in range(10)],
        ),
        (PlotMode.CONTOUR_2D, [0.0, 1.0, 2.0], [0.0, 0.0, 0.0]),
    ],
    ids=["non_grid_heatmap", "collinear_contour"],
)
def test_2d_falls_back_to_scatter(mode: PlotMode, xs: list[float], ys: list[float]):
    data = {
        "s": ScanRecord(
            data={"x": xs, "y": ys, "det": [float(i + 1) for i in range(len(xs))]}
        )
    }
    win = InteractivePlotWindow(data, initial_scan_id="s")
    win.on_mode_change(mode)
    assert isinstance(win.ax.collections[0], PathCollection)

    win.on_log_toggle("Log Scale")
    assert isinstance(win.ax.collections[0], PathCollection)
    assert isinstance(win.ax.collections[0].norm, LogNorm)


@pytest.mark.parametrize(
    "mode, expected_cls",
    [(PlotMode.GRID_2D, QuadMesh), (PlotMode.CONTOUR_2D, TriContourSet)],
    ids=["grid_2d", "contour_2d"],
)
def test_2d_log_scale_applies_lognorm(
    grid_data: dict[str, ScanRecord], mode: PlotMode, expected_cls: type
):
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(mode)
    win.on_log_toggle("Log Scale")

    mappable = win.ax.collections[0]
    assert isinstance(mappable, expected_cls)
    assert isinstance(mappable.norm, LogNorm)


@pytest.mark.parametrize(
    "zs, expected_bounds",
    [
        ([0.0, -1.0, -2.0], None),
        ([10.0, 10.0], (9.0, 11.0)),
        ([1.0, 100.0], (1.0, 100.0)),
    ],
    ids=["non_positive", "uniform_positive", "range"],
)
def test_get_2d_norm(
    grid_window: InteractivePlotWindow,
    zs: list[float],
    expected_bounds: tuple[float, float] | None,
):
    grid_window.log_scale = True
    norm = grid_window._get_2d_norm(zs)
    if expected_bounds is None:
        assert norm is None
    else:
        assert isinstance(norm, LogNorm)
        assert (norm.vmin, norm.vmax) == pytest.approx(expected_bounds)


def test_2d_axis_selection_and_mode_round_trip(grid_window: InteractivePlotWindow):
    win = grid_window
    win.on_x_change("y_motor")
    win.on_y_change("x_motor")
    win.on_z_change("x_motor")
    win.on_y_change(None)
    win.on_z_change(NO_FIELDS)
    assert (win.x_field, win.y_field, win.z_field) == ("y_motor", "x_motor", "x_motor")

    win.build_ui()
    assert win.widgets["radio_z"].value_selected == "x_motor"

    n_axes = len(win.fig.axes)
    win.draw_plot()
    assert len(win.fig.axes) == n_axes

    win.on_log_toggle("Log Scale")
    win.on_mode_change(PlotMode.LINE_1D)
    assert win.mode == PlotMode.LINE_1D
    assert win.log_scale is True
    assert "check_y" in win.widgets
    assert "radio_z" not in win.widgets


def test_2d_empty_and_multi_scan_states(grid_window: InteractivePlotWindow):
    win = grid_window
    win.active_scans.add("other")
    assert win.get_2d_scan() == "other"

    win.scans_source["other"].data = {"x_motor": [], "y_motor": [], "det": []}
    win.draw_plot()
    assert "waiting for data" in win.ax.get_title()

    win.unselect_all(None)
    assert win.get_2d_scan() is None
    assert "no scan selected" in win.ax.get_title()


def test_2d_single_field_scan_defaults():
    win = InteractivePlotWindow(
        {"grid": ScanRecord(data={"only": [1.0, 2.0]})}, initial_scan_id="grid"
    )
    win.on_mode_change(PlotMode.GRID_2D)
    assert (win.x_field, win.y_field, win.z_field) == ("only", "only", "only")


@pytest.mark.parametrize("label", [PlotMode.GRID_2D, "junk", None])
def test_on_mode_change_ignores_same_or_invalid(
    grid_window: InteractivePlotWindow, label: str | None
):
    with patch.object(grid_window, "build_ui") as mock_build:
        grid_window.on_mode_change(label)
        mock_build.assert_not_called()


def test_fit_toggle_and_y_toggle_select_fit_x(fit_window: InteractivePlotWindow):
    assert fit_window.widgets["radio_x"].value_selected == POINT_NUMBER
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert fit_window.widgets["radio_x"].value_selected == "field"
    assert np.asarray(fit_window.ax.lines[1].get_xdata()).tolist() == sorted(FIT_X)
    _select_radio(fit_window.widgets["radio_x"], POINT_NUMBER)
    assert len(fit_window.ax.lines) == 1
    assert "select X 'field' to show fits" in fit_window.ax.get_title()

    fit_window.active_y_states["det"] = False
    fit_window.on_y_toggle("det")
    assert fit_window.widgets["radio_x"].value_selected == "field"


@pytest.mark.parametrize("label", [None, "junk"])
def test_fit_toggle_ignores_unknown_labels(
    fit_window: InteractivePlotWindow, label: str | None
):
    fit_window.on_fit_toggle(label)
    assert not any(fit_window.active_fit_states.values())


@pytest.mark.parametrize(
    "kind, log_df, deriv_visible, expected_legend",
    [
        (FitCurve.GAUSSIAN, False, False, "Scan 47: Gaussian fit of det"),
        (FitCurve.D1, False, True, "Scan 47: d/dx of det"),
        (FitCurve.D2, False, True, "Scan 47: d²/dx² of det"),
        (FitCurve.D1, True, True, "Scan 47: d ln(det)/dx"),
        (FitCurve.D2, True, True, "Scan 47: d² ln(det)/dx²"),
    ],
    ids=["gaussian", "d1", "d2", "d1_log", "d2_log"],
)
def test_fit_curve_axes_and_legend(
    fit_window: InteractivePlotWindow,
    kind: FitCurve,
    log_df: bool,
    deriv_visible: bool,
    expected_legend: str,
):
    fit_window.scans_source["47"].analysis["det"] = _summary(log_df=log_df)
    fit_window.on_fit_toggle(kind)
    assert fit_window.ax_deriv.get_visible() is deriv_visible
    assert _legend_labels(fit_window) == ["Scan 47: det", expected_legend]


@pytest.mark.parametrize(
    "kinds, log_df, extra_plain_scan, expected",
    [
        ([FitCurve.D1], False, False, "d/d(field)"),
        ([FitCurve.D2], False, False, "d²/d(field)²"),
        ([FitCurve.D1, FitCurve.D2], False, False, "d/d(field), d²/d(field)²"),
        ([FitCurve.D1], True, False, "d ln(y)/d(field)"),
        ([FitCurve.D2], True, False, "d² ln(y)/d(field)²"),
        ([FitCurve.D1], True, True, "d/d(field), d ln(y)/d(field)"),
    ],
    ids=["d1", "d2", "both", "d1_log", "d2_log", "mixed_plain_and_log"],
)
def test_twin_axis_label(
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


def test_fit_text_box_formats_finite_metrics(fit_data: dict[str, ScanRecord]):
    fit_data["47"].analysis["det"] = _summary()
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.active_y_states = {"det": True, "field": False, "mon": False}
    assert len(win.ax.texts) == 0

    win.on_fit_toggle(FitCurve.GAUSSIAN)
    content = win.ax.texts[0].get_text()
    for token in ("Scan 47, det vs field", "centre=0", "FWHM=1.5", "COM=0.1"):
        assert token in content

    # Failed Gaussian (NaN params) omits Gaussian metrics without printing 'nan'
    nan = float("nan")
    fit_data["47"].analysis["det"] = FitSummary(
        x="field",
        y="det",
        gaussian=[],
        d1=[1.0] * len(FIT_Y),
        d2=[0.0] * len(FIT_Y),
        centre=nan,
        fwhm=nan,
        height=nan,
        amplitude=nan,
        sigma=nan,
        com=0.1,
        zero_crossing=[],
        max_slope_x=-1.0,
        min_slope_x=1.0,
    )
    win.on_fit_toggle(FitCurve.D1)
    deriv_text = win.ax_deriv.texts[0].get_text()
    assert "max_slope_x=-1" in deriv_text
    assert "nan" not in deriv_text


def test_fit_text_box_omitted_when_all_metrics_nan(fit_data: dict[str, ScanRecord]):
    nan = float("nan")
    fit_data["47"].analysis["det"] = FitSummary(
        x="field",
        y="det",
        gaussian=[],
        d1=[1.0] * len(FIT_Y),
        d2=[],
        centre=nan,
        fwhm=nan,
        height=nan,
        amplitude=nan,
        sigma=nan,
        com=nan,
        zero_crossing=[],
        max_slope_x=nan,
        min_slope_x=nan,
    )
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.active_y_states = {"det": True, "field": False, "mon": False}
    win.on_fit_toggle(FitCurve.D1)
    assert len(win.ax_deriv.texts) == 0


def test_multi_scan_fits_and_missing_x_fallback(fit_window: InteractivePlotWindow):
    fit_window.active_scans.add("48")
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert _legend_labels(fit_window) == [
        "Scan 47: det",
        "Scan 47: Gaussian fit of det",
        "Scan 48: det",
        "Scan 48: Gaussian fit of det",
    ]

    fit_window.scans_source["48"] = ScanRecord(
        data={"det": list(FIT_Y), "temp": list(FIT_X)},
        analysis={"det": _summary(x="temp")},
    )
    fit_window.draw_plot()
    assert fit_window.ax.get_xlabel() == POINT_NUMBER
    assert "scan 48 missing 'field'; using Point number" in fit_window.ax.get_title()

    _select_radio(fit_window.widgets["radio_x"], POINT_NUMBER)
    assert "fits use different X axes: field, temp" in fit_window.ax.get_title()


@pytest.mark.parametrize("mode", [PlotMode.GRID_2D, PlotMode.CONTOUR_2D])
def test_2d_hides_fit_controls_and_twin_axis(
    fit_window: InteractivePlotWindow, mode: PlotMode
):
    fit_window.on_fit_toggle(FitCurve.D1)
    fit_window.on_mode_change(mode)
    assert not fit_window.ax_deriv.get_visible()
    assert not fit_window.ax_fit.get_visible()
    assert "check_fit" not in fit_window.widgets


@pytest.mark.parametrize(
    "meta, expected_y",
    [
        (
            ScanMeta(
                start={"motors": ["a-motor"]},
                descriptors={"primary": {"hints": {"d": {"fields": ["det"]}}}},
            ),
            "det",
        ),
        (ScanMeta(start={"motors": ["a-motor"]}), "det"),
        (ScanMeta(start={"motors": ["a"]}), "det"),
        (ScanMeta(), "a-motor"),
    ],
    ids=[
        "descriptor_hint",
        "exact_motor_excluded",
        "prefixed_motor_excluded",
        "fallback_first",
    ],
)
def test_default_y_prefers_detector_over_motor(meta: ScanMeta, expected_y: str):
    scans = {
        "47": ScanRecord(data={"a-motor": list(FIT_X), "det": list(FIT_Y)}, meta=meta)
    }
    win = InteractivePlotWindow(scans, initial_scan_id="47")
    assert win.active_y_states == {f: f == expected_y for f in ("a-motor", "det")}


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

    scans["47"].analysis["det"] = _summary(x="a_motor", y="det")
    win.update_plot()
    assert win.active_y_states["det"] is expected_det_active
