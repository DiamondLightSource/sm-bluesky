from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import LogNorm
from matplotlib.tri import TriContourSet

from sm_bluesky.common.clients.interactive_plot import (
    NO_FIELDS,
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


@pytest.fixture
def sample_data():
    return {
        "scan1": ScanRecord(
            data={"Point number": [1, 2], "motor1": [0.1, 0.2], "det1": [10, 20]}
        ),
        "scan2": ScanRecord(data={"Point number": [1], "motor2": [0.5], "det1": [15]}),
    }


@pytest.fixture(autouse=True)
def mock_show(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    monkeypatch.setattr(plt, "pause", lambda *args, **kwargs: None)


@pytest.fixture
def window(sample_data):
    plt.close("all")
    return InteractivePlotWindow(sample_data, initial_scan_id="scan1")


def test_init(window: InteractivePlotWindow):
    assert "scan1" in window.active_scans
    assert len(window.scans) == 2
    assert "text_box" in window.widgets
    assert "unselect_btn" in window.widgets
    assert "scan_check" in window.widgets
    assert "radio_x" in window.widgets
    assert "check_y" in window.widgets


def test_get_active_fields(window: InteractivePlotWindow):
    fields = window.get_active_fields()
    assert "Point number" in fields
    assert "motor1" in fields
    assert "det1" in fields
    assert "motor2" not in fields


def test_get_visible_scans(window: InteractivePlotWindow):
    large_data = {f"scan{i}": ScanRecord(data={"Point number": [1]}) for i in range(15)}
    win = InteractivePlotWindow(large_data)
    win.active_scans.add("scan1")
    win.active_scans.add("scan10")

    vis = win.get_visible_scans()
    assert len(vis) == 10
    assert "scan1" in vis
    assert "scan10" in vis
    assert "scan14" in vis


def test_unselect_all(window: InteractivePlotWindow):
    window.unselect_all(None)
    assert len(window.active_scans) == 0


def test_submit_scan_valid(window: InteractivePlotWindow):
    window.active_scans.clear()
    window.submit_scan("scan2")
    assert "scan2" in window.active_scans


def test_submit_scan_invalid(window: InteractivePlotWindow):
    window.submit_scan("scan_missing")
    assert "scan_missing" not in window.active_scans


def test_submit_scan_empty_or_error(window: InteractivePlotWindow):
    initial_scans = set(window.active_scans)
    window.submit_scan("")
    assert window.active_scans == initial_scans

    window.submit_scan("Not found: 123")
    assert window.active_scans == initial_scans


def test_on_x_change(window: InteractivePlotWindow):
    with patch.object(window, "draw_plot") as mock_draw:
        window.on_x_change("motor1")
        mock_draw.assert_called_once()


def test_on_y_toggle(window: InteractivePlotWindow):
    window.active_y_states["det1"] = False
    with patch.object(window, "draw_plot") as mock_draw:
        window.on_y_toggle("det1")
        assert window.active_y_states["det1"] is True
        mock_draw.assert_called_once()

    window.on_y_toggle("det1")
    assert window.active_y_states["det1"] is False
    window.on_y_toggle(None)


def test_on_scan_toggle(window: InteractivePlotWindow):
    window.active_scans.clear()
    window.on_scan_toggle("scan2")
    assert "scan2" in window.active_scans
    window.on_scan_toggle("scan2")
    assert "scan2" not in window.active_scans
    window.on_scan_toggle(None)


def test_update_plot(window: InteractivePlotWindow):
    window.scans_source["scan3"] = ScanRecord(data={"Point number": [1]})
    with (
        patch.object(window, "build_ui") as mock_build,
        patch.object(window, "draw_plot") as mock_draw,
    ):
        window.update_plot()
        mock_build.assert_called_once()
        mock_draw.assert_called_once()

    assert "scan3" in window.scans
    assert "scan3" in window.active_scans

    window.scans_source["scan3"].data["Point number"].append(2)
    with (
        patch.object(window, "build_ui") as mock_build,
        patch.object(window, "draw_plot") as mock_draw,
    ):
        window.update_plot()
        mock_build.assert_not_called()
        mock_draw.assert_called_once()


def test_update_plot_closed(window: InteractivePlotWindow):
    plt.close(window.fig)
    with patch.object(window, "draw_plot") as mock_draw:
        window.update_plot()
        mock_draw.assert_not_called()


def test_draw_with_x_choice(window: InteractivePlotWindow):
    class MockRadio:
        value_selected = "motor1"

    window.widgets["radio_x"] = MockRadio()
    with patch.object(window.ax, "set_xlabel") as mock_xlabel:
        window.draw_plot()
        mock_xlabel.assert_called_with("motor1")


def test_build_ui_explicitly(window: InteractivePlotWindow):
    window.scans_source["scan1"].data["brand_new_motor"] = [5, 10]
    assert "brand_new_motor" not in window.active_y_states
    window.build_ui()
    assert "brand_new_motor" in window.active_y_states


def test_draw_plot_explicitly(window: InteractivePlotWindow):
    window.active_y_states["det1"] = True
    window.active_scans.add("scan1")
    window.draw_plot()
    assert len(window.ax.lines) > 0


def test_draw_plot_x_axis_fallback(window: InteractivePlotWindow):
    class MockRadio:
        value_selected = "motor1"

    window.widgets["radio_x"] = MockRadio()
    window.active_scans.add("scan1")
    window.active_scans.add("scan2")
    with patch.object(window.ax, "set_xlabel") as mock_xlabel:
        window.draw_plot()
        mock_xlabel.assert_called_with("Point number")


@pytest.fixture
def grid_data():
    xs = [0.0, 1.0, 2.0] * 3
    ys = [0.0] * 3 + [1.0] * 3 + [2.0] * 3
    return {
        "grid": ScanRecord(
            data={
                "x_motor": xs,
                "y_motor": ys,
                "det": [float(i) for i in range(9)],
            }
        ),
        "other": ScanRecord(data={"x_motor": [0.0], "y_motor": [0.0], "det": [1.0]}),
    }


@pytest.fixture
def grid_window(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.GRID_2D)
    return win


def test_mode_defaults_to_1d(window: InteractivePlotWindow):
    assert window.mode == PlotMode.LINE_1D
    assert "mode_radio" in window.widgets
    assert not window.ax_cbar.get_visible()
    assert not window.ax_z.get_visible()


def test_switch_to_2d_builds_2d_controls(grid_window: InteractivePlotWindow):
    win = grid_window
    assert win.mode == PlotMode.GRID_2D
    assert "radio_x" in win.widgets
    assert "radio_y" in win.widgets
    assert "radio_z" in win.widgets
    assert "check_y" not in win.widgets
    assert win.ax_z.get_visible()
    assert win.ax_cbar.get_visible()
    assert (win.x_field, win.y_field, win.z_field) == ("x_motor", "y_motor", "det")


def _filled_cells(win) -> int:
    mesh = win.ax.collections[0]
    return int(np.ma.masked_invalid(mesh.get_array()).count())


def test_2d_draw_heatmap_with_colorbar(grid_window: InteractivePlotWindow):
    win = grid_window
    assert len(win.ax.collections) == 1
    assert len(win.ax.lines) == 0
    assert isinstance(win.ax.collections[0], QuadMesh)
    assert _filled_cells(win) == 9
    assert win.ax.get_xlabel() == "x_motor"
    assert win.ax.get_ylabel() == "y_motor"
    assert win.ax_cbar.get_ylabel() == "det"
    assert win.ax.collections[0].get_cmap().name == "viridis"


def test_2d_falls_back_to_scatter_when_not_on_a_grid(
    grid_window: InteractivePlotWindow,
):
    win = grid_window
    scan = win.scans_source["grid"].data
    scan["x_motor"] = [float(i) for i in range(10)]
    scan["y_motor"] = [i * 0.37 for i in range(10)]
    scan["det"] = [float(i) for i in range(10)]
    win.draw_plot()
    assert not isinstance(win.ax.collections[0], QuadMesh)
    assert len(np.asarray(win.ax.collections[0].get_offsets())) == 10
    assert win.ax_cbar.get_visible()


def test_2d_selection_changes_update_state_and_plot(grid_window: InteractivePlotWindow):
    win = grid_window
    win.on_x_change("y_motor")
    win.on_y_change("x_motor")
    win.on_z_change("x_motor")
    assert (win.x_field, win.y_field, win.z_field) == ("y_motor", "x_motor", "x_motor")
    assert win.ax.get_xlabel() == "y_motor"
    assert win.ax.get_ylabel() == "x_motor"
    assert win.ax_cbar.get_ylabel() == "x_motor"


def test_2d_selection_survives_ui_rebuild(grid_window: InteractivePlotWindow):
    win = grid_window
    win.on_z_change("y_motor")
    win.build_ui()
    assert win.z_field == "y_motor"
    assert win.widgets["radio_z"].value_selected == "y_motor"


def test_2d_ignores_placeholder_and_none_labels(grid_window: InteractivePlotWindow):
    win = grid_window
    win.on_x_change(None)
    win.on_y_change(None)
    win.on_z_change(None)
    win.on_y_change(NO_FIELDS)
    win.on_z_change(NO_FIELDS)
    assert (win.x_field, win.y_field, win.z_field) == ("x_motor", "y_motor", "det")


def test_2d_uses_most_recent_active_scan(grid_window: InteractivePlotWindow):
    win = grid_window
    assert win.get_2d_scan() == "grid"
    win.active_scans.add("other")
    assert win.get_2d_scan() == "other"
    win.build_ui()
    win.draw_plot()
    assert _filled_cells(win) == 1
    assert "Scan other" in win.ax.get_title()


def test_2d_no_scan_selected(grid_window: InteractivePlotWindow):
    win = grid_window
    win.unselect_all(None)
    assert win.get_2d_scan() is None
    assert win.get_2d_fields() == []
    assert len(win.ax.collections) == 0
    assert "no scan selected" in win.ax.get_title()
    assert (win.x_field, win.y_field, win.z_field) == (None, None, None)


def test_2d_waiting_for_data(grid_data):
    plt.close("all")
    grid_data["grid"] = ScanRecord(data={"x_motor": [], "y_motor": [], "det": []})
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.GRID_2D)
    assert len(win.ax.collections) == 0
    assert "waiting for data" in win.ax.get_title()
    assert not win.ax_cbar.get_visible()


def test_2d_incomplete_rows_and_mismatched_columns(grid_window: InteractivePlotWindow):
    win = grid_window
    win.scans_source["grid"].data["det"] = [1.0, 2.0, 3.0, 4.0]
    win.draw_plot()
    assert _filled_cells(win) == 4


def test_2d_update_plot_picks_up_new_points(grid_window: InteractivePlotWindow):
    win = grid_window
    win.update_plot()
    n_before = _filled_cells(win)
    for column in win.scans_source["grid"].data.values():
        column.append(9.0)
    win.update_plot()
    assert _filled_cells(win) == n_before + 1


def test_2d_redraw_reuses_single_colorbar_axes(grid_window: InteractivePlotWindow):
    win = grid_window
    n_axes = len(win.fig.axes)
    for _ in range(3):
        win.draw_plot()
    assert len(win.fig.axes) == n_axes


def test_switch_back_to_1d_restores_1d_controls(grid_window: InteractivePlotWindow):
    win = grid_window
    win.on_mode_change(PlotMode.LINE_1D)
    assert win.mode == PlotMode.LINE_1D
    assert "check_y" in win.widgets
    assert "radio_y" not in win.widgets
    assert "radio_z" not in win.widgets
    assert not win.ax_cbar.get_visible()
    assert not win.ax_z.get_visible()
    assert "Point number" in [t.get_text() for t in win.widgets["radio_x"].labels]


def test_on_mode_change_ignores_unknown_and_same_mode(
    grid_window: InteractivePlotWindow,
):
    win = grid_window
    with patch.object(win, "build_ui") as mock_build:
        win.on_mode_change(PlotMode.GRID_2D)
        win.on_mode_change("junk")
        win.on_mode_change(None)
        mock_build.assert_not_called()


def test_1d_x_change_does_not_touch_2d_state(window: InteractivePlotWindow):
    window.on_x_change("motor1")
    assert window.x_field is None


def test_2d_single_field_scan_defaults(grid_data):
    plt.close("all")
    grid_data["grid"] = ScanRecord(data={"only": [1.0, 2.0]})
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.GRID_2D)
    assert (win.x_field, win.y_field, win.z_field) == ("only", "only", "only")


def test_switch_to_contour_builds_2d_controls(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    assert win.mode == PlotMode.CONTOUR_2D
    assert "radio_x" in win.widgets
    assert "radio_y" in win.widgets
    assert "radio_z" in win.widgets
    assert "check_y" not in win.widgets
    assert win.ax_z.get_visible()
    assert win.ax_cbar.get_visible()


def test_contour_draw_with_colorbar(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    assert win.ax_cbar.get_visible()
    assert win.ax.get_xlabel() == "x_motor"
    assert win.ax.get_ylabel() == "y_motor"
    assert win.ax_cbar.get_ylabel() == "det"
    assert isinstance(win.ax.collections[0], TriContourSet)


def test_contour_draw_fallback_collinear(grid_data):
    plt.close("all")
    grid_data["grid"] = ScanRecord(
        data={
            "x_motor": [0.0, 1.0, 2.0],
            "y_motor": [0.0, 0.0, 0.0],
            "det": [1.0, 2.0, 3.0],
        }
    )
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    assert win.ax_cbar.get_visible()
    assert isinstance(win.ax.collections[0], PathCollection)

    win.on_log_toggle("Log Scale")
    assert isinstance(win.ax.collections[0], PathCollection)
    assert isinstance(win.ax.collections[0].norm, LogNorm)


def test_contour_no_scan_selected(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    win.unselect_all(None)
    assert "no scan selected" in win.ax.get_title()
    assert len(win.ax.collections) == 0


def test_contour_waiting_for_data(grid_data):
    plt.close("all")
    grid_data["grid"] = ScanRecord(data={"x_motor": [], "y_motor": [], "det": []})
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    assert "waiting for data" in win.ax.get_title()
    assert not win.ax_cbar.get_visible()


def test_log_scale_default_false(window: InteractivePlotWindow):
    assert window.log_scale is False
    assert "check_log" in window.widgets


def test_on_log_toggle(window: InteractivePlotWindow):
    with patch.object(window, "draw_plot") as mock_draw:
        window.on_log_toggle("Log Scale")
        assert window.log_scale is True
        mock_draw.assert_called_once()

        window.on_log_toggle("Log Scale")
        assert window.log_scale is False
        assert mock_draw.call_count == 2

    window.on_log_toggle("Other")
    assert window.log_scale is False


def test_1d_log_scale(window: InteractivePlotWindow):
    assert window.ax.get_yscale() == "linear"
    window.on_log_toggle("Log Scale")
    assert window.ax.get_yscale() == "log"
    window.on_log_toggle("Log Scale")
    assert window.ax.get_yscale() == "linear"


def test_1d_log_scale_non_positive():
    plt.close("all")
    data = {"1": ScanRecord(data={"y1": [-5, 0], "y2": [-1, -2]})}
    win = InteractivePlotWindow(data, initial_scan_id="1")
    win.on_log_toggle("Log Scale")
    assert win.ax.get_yscale() == "linear"


def test_2d_log_scale_heatmap(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.GRID_2D)
    win.on_log_toggle("Log Scale")
    assert isinstance(win.ax.collections[0], QuadMesh)
    mappable = win.ax.collections[0]
    assert isinstance(mappable.norm, LogNorm)
    assert win.ax_cbar.get_visible()


def test_2d_log_scale_contour(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    win.on_log_toggle("Log Scale")
    assert isinstance(win.ax.collections[0], TriContourSet)
    mappable = win.ax.collections[0]
    assert isinstance(mappable.norm, LogNorm)
    assert win.ax_cbar.get_visible()


def test_2d_log_scale_non_positive():
    plt.close("all")
    data = {
        "grid": ScanRecord(
            data={
                "x": [0, 1, 0, 1],
                "y": [0, 0, 1, 1],
                "det": [0.0, -1.0, -2.0, 0.0],
            }
        )
    }
    win = InteractivePlotWindow(data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.GRID_2D)
    win.on_log_toggle("Log Scale")
    assert win._get_2d_norm([0.0, -1.0, -2.0]) is None
    mappable = win.ax.collections[0]
    assert not isinstance(mappable.norm, LogNorm)


def test_2d_log_scale_uniform_positive():
    plt.close("all")
    data = {
        "grid": ScanRecord(
            data={
                "x": [0, 1, 0, 1],
                "y": [0, 0, 1, 1],
                "det": [10.0, 10.0, 10.0, 10.0],
            }
        )
    }
    win = InteractivePlotWindow(data, initial_scan_id="grid")
    win.on_mode_change(PlotMode.GRID_2D)
    win.on_log_toggle("Log Scale")
    norm = win.ax.collections[0].norm
    assert isinstance(norm, LogNorm)
    assert norm.vmin == pytest.approx(9.0)
    assert norm.vmax == pytest.approx(11.0)


def test_log_scale_persists_across_mode_changes(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid")
    win.on_log_toggle("Log Scale")
    assert win.log_scale is True
    win.on_mode_change(PlotMode.GRID_2D)
    assert win.log_scale is True
    assert isinstance(win.ax.collections[0].norm, LogNorm)
    win.on_mode_change(PlotMode.LINE_1D)
    assert win.log_scale is True
    assert win.ax.get_yscale() == "log"


def test_2d_log_scale_contour_single_decade():
    plt.close("all")
    data = {
        "scan": ScanRecord(
            data={
                "x": [0, 1, 2, 0, 1, 2, 0, 1, 2],
                "y": [0, 0, 0, 1, 1, 1, 2, 2, 2],
                "det": [1e8, 2e8, 3e8, 4e8, 5e8, 6e8, 7e8, 8e8, 9e8],
            }
        )
    }
    win = InteractivePlotWindow(data, initial_scan_id="scan")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    win.on_log_toggle("Log Scale")
    assert win.log_scale is True
    assert isinstance(win.ax.collections[0], TriContourSet)
    assert isinstance(win.ax.collections[0].norm, LogNorm)


def test_2d_contour_large_z_overflow():
    """Ensure z values exceeding 32 bit do not trigger OverflowError
    and default to scatter"""
    plt.close("all")
    data = {
        "scan": ScanRecord(
            data={
                "x": [0, 1, 2, 0, 1, 2, 0, 1, 2],
                "y": [0, 0, 0, 1, 1, 1, 2, 2, 2],
                "det": [1e8, 5e8, 4.5e9, 2e8, 3e9, 1e9, 4e8, 2.5e9, 3.5e19],
            }
        )
    }
    win = InteractivePlotWindow(data, initial_scan_id="scan")
    win.on_mode_change(PlotMode.CONTOUR_2D)
    assert isinstance(win.ax.collections[0], TriContourSet)

    win.on_log_toggle("Log Scale")
    assert isinstance(win.ax.collections[0], TriContourSet)


def test_custom_cmap(grid_data):
    plt.close("all")
    win = InteractivePlotWindow(grid_data, initial_scan_id="grid", cmap="plasma")
    win.on_mode_change(PlotMode.GRID_2D)
    assert win.cmap == "plasma"
    assert win.ax.collections[0].get_cmap().name == "plasma"


def test_invalid_cmap_fallback(grid_data):
    plt.close("all")
    with patch("click.secho") as mock_secho:
        win_bad = InteractivePlotWindow(
            grid_data, initial_scan_id="grid", cmap="not_a_colormap"
        )
        assert win_bad.cmap == "viridis"
        mock_secho.assert_called_once_with(
            "Unknown colormap 'not_a_colormap', falling back to 'viridis'.",
            fg="yellow",
        )


FIT_X = [-2.0, -1.0, 0.0, 1.0, 2.0, 1.0, 0.0, -1.0, -2.0]
FIT_Y = [1.0, 5.0, 20.0, 5.0, 1.0, 5.0, 20.0, 5.0, 1.0]


def _summary(y: str = "det", x: str = "field") -> FitSummary:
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
    )


@pytest.fixture
def fit_data():
    return {
        "47": ScanRecord(
            data={"det": list(FIT_Y), "mon": [3.0] * 9, "field": list(FIT_X)}
        ),
        "48": ScanRecord(
            data={"det": list(FIT_Y), "mon": [3.0] * 9, "field": list(FIT_X)}
        ),
    }


@pytest.fixture
def fit_window(fit_data):
    plt.close("all")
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


def test_fit_check_buttons_offer_each_curve(fit_window: InteractivePlotWindow):
    labels = [t.get_text() for t in fit_window.widgets["check_fit"].labels]
    assert labels == [str(kind) for kind in FitCurve]


def test_fit_toggle_selects_fit_x(fit_window: InteractivePlotWindow):
    assert fit_window.widgets["radio_x"].value_selected == POINT_NUMBER
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert fit_window.widgets["radio_x"].value_selected == "field"
    assert fit_window.ax.get_xlabel() == "field"


def test_y_toggle_selects_fit_x_when_fits_shown(fit_window: InteractivePlotWindow):
    fit_window.active_fit_states[FitCurve.GAUSSIAN] = True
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
    "kind, expected",
    [
        (FitCurve.GAUSSIAN, "Scan 47: Gaussian fit of det"),
        (FitCurve.D1, "Scan 47: d/dx of det"),
        (FitCurve.D2, "Scan 47: d²/dx² of det"),
    ],
)
def test_fit_curve_legend_names_scan_and_channel(
    fit_window: InteractivePlotWindow, kind: FitCurve, expected: str
):
    fit_window.on_fit_toggle(kind)
    assert _legend_labels(fit_window) == ["Scan 47: det", expected]


@pytest.mark.parametrize(
    "kind, deriv_visible",
    [(FitCurve.GAUSSIAN, False), (FitCurve.D1, True), (FitCurve.D2, True)],
)
def test_derivatives_drawn_on_twin_axis(
    fit_window: InteractivePlotWindow, kind: FitCurve, deriv_visible: bool
):
    fit_window.on_fit_toggle(kind)
    assert fit_window.ax_deriv.get_visible() is deriv_visible
    assert len(fit_window.ax_deriv.lines) == int(deriv_visible)
    assert len(fit_window.ax.lines) == 1 + int(not deriv_visible)


@pytest.mark.parametrize(
    "kinds, expected",
    [
        ([FitCurve.D1], "d/d(field)"),
        ([FitCurve.D2], "d²/d(field)²"),
        ([FitCurve.D1, FitCurve.D2], "d/d(field), d²/d(field)²"),
    ],
)
def test_twin_axis_label(
    fit_window: InteractivePlotWindow, kinds: list[FitCurve], expected: str
):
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
)
def test_1d_ylabel_names_channels(
    fit_window: InteractivePlotWindow, channels: list[str], expected: str
):
    fit_window.active_y_states = {f: f in channels for f in ("det", "field", "mon")}
    fit_window.draw_plot()
    assert fit_window.ax.get_ylabel() == expected


def test_fit_text_box_shows_parameters(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    (text,) = fit_window.ax.texts
    content = text.get_text()
    assert "Scan 47, det vs field" in content
    assert "centre=0" in content
    assert "FWHM=1.5" in content
    assert "height=19" in content
    assert "amplitude=30" in content
    assert "COM=0.1" in content


def test_no_fit_text_box_without_fit_curves(fit_window: InteractivePlotWindow):
    assert len(fit_window.ax.texts) == 0


def test_fit_hidden_when_x_differs(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    fit_window.widgets["radio_x"].set_active(0)
    assert fit_window.ax.get_xlabel() == POINT_NUMBER
    assert len(fit_window.ax.lines) == 1
    assert len(fit_window.ax.texts) == 0
    assert "select X 'field' to show fits" in fit_window.ax.get_title()


def test_fit_title_names_scan_missing_x(fit_data: dict[str, ScanRecord]):
    plt.close("all")
    fit_data["47"].analysis["det"] = _summary()
    fit_data["48"] = ScanRecord(data={"det": list(FIT_Y)})
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.active_y_states = {"det": True, "field": False, "mon": False}
    win.on_fit_toggle(FitCurve.GAUSSIAN)
    win.active_scans.add("48")
    win.draw_plot()
    assert win.ax.get_xlabel() == POINT_NUMBER
    assert "scan 48 missing 'field'; using Point number" in win.ax.get_title()
    assert "select X 'field'" not in win.ax.get_title()


def test_fit_drawn_sorted_by_x(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    xs = fit_window.ax.lines[1].get_xdata()
    assert np.asarray(xs).tolist() == sorted(FIT_X)


def test_multi_scan_fits_labelled_per_scan(fit_window: InteractivePlotWindow):
    fit_window.active_scans.add("48")
    fit_window.on_fit_toggle(FitCurve.GAUSSIAN)
    assert _legend_labels(fit_window) == [
        "Scan 47: det",
        "Scan 47: Gaussian fit of det",
        "Scan 48: det",
        "Scan 48: Gaussian fit of det",
    ]


def test_fit_toggle_without_analysis_draws_data_only(fit_data):
    plt.close("all")
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.active_y_states = {"det": True, "field": False, "mon": False}
    win.on_fit_toggle(FitCurve.GAUSSIAN)
    assert len(win.ax.lines) == 1
    assert win.widgets["radio_x"].value_selected == POINT_NUMBER


@pytest.mark.parametrize("mode", [PlotMode.GRID_2D, PlotMode.CONTOUR_2D])
def test_2d_hides_fit_controls_and_twin_axis(
    fit_window: InteractivePlotWindow, mode: PlotMode
):
    fit_window.on_fit_toggle(FitCurve.D1)
    fit_window.on_mode_change(mode)
    assert not fit_window.ax_deriv.get_visible()
    assert not fit_window.ax_fit.get_visible()
    assert "check_fit" not in fit_window.widgets


def test_update_plot_redraws_when_analysis_arrives(fit_data):
    plt.close("all")
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.update_plot()
    fit_data["47"].analysis["det"] = _summary()
    with patch.object(win, "draw_plot") as mock_draw:
        win.update_plot()
        mock_draw.assert_called_once()


def test_derivative_offset_text_on_right(fit_window: InteractivePlotWindow):
    fit_window.on_fit_toggle(FitCurve.D1)
    assert fit_window.ax_deriv.yaxis.offsetText.get_position()[0] == 1


def test_derivative_fit_text_omits_nan_gaussian_params(fit_data: dict[str, ScanRecord]):
    plt.close("all")
    nan = float("nan")
    failed_gauss = FitSummary(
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
    fit_data["47"].analysis["det"] = failed_gauss
    win = InteractivePlotWindow(fit_data, initial_scan_id="47")
    win.active_y_states = {"det": True, "field": False, "mon": False}
    win.on_fit_toggle(FitCurve.D1)
    (text,) = win.ax_deriv.texts
    content = text.get_text()
    assert "max_slope_x=-1" in content
    assert "min_slope_x=1" in content
    assert "COM=0.1" in content
    assert "centre=" not in content
    assert "FWHM=" not in content
    assert "nan" not in content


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
)
def test_default_y_prefers_detector_over_motor(meta: ScanMeta, expected_y: str):
    plt.close("all")
    scans = {
        "47": ScanRecord(data={"a-motor": list(FIT_X), "det": list(FIT_Y)}, meta=meta)
    }
    win = InteractivePlotWindow(scans, initial_scan_id="47")
    assert win.active_y_states[expected_y] is True
    assert sum(win.active_y_states.values()) == 1


def test_update_plot_switches_auto_default_y_when_analysis_arrives():
    plt.close("all")
    scans = {"47": ScanRecord(data={"a_motor": list(FIT_X), "det": list(FIT_Y)})}
    win = InteractivePlotWindow(scans, initial_scan_id="47")
    assert win.active_y_states == {"a_motor": True, "det": False}

    scans["47"].analysis["det"] = _summary(x="a_motor", y="det")
    win.update_plot()
    assert win.active_y_states == {"a_motor": False, "det": True}


def test_update_plot_preserves_manual_y_when_analysis_arrives():
    plt.close("all")
    scans = {"47": ScanRecord(data={"a_motor": list(FIT_X), "det": list(FIT_Y)})}
    win = InteractivePlotWindow(scans, initial_scan_id="47")
    win.on_y_toggle("det")
    win.on_y_toggle("det")
    assert win.active_y_states == {"a_motor": True, "det": False}

    scans["47"].analysis["det"] = _summary(x="a_motor", y="det")
    win.update_plot()
    assert win.active_y_states == {"a_motor": True, "det": False}
