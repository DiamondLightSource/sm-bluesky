import math
from collections.abc import Callable
from enum import StrEnum
from typing import Any

import click
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LogNorm
from matplotlib.tri import Triangulation
from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

from sm_bluesky.common.math.rebinning import (
    extract_xyz,
    grid_heatmap,
)

from .scan_models import POINT_NUMBER, FitSummary, ScanRecord


class PlotMode(StrEnum):
    """Supported plotting modes for the interactive plot window."""

    LINE_1D = "1D Line"
    GRID_2D = "2D Grid"
    CONTOUR_2D = "2D Contour"


class FitCurve(StrEnum):
    """Analysis curves that can be overlaid on the selected Y channels."""

    GAUSSIAN = "Gaussian fit"
    D1 = "d/dx"
    D2 = "d²/dx²"


DEFAULT_CMAP = "viridis"
NO_FIELDS = "(no data)"
MAX_YLABEL_CHANNELS = 2
MAX_FIT_METRICS = 3
AX_1D = (0.09, 0.10, 0.63, 0.83)
AX_1D_TWIN = (0.09, 0.10, 0.58, 0.83)
AX_2D = (0.09, 0.10, 0.56, 0.83)
AX_CBAR = (0.670, 0.10, 0.020, 0.83)
# Side-panel rectangles (left, bottom, width, height) in figure coordinates.
PANEL_FIXED = {
    "scan_txt": (0.76, 0.920, 0.21, 0.035),
    "scan": (0.76, 0.735, 0.21, 0.145),
    "scan_btn": (0.76, 0.695, 0.21, 0.030),
    "mode": (0.76, 0.575, 0.21, 0.085),
    "log": (0.76, 0.530, 0.21, 0.035),
}
PANEL_1D = {
    "x": (0.76, 0.325, 0.21, 0.170),
    "y": (0.76, 0.130, 0.21, 0.170),
    "fit": (0.76, 0.025, 0.21, 0.080),
}
PANEL_2D = {
    "x": (0.76, 0.380, 0.21, 0.115),
    "y": (0.76, 0.225, 0.21, 0.115),
    "z": (0.76, 0.070, 0.21, 0.115),
}


def _has_positive_number(values: Any) -> bool:
    """Return True if values contain at least one positive real number."""
    if isinstance(values, bool):
        return False
    if isinstance(values, int | float | np.number):
        return bool(values > 0)
    if isinstance(values, list | tuple | np.ndarray):
        return any(_has_positive_number(v) for v in values)
    return False


class InteractivePlotWindow:
    """Interactive Matplotlib window for live plotting of 1D and 2D scan data.

    Provides UI controls to select active scans, switch between 1D line,
    2D grid heatmap, and 2D contour plot modes, toggle logarithmic scaling,
    and choose X/Y/Z data channels. In 1D mode, fit curves from each scan's
    ``analysis`` (Gaussian fit, d/dx, d²/dx²) can be overlaid on the selected
    Y channels: fits are drawn only against the X they were fitted on,
    derivatives use a right-hand axis, and the legend lists the fit metrics. The
    default Y channel prefers a successfully fitted channel, then a hinted
    detector.

    Parameters
    ----------
    scans_source : dict[str, ScanRecord]
        Mapping of scan IDs to ``ScanRecord`` objects holding measured data,
        fit summaries, and Bluesky metadata.
    initial_scan_id : Any | None, optional
        Scan ID to select initially. If not found or None, defaults to the most
        recent scan in ``scans_source``.
    cmap : str, optional
        Matplotlib colormap name used for 2D plots. Defaults to ``"viridis"``.
    """

    def __init__(
        self,
        scans_source: dict[str, ScanRecord],
        initial_scan_id: Any | None = None,
        cmap: str = DEFAULT_CMAP,
    ):
        self.scans_source = scans_source
        self.scans = list(self.scans_source.keys())
        self.active_scans: set[Any] = set()

        if initial_scan_id in self.scans:
            self.active_scans.add(initial_scan_id)
        elif self.scans:
            self.active_scans.add(self.scans[-1])

        if cmap not in colormaps:
            click.secho(
                f"Unknown colormap '{cmap}', falling back to '{DEFAULT_CMAP}'.",
                fg="yellow",
            )
            cmap = DEFAULT_CMAP
        self.cmap: str = cmap

        self.active_y_states: dict[str, bool] = {}
        self._auto_default_y: str | None = None
        # X picked by the user in 1D mode; automatic fit-X switching respects it.
        self._manual_x: str | None = None
        self.active_fit_states: dict[FitCurve, bool] = dict.fromkeys(FitCurve, False)
        self.last_seen_points: dict[Any, int] = {}
        self._last_seen_fields: list[str] = []
        self._last_seen_analysis: tuple[tuple[Any, str, FitSummary], ...] = ()

        self.mode: PlotMode = PlotMode.LINE_1D
        self.log_scale: bool = False
        self.x_field: str | None = None
        self.y_field: str | None = None
        self.z_field: str | None = None

        self.widgets: dict[str, Any] = {}

        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.ax.set_position(AX_1D)
        self.ax_deriv = self.ax.twinx()
        self.ax_deriv.set_visible(False)
        # Keep the main axis (data, legend, fit box) above the derivative axis.
        self.ax.set_zorder(self.ax_deriv.get_zorder() + 1)

        self.ax_scan_txt = plt.axes(PANEL_FIXED["scan_txt"])
        self.ax_scan = plt.axes(PANEL_FIXED["scan"])
        self.ax_scan_btn = plt.axes(PANEL_FIXED["scan_btn"])
        self.ax_mode = plt.axes(PANEL_FIXED["mode"])
        self.ax_log = plt.axes(PANEL_FIXED["log"])
        self.ax_x = plt.axes(PANEL_1D["x"])
        self.ax_y = plt.axes(PANEL_1D["y"])
        self.ax_z = plt.axes(PANEL_2D["z"])
        self.ax_fit = plt.axes(PANEL_1D["fit"])
        self.ax_cbar = plt.axes(AX_CBAR)
        self.ax_z.set_visible(False)
        self.ax_cbar.set_visible(False)

        # Text box for adding scan
        self.ax_scan_txt.set_title("Add Scan ID", fontsize=10, fontweight="bold")
        self.widgets["text_box"] = TextBox(self.ax_scan_txt, "", initial="")
        self.widgets["text_box"].on_submit(self.submit_scan)

        # Unselect scan
        self.widgets["unselect_btn"] = Button(self.ax_scan_btn, "Unselect All")
        self.widgets["unselect_btn"].on_clicked(self.unselect_all)

        # Plot mode
        self.ax_mode.set_title("Plot Mode", fontsize=10, fontweight="bold")
        self.widgets["mode_radio"] = RadioButtons(
            self.ax_mode, list(PlotMode), active=0
        )
        self.widgets["mode_radio"].on_clicked(self.on_mode_change)

        self.build_ui()
        self.draw_plot()
        plt.show(block=False)

    def submit_scan(self, text: str) -> None:
        """Add a scan ID from the text box to the active scans and redraw."""
        if not text or text.startswith("Not found:"):
            return
        s_id = text
        if s_id in self.scans_source:
            self.active_scans.add(s_id)
            self.widgets["text_box"].set_val("")
            self.build_ui()
            self._select_fit_x()
            self.draw_plot()
        else:
            click.secho(f"Scan '{s_id}' not found.", fg="red")
            self.widgets["text_box"].eventson = False
            self.widgets["text_box"].set_val(f"Not found: {text}")
            self.widgets["text_box"].eventson = True
            self.fig.canvas.draw_idle()

    def unselect_all(self, event: Any) -> None:
        """Clear all active scan selections and redraw."""
        self.active_scans.clear()
        self._auto_default_y = None
        self.build_ui()
        self.draw_plot()

    def get_active_fields(self) -> list[str]:
        """Return a sorted list of all data fields across active scans."""
        fields = set()
        for s_id in self.active_scans:
            fields.update(list(self.scans_source[s_id].data))
        return sorted(fields)

    def get_ordered_active_scans(self) -> list[Any]:
        """Return the active scan IDs in scan order."""
        return [s for s in self.scans if s in self.active_scans]

    def get_visible_scans(self) -> list[Any]:
        """Return up to 10 active and most recent scan IDs in scan order."""
        max_items = 10
        visible = list(self.active_scans)
        for s in reversed(self.scans):
            if len(visible) >= max_items:
                break
            if s not in visible:
                visible.append(s)
        visible.sort(key=lambda s: self.scans.index(s))
        return visible

    def get_2d_scan(self) -> Any | None:
        """Return the most recent active scan ID for 2D plotting, or None."""
        if not self.active_scans:
            return None
        n_scans = len(self.scans)
        return max(
            self.active_scans,
            key=lambda s: self.scans.index(s) if s in self.scans else n_scans,
        )

    def get_2d_fields(self) -> list[str]:
        """Return the available field names for the current 2D scan."""
        s_id = self.get_2d_scan()
        if s_id is None:
            return []
        return list(self.scans_source[s_id].data.keys())

    def _clear_widgets(self, *names: str) -> None:
        """Remove and disconnect the specified Matplotlib widgets."""
        for name in names:
            widget = self.widgets.pop(name, None)
            disconnect = getattr(widget, "disconnect_events", None)
            if disconnect is not None:
                disconnect()

    def _apply_layout(self) -> None:
        """Position axes and toggle visibility of 2D controls by plot mode."""
        if self.mode in (PlotMode.GRID_2D, PlotMode.CONTOUR_2D):
            self.ax.set_position(AX_2D)
            self.ax_cbar.set_visible(True)
            self.ax_deriv.cla()
            self.ax_deriv.set_visible(False)
            self.ax_fit.set_visible(False)
            self.ax_x.set_position(PANEL_2D["x"])
            self.ax_y.set_position(PANEL_2D["y"])
            self.ax_z.set_visible(True)
        else:
            self.ax.set_position(AX_1D)
            self.ax_cbar.cla()
            self.ax_cbar.set_visible(False)
            self.ax_x.set_position(PANEL_1D["x"])
            self.ax_y.set_position(PANEL_1D["y"])
            self.ax_fit.set_visible(True)
            self.ax_z.cla()
            self.ax_z.set_visible(False)

    def build_ui(self) -> None:
        """Rebuild interactive widgets for the current scans and plot mode."""
        old_x = (
            self.widgets["radio_x"].value_selected
            if "radio_x" in self.widgets
            else self.x_field
        )
        self._clear_widgets(
            "scan_check",
            "check_log",
            "radio_x",
            "check_y",
            "check_fit",
            "radio_y",
            "radio_z",
        )
        self.ax_scan.cla()
        self.ax_fit.cla()
        self.ax_log.cla()
        self.ax_x.cla()
        self.ax_y.cla()
        self.ax_z.cla()

        vis_scans = self.get_visible_scans()
        scan_labels = [str(s) for s in vis_scans]

        self.ax_scan.set_title("Recent / Active Scans", fontsize=10, fontweight="bold")
        self.widgets["scan_check"] = CheckButtons(
            self.ax_scan,
            scan_labels,
            actives=[(s in self.active_scans) for s in vis_scans],
        )

        self.widgets["check_log"] = CheckButtons(
            self.ax_log,
            ["Log Scale"],
            actives=[self.log_scale],
        )
        self.widgets["check_log"].on_clicked(self.on_log_toggle)

        self._apply_layout()
        if self.mode in (PlotMode.GRID_2D, PlotMode.CONTOUR_2D):
            self._build_controls_2d()
        else:
            self._build_controls_1d(old_x)

        self.widgets["scan_check"].on_clicked(self.on_scan_toggle)

    def _default_y(self, fields: list[str]) -> str | None:
        """Pick Y: Gaussian fitted, any fit, hinted detector, non-motor, then first."""
        if not fields:
            return None

        records = [self.scans_source[s] for s in self.active_scans]
        metas_with_axes = [r.meta for r in records if r.meta.scan_axes]

        gaussian_fitted = {
            f for r in records for f, s in list(r.analysis.items()) if s.gaussian
        }
        fitted = {f for r in records for f in list(r.analysis)}
        detectors = {f for r in records for f in r.meta.detector_fields}
        non_axes = {
            f for f in fields if any(not m.is_scan_axis(f) for m in metas_with_axes)
        }

        for preferred in (gaussian_fitted, fitted, detectors, non_axes):
            for f in fields:
                if f in preferred:
                    return f
        return fields[0]

    def _build_controls_1d(self, old_x: str | None = None) -> None:
        """Build X-axis radio buttons and Y-channel checkboxes for 1D mode."""
        self.ax_x.set_title("X Axis", fontsize=10, fontweight="bold")
        fields = self.get_active_fields()
        x_options = [POINT_NUMBER] + fields

        active_x_idx = 0
        if old_x in x_options:
            active_x_idx = x_options.index(old_x)

        self.widgets["radio_x"] = RadioButtons(
            self.ax_x, x_options, active=active_x_idx
        )

        self.ax_y.set_title("Y Channels", fontsize=10, fontweight="bold")
        default_y = self._default_y(fields)
        had_active = any(self.active_y_states.values())
        new_active_y = {}
        for f in fields:
            if f in self.active_y_states:
                new_active_y[f] = self.active_y_states[f]
            else:
                new_active_y[f] = f == default_y and not had_active
        self.active_y_states.clear()
        self.active_y_states.update(new_active_y)
        if not had_active:
            self._auto_default_y = default_y

        self.widgets["check_y"] = CheckButtons(
            self.ax_y,
            fields,
            actives=[self.active_y_states[f] for f in fields] if fields else [],
        )

        self.ax_fit.set_title("Fit Curves", fontsize=10, fontweight="bold")
        self.widgets["check_fit"] = CheckButtons(
            self.ax_fit,
            [str(kind) for kind in FitCurve],
            actives=[self.active_fit_states[kind] for kind in FitCurve],
        )

        self.widgets["radio_x"].on_clicked(self.on_x_change)
        self.widgets["check_y"].on_clicked(self.on_y_toggle)
        self.widgets["check_fit"].on_clicked(self.on_fit_toggle)

    def _resolve_2d_fields(self, fields: list[str]) -> None:
        """Set default X, Y, and Z fields for 2D plotting if unset or invalid."""
        if not fields:
            self.x_field = self.y_field = self.z_field = None
            return

        candidates = [f for f in fields if f != POINT_NUMBER] or fields
        defaults = (
            candidates[0],
            candidates[1] if len(candidates) > 1 else candidates[0],
            candidates[2] if len(candidates) > 2 else candidates[-1],
        )
        if self.x_field not in fields:
            self.x_field = defaults[0]
        if self.y_field not in fields:
            self.y_field = defaults[1]
        if self.z_field not in fields:
            self.z_field = defaults[2]

    def _build_controls_2d(self) -> None:
        """Build X, Y, and Z radio buttons for 2D plotting modes."""
        fields = self.get_2d_fields()
        self._resolve_2d_fields(fields)
        options = fields or [NO_FIELDS]

        def active_idx(selected: str | None) -> int:
            return options.index(selected) if selected in options else 0

        self.ax_x.set_title("X", fontsize=10, fontweight="bold")
        self.ax_y.set_title("Y", fontsize=10, fontweight="bold")
        self.ax_z.set_title("Z", fontsize=10, fontweight="bold")

        self.widgets["radio_x"] = RadioButtons(
            self.ax_x, options, active=active_idx(self.x_field)
        )
        self.widgets["radio_y"] = RadioButtons(
            self.ax_y, options, active=active_idx(self.y_field)
        )
        self.widgets["radio_z"] = RadioButtons(
            self.ax_z, options, active=active_idx(self.z_field)
        )

        self.widgets["radio_x"].on_clicked(self.on_x_change)
        self.widgets["radio_y"].on_clicked(self.on_y_change)
        self.widgets["radio_z"].on_clicked(self.on_z_change)

    def on_mode_change(self, label: str | None) -> None:
        """Handle plot mode radio button selection changes."""
        if label is None or label == self.mode:
            return
        try:
            self.mode = PlotMode(label)
        except ValueError:
            return
        self.build_ui()
        self._select_fit_x()
        self.draw_plot()

    def on_log_toggle(self, label: str | None) -> None:
        """Toggle logarithmic scaling on or off and redraw the plot."""
        if label == "Log Scale":
            self.log_scale = not self.log_scale
            self.draw_plot()

    def on_x_change(self, label: str | None) -> None:
        """Handle X-axis field selection changes and redraw the plot."""
        if label not in (None, NO_FIELDS):
            if self.mode == PlotMode.LINE_1D:
                self._manual_x = label
            else:
                self.x_field = label
        self.draw_plot()

    def on_y_change(self, label: str | None) -> None:
        """Handle Y-axis field selection changes in 2D mode and redraw."""
        if label not in (None, NO_FIELDS):
            self.y_field = label
        self.draw_plot()

    def on_z_change(self, label: str | None) -> None:
        """Handle Z-axis field selection changes in 2D mode and redraw."""
        if label not in (None, NO_FIELDS):
            self.z_field = label
        self.draw_plot()

    def on_y_toggle(self, label: str | None) -> None:
        """Toggle visibility of a Y channel in 1D mode and redraw."""
        if label is not None:
            self._auto_default_y = None
            self.active_y_states[label] = not self.active_y_states.get(label, False)
            if self.active_y_states[label]:
                self._select_fit_x()
        self.draw_plot()

    def on_fit_toggle(self, label: str | None) -> None:
        """Toggle a fit curve overlay; switch X to the fitted axis when enabled."""
        try:
            kind = FitCurve(label)
        except ValueError:
            return
        self.active_fit_states[kind] = not self.active_fit_states[kind]
        if self.active_fit_states[kind]:
            self._manual_x = None
            self._select_fit_x()
        self.draw_plot()

    def _select_fit_x(self) -> None:
        """Select the fits' X channel in 1D mode when any fit curve is enabled."""
        if (
            self.mode != PlotMode.LINE_1D
            or not any(self.active_fit_states.values())
            or self._manual_x is not None
        ):
            return
        shown_ys = [y for y, active in self.active_y_states.items() if active]
        fit_xs: set[str] = set()
        for s_id in self.active_scans:
            analysis = self.scans_source[s_id].analysis
            for y in shown_ys:
                if (summary := analysis.get(y)) is not None:
                    fit_xs.add(summary.x)

        if len(fit_xs) != 1:
            return
        (fit_x,) = fit_xs
        radio = self.widgets["radio_x"]
        labels = [t.get_text() for t in radio.labels]
        if fit_x in labels and radio.value_selected != fit_x:
            # Callers redraw afterwards, so do not fire on_x_change here.
            radio.eventson = False
            radio.set_active(labels.index(fit_x))
            radio.eventson = True

    def on_scan_toggle(self, label: str | None) -> None:
        """Toggle whether a scan ID is active and update the UI and plot."""
        if label is None:
            return

        vis_scans = self.get_visible_scans()
        for s in vis_scans:
            if str(s) == label:
                if s in self.active_scans:
                    self.active_scans.remove(s)
                else:
                    self.active_scans.add(s)
                break
        self.build_ui()
        self._select_fit_x()
        self.draw_plot()

    def draw_plot(self) -> None:
        """Render the plot according to the currently selected plot mode."""
        if self.mode == PlotMode.GRID_2D:
            self._draw_2d()
        elif self.mode == PlotMode.CONTOUR_2D:
            self._draw_contour()
        else:
            self._draw_1d()

    def _reset_deriv_axis(self) -> None:
        """Clear the derivative twin axis and restore its right-hand styling."""
        self.ax_deriv.cla()
        self.ax_deriv.patch.set_visible(False)
        self.ax_deriv.yaxis.tick_right()
        self.ax_deriv.yaxis.set_label_position("right")
        self.ax_deriv.yaxis.set_offset_position("right")
        self.ax_deriv.set_visible(False)

    def _draw_1d(self) -> None:
        """Render 1D line plots for all active scans and selected Y channels."""
        self.ax.cla()
        self.ax.patch.set_visible(False)
        self._reset_deriv_axis()
        x_widget = self.widgets.get("radio_x")
        selected_x = x_widget.value_selected if x_widget else POINT_NUMBER
        x_choice = selected_x
        missing_x_scans: list[str] = []

        if x_choice != POINT_NUMBER:
            missing_x_scans = [
                str(s_id)
                for s_id in self.get_ordered_active_scans()
                if x_choice not in self.scans_source[s_id].data
            ]
            if missing_x_scans:
                x_choice = POINT_NUMBER

        y_labels: list[str] = []
        fitted: list[tuple[Any, FitSummary]] = []
        other_fit_xs: set[str] = set()
        failed_gaussians: list[str] = []
        has_pos = False
        for s_id in self.get_ordered_active_scans():
            record = self.scans_source[s_id]
            s_data = record.data

            if x_choice == POINT_NUMBER or x_choice not in s_data:
                first_key = next(iter(s_data.keys())) if s_data else None
                n_pts = len(s_data[first_key]) if first_key else 0
                x_vals = list(range(1, n_pts + 1))
            else:
                x_vals = s_data[x_choice]

            for y_field, is_active in self.active_y_states.items():
                if not (is_active and y_field in s_data):
                    continue
                min_len = min(len(x_vals), len(s_data[y_field]))
                y_vals = s_data[y_field][:min_len]
                if self.log_scale and not has_pos:
                    has_pos = _has_positive_number(y_vals)
                lines = self.ax.plot(
                    x_vals[:min_len],
                    y_vals,
                    marker="o",
                    label=f"Scan {s_id}: {y_field}",
                )
                if y_field not in y_labels:
                    y_labels.append(y_field)

                summary = record.analysis.get(y_field)
                if summary is None or not any(self.active_fit_states.values()):
                    continue
                if summary.x != x_choice:
                    other_fit_xs.add(summary.x)
                    continue
                if self.active_fit_states[FitCurve.GAUSSIAN] and not summary.gaussian:
                    failed_gaussians.append(f"{s_id} {y_field}")
                if self._draw_fit_curves(s_id, summary, x_vals, lines[0].get_color()):
                    fitted.append((s_id, summary))

        self.ax.set_xlabel(x_choice)
        self.ax.set_ylabel(self._format_ylabel(y_labels))
        title = "Live Plot"
        if missing_x_scans:
            scans_str = ", ".join(missing_x_scans)
            title += f" (scan {scans_str} missing '{selected_x}'; using {POINT_NUMBER})"
        elif len(other_fit_xs) == 1:
            (fit_x,) = other_fit_xs
            title += f" (select X '{fit_x}' to show fits)"
        elif other_fit_xs:
            xs_str = ", ".join(sorted(other_fit_xs))
            title += f" (fits use different X axes: {xs_str})"
        if len(failed_gaussians) == 1:
            title += f" (Gaussian fit failed: {failed_gaussians[0]})"
        elif failed_gaussians:
            title += f" (Gaussian fit failed for {len(failed_gaussians)} channels)"
        self.ax.set_title(title)
        self.ax.grid(True)
        self._draw_legend_and_fit_text(x_choice, fitted)
        self.ax.set_yscale("log" if self.log_scale and has_pos else "linear")
        self.fig.canvas.draw_idle()

    def _draw_fit_curves(
        self, s_id: Any, summary: FitSummary, x_vals: list[Any], colour: Any
    ) -> bool:
        """Draw the enabled fit curves for one channel; return True if any drawn."""
        drawn = False
        if self.active_fit_states[FitCurve.GAUSSIAN] and summary.gaussian:
            n_pts = min(len(x_vals), len(summary.gaussian))
            xs = np.asarray(x_vals[:n_pts], dtype=float)
            order = np.argsort(xs, kind="stable")
            self.ax.plot(
                xs[order],
                np.asarray(summary.gaussian[:n_pts], dtype=float)[order],
                linestyle="--",
                color=colour,
                label=f"Scan {s_id}: Gaussian fit of {summary.y}",
            )
            drawn = True
        d1_label = (
            f"d ln({summary.y})/dx"
            if summary.log_df
            else f"{FitCurve.D1} of {summary.y}"
        )
        d2_label = (
            f"d² ln({summary.y})/dx²"
            if summary.log_df
            else f"{FitCurve.D2} of {summary.y}"
        )
        for kind, values, style, curve_label in (
            (FitCurve.D1, summary.d1, ":", d1_label),
            (FitCurve.D2, summary.d2, "-.", d2_label),
        ):
            if not (self.active_fit_states[kind] and values):
                continue
            n_pts = min(len(x_vals), len(values))
            self.ax_deriv.set_visible(True)
            self.ax_deriv.plot(
                x_vals[:n_pts],
                values[:n_pts],
                linestyle=style,
                marker=".",
                color=colour,
                label=f"Scan {s_id}: {curve_label}",
            )
            drawn = True
        return drawn

    @staticmethod
    def _format_ylabel(y_labels: list[str]) -> str:
        """Name the plotted channels, or summarise when there are too many."""
        if len(y_labels) > MAX_YLABEL_CHANNELS:
            return "Multiple channels"
        return ", ".join(y_labels)

    def _format_fit_line(self, s_id: Any, summary: FitSummary) -> str | None:
        """Format finite fit metrics for one channel as a header plus short lines."""

        def metrics(pairs: tuple[tuple[str, float], ...]) -> str:
            return ", ".join(f"{n}={v:.4g}" for n, v in pairs if math.isfinite(v))

        rows: list[str] = []
        if self.active_fit_states[FitCurve.GAUSSIAN] and summary.gaussian:
            rows.append(
                metrics(
                    (
                        ("centre", summary.centre),
                        ("FWHM", summary.fwhm),
                        ("height", summary.height),
                        ("amplitude", summary.amplitude),
                    )
                )
            )
        if (self.active_fit_states[FitCurve.D1] and summary.d1) or (
            self.active_fit_states[FitCurve.D2] and summary.d2
        ):
            rows.append(
                metrics(
                    (
                        ("max_slope_x", summary.max_slope_x),
                        ("min_slope_x", summary.min_slope_x),
                    )
                )
            )
        rows.append(metrics((("COM", summary.com),)))
        rows = [row for row in rows if row]
        if not rows:
            return None
        header = f"Scan {s_id}, {summary.y} vs {summary.x}"
        return "\n".join([header, *(f"  {row}" for row in rows)])

    def _draw_legend_and_fit_text(
        self, x_choice: str, fitted: list[tuple[Any, FitSummary]]
    ) -> None:
        """Draw one legend for both Y axes, with the fit parameters as its title."""
        self.ax.set_position(AX_1D_TWIN if self.ax_deriv.get_visible() else AX_1D)
        if self.ax_deriv.get_visible():
            deriv_fits = [s for _, s in fitted if s.d1 or s.d2]
            all_log = bool(deriv_fits) and all(s.log_df for s in deriv_fits)
            any_log = any(s.log_df for s in deriv_fits)
            if all_log:
                d1_ax, d2_ax = f"d ln(y)/d({x_choice})", f"d² ln(y)/d({x_choice})²"
            elif any_log:
                d1_ax = d2_ax = "derivatives (see legend)"
            else:
                d1_ax, d2_ax = f"d/d({x_choice})", f"d²/d({x_choice})²"
            axis_labels = {FitCurve.D1: d1_ax, FitCurve.D2: d2_ax}
            shown = [
                label
                for kind, label in axis_labels.items()
                if self.active_fit_states[kind]
            ]
            self.ax_deriv.set_ylabel(", ".join(dict.fromkeys(shown)))

        handles, labels = self.ax.get_legend_handles_labels()
        deriv_handles, deriv_labels = self.ax_deriv.get_legend_handles_labels()
        if not (handles or deriv_handles):
            return
        metrics = [
            line
            for s_id, summary in fitted
            if (line := self._format_fit_line(s_id, summary))
        ]
        if len(metrics) > MAX_FIT_METRICS:
            hidden = len(metrics) - MAX_FIT_METRICS
            metrics = [
                *metrics[:MAX_FIT_METRICS],
                f"+{hidden} more (see scans[...].analysis)",
            ]
        # Fit metrics form the legend title, so the two can never overlap.
        self.ax.legend(
            handles + deriv_handles,
            labels + deriv_labels,
            loc="best",
            fontsize=8 if metrics else None,
            title="\n".join(metrics) or None,
            title_fontsize=8,
            alignment="left",
        )

    def _get_2d_norm(self, zs: list[float]) -> Any:
        """Return a LogNorm for positive Z values if log scale is on, else None."""
        if not self.log_scale:
            return None
        positives = [v for v in zs if v > 0]
        if not positives:
            return None
        vmin = min(positives)
        vmax = max(positives)
        if vmin == vmax:
            vmin = vmin * 0.9
            vmax = vmax * 1.1
        return LogNorm(vmin=vmin, vmax=vmax)

    def _draw_2d_plot(
        self,
        render_fn: Callable[[list[float], list[float], list[float], Any], Any],
    ) -> None:
        """Prepare axes, extract XYZ data, and render a 2D plot with colorbar."""
        self.ax.cla()
        self.ax.patch.set_visible(True)
        self.ax_deriv.cla()
        self.ax_deriv.set_visible(False)
        self.ax_cbar.cla()
        self.ax_cbar.set_visible(False)

        s_id = self.get_2d_scan()
        if s_id is None:
            self.ax.set_title(f"{self.mode}: no scan selected")
            self.fig.canvas.draw_idle()
            return

        xs, ys, zs = extract_xyz(
            self.scans_source[s_id].data, self.x_field, self.y_field, self.z_field
        )

        self.ax.set_xlabel(self.x_field or "")
        self.ax.set_ylabel(self.y_field or "")
        if not xs:
            self.ax.set_title(f"Scan {s_id}: waiting for data")
            self.ax.grid(True)
            self.fig.canvas.draw_idle()
            return

        norm = self._get_2d_norm(zs)
        mappable = render_fn(xs, ys, zs, norm)

        self.ax_cbar.set_visible(True)
        colorbar = self.fig.colorbar(mappable, cax=self.ax_cbar)
        colorbar.set_label(self.z_field or "")

        self.ax.set_title(f"Scan {s_id}: {self.z_field}")
        self.ax.grid(True)
        self.fig.canvas.draw_idle()

    def _render_heatmap(
        self, xs: list[float], ys: list[float], zs: list[float], norm: Any = None
    ) -> Any:
        """Render 2D data as a gridded heatmap, falling back to scatter."""
        heatmap = grid_heatmap(xs, ys, zs)
        if heatmap is not None:
            x_edges, y_edges, grid = heatmap
            return self.ax.pcolormesh(
                x_edges, y_edges, grid, cmap=self.cmap, shading="flat", norm=norm
            )
        return self.ax.scatter(xs, ys, c=zs, cmap=self.cmap, norm=norm)

    def _render_contour(
        self, xs: list[float], ys: list[float], zs: list[float], norm: Any = None
    ) -> Any:
        """Render 2D data as a filled contour plot, falling back to scatter."""
        if norm is not None:
            pos_pts = [(x, y, z) for x, y, z in zip(xs, ys, zs, strict=True) if z > 0]
            if len(pos_pts) >= 3 and len({round(p[2], 6) for p in pos_pts}) > 1:
                cx, cy, cz = zip(*pos_pts, strict=False)
                try:
                    tri = Triangulation(cx, cy)
                    levels = np.geomspace(norm.vmin, norm.vmax, 15)
                    return self.ax.tricontourf(
                        tri, cz, levels=levels, cmap=self.cmap, norm=norm
                    )
                except Exception:
                    pass
        elif len(xs) >= 3 and len({round(v, 6) for v in zs}) > 1:
            try:
                tri = Triangulation(xs, ys)
                return self.ax.tricontourf(tri, zs, cmap=self.cmap)
            except Exception:
                pass
        return self.ax.scatter(xs, ys, c=zs, cmap=self.cmap, norm=norm)

    def _draw_2d(self) -> None:
        """Draw the 2D grid heatmap plot."""
        self._draw_2d_plot(self._render_heatmap)

    def _draw_contour(self) -> None:
        """Draw the 2D triangulated contour plot."""
        self._draw_2d_plot(self._render_contour)

    def update_plot(self) -> None:
        """Check for new scans, fields, or points and refresh the UI and plot."""
        if not plt.fignum_exists(self.fig.number):
            return

        new_scans = list(self.scans_source.keys())
        added = False

        if len(new_scans) > len(self.scans):
            for s in new_scans[len(self.scans) :]:
                self.scans.append(s)
                self.active_scans.add(s)
            added = True

        current_fields = self.get_active_fields()
        fields_changed = current_fields != self._last_seen_fields
        if fields_changed:
            self._last_seen_fields = current_fields

        # list() snapshots in C, so fits added by the event thread mid-loop
        # cannot raise "dictionary changed size during iteration".
        current_analysis = tuple(
            (s_id, y_field, summary)
            for s_id in self.get_ordered_active_scans()
            for y_field, summary in list(self.scans_source[s_id].analysis.items())
        )
        analysis_changed = current_analysis != self._last_seen_analysis
        self._last_seen_analysis = current_analysis

        needs_redraw = added or fields_changed or analysis_changed
        for s_id in self.active_scans:
            s_data = self.scans_source[s_id].data
            first_key = next(iter(s_data.keys())) if s_data else None
            n_pts = len(s_data[first_key]) if first_key else 0
            if self.last_seen_points.get(s_id, 0) != n_pts:
                self.last_seen_points[s_id] = n_pts
                needs_redraw = True

        auto_y_changed = False
        if (
            self.mode == PlotMode.LINE_1D
            and analysis_changed
            and self._auto_default_y is not None
            and self.active_y_states
            == {f: f == self._auto_default_y for f in self.active_y_states}
        ):
            preferred_y = self._default_y(current_fields)
            if preferred_y is not None and preferred_y != self._auto_default_y:
                self.active_y_states.clear()
                self._auto_default_y = None
                auto_y_changed = True

        if added or fields_changed or auto_y_changed:
            self.build_ui()

        if analysis_changed:
            self._select_fit_x()

        if needs_redraw:
            self.draw_plot()
