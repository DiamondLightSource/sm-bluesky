from collections.abc import Callable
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

from .plot_common import (
    DEFAULT_CMAP,
    DERIVATIVES,
    FitCurve,
    PlotMode,
    active_fields,
    analysis_signature,
    contour_points,
    default_y,
    derivative_axis_label,
    fit_curve_label,
    fit_curve_xy,
    fit_metrics,
    fit_x_axes,
    format_ylabel,
    latest_scan,
    n_points,
    ordered_scans,
    plan_lines,
    positive_range,
    resolve_2d_fields,
    title_notes,
)
from .scan_models import POINT_NUMBER, FitSummary, ScanRecord

__all__ = [
    "DEFAULT_CMAP",
    "FitCurve",
    "InteractivePlotWindow",
    "PlotMode",
]

NO_FIELDS = "(no data)"

# Axes and widget boxes in figure fractions: (left, bottom, width, height)
AX_1D = (0.09, 0.10, 0.63, 0.83)
AX_1D_TWIN = (0.09, 0.10, 0.58, 0.83)
AX_2D = (0.09, 0.10, 0.56, 0.83)
AX_CBAR = (0.670, 0.10, 0.020, 0.83)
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


class InteractivePlotWindow:
    """Interactive Matplotlib window for live plotting of 1D and 2D scan data.

    Provides UI controls to select active scans, switch between 1D line,
    2D grid heatmap, and 2D contour plot modes, toggle logarithmic scaling
    and fit curves from each scan's ``analysis``can be overlaid on the selected
    Y channels: fits are drawn only against the X they were fitted on.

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
        self._manual_x: str | None = None
        # 2D X, Y, Z picked with the radio buttons; None means automatic.
        self._manual_2d: list[str | None] = [None, None, None]
        self._last_seen_2d: tuple[Any, tuple[str, ...]] = (None, ())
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
        self.ax.set_zorder(self.ax_deriv.get_zorder() + 1)
        # Positioning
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
            self._select_fit_x_axis()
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
        return active_fields(self.scans_source, self.active_scans)

    def get_ordered_active_scans(self) -> list[Any]:
        """Return the active scan IDs in scan order."""
        return ordered_scans(self.scans, self.active_scans)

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
        return latest_scan(self.scans, self.active_scans)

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
        return default_y(self.scans_source, self.active_scans, fields)

    def _build_controls_1d(self, old_x: str | None = None) -> None:
        """Build X-axis radio buttons and Y-channel checkboxes for 1D mode."""
        self.ax_x.set_title("X Axis", fontsize=10, fontweight="bold")
        fields = self.get_active_fields()
        x_options = [POINT_NUMBER] + fields
        if self._manual_x not in x_options:
            self._manual_x = None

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
        """Choose X, Y and Z: manual picks if present, else scan defaults.

        Keeps the current choice while the scan has no data yet.
        """
        if not fields:
            return
        s_id = self.get_2d_scan()
        record = self.scans_source[s_id] if s_id is not None else None
        manual_x, manual_y, manual_z = self._manual_2d
        self.x_field, self.y_field, self.z_field = resolve_2d_fields(
            fields, manual_x, manual_y, manual_z, record
        )

    def _build_controls_2d(self) -> None:
        """Build X, Y, and Z radio buttons for 2D plotting modes."""
        fields = self.get_2d_fields()
        self._last_seen_2d = (self.get_2d_scan(), tuple(fields))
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
        self._select_fit_x_axis()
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
                self.x_field = self._manual_2d[0] = label
        self.draw_plot()

    def on_y_change(self, label: str | None) -> None:
        """Handle Y-axis field selection changes in 2D mode and redraw."""
        if label not in (None, NO_FIELDS):
            self.y_field = self._manual_2d[1] = label
        self.draw_plot()

    def on_z_change(self, label: str | None) -> None:
        """Handle Z-axis field selection changes in 2D mode and redraw."""
        if label not in (None, NO_FIELDS):
            self.z_field = self._manual_2d[2] = label
        self.draw_plot()

    def on_y_toggle(self, label: str | None) -> None:
        """Toggle visibility of a Y channel in 1D mode and redraw."""
        if label is not None:
            self._auto_default_y = None
            self.active_y_states[label] = not self.active_y_states.get(label, False)
            if self.active_y_states[label]:
                self._select_fit_x_axis()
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
            self._select_fit_x_axis()
        self.draw_plot()

    def _select_fit_x_axis(self) -> None:
        """Select the fits' X channel in 1D mode when any fit curve is enabled."""
        if (
            self.mode != PlotMode.LINE_1D
            or not any(self.active_fit_states.values())
            or self._manual_x is not None
        ):
            return
        shown_ys = [y for y, active in self.active_y_states.items() if active]
        fit_xs = fit_x_axes(self.scans_source, self.active_scans, shown_ys)

        if len(fit_xs) != 1:
            return
        (fit_x,) = fit_xs
        radio = self.widgets["radio_x"]
        labels = [t.get_text() for t in radio.labels]
        if fit_x in labels and radio.value_selected != fit_x:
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
        self._select_fit_x_axis()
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
        shown_ys = [y for y, active in self.active_y_states.items() if active]
        plan = plan_lines(
            self.scans_source,
            self.get_ordered_active_scans(),
            shown_ys,
            selected_x,
            self.active_fit_states,
            self.log_scale,
        )
        for series in plan.series:
            lines = self.ax.plot(
                series.x[: len(series.y)],
                series.y,
                marker="o",
                label=f"Scan {series.scan_id}: {series.y_field}",
            )
            if series.summary is not None:
                self._draw_fit_curves(
                    series.scan_id, series.summary, series.x, lines[0].get_color()
                )

        self.ax.set_xlabel(plan.x_choice)
        self.ax.set_ylabel(format_ylabel(plan.y_labels))
        self.ax.set_title("Live Plot" + title_notes(plan))
        self.ax.grid(True)
        self._draw_legend_and_fit_text(plan.x_choice, plan.fitted)
        self.ax.set_yscale("log" if plan.has_positive else "linear")
        self.fig.canvas.draw_idle()

    def _draw_fit_curves(
        self, s_id: Any, summary: FitSummary, x_vals: Any, colour: Any
    ) -> None:
        """Draw the enabled fit curves for one channel."""
        styles = {FitCurve.GAUSSIAN: "--", FitCurve.D1: ":", FitCurve.D2: "-."}
        for kind, style in styles.items():
            if not self.active_fit_states[kind]:
                continue
            if (xy := fit_curve_xy(kind, summary, x_vals)) is None:
                continue
            label = f"Scan {s_id}: {fit_curve_label(kind, summary)}"
            if kind is FitCurve.GAUSSIAN:
                self.ax.plot(*xy, linestyle=style, color=colour, label=label)
                continue
            self.ax_deriv.set_visible(True)
            self.ax_deriv.plot(
                *xy, linestyle=style, marker=".", color=colour, label=label
            )

    def _draw_legend_and_fit_text(
        self, x_choice: str, fitted: list[tuple[Any, FitSummary]]
    ) -> None:
        """Draw one legend for both Y axes, with the fit parameters as its title."""
        self.ax.set_position(AX_1D_TWIN if self.ax_deriv.get_visible() else AX_1D)
        if self.ax_deriv.get_visible():
            deriv_fits = [s for _, s in fitted if s.d1 or s.d2]
            shown = [k for k in DERIVATIVES if self.active_fit_states[k]]
            self.ax_deriv.set_ylabel(derivative_axis_label(x_choice, deriv_fits, shown))

        handles, labels = self.ax.get_legend_handles_labels()
        deriv_handles, deriv_labels = self.ax_deriv.get_legend_handles_labels()
        if not (handles or deriv_handles):
            return
        metrics = fit_metrics(fitted, self.active_fit_states)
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
        if not self.log_scale or (limits := positive_range(zs)) is None:
            return None
        vmin, vmax = limits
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
        if (pts := contour_points(xs, ys, zs, norm is not None)) is not None:
            cx, cy, cz = pts
            try:
                tri = Triangulation(cx, cy)
                if norm is None:
                    return self.ax.tricontourf(tri, cz, cmap=self.cmap)
                levels = np.geomspace(norm.vmin, norm.vmax, 15)
                return self.ax.tricontourf(
                    tri, cz, levels=levels, cmap=self.cmap, norm=norm
                )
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
        if not self.is_open():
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

        current_analysis = analysis_signature(
            self.scans_source, self.get_ordered_active_scans()
        )
        analysis_changed = current_analysis != self._last_seen_analysis
        self._last_seen_analysis = current_analysis

        scan_2d_changed = (
            self.mode != PlotMode.LINE_1D
            and (
                self.get_2d_scan(),
                tuple(self.get_2d_fields()),
            )
            != self._last_seen_2d
        )

        needs_redraw = added or fields_changed or analysis_changed or scan_2d_changed
        for s_id in self.active_scans:
            n_pts = n_points(self.scans_source[s_id].data)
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

        if added or fields_changed or auto_y_changed or scan_2d_changed:
            self.build_ui()

        if analysis_changed:
            self._select_fit_x_axis()

        if needs_redraw:
            self.draw_plot()

    def is_open(self) -> bool:
        """Return whether the Matplotlib figure window is still open."""
        return plt.fignum_exists(self.fig.number)

    def flush(self) -> None:
        """Process pending GUI events so the window stays responsive."""
        self.fig.canvas.flush_events()

    def close(self) -> None:
        """Close the figure window."""
        plt.close(self.fig)
