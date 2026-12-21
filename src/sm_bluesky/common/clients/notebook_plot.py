"""Live Plotly plots of scan data for Jupyter notebooks (e.g. under JEG).

The figure is built in Python and shown as kernel output, so it works when
the kernel runs remotely and only the browser can draw. Instead of widgets,
traces are toggled by clicking the legend and the plot is chosen with keyword
arguments (``x``, ``y``, ``mode``, ``scans``, ...). Live updates replace the
output in place via ``update_display_data``; ``layout.uirevision`` keeps zoom
and legend toggles while the same scans and axes are shown.
"""

import html
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

import click
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.basedatatypes import BaseTraceType
from plotly.colors import qualitative

from sm_bluesky.common.math.rebinning import extract_xyz, grid_heatmap

from .plot_common import (
    DEFAULT_CMAP,
    DERIVATIVES,
    FitCurve,
    PlotMode,
    active_fields,
    analysis_signature,
    contour_points,
    default_x,
    default_y,
    derivative_axis_label,
    fit_curve_label,
    fit_curve_xy,
    fit_metrics,
    format_ylabel,
    latest_scan,
    ordered_scans,
    parse_fits,
    parse_mode,
    plan_lines,
    positive_range,
    resolve_2d_fields,
    scan_label,
    title_notes,
)
from .scan_models import ScanRecord

__all__ = ["NotebookPlot", "figure_bundle"]

PLOTLY_MIME = "application/vnd.plotly.v1+json"
PLOT_CONFIG = {"displaylogo": False, "responsive": True}
FIGURE_HEIGHT = 520
CONTOUR_GRID = 100
CONTOUR_LEVELS = 15
PALETTE = qualitative.Plotly
FIT_DASH = {FitCurve.GAUSSIAN: "dash", FitCurve.D1: "dot", FitCurve.D2: "dashdot"}
ALL_FITS = dict.fromkeys(FitCurve, True)
FIT_X_HINT = "use plot(x='{x}') to show fits"


def figure_bundle(fig: go.Figure) -> dict[str, Any]:
    """Return the Jupyter display bundle for a figure.

    Built directly (not via ``fig.show()``/``pio.renderers``) so it can be
    published with a ``display_id`` and needs no ``nbformat``; trace ``uid``\\s
    are kept so legend toggles survive updates.
    """
    payload = json.loads(cast(str, pio.to_json(fig, validate=False, remove_uids=False)))
    payload["config"] = dict(PLOT_CONFIG)
    title = fig.layout.title.text or "Live plot"
    return {PLOTLY_MIME: payload, "text/plain": f"<Plotly figure: {title}>"}


def _valid_colourscale(cmap: str) -> str:
    try:
        go.Heatmap(colorscale=cmap)
    except ValueError:
        click.secho(
            f"Unknown colormap '{cmap}', falling back to '{DEFAULT_CMAP}'.",
            fg="yellow",
        )
        return DEFAULT_CMAP
    return cmap


def _log10_positive(values: Any) -> np.ndarray:
    """log10 of positive values; NaN elsewhere (shown as gaps)."""
    arr = np.asarray(values, dtype=float)
    out = np.full(arr.shape, np.nan)
    np.log10(arr, out=out, where=arr > 0)
    return out


class NotebookPlot:
    """Live Plotly plot of scans, shown as Jupyter notebook output.

    Parameters
    ----------
    scans_source : dict[str, ScanRecord]
        Mapping of scan IDs to records; read again on every update.
    scans : Any | Sequence[Any] | None, optional
        Scan IDs to plot. ``None`` (default) follows the latest scan,
        switching to each new scan as it starts.
    x, y, z : optional
        Channels to plot. In 1D mode ``y`` may be a list. Unset channels are
        chosen as in the Matplotlib window: Y prefers fitted then detector
        channels; X prefers the fitted X, then the scan axis, then point number.
    mode : str | PlotMode, optional
        ``"1d"`` (default), ``"2d"``/``"grid"`` or ``"contour"``.
    log : bool, optional
        Log Y axis (1D) or log colour scale (2D).
    fits : bool | str | Iterable[str] | None, optional
        Fit curves to show at first ("gaussian", "d1", "d2" or True for
        all). Fits not listed are still added, hidden, so a legend click
        shows them.
    cmap : str, optional
        Plotly colour scale name for 2D plots (e.g. "viridis", "plasma").
    show : bool, optional
        Display the plot immediately (default True).
    """

    def __init__(
        self,
        scans_source: Mapping[Any, ScanRecord],
        scans: Any | Sequence[Any] | None = None,
        *,
        x: str | None = None,
        y: str | Sequence[str] | None = None,
        z: str | None = None,
        mode: str | PlotMode = PlotMode.LINE_1D,
        log: bool = False,
        fits: bool | str | Iterable[str] | None = None,
        cmap: str = DEFAULT_CMAP,
        show: bool = True,
    ):
        self.scans_source = scans_source
        self.scans: list[Any] | None = self._resolve_scans(scans)
        self.mode: PlotMode = parse_mode(mode)
        self.x: str | None = x
        self.y: list[str] | None = [y] if isinstance(y, str) else _opt_list(y)
        self.z: str | None = z
        self.log: bool = log
        self.fit_states: dict[FitCurve, bool] = parse_fits(fits)
        self.cmap: str = _valid_colourscale(cmap)
        self._handle: Any | None = None
        self._signature: Any = None
        self._open = True
        if show:
            self.show()

    def _resolve_scans(self, scans: Any | Sequence[Any] | None) -> list[Any] | None:
        if scans is None:
            return None
        requested = (
            list(scans) if isinstance(scans, list | tuple | set | range) else [scans]
        )
        found, missing = [], []
        for s_id in requested:
            if s_id in self.scans_source:
                found.append(s_id)
            elif str(s_id) in self.scans_source:
                found.append(str(s_id))
            else:
                missing.append(str(s_id))
        if missing:
            click.secho(f"Scan(s) not found: {', '.join(missing)}", fg="red")
        return found

    def displayed_scans(self) -> list[Any]:
        """Scan IDs currently plotted, in scan order."""
        order = list(self.scans_source)
        if self.scans is None:
            return order[-1:]
        return ordered_scans(order, self.scans)

    def _current_signature(self) -> Any:
        source = self.scans_source
        ids = self.displayed_scans()
        data_shape = tuple(
            (s_id, tuple((k, len(v)) for k, v in list(source[s_id].data.items())))
            for s_id in ids
        )
        settings = (
            self.mode,
            self.x,
            tuple(self.y or ()),
            self.z,
            self.log,
            self.cmap,
            tuple(self.fit_states.items()),
        )
        return data_shape, analysis_signature(self.scans_source, ids), settings

    def build_figure(self) -> go.Figure:
        """Build the figure for the current data and settings."""
        if self.mode is PlotMode.LINE_1D:
            return self._build_1d()
        return self._build_2d()

    def show(self) -> None:
        """Display the plot as output of the current notebook cell."""
        from IPython.display import display

        fig = self.build_figure()
        self._signature = self._current_signature()
        self._handle = display(figure_bundle(fig), raw=True, display_id=True)

    def update_plot(self) -> None:
        """Redraw the displayed output in place if the data or settings changed."""
        if not self._open or self._handle is None:
            return
        signature = self._current_signature()
        if signature == self._signature:
            return
        self._signature = signature
        self._handle.update(figure_bundle(self.build_figure()), raw=True)

    def flush(self) -> None:
        """No-op: the kernel sends display updates immediately."""

    def is_open(self) -> bool:
        """Return whether the plot is still being refreshed."""
        return self._open

    def close(self) -> None:
        """Stop refreshing the plot; the last output stays in the notebook."""
        self._open = False

    def _base_layout(self, fig: go.Figure, uirevision: str) -> None:
        fig.update_layout(
            height=FIGURE_HEIGHT,
            template="plotly_white",
            uirevision=uirevision,
            hovermode="closest",
        )

    def _build_1d(self) -> go.Figure:
        source = self.scans_source
        ids = self.displayed_scans()
        if self.y is not None:
            y_fields = self.y
        else:
            auto_y = default_y(source, ids, active_fields(source, ids))
            y_fields = [auto_y] if auto_y else []
        selected_x = self.x or default_x(source, ids, y_fields)
        plan = plan_lines(source, ids, y_fields, selected_x, ALL_FITS, self.log)

        fig = go.Figure()
        uirevision = "|".join([self.mode, plan.x_choice, *map(str, ids)])
        self._base_layout(fig, uirevision)
        derivative_kinds: set[FitCurve] = set()
        for i, series in enumerate(plan.series):
            colour = PALETTE[i % len(PALETTE)]
            group = str(series.scan_id)
            uid = f"{group}|{series.y_field}"
            fig.add_trace(
                go.Scatter(
                    x=list(series.x[: len(series.y)]),
                    y=list(series.y),
                    mode="lines+markers",
                    name=series.y_field,
                    legendgroup=group,
                    legendgrouptitle_text=scan_label(group, source[series.scan_id]),
                    line={"color": colour},
                    marker={"size": 6},
                    uid=uid,
                )
            )
            if series.summary is None:
                continue
            for kind in FitCurve:
                xy = fit_curve_xy(kind, series.summary, series.x)
                if xy is None:
                    continue
                is_derivative = kind in DERIVATIVES
                if is_derivative:
                    derivative_kinds.add(kind)
                fig.add_trace(
                    go.Scatter(
                        x=list(xy[0]),
                        y=list(xy[1]),
                        mode="lines+markers" if is_derivative else "lines",
                        name=fit_curve_label(kind, series.summary),
                        legendgroup=group,
                        line={"color": colour, "dash": FIT_DASH[kind]},
                        marker={"size": 4},
                        yaxis="y2" if is_derivative else "y",
                        visible=True if self.fit_states[kind] else "legendonly",
                        uid=f"{uid}|{kind.name}",
                    )
                )

        shown_notes = replace(
            plan,
            failed_gaussians=(
                plan.failed_gaussians if self.fit_states[FitCurve.GAUSSIAN] else []
            ),
        )
        metrics = [
            html.escape(line).replace("\n  ", "<br>&nbsp;&nbsp;")
            for line in fit_metrics(plan.fitted, ALL_FITS)
        ]
        fig.update_layout(
            title_text="Live Plot" + title_notes(shown_notes, FIT_X_HINT),
            xaxis_title_text=plan.x_choice,
            yaxis_title_text=format_ylabel(plan.y_labels),
            yaxis_type="log" if plan.has_positive else "linear",
            legend={
                "groupclick": "toggleitem",
                "title_text": "<br>".join(metrics) or None,
                "title_font_size": 11,
            },
        )
        if derivative_kinds:
            deriv_fits = [s for _, s in plan.fitted if s.d1 or s.d2]
            fig.update_layout(
                yaxis2={
                    "title_text": derivative_axis_label(
                        plan.x_choice, deriv_fits, derivative_kinds
                    ),
                    "overlaying": "y",
                    "side": "right",
                    "showgrid": False,
                    "zeroline": False,
                },
                legend_x=1.1,
            )
        return fig

    def _build_2d(self) -> go.Figure:
        fig = go.Figure()
        s_id = latest_scan(list(self.scans_source), self.displayed_scans())
        if s_id is None:
            self._base_layout(fig, str(self.mode))
            fig.update_layout(title_text=f"{self.mode}: no scan selected")
            return fig

        record = self.scans_source[s_id]
        x, y, z = resolve_2d_fields(
            list(record.data), self.x, self.y[0] if self.y else None, self.z
        )
        self._base_layout(fig, "|".join(map(str, (self.mode, s_id, x, y, z))))
        fig.update_layout(xaxis_title_text=x or "", yaxis_title_text=y or "")
        label = scan_label(s_id, record)
        xs, ys, zs = extract_xyz(record.data, x, y, z)
        if not xs:
            fig.update_layout(title_text=f"{label}: waiting for data")
            return fig

        log = self.log and positive_range(zs) is not None
        colour_title = f"log10({z})" if log else str(z)
        if self.mode is PlotMode.GRID_2D:
            trace = self._heatmap(xs, ys, zs, log, colour_title)
        else:
            trace = self._contour(xs, ys, zs, log, colour_title)
        fig.add_trace(trace)
        fig.update_layout(title_text=f"{label}: {z}")
        return fig

    def _scatter(
        self, xs: list[float], ys: list[float], zs: Any, colour_title: str
    ) -> go.Scatter:
        return go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker={
                "color": list(zs),
                "colorscale": self.cmap,
                "showscale": True,
                "colorbar": {"title": {"text": colour_title}},
                "size": 8,
            },
            showlegend=False,
        )

    def _heatmap(
        self, xs: list[float], ys: list[float], zs: list[float], log: bool, title: str
    ) -> BaseTraceType:
        """Gridded heatmap (cell edges from ``grid_heatmap``), else scatter."""
        values = _log10_positive(zs) if log else zs
        heatmap = grid_heatmap(xs, ys, zs)
        if heatmap is None:
            return self._scatter(xs, ys, values, title)
        x_edges, y_edges, grid = heatmap
        z_grid = np.ma.filled(np.ma.asarray(grid, dtype=float), np.nan)
        return go.Heatmap(
            x=x_edges,
            y=y_edges,
            z=_log10_positive(z_grid) if log else z_grid,
            colorscale=self.cmap,
            colorbar={"title": {"text": title}},
            hoverongaps=False,
        )

    def _contour(
        self, xs: list[float], ys: list[float], zs: list[float], log: bool, title: str
    ) -> BaseTraceType:
        """Filled contour of linearly interpolated points, else scatter."""
        values = _log10_positive(zs) if log else zs
        pts = contour_points(xs, ys, zs, positive_only=log)
        if pts is None:
            return self._scatter(xs, ys, values, title)
        cx, cy, cz = pts
        try:
            from scipy.interpolate import griddata

            gx = np.linspace(min(cx), max(cx), CONTOUR_GRID)
            gy = np.linspace(min(cy), max(cy), CONTOUR_GRID)
            gz = griddata((cx, cy), cz, (gx[None, :], gy[:, None]), method="linear")
        except Exception:
            return self._scatter(xs, ys, values, title)
        return go.Contour(
            x=gx,
            y=gy,
            z=_log10_positive(gz) if log else gz,
            colorscale=self.cmap,
            ncontours=CONTOUR_LEVELS,
            connectgaps=False,
            colorbar={"title": {"text": title}},
        )


def _opt_list(values: Sequence[str] | None) -> list[str] | None:
    return None if values is None else list(values)
