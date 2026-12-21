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
from scipy.interpolate import griddata
from scipy.spatial import QhullError

from sm_bluesky.common.math.rebinning import extract_xyz, grid_heatmap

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
    ordered_scans,
    parse_mode,
    plan_lines,
    positive_range,
    resolve_2d_fields,
    title_notes,
)
from .scan_models import POINT_NUMBER, ScanRecord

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
_FIT_ALIASES = {"gaussian": FitCurve.GAUSSIAN, "d1": FitCurve.D1, "d2": FitCurve.D2}


def parse_fits(fits: bool | str | Iterable[str] | None) -> dict[FitCurve, bool]:
    """Which fit curves start visible: True for all, or names such as "d1"."""
    if fits is None or isinstance(fits, bool):
        return dict.fromkeys(FitCurve, bool(fits))
    names = [fits] if isinstance(fits, str) else list(fits)
    states = dict.fromkeys(FitCurve, False)
    lookup = {**_FIT_ALIASES, **{str(k).lower(): k for k in FitCurve}}
    for name in names:
        kind = lookup.get(str(name).lower())
        if kind is None:
            options = ", ".join(repr(n) for n in lookup)
            raise ValueError(f"Unknown fit curve {name!r}; choose from {options}.")
        states[kind] = True
    return states


def scan_label(scan_id: Any, record: ScanRecord) -> str:
    """Name a scan by its ID and, when known, the plan that produced it."""
    plan_name = record.meta.start.get("plan_name")
    return f"Scan {scan_id} ({plan_name})" if plan_name else f"Scan {scan_id}"


def default_x(
    scans_source: Mapping[Any, ScanRecord],
    scan_ids: Sequence[Any],
    y_fields: Iterable[str],
) -> str:
    """Pick X: the single fitted X, else a scan axis all scans have, else points.

    Scan axes are tried fastest first when ``hints.dimensions`` lists several
    (as for 2D plots). Unlike the Matplotlib window (which starts on point
    number), the notebook plot starts on a scanned axis so live scans are not
    redrawn against a new X when their fits arrive.
    """
    fit_xs = fit_x_axes(scans_source, scan_ids, y_fields)
    if len(fit_xs) == 1:
        return next(iter(fit_xs))
    records = [scans_source[s] for s in scan_ids]
    for record in records:
        dims = record.meta.primary_dimensions
        axes = [f for group in reversed(dims) for f in group] or record.meta.scan_axes
        for axis in axes:
            if all(axis in r.data for r in records):
                return axis
    return POINT_NUMBER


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
            f"Unknown colour map '{cmap}', falling back to '{DEFAULT_CMAP}'.",
            fg="yellow",
        )
        return DEFAULT_CMAP
    return cmap


def _colourbar(title: str, values: np.ndarray, log: bool) -> dict[str, Any]:
    """Colour bar titled ``title``; log10 data gets ``10^n`` tick labels."""
    colourbar: dict[str, Any] = {"title": {"text": title}}
    finite = values[np.isfinite(values)]
    # A log grid can be all NaN: grid cells keep the last value written, so
    # positive Z can be overwritten by non-positive Z.
    if log and finite.size:
        exponents = list(
            range(int(np.floor(finite.min())), int(np.ceil(finite.max())) + 1)
        )
        colourbar["tickvals"] = exponents
        colourbar["ticktext"] = [f"10<sup>{n}</sup>" for n in exponents]
    return colourbar


def _log_hover(title: str, raw: Any, log: bool) -> dict[str, Any]:
    """Log colour scales plot log10(z); make hover show the real z instead."""
    if not log:
        return {}
    label = html.escape(title)
    return {
        "customdata": raw,
        "hovertemplate": (
            f"x: %{{x}}<br>y: %{{y}}<br>{label}: %{{customdata:.4g}}<extra></extra>"
        ),
    }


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
        Channels to plot. In 1D mode ``y`` may be a list; 2D modes use its
        first entry. If unset, Y is chosen as in the Matplotlib window
        (fitted, then detector channels) and X by :func:`default_x` (the
        fitted X, then the fastest scanned axis, then point number).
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
        self.y: list[str] | None = (
            [y] if isinstance(y, str) else None if y is None else list(y)
        )
        self.z: str | None = z
        self.log: bool = log
        self.fit_states: dict[FitCurve, bool] = parse_fits(fits)
        self.cmap: str = _valid_colourscale(cmap)
        if self.mode is not PlotMode.LINE_1D and self.y and len(self.y) > 1:
            click.secho(
                f"2D plots use one Y channel; using '{self.y[0]}'.", fg="yellow"
            )
        self._handle: Any | None = None
        self._signature: Any = None
        self._open = True
        if show:
            self.show()

    def _resolve_scans(self, scans: Any | Sequence[Any] | None) -> list[Any] | None:
        if scans is None:
            return None
        requested = (
            [scans]
            if isinstance(scans, str | bytes) or not isinstance(scans, Iterable)
            else list(scans)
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

        self._signature = self._current_signature()
        fig = self.build_figure()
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
        uirevision = "|".join(
            [self.mode, plan.x_choice, ",".join(y_fields), ",".join(map(str, ids))]
        )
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
        if ids and not any(source[s].data for s in ids):
            labels = ", ".join(scan_label(s, source[s]) for s in ids)
            title = f"{labels}: waiting for data"
        else:
            title = "Live Plot" + title_notes(shown_notes, FIT_X_HINT)
            if self.y and not plan.series:
                title += f" (no data for {', '.join(map(repr, self.y))})"
        fig.update_layout(
            title_text=title,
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
            # Defined whenever derivative traces exist so a legend click draws
            # them on the right; hidden until a derivative starts visible.
            axis_shown = any(self.fit_states[k] for k in derivative_kinds)
            deriv_fits = [s for _, s in plan.fitted if s.d1 or s.d2]
            fig.update_layout(
                yaxis2={
                    "visible": axis_shown,
                    "title_text": derivative_axis_label(
                        plan.x_choice, deriv_fits, derivative_kinds
                    ),
                    "overlaying": "y",
                    "side": "right",
                    "showgrid": False,
                    "zeroline": False,
                },
            )
            if axis_shown:
                fig.update_layout(legend_x=1.1)
        return fig

    def _build_2d(self) -> go.Figure:
        fig = go.Figure()
        s_id = latest_scan(list(self.scans_source), self.displayed_scans())
        if s_id is None:
            self._base_layout(fig, str(self.mode))
            fig.update_layout(title_text=f"{self.mode}: no scan selected")
            return fig

        record = self.scans_source[s_id]
        requested = (self.x, self.y[0] if self.y else None, self.z)
        x, y, z = resolve_2d_fields(list(record.data), *requested, record)
        swaps = "".join(
            f" (no '{asked}'; showing '{shown}')"
            for asked, shown in zip(requested, (x, y, z), strict=True)
            if asked is not None and shown is not None and asked != shown
        )
        self._base_layout(fig, "|".join(map(str, (self.mode, s_id, x, y, z))))
        fig.update_layout(xaxis_title_text=x or "", yaxis_title_text=y or "")
        label = scan_label(s_id, record)
        xs, ys, zs = extract_xyz(record.data, x, y, z)
        if not xs:
            fig.update_layout(title_text=f"{label}: waiting for data{swaps}")
            return fig

        log = self.log and positive_range(zs) is not None
        if self.mode is PlotMode.GRID_2D:
            trace = self._heatmap(xs, ys, zs, log, str(z))
        else:
            trace = self._contour(xs, ys, zs, log, str(z))
        fig.add_trace(trace)
        fig.update_layout(title_text=f"{label}: {z}{swaps}")
        return fig

    def _scatter(
        self, xs: list[float], ys: list[float], zs: list[float], log: bool, title: str
    ) -> go.Scatter:
        """Scatter fallback for points that cannot be gridded or contoured."""
        values = _log10_positive(zs) if log else np.asarray(zs, dtype=float)
        return go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker={
                "color": list(values),
                "colorscale": self.cmap,
                "showscale": True,
                "colorbar": _colourbar(title, values, log),
                "size": 8,
            },
            showlegend=False,
            **_log_hover(title, list(zs), log),
        )

    def _heatmap(
        self, xs: list[float], ys: list[float], zs: list[float], log: bool, title: str
    ) -> BaseTraceType:
        """Gridded heatmap (cell edges from ``grid_heatmap``), else scatter."""
        heatmap = grid_heatmap(xs, ys, zs)
        if heatmap is None:
            return self._scatter(xs, ys, zs, log, title)
        x_edges, y_edges, grid = heatmap
        raw = np.ma.filled(np.ma.asarray(grid, dtype=float), np.nan)
        z_grid = _log10_positive(raw) if log else raw
        return go.Heatmap(
            x=x_edges,
            y=y_edges,
            z=z_grid,
            colorscale=self.cmap,
            colorbar=_colourbar(title, z_grid, log),
            hoverongaps=False,
            **_log_hover(title, raw, log),
        )

    def _contour(
        self, xs: list[float], ys: list[float], zs: list[float], log: bool, title: str
    ) -> BaseTraceType:
        """Filled contour of linearly interpolated points, else scatter."""
        pts = contour_points(xs, ys, zs, positive_only=log)
        if pts is None:
            return self._scatter(xs, ys, zs, log, title)
        cx, cy, cz = pts
        gx = np.linspace(min(cx), max(cx), CONTOUR_GRID)
        gy = np.linspace(min(cy), max(cy), CONTOUR_GRID)
        try:
            gz = griddata((cx, cy), cz, (gx[None, :], gy[:, None]), method="linear")
        except (ValueError, QhullError):
            return self._scatter(xs, ys, zs, log, title)
        z_grid = _log10_positive(gz) if log else gz
        return go.Contour(
            x=gx,
            y=gy,
            z=z_grid,
            colorscale=self.cmap,
            ncontours=CONTOUR_LEVELS,
            connectgaps=False,
            colorbar=_colourbar(title, z_grid, log),
            **_log_hover(title, gz, log),
        )
