"""Plotting-library-free helpers shared by the live plot backends.

``InteractivePlotWindow`` (Matplotlib, terminal sessions) and ``NotebookPlot``
(Plotly, Jupyter notebooks) both decide *what* to draw with the functions in
this module, so they choose channels, match fits to X axes and word labels in
the same way. Nothing here imports Matplotlib or Plotly.
"""

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

import numpy as np

from .scan_models import POINT_NUMBER, FitSummary, ScanRecord


class PlotMode(StrEnum):
    """Supported plotting modes."""

    LINE_1D = "1D Line"
    GRID_2D = "2D Grid"
    CONTOUR_2D = "2D Contour"


class FitCurve(StrEnum):
    """Analysis curves that can be overlaid on the selected Y channels."""

    GAUSSIAN = "Gaussian fit"
    D1 = "d/dx"
    D2 = "d²/dx²"


DEFAULT_CMAP = "viridis"
MAX_YLABEL_CHANNELS = 2
MAX_FIT_METRICS = 3
DERIVATIVES = (FitCurve.D1, FitCurve.D2)


class PlotWindow(Protocol):
    """What ``BlueAPISession`` needs from a live plot to keep it refreshed."""

    def is_open(self) -> bool:
        """Return whether the plot is still shown and should be refreshed."""
        ...

    def update_plot(self) -> None:
        """Redraw if the scans have changed since the last draw."""
        ...

    def flush(self) -> None:
        """Process pending GUI events (no-op for backends without a GUI loop)."""
        ...

    def close(self) -> None:
        """Stop refreshing the plot and release its resources."""
        ...


_MODE_ALIASES = {
    "1d": PlotMode.LINE_1D,
    "line": PlotMode.LINE_1D,
    "2d": PlotMode.GRID_2D,
    "grid": PlotMode.GRID_2D,
    "heatmap": PlotMode.GRID_2D,
    "contour": PlotMode.CONTOUR_2D,
}


def parse_mode(mode: str | PlotMode) -> PlotMode:
    """Accept a ``PlotMode`` or a short name: "1d", "2d"/"grid", "contour".

    Used by ``NotebookPlot`` and by ``BlueAPISession.plot`` (which must not
    import Plotly to validate the mode for the Matplotlib backend).
    """
    key = str(mode)
    for name, value in (*_MODE_ALIASES.items(), *((m.value, m) for m in PlotMode)):
        if key.lower() == name.lower():
            return value
    options = ", ".join(repr(m) for m in (*_MODE_ALIASES, *(m.value for m in PlotMode)))
    raise ValueError(f"Unknown plot mode {mode!r}; choose from {options}.")


def has_positive_number(values: Any) -> bool:
    """Return True if values contain at least one positive real number."""
    if isinstance(values, bool):
        return False
    if isinstance(values, int | float | np.number):
        return bool(values > 0)
    if isinstance(values, list | tuple | np.ndarray):
        return any(has_positive_number(v) for v in values)
    return False


def n_points(data: Mapping[str, Sequence[Any]]) -> int:
    """Number of points recorded so far, judged by the first data column."""
    first_key = next(iter(data.keys())) if data else None
    return len(data[first_key]) if first_key else 0


def x_values(data: Mapping[str, Sequence[Any]], x_field: str) -> Sequence[Any]:
    """X data for a scan, or point numbers (from 1) if X is absent."""
    if x_field == POINT_NUMBER or x_field not in data:
        return list(range(1, n_points(data) + 1))
    return data[x_field]


def ordered_scans(scans: Sequence[Any], active: Collection[Any]) -> list[Any]:
    """Return the active scan IDs in scan order."""
    return [s for s in scans if s in active]


def latest_scan(scans: Sequence[Any], active: Collection[Any]) -> Any | None:
    """Return the most recent active scan ID (used for 2D plots), or None."""
    if not active:
        return None
    n_scans = len(scans)
    return max(active, key=lambda s: scans.index(s) if s in scans else n_scans)


def active_fields(
    scans_source: Mapping[Any, ScanRecord], scan_ids: Iterable[Any]
) -> list[str]:
    """Return a sorted list of all data fields across the given scans."""
    fields: set[str] = set()
    for s_id in scan_ids:
        fields.update(list(scans_source[s_id].data))
    return sorted(fields)


def default_y(
    scans_source: Mapping[Any, ScanRecord],
    scan_ids: Iterable[Any],
    fields: Sequence[str],
) -> str | None:
    """Pick Y: Gaussian fitted, any fit, hinted detector, non-motor, then first."""
    if not fields:
        return None

    records = [scans_source[s] for s in scan_ids]
    metas_with_axes = [r.meta for r in records if r.meta.scan_axes]

    analyses = [item for r in records for item in list(r.analysis.items())]
    gaussian_fitted = {f for f, s in analyses if s.gaussian}
    fitted = {f for f, _ in analyses}
    detectors = {f for r in records for f in r.meta.detector_fields}
    non_axes = {
        f for f in fields if any(not m.is_scan_axis(f) for m in metas_with_axes)
    }

    for preferred in (gaussian_fitted, fitted, detectors, non_axes):
        for f in fields:
            if f in preferred:
                return f
    return fields[0]


def fit_x_axes(
    scans_source: Mapping[Any, ScanRecord],
    scan_ids: Iterable[Any],
    y_fields: Iterable[str],
) -> set[str]:
    """Return the X channels the given Y channels were fitted against."""
    y_list = list(y_fields)
    xs: set[str] = set()
    for s_id in scan_ids:
        analysis = scans_source[s_id].analysis
        for y in y_list:
            if (summary := analysis.get(y)) is not None:
                xs.add(summary.x)
    return xs


def scan_axis_fields(record: ScanRecord) -> list[str]:
    """One data field per scanned axis, slow axis first (bluesky order).

    Only the start document's ``hints.dimensions`` are used: the order of
    ``motors`` is not standardised between plans. Each dimension contributes
    its first field present in data.
    """
    return [
        next(f for f in group if f in record.data)
        for group in record.meta.primary_dimensions
        if any(f in record.data for f in group)
    ]


def resolve_2d_fields(
    fields: Sequence[str],
    x_field: str | None,
    y_field: str | None,
    z_field: str | None,
    record: ScanRecord | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Keep valid X, Y and Z choices; fill unset or invalid ones by defaults.

    With a ``record`` whose ``hints.dimensions`` give at least two axes in its
    data, X defaults to the fast (last) axis and Y to the next slower one;
    otherwise to the first and second fields. Defaults avoid the channels
    picked explicitly (swapping X and Y defaults on a clash). Z defaults to
    a field not on X or Y, chosen like the 1D default Y.
    """
    if not fields:
        return None, None, None

    candidates = [f for f in fields if f != POINT_NUMBER] or list(fields)
    axes = scan_axis_fields(record) if record is not None else []
    if len(axes) >= 2:
        default_xy = (axes[-1], axes[-2])
    else:
        default_xy = (candidates[0], candidates[min(1, len(candidates) - 1)])
    rest = [f for f in candidates if f not in default_xy]
    x_pick, y_pick, z_pick = (
        f if f in fields else None for f in (x_field, y_field, z_field)
    )
    taken = {f for f in (x_pick, y_pick, z_pick) if f is not None}

    def fill(pick: str | None, order: list[str]) -> str:
        if pick is not None:
            return pick
        choice = next((f for f in order if f not in taken), order[0])
        taken.add(choice)
        return choice

    dx, dy = default_xy
    x = fill(x_pick, [dx, dy, *rest])
    y = fill(y_pick, [dy, dx, *rest])
    if z_pick is not None:
        return x, y, z_pick
    z_options = [f for f in candidates if f not in (x, y)]
    if record is not None and z_options:
        z = default_y({0: record}, [0], z_options)
    else:
        z = z_options[0] if z_options else candidates[-1]
    return x, y, z


def analysis_signature(
    scans_source: Mapping[Any, ScanRecord], scan_ids: Iterable[Any]
) -> tuple[tuple[Any, str, FitSummary], ...]:
    """Snapshot of the fits of the given scans, for cheap change detection."""
    return tuple(
        (s_id, y_field, summary)
        for s_id in scan_ids
        for y_field, summary in list(scans_source[s_id].analysis.items())
    )


@dataclass
class LineSeries:
    """One Y channel of one scan, ready to draw.

    ``x`` holds the full X data (fit curves may be longer than ``y``);
    ``summary`` is set only when the channel's fit applies to the plotted X.
    """

    scan_id: Any
    y_field: str
    x: Sequence[Any]
    y: Sequence[Any]
    summary: FitSummary | None = None


@dataclass
class LinePlan:
    """Everything a backend needs to draw a 1D line plot."""

    selected_x: str
    x_choice: str
    series: list[LineSeries] = field(default_factory=list)
    y_labels: list[str] = field(default_factory=list)
    fitted: list[tuple[Any, FitSummary]] = field(default_factory=list)
    missing_x_scans: list[str] = field(default_factory=list)
    other_fit_xs: set[str] = field(default_factory=set)
    failed_gaussians: list[str] = field(default_factory=list)
    has_positive: bool = False


def has_fit_curve(summary: FitSummary, fit_states: Mapping[FitCurve, bool]) -> bool:
    """Return True if any enabled fit curve has data in ``summary``."""
    return any(
        fit_states.get(kind, False) and bool(fit_curve_values(kind, summary))
        for kind in FitCurve
    )


def plan_lines(
    scans_source: Mapping[Any, ScanRecord],
    scan_ids: Iterable[Any],
    y_fields: Sequence[str],
    selected_x: str,
    fit_states: Mapping[FitCurve, bool],
    log_scale: bool = False,
) -> LinePlan:
    """Work out the 1D series, fits and notes for the given scans and channels.

    Falls back to point number if any scan lacks ``selected_x``. A channel's
    fit is attached only when fits are enabled and it was fitted against the
    plotted X; otherwise its X is noted in ``other_fit_xs``.
    """
    ids = list(scan_ids)
    plan = LinePlan(selected_x=selected_x, x_choice=selected_x)
    if selected_x != POINT_NUMBER:
        plan.missing_x_scans = [
            str(s)
            for s in ids
            if scans_source[s].data and selected_x not in scans_source[s].data
        ]
        if plan.missing_x_scans:
            plan.x_choice = POINT_NUMBER

    fits_on = any(fit_states.values())
    for s_id in ids:
        record = scans_source[s_id]
        s_data = record.data
        x_vals = x_values(s_data, plan.x_choice)
        for y_field in y_fields:
            if y_field not in s_data:
                continue
            min_len = min(len(x_vals), len(s_data[y_field]))
            y_vals = s_data[y_field][:min_len]
            if log_scale and not plan.has_positive:
                plan.has_positive = has_positive_number(y_vals)
            series = LineSeries(s_id, y_field, x_vals, y_vals)
            plan.series.append(series)
            if y_field not in plan.y_labels:
                plan.y_labels.append(y_field)

            summary = record.analysis.get(y_field)
            if summary is None or not fits_on:
                continue
            if summary.x != plan.x_choice:
                plan.other_fit_xs.add(summary.x)
                continue
            if fit_states.get(FitCurve.GAUSSIAN) and not summary.gaussian:
                plan.failed_gaussians.append(f"{s_id} {y_field}")
            series.summary = summary
            if has_fit_curve(summary, fit_states):
                plan.fitted.append((s_id, summary))
    return plan


def fit_curve_values(kind: FitCurve, summary: FitSummary) -> list[float]:
    """Return the stored values of one fit curve (empty if unavailable)."""
    return {
        FitCurve.GAUSSIAN: summary.gaussian,
        FitCurve.D1: summary.d1,
        FitCurve.D2: summary.d2,
    }[kind]


def fit_curve_xy(
    kind: FitCurve, summary: FitSummary, x_vals: Sequence[Any]
) -> tuple[Any, Any] | None:
    """Return (x, y) to draw one fit curve, or None if it has no data.

    The Gaussian is sorted by X so it draws as a smooth curve even for
    back-and-forth scans; derivatives keep scan order.
    """
    values = fit_curve_values(kind, summary)
    if not values:
        return None
    n_pts = min(len(x_vals), len(values))
    if kind is FitCurve.GAUSSIAN:
        xs = np.asarray(x_vals[:n_pts], dtype=float)
        order = np.argsort(xs, kind="stable")
        return xs[order], np.asarray(values[:n_pts], dtype=float)[order]
    return x_vals[:n_pts], values[:n_pts]


def fit_curve_label(kind: FitCurve, summary: FitSummary) -> str:
    """Legend label for one fit curve of a channel."""
    if kind is FitCurve.GAUSSIAN:
        return f"{FitCurve.GAUSSIAN} of {summary.y}"
    if summary.log_df:
        return (
            f"d ln({summary.y})/dx"
            if kind is FitCurve.D1
            else f"d² ln({summary.y})/dx²"
        )
    return f"{kind} of {summary.y}"


def derivative_axis_label(
    x_choice: str, deriv_fits: Sequence[FitSummary], shown: Iterable[FitCurve]
) -> str:
    """Label the derivative axis, naming log derivatives when all fits use them."""
    all_log = bool(deriv_fits) and all(s.log_df for s in deriv_fits)
    any_log = any(s.log_df for s in deriv_fits)
    if all_log:
        d1_ax, d2_ax = f"d ln(y)/d({x_choice})", f"d² ln(y)/d({x_choice})²"
    elif any_log:
        d1_ax = d2_ax = "derivatives (see legend)"
    else:
        d1_ax, d2_ax = f"d/d({x_choice})", f"d²/d({x_choice})²"
    axis_labels = {FitCurve.D1: d1_ax, FitCurve.D2: d2_ax}
    shown_kinds = set(shown)
    labels = [label for kind, label in axis_labels.items() if kind in shown_kinds]
    return ", ".join(dict.fromkeys(labels))


def format_ylabel(y_labels: Sequence[str]) -> str:
    """Name the plotted channels, or summarise when there are too many."""
    if len(y_labels) > MAX_YLABEL_CHANNELS:
        return "Multiple channels"
    return ", ".join(y_labels)


def format_fit_line(
    s_id: Any, summary: FitSummary, fit_states: Mapping[FitCurve, bool]
) -> str | None:
    """Format finite fit metrics for one channel as a header plus short lines."""

    def metrics(pairs: tuple[tuple[str, float], ...]) -> str:
        return ", ".join(f"{n}={v:.4g}" for n, v in pairs if math.isfinite(v))

    rows: list[str] = []
    if fit_states.get(FitCurve.GAUSSIAN) and summary.gaussian:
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
    if (fit_states.get(FitCurve.D1) and summary.d1) or (
        fit_states.get(FitCurve.D2) and summary.d2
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


def fit_metrics(
    fitted: Iterable[tuple[Any, FitSummary]], fit_states: Mapping[FitCurve, bool]
) -> list[str]:
    """Fit metric blocks for the fitted channels, capped at ``MAX_FIT_METRICS``."""
    lines = [
        line
        for s_id, summary in fitted
        if (line := format_fit_line(s_id, summary, fit_states))
    ]
    if len(lines) > MAX_FIT_METRICS:
        hidden = len(lines) - MAX_FIT_METRICS
        lines = [*lines[:MAX_FIT_METRICS], f"+{hidden} more (see scans[...].analysis)"]
    return lines


def title_notes(plan: LinePlan, fit_x_hint: str = "select X '{x}' to show fits") -> str:
    """Explain an X fallback, hidden fits and failed Gaussians for the title."""
    notes = ""
    if plan.missing_x_scans:
        scans_str = ", ".join(plan.missing_x_scans)
        notes += (
            f" (scan {scans_str} missing '{plan.selected_x}'; using {POINT_NUMBER})"
        )
    elif len(plan.other_fit_xs) == 1:
        (fit_x,) = plan.other_fit_xs
        notes += f" ({fit_x_hint.format(x=fit_x)})"
    elif plan.other_fit_xs:
        xs_str = ", ".join(sorted(plan.other_fit_xs))
        notes += f" (fits use different X axes: {xs_str})"
    if len(plan.failed_gaussians) == 1:
        notes += f" (Gaussian fit failed: {plan.failed_gaussians[0]})"
    elif plan.failed_gaussians:
        notes += f" (Gaussian fit failed for {len(plan.failed_gaussians)} channels)"
    return notes


def positive_range(zs: Iterable[float]) -> tuple[float, float] | None:
    """Return (min, max) of positive values for log colour scales, or None."""
    positives = [v for v in zs if v > 0]
    if not positives:
        return None
    vmin, vmax = min(positives), max(positives)
    if vmin == vmax:
        vmin, vmax = vmin * 0.9, vmax * 1.1
    return vmin, vmax


def contour_points(
    xs: list[float], ys: list[float], zs: list[float], positive_only: bool
) -> tuple[list[float], list[float], list[float]] | None:
    """Return the points to contour, or None if a contour cannot be drawn.

    Needs at least three points and more than one distinct Z; with
    ``positive_only`` (log colour scale) non-positive Z points are dropped.
    """
    if positive_only:
        pts = [(x, y, z) for x, y, z in zip(xs, ys, zs, strict=True) if z > 0]
        xs, ys, zs = ([p[i] for p in pts] for i in range(3))
    if len(xs) >= 3 and len({round(v, 6) for v in zs}) > 1:
        return xs, ys, zs
    return None
