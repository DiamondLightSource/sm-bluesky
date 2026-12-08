"""Scan axis resolution, fitting, and post-scan auto-analysis."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import click
import numpy as np
from lmfit.model import ModelResult
from lmfit.models import GaussianModel, LinearModel

from sm_bluesky.common.math import (
    DerivativeResult,
    calculate_com,
    calculate_derivatives,
    fit_gaussian,
)

from .scan_models import POINT_NUMBER, FitSummary, ScanMeta, ScanRecord


@dataclass
class FitResult:
    """Full fit objects returned from fitting one channel of a scan."""

    gaussian: ModelResult
    com: float
    df: DerivativeResult
    x: str
    y: str
    log_df: bool = False


@dataclass
class LastFit:
    """Latest fitted summary metrics, updated in place for shell/script access."""

    x: str | None = None
    y: str | None = None
    centre: float | None = None
    com: float | None = None
    max_slope_x: float | None = None
    min_slope_x: float | None = None
    zero_crossing: list[float] | None = None

    def reset(self) -> None:
        """Clear all fields in place so external references stay valid."""
        self.x = None
        self.y = None
        self.centre = None
        self.com = None
        self.max_slope_x = None
        self.min_slope_x = None
        self.zero_crossing = None

    def update(self, summary: FitSummary) -> None:
        """Populate fields in place from a ``FitSummary``."""
        self.x = summary.x
        self.y = summary.y
        self.centre = summary.centre
        self.com = summary.com
        self.max_slope_x = summary.max_slope_x
        self.min_slope_x = summary.min_slope_x
        self.zero_crossing = summary.zero_crossing


class ScanFitter:
    """Resolve axes and run Gaussian/COM/derivative fits over ``ScanRecord``s.

    Parameters
    ----------
    scans : dict[str, ScanRecord]
        Shared mapping of scan IDs to ``ScanRecord`` objects.
    """

    def __init__(self, scans: dict[str, ScanRecord]) -> None:
        self.scans = scans
        self.preferred_x: str | None = None
        self.preferred_y: str | None = None
        self.log_df: bool = False
        self.last_fit: LastFit = LastFit()

    def set_axes(
        self,
        x: str | None = None,
        y: str | None = None,
        log_df: bool = False,
    ) -> None:
        """Set preferred X/Y channels and log-derivative flag for fitting."""
        self.preferred_x = x
        self.preferred_y = y
        self.log_df = log_df

    def resolve_axes(
        self, scan_id: str, x: str | None = None, y: str | None = None
    ) -> tuple[str, list[str]]:
        """Resolve X and Y channel names to fit for ``scan_id``.

        Precedence for both X and Y is: explicit argument > ``set_axes``
        preference (if present in the scan) > Bluesky metadata hints > fallback
        (``POINT_NUMBER`` for X; all remaining non-axis channels for Y).
        """
        record = self.scans[scan_id]
        scan, meta = record.data, record.meta
        if not scan:
            raise ValueError("Scan has no data")

        x_col = (
            x
            or (self.preferred_x if self.preferred_x in scan else None)
            or _match_scan_axis(meta, scan)
            or POINT_NUMBER
        )

        if y:
            y_cols = [y]
        elif self.preferred_y in scan:
            y_cols = [str(self.preferred_y)]
        else:
            y_cols = [f for f in meta.detector_fields if f in scan and f != x_col] or [
                k for k in scan if k != x_col and not meta.is_scan_axis(k)
            ]

        for col in (x_col, *y_cols):
            if col != POINT_NUMBER and col not in scan:
                raise ValueError(f"Channel '{col}' not found in scan {scan_id}")
        if not y_cols:
            raise ValueError(f"Scan {scan_id} has no channel to fit against {x_col}")
        return x_col, y_cols

    def fit_channel(
        self,
        scan_id: str,
        x_col: str,
        y_col: str,
        guess: Any | None = None,
        log_df: bool | None = None,
    ) -> tuple[FitResult, FitSummary]:
        """Analyse one Y channel against one X channel and store its summary."""
        record = self.scans[scan_id]
        scan = record.data
        y_data = list(scan[y_col])
        x_data = (
            list(range(1, len(y_data) + 1))
            if x_col == POINT_NUMBER
            else list(scan[x_col])
        )
        n_pts = min(len(x_data), len(y_data))
        x_data, y_data = x_data[:n_pts], y_data[:n_pts]
        use_log = self.log_df if log_df is None else log_df

        errors: list[Exception] = []
        try:
            gaussian = fit_gaussian(x_data, y_data, guess)
        except Exception as e:
            errors.append(e)
            click.echo(f"Gaussian fit failed for {y_col}: {e}")
            gaussian = _empty_gaussian()
        try:
            com = calculate_com(x_data, y_data)
        except Exception as e:
            errors.append(e)
            click.echo(f"COM calculation failed for {y_col}: {e}")
            com = float("nan")
        try:
            df = calculate_derivatives(x_data, y_data, log=use_log)
        except Exception as e:
            errors.append(e)
            click.echo(f"Derivative calculation failed for {y_col}: {e}")
            df = DerivativeResult(
                d1=np.array([], dtype=float),
                d2=np.array([], dtype=float),
                max_slope_x=float("nan"),
                min_slope_x=float("nan"),
                zero_crossings=[],
            )

        result = FitResult(
            gaussian=gaussian,
            com=com,
            df=df,
            x=x_col,
            y=y_col,
            log_df=use_log,
        )
        summary = _to_fit_summary(result)
        if summary.gaussian or summary.d1 or not math.isnan(summary.com):
            record.analysis[y_col] = summary
            click.echo(_format_fit_echo(scan_id, summary))
        else:
            record.analysis.pop(y_col, None)
            if len(errors) == 3:
                raise errors[0]
        return result, summary

    def fit_scan(
        self,
        scan_id: Any | None = None,
        x: str | None = None,
        y: str | None = None,
        guess: Any | None = None,
        log_df: bool | None = None,
    ) -> FitResult:
        """Fit the chosen (or latest) scan and update ``last_fit``."""
        if scan_id is None:
            if not self.scans:
                raise ValueError("No scans available")
            scan_id = next(reversed(self.scans))
        scan_id = str(scan_id)
        x_col, y_cols = self.resolve_axes(scan_id, x, y)
        first_error: Exception | None = None
        chosen: tuple[FitResult, FitSummary] | None = None
        for y_col in y_cols:
            try:
                res, summary = self.fit_channel(scan_id, x_col, y_col, guess, log_df)
            except Exception as e:
                first_error = first_error or e
                if len(y_cols) > 1:
                    click.echo(f"Skipping {y_col}: {e}")
                continue
            if chosen is None or summary.gaussian:
                chosen = (res, summary)
                if summary.gaussian:
                    break
        if chosen is None:
            raise first_error or ValueError(f"Scan {scan_id} has no fittable channel")
        result, summary = chosen
        if summary.y in self.scans[scan_id].analysis:
            self.last_fit.update(summary)
        return result

    def auto_analyse(self, scan_id: str) -> None:
        """Fit every resolved Y channel of a 1D scan and update ``last_fit``."""
        self.last_fit.reset()
        try:
            if len(self.scans[scan_id].meta.primary_dimensions) > 1:
                return
            x_col, y_cols = self.resolve_axes(scan_id)
        except Exception as e:
            click.echo(f"Auto-fit failed: {e}")
            return
        summaries: list[FitSummary] = []
        for y_col in y_cols:
            try:
                _, summary = self.fit_channel(scan_id, x_col, y_col)
            except Exception as e:
                click.echo(f"Auto-fit failed for {y_col}: {e}")
                continue
            summaries.append(summary)
        chosen = next(
            (s for s in summaries if s.gaussian),
            summaries[0] if summaries else None,
        )
        if chosen is not None:
            self.last_fit.update(chosen)


def _empty_gaussian() -> ModelResult:
    model = GaussianModel() + LinearModel()
    params = model.make_params(
        amplitude=float("nan"),
        center=float("nan"),
        sigma=float("nan"),
        intercept=float("nan"),
        slope=float("nan"),
    )
    res = ModelResult(model, params)
    res.success = False
    res.best_fit = np.array([], dtype=float)
    res.best_values = params.valuesdict()
    return res


def _match_scan_axis(meta: ScanMeta, scan: Mapping[str, Any]) -> str | None:
    """Return the first scan axis key present in ``scan``."""
    axes = meta.scan_axes
    for axis in axes:
        if axis in scan:
            return axis
    object_keys = meta.descriptors.get("primary", {}).get("object_keys", {})
    if isinstance(object_keys, dict):
        for axis in axes:
            keys = object_keys.get(axis, [])
            if isinstance(keys, list):
                matched = next((k for k in keys if k in scan), None)
                if matched is not None:
                    return matched
    for axis in axes:
        prefixed = next(
            (k for k in scan if k.startswith(f"{axis}-") and meta.is_scan_axis(k)),
            None,
        )
        if prefixed is not None:
            return prefixed
    return None


def _get_fit_param(result: ModelResult, name: str) -> float:
    if not result.success:
        return float("nan")
    return float(result.params[name].value)


def _to_fit_summary(result: FitResult) -> FitSummary:
    """Convert a ``FitResult`` into a JSON-friendly ``FitSummary``."""
    g_res = result.gaussian
    return FitSummary(
        x=result.x,
        y=result.y,
        gaussian=g_res.best_fit.tolist() if g_res.success else [],
        d1=result.df.d1.tolist(),
        d2=result.df.d2.tolist(),
        centre=_get_fit_param(g_res, "center"),
        fwhm=_get_fit_param(g_res, "fwhm"),
        height=_get_fit_param(g_res, "height"),
        amplitude=_get_fit_param(g_res, "amplitude"),
        sigma=_get_fit_param(g_res, "sigma"),
        com=float(result.com),
        zero_crossing=list(result.df.zero_crossings),
        max_slope_x=float(result.df.max_slope_x),
        min_slope_x=float(result.df.min_slope_x),
        log_df=result.log_df,
    )


def _format_fit_echo(scan_id: str, summary: FitSummary) -> str:
    parts: list[str] = []
    if summary.gaussian:
        parts.extend(
            f"{name}={val:.4f}"
            for name, val in (
                ("centre", summary.centre),
                ("FWHM", summary.fwhm),
                ("height", summary.height),
                ("amplitude", summary.amplitude),
            )
            if not math.isnan(val)
        )
    if not math.isnan(summary.com):
        parts.append(f"COM={summary.com:.4f}")
    parts.append(f"zero_crossing={summary.zero_crossing}")
    return f"Fit scan {scan_id} [{summary.y} vs {summary.x}]: {', '.join(parts)}"
