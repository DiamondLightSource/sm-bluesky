import json
import math
import os
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any

import click
import matplotlib.pyplot as plt
from blueapi.client import BlueapiClient
from blueapi.client.event_bus import AnyEvent
from blueapi.config import ApplicationConfig
from blueapi.core import DataEvent
from lmfit.model import ModelResult

from sm_bluesky.common.math import (
    DerivativeResult,
    calculate_com,
    calculate_derivatives,
    fit_gaussian,
)

from .interactive_plot import DEFAULT_CMAP, InteractivePlotWindow
from .scan_models import POINT_NUMBER, FitSummary, ScanMeta, ScanRecord


@dataclass
class FitResult:
    gaussian: ModelResult
    com: float
    df: DerivativeResult
    x: str
    y: str
    log_df: bool = False


@dataclass
class LastFit:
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


class BlueAPISession:
    def __init__(
        self, config: ApplicationConfig, instrument_session: str | None = None
    ):
        self.config: ApplicationConfig = config
        self.scans: dict[str, ScanRecord] = {}
        self.current_scan_id: Any | None = None
        self._active_plot_windows: list[InteractivePlotWindow] = []
        self.auto_analyse: bool = True
        self.preferred_x: str | None = None
        self.preferred_y: str | None = None
        self.log_df: bool = False
        self.last_fit: LastFit = LastFit()
        click.echo("Connecting to BlueAPI service...")
        self.bc = BlueapiClient.from_config(self.config)
        self.bc.login()

        self._install_callbacks()
        self.bc.run_task = self._live_plot_during_task(self.bc.run_task)
        self.print_inventory()

        if instrument_session:
            self.bc.instrument_session = instrument_session
            click.echo(f"Active instrument session: {instrument_session}")
            self._load_scan_cache()
        else:
            click.secho(
                "\n[Notice] No instrument session set. Set `bc.instrument_session ="
                " '<session_id>'` before dispatching plans.",
                fg="red",
            )

    def _get_cache_path(self) -> str | None:
        if not getattr(self.bc, "instrument_session", None):
            return None
        cache_dir = os.path.expanduser("~/.sm-bluesky/cache")
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f"{self.bc.instrument_session}_scans.jsonl")

    def _load_scan_cache(self) -> None:
        cache_file = self._get_cache_path()
        if not cache_file or not os.path.exists(cache_file):
            return

        n_skipped = 0
        try:
            with open(cache_file) as f:
                for line in f:
                    try:
                        raw = json.loads(line)
                        scan_id = str(raw["scan_id"])
                        record = ScanRecord.from_dict(raw)
                    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                        n_skipped += 1
                        continue
                    self.scans[scan_id] = record
        except Exception as e:
            click.echo(f"Warning: Could not read scan cache: {e}")
            return

        if n_skipped:
            click.echo(f"Warning: Skipped {n_skipped} unreadable scan cache line(s).")
        if self.scans:
            click.echo(f"Loaded {len(self.scans)} previous scans from cache.")

    def _save_scan_to_cache(self, scan_id: str) -> None:
        cache_file = self._get_cache_path()
        if not cache_file or scan_id not in self.scans:
            return

        try:
            record = {"scan_id": str(scan_id), **asdict(self.scans[scan_id])}
            with open(cache_file, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            click.echo(f"Warning: Could not write to scan cache: {e}")

    def start_shell(self) -> None:
        """Start an interactive IPython shell with the BlueAPI client available."""
        from IPython import start_ipython
        from traitlets.config import Config

        c = Config()
        c.InteractiveShellApp.exec_lines = [
            (
                "try:\n\tget_ipython().run_line_magic('matplotlib', 'auto')"
                "\n\tplot()\n"
                "except Exception as e:"
                "\n\tprint(f'Failed to start interactive plot: {e}')"
            )
        ]

        c.TerminalInteractiveShell.banner1 = (
            "\nBlueAPI client ready.\n"
            'The client is available as "bc".\n'
            "Use exit() or Ctrl-D to leave.\n"
        )

        start_ipython(
            argv=[],
            config=c,
            user_ns={
                "bc": self.bc,
                "pl": self.bc.plans,
                "show_plan": self.print_plans,
                "dev": self.bc.devices,
                "show_devices": self.print_devices,
                "scans": self.scans,
                "plot": self.plot,
                "run": self.run,
                "fit_scan": self.fit_scan,
                "set_fit_axes": self.set_fit_axes,
                "last_fit": self.last_fit,
            },
        )

    def _refresh_plots(self, update_data: bool = True) -> None:
        self._active_plot_windows = [
            win
            for win in self._active_plot_windows
            if plt.fignum_exists(win.fig.number)
        ]
        for win in self._active_plot_windows:
            if update_data:
                win.update_plot()
            win.fig.canvas.flush_events()

    def _live_plot_during_task(self, func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            executor = ThreadPoolExecutor(max_workers=1)
            future = executor.submit(func, *args, **kwargs)
            try:
                last_update = 0.0
                while not future.done():
                    now = time.monotonic()
                    should_update = (now - last_update) >= 1.0
                    if should_update:
                        last_update = now
                    self._refresh_plots(update_data=should_update)
                    time.sleep(0.18)
                self._refresh_plots(update_data=True)
                return future.result()
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        return wrapper

    def plot(self, scan_id: Any | None = None, cmap: str = DEFAULT_CMAP) -> None:
        """Open an interactive plot window for multiple scans and axes."""
        self._active_plot_windows = [
            win
            for win in self._active_plot_windows
            if plt.fignum_exists(win.fig.number)
        ]

        window = InteractivePlotWindow(self.scans, scan_id, cmap=cmap)
        self._active_plot_windows.append(window)

    def set_fit_axes(
        self,
        x: str | None = None,
        y: str | None = None,
        log_df: bool = False,
    ) -> None:
        """Set preferred X/Y channels and log-derivative flag for fit_scan."""
        self.preferred_x = x
        self.preferred_y = y
        self.log_df = log_df

    def fit_scan(
        self,
        scan_id: Any | None = None,
        x: str | None = None,
        y: str | None = None,
        guess: Any | None = None,
        log_df: bool | None = None,
    ) -> FitResult:
        """Perform Gaussian fit and Centre of Mass calculation on scan data."""
        if scan_id is None:
            if not self.scans:
                raise ValueError("No scans available")
            scan_id = next(reversed(self.scans))
        scan_id = str(scan_id)
        x_col, y_cols = self._resolve_fit_axes(scan_id, x, y)
        result, summary = self._fit(scan_id, x_col, y_cols[0], guess, log_df)
        self._update_last_fit(summary)
        self._refresh_plots(update_data=True)
        return result

    def _resolve_fit_axes(
        self, scan_id: str, x: str | None, y: str | None
    ) -> tuple[str, list[str]]:
        """Guess the x, y channels to fit for a scan."""
        record = self.scans[scan_id]
        scan, meta = record.data, record.meta
        if not scan:
            raise ValueError("Scan has no data")

        x_col = (
            x
            or (self.preferred_x if self.preferred_x in scan else None)
            or _match_scan_axis(meta.scan_axes, scan)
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

    def _fit(
        self,
        scan_id: str,
        x_col: str,
        y_col: str,
        guess: Any | None = None,
        log_df: bool | None = None,
    ) -> tuple[FitResult, FitSummary]:
        """Analyse one channel against one X and store return fit result and summary."""
        record = self.scans[scan_id]
        scan = record.data
        y_data = scan[y_col]
        x_data = (
            list(range(1, len(y_data) + 1)) if x_col == POINT_NUMBER else scan[x_col]
        )
        n_pts = min(len(x_data), len(y_data))
        x_data, y_data = x_data[:n_pts], y_data[:n_pts]
        use_log = self.log_df if log_df is None else log_df

        result = FitResult(
            gaussian=fit_gaussian(x_data, y_data, guess),
            com=calculate_com(x_data, y_data),
            df=calculate_derivatives(x_data, y_data, log=use_log),
            x=x_col,
            y=y_col,
            log_df=use_log,
        )
        summary = _to_fit_summary(result)
        if summary.gaussian or summary.d1 or not math.isnan(summary.com):
            record.analysis[y_col] = summary
        else:
            record.analysis.pop(y_col, None)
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
        click.echo(f"Fit scan {scan_id} [{y_col} vs {x_col}]: {', '.join(parts)}")
        return result, summary

    def _update_last_fit(self, summary: FitSummary) -> None:
        self.last_fit.x = summary.x
        self.last_fit.y = summary.y
        self.last_fit.centre = summary.centre
        self.last_fit.com = summary.com
        self.last_fit.max_slope_x = summary.max_slope_x
        self.last_fit.min_slope_x = summary.min_slope_x
        self.last_fit.zero_crossing = summary.zero_crossing

    def _auto_analyse(self, scan_id: str) -> None:
        """Fit every Y channel of a finished scan; ``last_fit`` is the first result."""
        self.last_fit.reset()
        try:
            x_col, y_cols = self._resolve_fit_axes(scan_id, None, None)
        except Exception as e:
            click.echo(f"Auto-fit failed: {e}")
            return
        first: FitSummary | None = None
        for y_col in y_cols:
            try:
                _, summary = self._fit(scan_id, x_col, y_col)
            except Exception as e:
                click.echo(f"Auto-fit failed for {y_col}: {e}")
                continue
            first = first or summary
        if first is not None:
            self._update_last_fit(first)

    def print_plans(self) -> None:
        click.echo("\nPlans available:")
        for plan in self.bc.plans:
            click.echo(f"  {plan.name}")

    def print_devices(self) -> None:
        click.echo("\nDevices available:")
        for device in self.bc.devices:
            click.echo(f"  {device.name}")

    def print_inventory(self) -> None:
        self.print_plans()
        self.print_devices()

    def run(self, script: str | Path) -> None:
        """Execute a Python script inside the active session namespace."""
        from IPython.core.getipython import get_ipython

        script_path = Path(script).expanduser().resolve()
        if not script_path.is_file():
            click.secho(f"Error: Script not found: {script_path}", fg="red")
            return

        try:
            source = script_path.read_text()
            compile(source, str(script_path), "exec")
        except Exception as e:
            click.secho(f"Error in script {script_path}: {e}", fg="red")
            return

        ip = get_ipython()
        if ip is None:
            click.secho(
                f"Error: Cannot execute script {script_path}: No active session found.",
                fg="red",
            )
            return
        try:
            ip.run_line_magic("run", f'-i "{script_path}"')

        except Exception as e:
            click.secho(f"Error executing script {script_path}: {e}", fg="red")

    def _install_callbacks(self) -> None:
        """Install a callback to store the data events locally"""
        descriptor_streams: dict[str, str] = {}

        def feedback(event: AnyEvent) -> None:

            match event:
                case DataEvent(
                    name="start",
                    doc={"scan_id": scan_id, "uid": uid, "time": time} as start_doc,
                ):
                    descriptor_streams.clear()
                    scan_id_str = str(scan_id)
                    idx = 1
                    while scan_id_str in self.scans:
                        scan_id_str = f"{scan_id}_{idx}"
                        idx += 1
                    self.current_scan_id = scan_id_str
                    self.scans[scan_id_str] = ScanRecord(
                        meta=ScanMeta(start=dict(start_doc))
                    )

                    click.echo(
                        f"{self._format_time(time)} -"
                        f" Run started (scan_id={scan_id_str}, uid={uid})"
                    )

                case DataEvent(
                    name="stop",
                    doc={
                        "exit_status": status,
                        "time": time,
                        "uid": uid,
                    } as stop_doc,
                ):
                    click.echo(
                        f"{self._format_time(time)} -"
                        f" Run complete (scan_id={self.current_scan_id}, "
                        f"uid: {uid}): {status}"
                    )
                    if self.current_scan_id is not None:
                        self.scans[self.current_scan_id].meta.stop = dict(stop_doc)
                        if self.auto_analyse:
                            self._auto_analyse(self.current_scan_id)
                        self._save_scan_to_cache(str(self.current_scan_id))
                    self.current_scan_id = None

                case DataEvent(name="descriptor", doc=descriptor_doc):
                    if self.current_scan_id is None:
                        return
                    stream = str(descriptor_doc.get("name", "primary"))
                    if (desc_uid := descriptor_doc.get("uid")) is not None:
                        descriptor_streams[str(desc_uid)] = stream
                    self.scans[self.current_scan_id].meta.descriptors[stream] = dict(
                        descriptor_doc
                    )

                case DataEvent(
                    name="event",
                    doc={
                        "seq_num": point,
                        "data": event_data,
                        "time": time,
                    } as event_doc,
                ):
                    if self.current_scan_id is None:
                        return
                    desc_uid = event_doc.get("descriptor")
                    if (
                        desc_uid is not None
                        and descriptor_streams.get(str(desc_uid), "primary")
                        != "primary"
                    ):
                        return

                    scan_data = self.scans[self.current_scan_id].data

                    for device, value in event_data.items():
                        scan_data.setdefault(device, []).append(value)

                    values = ", ".join(
                        f"{name}={value}" for name, value in event_data.items()
                    )
                    click.echo(f"{self._format_time(time)} - Point {point}: {values}")

        callback_id = self.bc.add_callback(feedback)
        click.echo(f"Installed data event callback (id={callback_id}).")

    @staticmethod
    def _format_time(timestamp: int) -> str:
        return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def _match_scan_axis(axes: list[str], scan: Mapping[str, Any]) -> str | None:
    """Return the first scan axis in scan."""
    for axis in axes:
        if axis in scan:
            return axis
        prefixed = next((k for k in scan if k.startswith(f"{axis}-")), None)
        if prefixed is not None:
            return prefixed
    return None


def _get_fit_param(result: ModelResult, name: str) -> float:
    if not result.success:
        return float("nan")
    return float(result.params[name].value)


def _to_fit_summary(result: FitResult) -> FitSummary:
    """Convert a FitResult into a JSON-friendly FitSummary."""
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
