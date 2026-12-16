import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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

from .interactive_plot import DEFAULT_CMAP, InteractivePlotWindow
from .scan_analysis import FitResult, LastFit, ScanFitter
from .scan_models import ScanMeta, ScanRecord

__all__ = ["BlueAPISession", "FitResult", "LastFit"]


class BlueAPISession:
    def __init__(
        self,
        config: ApplicationConfig,
        instrument_session: str | None = None,
        cache_dir: str | Path = "~/.sm-bluesky",
    ):
        self.config: ApplicationConfig = config
        self.cache_dir: Path = Path(os.path.expanduser(str(cache_dir)))
        self.scans: dict[str, ScanRecord] = {}
        self.current_scan_id: Any | None = None
        self._active_plot_windows: list[InteractivePlotWindow] = []
        self.auto_analyse: bool = True
        self.fitter: ScanFitter = ScanFitter(self.scans)
        self.last_fit: LastFit = self.fitter.last_fit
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

    def _get_cache_path(self) -> Path | None:
        if not getattr(self.bc, "instrument_session", None):
            return None
        scan_cache_dir = self.cache_dir / "cache"
        scan_cache_dir.mkdir(parents=True, exist_ok=True)
        return scan_cache_dir / f"{self.bc.instrument_session}_scans.jsonl"

    def _load_scan_cache(self) -> None:
        cache_file = self._get_cache_path()
        if not cache_file or not cache_file.exists():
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
            record = {"scan_id": str(scan_id), **self.scans[scan_id].to_dict()}
            line = json.dumps(record, allow_nan=False)
            with open(cache_file, "a") as f:
                f.write(line + "\n")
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
        self.fitter.set_axes(x=x, y=y, log_df=log_df)

    def fit_scan(
        self,
        scan_id: Any | None = None,
        x: str | None = None,
        y: str | None = None,
        guess: Any | None = None,
        log_df: bool | None = None,
    ) -> FitResult:
        """Fit a scan with ``ScanFitter`` and refresh open plots."""
        result = self.fitter.fit_scan(
            scan_id=scan_id, x=x, y=y, guess=guess, log_df=log_df
        )
        self._refresh_plots(update_data=True)
        return result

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
        """Install a callback to store the data events locally."""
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
                            self.fitter.auto_analyse(self.current_scan_id)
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
