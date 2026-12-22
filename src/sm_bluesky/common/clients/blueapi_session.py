import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime
from enum import StrEnum
from functools import wraps
from pathlib import Path
from typing import Any

import click
from blueapi.client import BlueapiClient
from blueapi.client.event_bus import AnyEvent
from blueapi.config import ApplicationConfig
from blueapi.core import DataEvent

from .plot_common import DEFAULT_CMAP, PlotMode, PlotWindow, parse_mode
from .scan_analysis import FitResult, LastFit, ScanFitter
from .scan_models import ScanMeta, ScanRecord

__all__ = ["BlueAPISession", "FitResult", "LastFit", "PlotBackend"]


class PlotBackend(StrEnum):
    """Plotting libraries ``BlueAPISession.plot`` can draw with."""

    AUTO = "auto"
    MATPLOTLIB = "matplotlib"
    PLOTLY = "plotly"


def in_jupyter_kernel() -> bool:
    """Return True when running inside a Jupyter (ZMQ) kernel, e.g. under JEG."""
    try:
        from IPython.core.getipython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and any(
        cls.__name__ == "ZMQInteractiveShell" for cls in type(shell).__mro__
    )


def resolve_backend(backend: str | PlotBackend) -> PlotBackend:
    """Turn a backend name into a concrete backend, detecting ``"auto"``.

    ``"auto"`` picks Plotly inside a Jupyter kernel (where a desktop window
    cannot open) and Matplotlib otherwise.
    """
    try:
        choice = PlotBackend(str(backend).lower())
    except ValueError:
        options = ", ".join(repr(b.value) for b in PlotBackend)
        raise ValueError(
            f"Unknown plot backend {backend!r}; choose from {options}."
        ) from None
    if choice is PlotBackend.AUTO:
        return PlotBackend.PLOTLY if in_jupyter_kernel() else PlotBackend.MATPLOTLIB
    return choice


class BlueAPISession:
    def __init__(
        self, config: ApplicationConfig, instrument_session: str | None = None
    ):
        self.config: ApplicationConfig = config
        self.scans: dict[str, ScanRecord] = {}
        self.current_scan_id: Any | None = None
        self._active_plot_windows: list[PlotWindow] = []
        self.plot_backend: str | PlotBackend = PlotBackend.AUTO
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
                "close_plots": self.close_plots,
                "run": self.run,
                "fit_scan": self.fit_scan,
                "set_fit_axes": self.set_fit_axes,
                "last_fit": self.last_fit,
            },
        )

    def _prune_plots(self) -> None:
        self._active_plot_windows = [
            win for win in self._active_plot_windows if win.is_open()
        ]

    def _refresh_plots(self, update_data: bool = True) -> None:
        self._prune_plots()
        for win in list(self._active_plot_windows):
            try:
                if update_data:
                    win.update_plot()
                win.flush()
            except Exception as e:
                # Drop the window so the wait loop does not warn ~5 times a second.
                self._active_plot_windows.remove(win)
                click.secho(
                    f"Warning: Stopped refreshing a plot after an error: {e}",
                    fg="yellow",
                )
                with suppress(Exception):
                    win.close()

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

    def plot(
        self,
        scan_id: Any | None = None,
        cmap: str = DEFAULT_CMAP,
        *,
        scans: Any | Sequence[Any] | None = None,
        x: str | None = None,
        y: str | Sequence[str] | None = None,
        z: str | None = None,
        mode: str | PlotMode = PlotMode.LINE_1D,
        log: bool = False,
        fits: bool | str | Iterable[str] | None = None,
        backend: str | PlotBackend | None = None,
        keep_previous: bool = False,
    ) -> None:
        """Open a live plot of scan data that refreshes while plans run.

        In a terminal this opens the interactive Matplotlib window, whose
        controls choose scans and channels. In a Jupyter notebook (including
        Jupyter Enterprise Gateway) it shows a Plotly figure in the cell
        output: click legend entries to toggle traces and use the keyword
        arguments below to choose what is plotted.

        Parameters
        ----------
        scan_id : Any | None, optional
            Scan to show first; defaults to the latest scan. With Plotly it
            pins the plot to this scan (same as ``scans=[scan_id]``) instead
            of following the latest scan.
        cmap : str, optional
            Colour map for 2D plots.
        scans : Any | Sequence[Any] | None, optional
            (Plotly) Scan IDs to plot. Default follows the latest scan.
        x, y, z : optional
            (Plotly) Channels to plot; ``y`` may be a list in 1D mode.
        mode : str | PlotMode, optional
            (Plotly) ``"1d"`` (default), ``"2d"``/``"grid"`` or ``"contour"``.
        log : bool, optional
            (Plotly) Log Y axis (1D) or colour scale (2D).
        fits : bool | str | Iterable[str] | None, optional
            (Plotly) Fit curves shown at first: ``True`` or names from
            ``"gaussian"``, ``"d1"``, ``"d2"``. Others stay one legend
            click away.
        backend : str | PlotBackend | None, optional
            ``"auto"``, ``"plotly"`` or ``"matplotlib"``; defaults to
            ``self.plot_backend`` (``"auto"``: Plotly inside a Jupyter kernel,
            Matplotlib otherwise). Plotly only works in a Jupyter notebook;
            elsewhere ``plot()`` prints an error and draws nothing.
        keep_previous : bool, optional
            (Plotly) Keep earlier notebook plots refreshing. By default they
            stop updating when a new one is opened, so re-running a cell does
            not pile up live plots.
        """
        self._prune_plots()
        chosen = resolve_backend(backend or self.plot_backend)
        if chosen is PlotBackend.PLOTLY and not in_jupyter_kernel():
            click.secho(
                "The Plotly backend needs a Jupyter notebook; use "
                "backend='matplotlib'.",
                fg="red",
            )
            return
        if chosen is PlotBackend.PLOTLY:
            try:
                from .notebook_plot import NotebookPlot
            except ImportError as e:
                raise ImportError(
                    "Plotly is needed to plot in a notebook; install it with "
                    "`pip install 'sm-bluesky[client]'` or pass "
                    "backend='matplotlib'."
                ) from e
            if scan_id is not None:
                if scans is None:
                    scans = [scan_id]
                else:
                    click.secho(
                        f"Ignoring scan_id={scan_id!r} because scans is given.",
                        fg="yellow",
                    )
            window: PlotWindow = NotebookPlot(
                self.scans,
                scans,
                x=x,
                y=y,
                z=z,
                mode=mode,
                log=log,
                fits=fits,
                cmap=cmap,
            )
            if not keep_previous:
                for win in self._active_plot_windows:
                    # Earlier notebook plots. Compared by type rather than
                    # isinstance(win, NotebookPlot) because tests replace the
                    # NotebookPlot class with a MagicMock, which isinstance
                    # rejects.
                    if type(win) is type(window):
                        win.close()
                self._prune_plots()
        else:
            from .interactive_plot import InteractivePlotWindow

            options = {
                "scans": scans is not None,
                "x": x is not None,
                "y": y is not None,
                "z": z is not None,
                "mode": parse_mode(mode) is not PlotMode.LINE_1D,
                "log": log,
                "fits": fits is not None,
                "keep_previous": keep_previous,
            }
            if ignored := [name for name, given in options.items() if given]:
                click.secho(
                    f"Ignoring {', '.join(ignored)}: set these with the "
                    "Matplotlib window's controls.",
                    fg="yellow",
                )
            window = InteractivePlotWindow(self.scans, scan_id, cmap=cmap)
        self._active_plot_windows.append(window)

    def close_plots(self) -> None:
        """Close all live plots so they stop refreshing."""
        for win in self._active_plot_windows:
            win.close()
        self._active_plot_windows = []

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
