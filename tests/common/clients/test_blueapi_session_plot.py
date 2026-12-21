import sys
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
from blueapi.config import ApplicationConfig

from sm_bluesky.common.clients.blueapi_session import (
    BlueAPISession,
    PlotBackend,
    in_jupyter_kernel,
    resolve_backend,
)

MPL_WINDOW = "sm_bluesky.common.clients.interactive_plot.InteractivePlotWindow"
NOTEBOOK_PLOT = "sm_bluesky.common.clients.notebook_plot.NotebookPlot"
IN_KERNEL = "sm_bluesky.common.clients.blueapi_session.in_jupyter_kernel"


@pytest.fixture
def mock_secho() -> Iterator[MagicMock]:
    with patch("sm_bluesky.common.clients.blueapi_session.click.secho") as secho:
        yield secho


@pytest.fixture
def session(mock_secho: MagicMock) -> BlueAPISession:
    with (
        patch("sm_bluesky.common.clients.blueapi_session.BlueapiClient"),
        patch("sm_bluesky.common.clients.blueapi_session.click.echo"),
    ):
        session = BlueAPISession(config=ApplicationConfig())
    mock_secho.reset_mock()
    return session


@pytest.fixture(autouse=True)
def in_kernel() -> Iterator[MagicMock]:
    with patch(IN_KERNEL, return_value=True) as mock:
        yield mock


@pytest.fixture
def windows() -> Iterator[dict[PlotBackend, MagicMock]]:
    with patch(MPL_WINDOW) as mpl, patch(NOTEBOOK_PLOT) as notebook:
        yield {PlotBackend.MATPLOTLIB: mpl, PlotBackend.PLOTLY: notebook}


@pytest.mark.parametrize(
    "session_backend, backend, in_kernel, expected",
    [
        ("auto", None, True, PlotBackend.PLOTLY),
        ("auto", None, False, PlotBackend.MATPLOTLIB),
        ("plotly", None, True, PlotBackend.PLOTLY),
        ("matplotlib", None, True, PlotBackend.MATPLOTLIB),
        ("auto", "matplotlib", True, PlotBackend.MATPLOTLIB),
        ("matplotlib", "plotly", True, PlotBackend.PLOTLY),
    ],
)
def test_plot_backend_selection(
    session: BlueAPISession,
    windows: dict[PlotBackend, MagicMock],
    session_backend: str,
    backend: str | None,
    in_kernel: bool,
    expected: PlotBackend,
):
    session.plot_backend = session_backend
    with patch(IN_KERNEL, return_value=in_kernel):
        session.plot(backend=backend)
    assert (
        {b: w.call_count for b, w in windows.items()},
        session._active_plot_windows,
    ) == (
        {b: int(b is expected) for b in windows},
        [windows[expected].return_value],
    )


@pytest.mark.parametrize("backend", [PlotBackend.MATPLOTLIB, PlotBackend.PLOTLY])
def test_plot_prunes_closed_windows(
    session: BlueAPISession,
    windows: dict[PlotBackend, MagicMock],
    backend: PlotBackend,
):
    open_win, closed_win = MagicMock(), MagicMock()
    open_win.is_open.return_value = True
    closed_win.is_open.return_value = False
    session._active_plot_windows = [open_win, closed_win]
    session.plot(backend=backend)
    assert session._active_plot_windows == [open_win, windows[backend].return_value]


def test_matplotlib_window_arguments(
    session: BlueAPISession, windows: dict[PlotBackend, MagicMock]
):
    session.plot("5", "plasma", backend="matplotlib")
    windows[PlotBackend.MATPLOTLIB].assert_called_once_with(
        session.scans, "5", cmap="plasma"
    )


@pytest.mark.parametrize(
    "args, kwargs, expected_scans",
    [
        pytest.param((), {}, None, id="follow_latest"),
        pytest.param(("5",), {}, ["5"], id="scan_id"),
        pytest.param(("5",), {"scans": ["1", "2"]}, ["1", "2"], id="scans_win"),
        pytest.param((), {"scans": ["1"]}, ["1"], id="scans"),
    ],
)
def test_plotly_plot_arguments(
    session: BlueAPISession,
    windows: dict[PlotBackend, MagicMock],
    args: tuple,
    kwargs: dict[str, Any],
    expected_scans: list[str] | None,
):
    session.plot(*args, backend="plotly", x="m", y=["a"], fits=True, **kwargs)
    windows[PlotBackend.PLOTLY].assert_called_once_with(
        session.scans,
        expected_scans,
        x="m",
        y=["a"],
        z=None,
        mode="1D Line",
        log=False,
        fits=True,
        cmap="viridis",
    )


@pytest.mark.parametrize(
    "kwargs, ignored",
    [
        ({"scans": ["1"]}, "scans"),
        ({"x": "m"}, "x"),
        ({"y": "det"}, "y"),
        ({"z": "det"}, "z"),
        ({"mode": "2d"}, "mode"),
        ({"log": True}, "log"),
        ({"fits": "d1"}, "fits"),
        ({"keep_previous": True}, "keep_previous"),
        ({"x": "m", "log": True}, "x, log"),
    ],
)
def test_matplotlib_warns_about_plotly_options(
    session: BlueAPISession,
    windows: dict[PlotBackend, MagicMock],
    mock_secho: MagicMock,
    kwargs: dict[str, Any],
    ignored: str,
):
    session.plot(backend="matplotlib", **kwargs)
    mock_secho.assert_called_once_with(
        f"Ignoring {ignored}: set these with the Matplotlib window's controls.",
        fg="yellow",
    )


@pytest.mark.parametrize("mode", ["1d", "1D Line", "line"])
def test_matplotlib_default_options_not_warned(
    session: BlueAPISession,
    windows: dict[PlotBackend, MagicMock],
    mock_secho: MagicMock,
    mode: str,
):
    session.plot(backend="matplotlib", mode=mode)
    mock_secho.assert_not_called()


def test_plotly_missing_raises_helpful_error(session: BlueAPISession):
    with (
        patch.dict(sys.modules, {"sm_bluesky.common.clients.notebook_plot": None}),
        pytest.raises(ImportError, match="Plotly is needed to plot in a notebook"),
    ):
        session.plot(backend="plotly")


def test_close_plots(session: BlueAPISession):
    wins = [MagicMock(), MagicMock()]
    session._active_plot_windows = list(wins)
    session.close_plots()
    assert ([w.close.call_count for w in wins], session._active_plot_windows) == (
        [1, 1],
        [],
    )


@pytest.mark.parametrize("update_data, n_updates", [(True, 1), (False, 0)])
def test_refresh_plots(session: BlueAPISession, update_data: bool, n_updates: int):
    win = MagicMock()
    win.is_open.return_value = True
    session._active_plot_windows = [win]
    session._refresh_plots(update_data=update_data)
    assert (win.update_plot.call_count, win.flush.call_count) == (n_updates, 1)


@pytest.mark.parametrize(
    "session_backend, backend",
    [("auto", "plotly"), ("plotly", None), ("plotly", "PLOTLY")],
)
def test_plotly_outside_notebook_errors_and_draws_nothing(
    session: BlueAPISession,
    windows: dict[PlotBackend, MagicMock],
    mock_secho: MagicMock,
    in_kernel: MagicMock,
    session_backend: str,
    backend: str | None,
):
    in_kernel.return_value = False
    session.plot_backend = session_backend
    session.plot(backend=backend)
    assert (
        mock_secho.call_args_list,
        [w.call_count for w in windows.values()],
        session._active_plot_windows,
    ) == (
        [
            call(
                "The Plotly backend needs a Jupyter notebook; use "
                "backend='matplotlib'.",
                fg="red",
            )
        ],
        [0, 0],
        [],
    )


def test_plotly_scan_id_ignored_when_scans_given(
    session: BlueAPISession,
    windows: dict[PlotBackend, MagicMock],
    mock_secho: MagicMock,
):
    session.plot("5", scans=["1"], backend="plotly")
    mock_secho.assert_called_once_with(
        "Ignoring scan_id='5' because scans is given.", fg="yellow"
    )


@pytest.mark.parametrize(
    "keep_previous, expected_open",
    [(False, [False, False, True]), (True, [True, True, True])],
)
def test_new_notebook_plot_replaces_earlier_ones(
    session: BlueAPISession, keep_previous: bool, expected_open: list[bool]
):
    matplotlib_win = MagicMock()
    session._active_plot_windows = [matplotlib_win]
    created = []
    with patch("IPython.display.display"):
        for _ in range(3):
            session.plot(backend="plotly", keep_previous=keep_previous)
            created.append(session._active_plot_windows[-1])
    still_live = [w for w, live in zip(created, expected_open, strict=True) if live]
    assert (
        [w.is_open() for w in created],
        session._active_plot_windows,
        matplotlib_win.close.called,
    ) == (expected_open, [matplotlib_win, *still_live], False)


@pytest.mark.parametrize("fail_in", ["update_plot", "flush"])
def test_failing_window_warned_once_and_dropped(
    session: BlueAPISession, mock_secho: MagicMock, fail_in: str
):
    bad, good = MagicMock(), MagicMock()
    getattr(bad, fail_in).side_effect = RuntimeError("boom")
    session._active_plot_windows = [bad, good]
    session._refresh_plots(update_data=True)
    session._refresh_plots(update_data=True)
    assert (
        mock_secho.call_args_list,
        bad.close.call_count,
        session._active_plot_windows,
        (good.update_plot.call_count, good.flush.call_count),
    ) == (
        [call("Warning: Stopped refreshing a plot after an error: boom", fg="yellow")],
        1,
        [good],
        (2, 2),
    )


def test_failing_window_close_error_suppressed(
    session: BlueAPISession, mock_secho: MagicMock
):
    bad = MagicMock()
    bad.flush.side_effect = RuntimeError("boom")
    bad.close.side_effect = RuntimeError("also boom")
    session._active_plot_windows = [bad]
    session._refresh_plots(update_data=False)
    assert session._active_plot_windows == []


class ZMQInteractiveShell:
    pass


class KernelSubclass(ZMQInteractiveShell):
    pass


class TerminalInteractiveShell:
    pass


@pytest.mark.parametrize(
    "shell, expected",
    [
        pytest.param(None, False, id="no_ipython"),
        pytest.param(TerminalInteractiveShell(), False, id="terminal"),
        pytest.param(ZMQInteractiveShell(), True, id="kernel"),
        pytest.param(KernelSubclass(), True, id="kernel_subclass"),
    ],
)
def test_in_jupyter_kernel(shell: Any, expected: bool):
    with patch("IPython.core.getipython.get_ipython", return_value=shell):
        assert in_jupyter_kernel() is expected


def test_in_jupyter_kernel_without_ipython():
    with patch.dict(sys.modules, {"IPython.core.getipython": None}):
        assert in_jupyter_kernel() is False


@pytest.mark.parametrize(
    "backend, in_kernel, expected",
    [
        (PlotBackend.AUTO, True, PlotBackend.PLOTLY),
        ("Plotly", False, PlotBackend.PLOTLY),
    ],
)
def test_resolve_backend(backend: str, in_kernel: bool, expected: PlotBackend):
    with patch(
        IN_KERNEL,
        return_value=in_kernel,
    ):
        assert resolve_backend(backend) is expected


def test_resolve_backend_unknown_raises():
    with pytest.raises(ValueError, match="Unknown plot backend 'bokeh'"):
        resolve_backend("bokeh")
