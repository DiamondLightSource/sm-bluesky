import sys
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from blueapi.config import ApplicationConfig

from sm_bluesky.common.clients.blueapi_session import BlueAPISession
from sm_bluesky.common.clients.plot_common import PlotBackend

MPL_WINDOW = "sm_bluesky.common.clients.interactive_plot.InteractivePlotWindow"
NOTEBOOK_PLOT = "sm_bluesky.common.clients.notebook_plot.NotebookPlot"
IN_KERNEL = "sm_bluesky.common.clients.plot_common.in_jupyter_kernel"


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


@pytest.fixture
def windows() -> Iterator[dict[PlotBackend, MagicMock]]:
    with patch(MPL_WINDOW) as mpl, patch(NOTEBOOK_PLOT) as notebook:
        yield {PlotBackend.MATPLOTLIB: mpl, PlotBackend.PLOTLY: notebook}


@pytest.mark.parametrize(
    "session_backend, backend, in_kernel, expected",
    [
        ("auto", None, True, PlotBackend.PLOTLY),
        ("auto", None, False, PlotBackend.MATPLOTLIB),
        ("plotly", None, False, PlotBackend.PLOTLY),
        ("matplotlib", None, True, PlotBackend.MATPLOTLIB),
        ("auto", "matplotlib", True, PlotBackend.MATPLOTLIB),
        ("matplotlib", "plotly", False, PlotBackend.PLOTLY),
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
    assert {b: w.call_count for b, w in windows.items()} == {
        b: int(b is expected) for b in windows
    }
    assert session._active_plot_windows == [windows[expected].return_value]


def test_plot_default_backend_is_auto(session: BlueAPISession):
    assert session.plot_backend == PlotBackend.AUTO


def test_plot_unknown_backend_raises(session: BlueAPISession):
    with pytest.raises(ValueError, match="Unknown plot backend"):
        session.plot(backend="bokeh")


@pytest.mark.parametrize("backend", list(PlotBackend)[1:])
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
    assert [w.close.call_count for w in wins] == [1, 1]
    assert session._active_plot_windows == []


@pytest.mark.parametrize("update_data, n_updates", [(True, 1), (False, 0)])
def test_refresh_plots(session: BlueAPISession, update_data: bool, n_updates: int):
    win = MagicMock()
    win.is_open.return_value = True
    session._active_plot_windows = [win]
    session._refresh_plots(update_data=update_data)
    assert (win.update_plot.call_count, win.flush.call_count) == (n_updates, 1)
