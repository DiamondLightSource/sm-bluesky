import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from blueapi.config import ApplicationConfig
from blueapi.core import DataEvent

from sm_bluesky.common.clients.blueapi_session import BlueAPISession, LastFit
from sm_bluesky.common.clients.scan_models import ScanMeta, ScanRecord

X_VALS = [float(i) for i in range(1, 11)]
PEAK = [2.0, 5.0, 15.0, 45.0, 100.0, 45.0, 15.0, 5.0, 2.0, 1.0]
SMALL_PEAK = [10.5, 11.0, 11.0, 12.5, 17.5, 32.5, 60.0, 32.5, 17.5, 12.5]

START_HINTS = {"dimensions": [[["motor-pos"], "primary"]]}
DESCRIPTOR_HINTS = {
    "scalers": {"fields": ["det", "fluo"]},
    "motor": {"fields": ["motor-pos"]},
}


@pytest.fixture
def mock_client_class():
    with patch("sm_bluesky.common.clients.blueapi_session.BlueapiClient") as mock_cls:
        yield mock_cls


@pytest.fixture
def mock_echo():
    with (
        patch("sm_bluesky.common.clients.blueapi_session.click.secho"),
        patch("sm_bluesky.common.clients.blueapi_session.click.echo") as echo,
    ):
        yield echo


@pytest.fixture
def session(mock_client_class: MagicMock, mock_echo: MagicMock) -> BlueAPISession:
    s = BlueAPISession(config=ApplicationConfig())
    mock_echo.reset_mock()
    return s


@pytest.fixture
def callback(session: BlueAPISession, mock_client_class: MagicMock):
    return mock_client_class.from_config.return_value.add_callback.call_args[0][0]


def _start(scan_id: str, hints: dict | None = None, **md: Any) -> DataEvent:
    doc = {"scan_id": scan_id, "uid": f"uid-{scan_id}", "time": 0, **md}
    if hints is not None:
        doc["hints"] = hints
    return DataEvent(name="start", doc=doc, task_id="task")


def _descriptor(hints: dict, name: str = "primary", uid: str = "desc") -> DataEvent:
    return DataEvent(
        name="descriptor",
        doc={"name": name, "hints": hints, "uid": uid},
        task_id="task",
    )


def _event(
    point: int, data: dict[str, float], descriptor: str | None = None
) -> DataEvent:
    doc: dict[str, Any] = {"seq_num": point, "data": data, "time": point}
    if descriptor is not None:
        doc["descriptor"] = descriptor
    return DataEvent(name="event", doc=doc, task_id="task")


def _stop() -> DataEvent:
    return DataEvent(
        name="stop",
        doc={"exit_status": "success", "time": 20, "uid": "uid"},
        task_id="task",
    )


def _run_scan(
    callback,
    scan_id: str,
    columns: dict[str, list[float]],
    start_hints: dict | None = None,
    descriptor_hints: dict | None = None,
    **start_md: Any,
) -> None:
    callback(_start(scan_id, start_hints, **start_md))
    if descriptor_hints is not None:
        callback(_descriptor(descriptor_hints))
    n_pts = len(next(iter(columns.values())))
    for i in range(n_pts):
        callback(_event(i + 1, {k: v[i] for k, v in columns.items()}))
    callback(_stop())


def test_stop_auto_analyses_and_records_meta(session: BlueAPISession, callback) -> None:
    callback(_descriptor(DESCRIPTOR_HINTS))
    assert session.scans == {}

    _run_scan(
        callback,
        "47",
        {"det": PEAK, "fluo": SMALL_PEAK, "motor-pos": X_VALS},
        START_HINTS,
        DESCRIPTOR_HINTS,
        plan_name="loop_step_scan",
        sample="FeCo",
    )
    record = session.scans["47"]
    assert record.meta.start["plan_name"] == "loop_step_scan"
    assert record.meta.start["sample"] == "FeCo"
    assert "primary" in record.meta.descriptors
    assert record.meta.stop["exit_status"] == "success"
    assert list(record.analysis) == ["det", "fluo"]
    assert (session.last_fit.x, session.last_fit.y) == ("motor-pos", "det")


def test_non_primary_stream_events_ignored(session: BlueAPISession, callback) -> None:
    callback(_start("47", START_HINTS))
    callback(
        _descriptor({"motor": {"fields": ["motor-pos"]}}, name="baseline", uid="d-base")
    )
    callback(_descriptor(DESCRIPTOR_HINTS, name="primary", uid="d-prim"))
    callback(_event(1, {"motor-pos": -999.0}, descriptor="d-base"))
    for i, (x_val, y_val) in enumerate(zip(X_VALS, PEAK, strict=True), start=1):
        callback(_event(i, {"motor-pos": x_val, "det": y_val}, descriptor="d-prim"))
    callback(_event(2, {"motor-pos": 999.0}, descriptor="d-base"))
    callback(_stop())

    record = session.scans["47"]
    assert "baseline" in record.meta.descriptors
    assert record.data["motor-pos"] == X_VALS
    assert record.analysis["det"].centre == pytest.approx(5.0, abs=0.2)


def test_auto_analyse_disabled_skips_fit(session: BlueAPISession, callback) -> None:
    session.auto_analyse = False
    _run_scan(callback, "off", {"m": X_VALS, "det": PEAK})
    assert session.last_fit == LastFit()
    assert session.scans["off"].analysis == {}


def test_fit_scan_and_set_fit_axes_delegate_and_refresh_plots(
    session: BlueAPISession,
) -> None:
    session.scans["1"] = ScanRecord(
        data={"m": list(X_VALS), "det": list(PEAK), "fluo": list(SMALL_PEAK)},
        meta=ScanMeta(start={"motors": ["m"]}),
    )
    win = MagicMock()
    win.fig.number = 1
    session._active_plot_windows = [win]

    session.set_fit_axes(x="m", y="fluo")
    with patch(
        "sm_bluesky.common.clients.blueapi_session.plt.fignum_exists",
        return_value=True,
    ):
        res = session.fit_scan("1")

    assert (res.x, res.y) == ("m", "fluo")
    assert session.last_fit.y == "fluo"
    win.update_plot.assert_called_once()
    win.fig.canvas.flush_events.assert_called_once()


def test_cache_restores_data_meta_and_analysis(
    mock_client_class: MagicMock, tmp_path: Path
) -> None:
    config = ApplicationConfig()
    original = BlueAPISession(config=config, instrument_session="cache-test")
    cb = mock_client_class.from_config.return_value.add_callback.call_args[0][0]
    _run_scan(
        cb,
        "88",
        {"det": PEAK, "motor-pos": X_VALS},
        START_HINTS,
        DESCRIPTOR_HINTS,
    )

    reloaded = BlueAPISession(config=config, instrument_session="cache-test")
    assert reloaded.scans["88"].data == original.scans["88"].data
    assert reloaded.scans["88"].meta == original.scans["88"].meta
    assert json.dumps(asdict(reloaded.scans["88"].analysis["det"])) == json.dumps(
        asdict(original.scans["88"].analysis["det"])
    )


GOOD_RECORD = json.dumps(
    {
        "scan_id": "1",
        "data": {"m": [1.0]},
        "analysis": {},
        "meta": {"start": {"motors": ["m"]}, "descriptors": {}, "stop": {}},
    }
)


@pytest.mark.parametrize(
    "bad_line",
    [
        pytest.param("invalid json {", id="invalid_json"),
        pytest.param(
            json.dumps({"scan_id": "2", "data": {}, "analysis": {}, "meta": {"x": 1}}),
            id="invalid_schema",
        ),
    ],
)
def test_cache_skips_bad_lines(
    mock_client_class: MagicMock,
    mock_echo: MagicMock,
    tmp_path: Path,
    bad_line: str,
) -> None:
    cache_dir = tmp_path / ".sm-bluesky" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "mixed_scans.jsonl").write_text(f"{GOOD_RECORD}\n{bad_line}\n")

    reloaded = BlueAPISession(config=ApplicationConfig(), instrument_session="mixed")
    assert list(reloaded.scans) == ["1"]
    mock_echo.assert_any_call("Warning: Skipped 1 unreadable scan cache line(s).")


def test_cache_unreadable_file_is_reported(
    mock_client_class: MagicMock, mock_echo: MagicMock, tmp_path: Path
) -> None:
    cache_dir = tmp_path / ".sm-bluesky" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "mixed_scans.jsonl").write_text(f"{GOOD_RECORD}\n")

    with patch("builtins.open", side_effect=OSError("denied")):
        BlueAPISession(config=ApplicationConfig(), instrument_session="mixed")
    mock_echo.assert_any_call("Warning: Could not read scan cache: denied")


def test_fit_scan_uses_session_settings(session: BlueAPISession) -> None:
    for scan_id in ("1", "2"):
        session.scans[scan_id] = ScanRecord(
            data={
                "m": list(X_VALS),
                "n": list(X_VALS),
                "det": list(PEAK),
                "fluo": list(SMALL_PEAK),
            },
            meta=ScanMeta(start={"motors": ["m"]}),
        )
    session.set_fit_axes(log_df=True)
    session.fit_scan("1", x="n", y="fluo")
    summary = session.scans["1"].analysis["fluo"]
    assert (summary.x, summary.y, summary.log_df) == ("n", "fluo", True)


@pytest.mark.parametrize("value", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_cache_restores_non_finite_data_as_nan(
    mock_client_class: MagicMock, mock_echo: MagicMock, value: float
) -> None:
    config = ApplicationConfig()
    BlueAPISession(config=config, instrument_session="non-finite")
    cb = mock_client_class.from_config.return_value.add_callback.call_args[0][0]
    det = list(PEAK)
    det[3] = value
    _run_scan(cb, "1", {"det": det, "motor-pos": X_VALS}, START_HINTS)
    reloaded = BlueAPISession(config=config, instrument_session="non-finite")
    assert math.isnan(reloaded.scans["1"].data["det"][3])
