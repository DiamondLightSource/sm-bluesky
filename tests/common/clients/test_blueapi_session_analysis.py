import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from blueapi.config import ApplicationConfig
from blueapi.core import DataEvent

from sm_bluesky.common.clients.blueapi_session import (
    BlueAPISession,
    FitResult,
    LastFit,
)
from sm_bluesky.common.clients.scan_models import (
    POINT_NUMBER,
    ScanMeta,
    ScanRecord,
)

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


def _meta(
    motors: list[str] | None = None, detectors: list[str] | None = None
) -> ScanMeta:
    start = {"motors": motors} if motors else {}
    descriptors = (
        {"primary": {"hints": {"det": {"fields": detectors}}}} if detectors else {}
    )
    return ScanMeta(start=start, descriptors=descriptors)


@pytest.fixture
def populated_session(session: BlueAPISession) -> BlueAPISession:
    session.scans["scan_1"] = ScanRecord(
        data={"motor1": list(X_VALS), "det1": list(PEAK)},
        meta=_meta(["motor1"], ["det1"]),
    )
    return session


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


@pytest.mark.parametrize(
    "order",
    [
        ("det", "fluo", "mon", "motor-pos"),
        ("motor-pos", "det", "fluo", "mon"),
        ("fluo", "motor-pos", "mon", "det"),
    ],
)
def test_auto_analyse_uses_hints_and_sets_last_fit(
    session: BlueAPISession, callback, order: tuple[str, ...]
) -> None:
    source = {
        "motor-pos": X_VALS,
        "det": PEAK,
        "fluo": SMALL_PEAK,
        "mon": [5.0] * 10,
    }
    _run_scan(
        callback,
        "47",
        {k: source[k] for k in order},
        START_HINTS,
        DESCRIPTOR_HINTS,
    )
    record = session.scans["47"]
    assert list(record.data) == list(order)
    assert list(record.analysis) == ["det", "fluo"]
    assert record.analysis["det"].centre == pytest.approx(5.0, abs=0.2)
    assert record.analysis["fluo"].centre == pytest.approx(7.0, abs=0.2)
    assert (session.last_fit.x, session.last_fit.y) == ("motor-pos", "det")


def test_scan_meta_recorded_for_streams(session: BlueAPISession, callback) -> None:
    callback(_descriptor(DESCRIPTOR_HINTS))
    assert session.scans == {}

    _run_scan(
        callback,
        "47",
        {"det": PEAK},
        START_HINTS,
        DESCRIPTOR_HINTS,
        plan_name="loop_step_scan",
        sample="FeCo",
    )
    meta = session.scans["47"].meta
    assert meta.start["uid"] == "uid-47"
    assert meta.start["plan_name"] == "loop_step_scan"
    assert meta.start["sample"] == "FeCo"
    assert "primary" in meta.descriptors
    assert meta.stop == {"exit_status": "success", "time": 20, "uid": "uid"}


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


def test_auto_analyse_handles_empty_and_partial_failures(
    session: BlueAPISession, callback, mock_echo: MagicMock
) -> None:
    initial_last_fit = session.last_fit
    real_fit = session._fit

    def failing_det(scan_id: str, x_col: str, y_col: str, *args: Any):
        if y_col == "det":
            raise RuntimeError("boohoo")
        return real_fit(scan_id, x_col, y_col, *args)

    with patch.object(session, "_fit", side_effect=failing_det):
        _run_scan(
            callback,
            "47",
            {"det": PEAK, "fluo": SMALL_PEAK, "motor-pos": X_VALS},
            START_HINTS,
            DESCRIPTOR_HINTS,
        )
    mock_echo.assert_any_call("Auto-fit failed for det: boohoo")
    assert list(session.scans["47"].analysis) == ["fluo"]
    assert session.last_fit.y == "fluo"
    callback(_start("empty"))
    callback(_stop())
    mock_echo.assert_any_call("Auto-fit failed: Scan has no data")
    assert session.last_fit is initial_last_fit
    assert session.last_fit == LastFit()


def test_auto_analyse_disabled_skips_fit(session: BlueAPISession, callback) -> None:
    session.auto_analyse = False
    _run_scan(callback, "off", {"m": X_VALS, "det": PEAK})
    assert session.last_fit == LastFit()
    assert session.scans["off"].analysis == {}


@pytest.mark.parametrize(
    "scan, meta, x, y, preferred, expected",
    [
        pytest.param(
            {"det": PEAK, "m": X_VALS},
            _meta(["m"], ["det"]),
            None,
            None,
            (None, None),
            ("m", ["det"]),
            id="hints_over_key_order",
        ),
        pytest.param(
            {"det": PEAK, "fluo": SMALL_PEAK, "m": X_VALS},
            _meta(["m"], ["det"]),
            "det",
            "fluo",
            (None, None),
            ("det", ["fluo"]),
            id="args_over_hints",
        ),
        pytest.param(
            {"det": PEAK, "fluo": SMALL_PEAK, "m": X_VALS},
            _meta(["m"], ["det"]),
            None,
            None,
            ("m", "fluo"),
            ("m", ["fluo"]),
            id="preferences_over_hints",
        ),
        pytest.param(
            {"m": X_VALS, "a": PEAK, "b": SMALL_PEAK},
            ScanMeta(),
            None,
            None,
            (None, None),
            (POINT_NUMBER, ["m", "a", "b"]),
            id="no_hints_uses_point_number_and_all_channels",
        ),
        pytest.param(
            {"det-total": PEAK, "det-mean": SMALL_PEAK},
            _meta(["time"], ["det-total"]),
            None,
            None,
            (None, None),
            (POINT_NUMBER, ["det-total"]),
            id="unmatched_motor_uses_point_number",
        ),
        pytest.param(
            {"det": PEAK, "sx-user_readback": X_VALS},
            _meta(["sx"], ["det"]),
            None,
            None,
            (None, None),
            ("sx-user_readback", ["det"]),
            id="motor_device_name_matches_prefixed_key",
        ),
        pytest.param(
            {
                "stage-user_setpoint": X_VALS,
                "stage-user_readback": X_VALS,
                "det": PEAK,
            },
            ScanMeta(
                start={"motors": ["stage"]},
                descriptors={
                    "primary": {
                        "hints": {
                            "stage": {"fields": ["stage-user_readback"]},
                            "det": {"fields": ["det"]},
                        }
                    }
                },
            ),
            None,
            None,
            (None, None),
            ("stage-user_readback", ["det"]),
            id="motor_descriptor_hint_before_setpoint",
        ),
    ],
)
def test_resolve_fit_axes(
    session: BlueAPISession,
    scan: dict,
    meta: ScanMeta,
    x: str | None,
    y: str | None,
    preferred: tuple[str | None, str | None],
    expected: tuple[str, list[str]],
) -> None:
    session.scans["888"] = ScanRecord(data=scan, meta=meta)
    session.set_fit_axes(*preferred)
    assert session._resolve_fit_axes("888", x, y) == expected


@pytest.mark.parametrize(
    "scans, scan_id, x, y, exc, match",
    [
        pytest.param(
            {}, None, None, None, ValueError, "No scans available", id="no_scans"
        ),
        pytest.param(
            {"1": ScanRecord(data={"m": X_VALS, "d": PEAK})},
            "999",
            None,
            None,
            KeyError,
            "999",
            id="unknown_scan_id",
        ),
        pytest.param(
            {"1": ScanRecord()},
            "1",
            None,
            None,
            ValueError,
            "Scan has no data",
            id="empty_scan",
        ),
        pytest.param(
            {"1": ScanRecord(data={"m": X_VALS}, meta=_meta(["m"]))},
            "1",
            None,
            None,
            ValueError,
            "no channel to fit against m",
            id="no_y_channel",
        ),
        pytest.param(
            {"1": ScanRecord(data={"m": X_VALS, "d": PEAK}, meta=_meta(["m"], ["d"]))},
            "1",
            "missing",
            None,
            ValueError,
            "Channel 'missing' not found",
            id="missing_x",
        ),
        pytest.param(
            {"1": ScanRecord(data={"m": X_VALS, "d": PEAK}, meta=_meta(["m"], ["d"]))},
            "1",
            None,
            "missing",
            ValueError,
            "Channel 'missing' not found",
            id="missing_y",
        ),
    ],
)
def test_fit_scan_invalid_inputs_raise(
    session: BlueAPISession,
    scans: dict[str, ScanRecord],
    scan_id: str | None,
    x: str | None,
    y: str | None,
    exc: type[Exception],
    match: str,
) -> None:
    session.scans = scans
    with pytest.raises(exc, match=match):
        session.fit_scan(scan_id, x=x, y=y)


def test_fit_scan_populates_result_summary_and_last_fit(
    populated_session: BlueAPISession, mock_echo: MagicMock
) -> None:
    win = MagicMock()
    win.fig.number = 1
    populated_session._active_plot_windows = [win]

    with patch(
        "sm_bluesky.common.clients.blueapi_session.plt.fignum_exists",
        return_value=True,
    ):
        res = populated_session.fit_scan(guess=(90.0, 4.8, 1.0, 1.0))

    assert isinstance(res, FitResult)
    summary = populated_session.scans["scan_1"].analysis["det1"]
    assert (summary.x, summary.y) == ("motor1", "det1")
    assert summary.centre == pytest.approx(5.0, abs=0.2)
    assert summary.com == pytest.approx(5.0, abs=0.2)
    assert summary.zero_crossing == [pytest.approx(5.0, abs=0.2)]
    assert len(summary.gaussian) == len(X_VALS)
    assert populated_session.last_fit.centre == pytest.approx(5.0, abs=0.2)
    assert any(
        "Fit scan scan_1 [det1 vs motor1]:" in c.args[0]
        for c in mock_echo.call_args_list
    )
    win.update_plot.assert_called_once()


def test_fit_scan_failed_gaussian_gives_nan_and_omits_from_echo(
    session: BlueAPISession, mock_echo: MagicMock
) -> None:
    session.scans["flat"] = ScanRecord(
        data={"m": list(X_VALS), "det": [3.0] * 10}, meta=_meta(["m"], ["det"])
    )
    session.fit_scan("flat")

    summary = session.scans["flat"].analysis["det"]
    assert summary.gaussian == []
    assert math.isnan(summary.centre)
    echoed = mock_echo.call_args_list[-1].args[0]
    assert "nan" not in echoed
    assert "centre=" not in echoed


def test_fit_scan_point_number_and_empty_refit_cleanup(session: BlueAPISession) -> None:
    session.scans["one"] = ScanRecord(data={"det1": list(PEAK)})
    res = session.fit_scan("one")
    assert res.x == POINT_NUMBER
    assert "det1" in session.scans["one"].analysis
    session.scans["one"].data = {"det1": [5.0]}
    session.fit_scan("one")
    assert "det1" not in session.scans["one"].analysis


@pytest.mark.parametrize(
    "session_log_df, call_log_df, expected_log",
    [
        pytest.param(True, None, True, id="session_default_true"),
        pytest.param(True, False, False, id="call_override_false"),
        pytest.param(False, True, True, id="call_override_true"),
    ],
)
def test_fit_scan_log_df(
    session: BlueAPISession,
    session_log_df: bool,
    call_log_df: bool | None,
    expected_log: bool,
) -> None:
    session.scans["exp"] = ScanRecord(
        data={"m": list(X_VALS), "det": [math.exp(2.0 * x) for x in X_VALS]},
        meta=_meta(["m"], ["det"]),
    )
    session.set_fit_axes(log_df=session_log_df)
    res = session.fit_scan("exp", log_df=call_log_df)
    expected_d1 = pytest.approx([2.0] * len(X_VALS))
    assert (res.df.d1 == expected_d1) is expected_log
    assert session.scans["exp"].analysis["det"].log_df is expected_log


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
