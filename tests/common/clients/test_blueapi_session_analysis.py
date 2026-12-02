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
    _get_fit_param,
)
from sm_bluesky.common.clients.scan_models import (
    POINT_NUMBER,
    FitSummary,
    ScanMeta,
    ScanRecord,
)

X_VALS = [float(i) for i in range(1, 11)]
PEAK = [2.0, 5.0, 15.0, 45.0, 100.0, 45.0, 15.0, 5.0, 2.0, 1.0]
SMALL_PEAK = [10.5, 11.0, 11.0, 12.5, 17.5, 32.5, 60.0, 32.5, 17.5, 12.5]


@pytest.fixture
def mock_client_class():
    with patch("sm_bluesky.common.clients.blueapi_session.BlueapiClient") as mock_cls:
        yield mock_cls


@pytest.fixture
def mock_secho():
    with patch("sm_bluesky.common.clients.blueapi_session.click.secho") as mock:
        yield mock


@pytest.fixture
def mock_echo():
    with patch("sm_bluesky.common.clients.blueapi_session.click.echo") as mock:
        yield mock


@pytest.fixture
def session(
    mock_client_class: MagicMock, mock_secho: MagicMock, mock_echo: MagicMock
) -> BlueAPISession:
    session = BlueAPISession(config=ApplicationConfig())
    mock_secho.reset_mock()
    mock_echo.reset_mock()
    return session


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


def _descriptor(hints: dict, name: str = "primary") -> DataEvent:
    return DataEvent(
        name="descriptor",
        doc={"name": name, "hints": hints, "uid": "desc"},
        task_id="task",
    )


def _event(point: int, data: dict[str, float]) -> DataEvent:
    return DataEvent(
        name="event",
        doc={"seq_num": point, "data": data, "time": point},
        task_id="task",
    )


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
) -> None:
    callback(_start(scan_id, start_hints))
    if descriptor_hints is not None:
        callback(_descriptor(descriptor_hints))
    n_pts = len(next(iter(columns.values())))
    for i in range(n_pts):
        callback(_event(i + 1, {k: v[i] for k, v in columns.items()}))
    callback(_stop())


START_HINTS = {"dimensions": [[["motor-pos"], "primary"]]}
DESCRIPTOR_HINTS = {
    "scalers": {"fields": ["det", "fluo"]},
    "motor": {"fields": ["motor-pos"]},
}


@pytest.mark.parametrize(
    "order",
    [
        ("det", "fluo", "mon", "motor-pos"),
        ("motor-pos", "det", "fluo", "mon"),
        ("fluo", "motor-pos", "mon", "det"),
    ],
)
def test_auto_analyse_uses_hints(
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
    assert list(session.scans["47"].analysis) == ["det", "fluo"]
    assert {s.x for s in session.scans["47"].analysis.values()} == {"motor-pos"}


@pytest.mark.parametrize("y_field, expected_centre", [("det", 5.0), ("fluo", 7.0)])
def test_auto_analyse_fits_multi_detector_field(
    session: BlueAPISession, callback, y_field: str, expected_centre: float
) -> None:
    _run_scan(
        callback,
        "47",
        {"det": PEAK, "fluo": SMALL_PEAK, "motor-pos": X_VALS},
        START_HINTS,
        DESCRIPTOR_HINTS,
    )
    summary = session.scans["47"].analysis[y_field]
    assert summary.y == y_field
    assert summary.centre == pytest.approx(expected_centre, abs=0.2)
    assert len(summary.gaussian) == len(X_VALS)


def test_auto_analyse_sets_last_fit_from_first_detector(
    session: BlueAPISession, callback
) -> None:
    _run_scan(
        callback,
        "47",
        {"det": PEAK, "fluo": SMALL_PEAK, "motor-pos": X_VALS},
        START_HINTS,
        DESCRIPTOR_HINTS,
    )
    assert (session.last_fit.x, session.last_fit.y) == ("motor-pos", "det")


def test_auto_analyse_do_not_store_analysis_keys_in_data(
    session: BlueAPISession, callback
) -> None:
    _run_scan(
        callback,
        "47",
        {"det": PEAK, "motor-pos": X_VALS},
        START_HINTS,
        DESCRIPTOR_HINTS,
    )
    assert list(session.scans["47"].data) == ["det", "motor-pos"]


def test_scan_meta_recorded(session: BlueAPISession, callback) -> None:
    _run_scan(callback, "47", {"det": PEAK}, START_HINTS, DESCRIPTOR_HINTS)
    meta = session.scans["47"].meta
    assert meta.start["uid"] == "uid-47"
    assert "primary" in meta.descriptors
    assert meta.stop == {"exit_status": "success", "time": 20, "uid": "uid"}


def test_scan_meta_start_document(session: BlueAPISession, callback) -> None:
    callback(
        _start(
            "47",
            START_HINTS,
            plan_name="loop_step_scan",
            sample="FeCo",
        )
    )
    assert session.scans["47"].meta.start["plan_name"] == "loop_step_scan"
    assert session.scans["47"].meta.start["sample"] == "FeCo"
    assert session.scans["47"].meta.start["uid"] == "uid-47"


def test_non_primary_descriptor_stored_without_detector_fields(
    session: BlueAPISession, callback
) -> None:
    callback(_start("47", START_HINTS))
    callback(_descriptor({"baseline_dev": {"fields": ["temp"]}}, name="baseline"))
    assert "baseline" in session.scans["47"].meta.descriptors
    assert session.scans["47"].meta.detector_fields == []


def test_descriptor_without_run_ignored(session: BlueAPISession, callback) -> None:
    callback(_descriptor(DESCRIPTOR_HINTS))
    assert session.scans == {}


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


@pytest.mark.parametrize("x, y", [("missing", None), (None, "missing")])
def test_resolve_fit_axes_unknown_channel_raises(
    populated_session: BlueAPISession, x: str | None, y: str | None
) -> None:
    with pytest.raises(ValueError, match="Channel 'missing' not found in scan scan_1"):
        populated_session._resolve_fit_axes("scan_1", x, y)


def test_fit_scan_defaults_to_latest_scan(
    populated_session: BlueAPISession, mock_echo: MagicMock
) -> None:
    initial_last_fit = populated_session.last_fit
    res = populated_session.fit_scan()

    assert isinstance(res, FitResult)
    assert (res.x, res.y) == ("motor1", "det1")
    assert res.gaussian.best_values["center"] == pytest.approx(5.0, abs=0.2)
    assert populated_session.last_fit is initial_last_fit
    mock_echo.assert_any_call(
        "Fit scan scan_1 [det1 vs motor1]: "
        f"centre={res.gaussian.best_values['center']:.4f}, "
        f"FWHM={res.gaussian.params['fwhm'].value:.4f}, "
        f"height={res.gaussian.params['height'].value:.4f}, "
        f"amplitude={res.gaussian.params['amplitude'].value:.4f}, "
        f"COM={res.com:.4f}, zero_crossing={res.df.zero_crossings}"
    )


def test_fit_scan_updates_last_fit(populated_session: BlueAPISession) -> None:
    populated_session.fit_scan()
    last = populated_session.last_fit
    assert last.x == "motor1"
    assert last.y == "det1"
    assert last.centre == pytest.approx(5.0, abs=0.2)
    assert last.com == pytest.approx(5.0, abs=0.2)
    assert last.zero_crossing == [pytest.approx(5.0, abs=0.2)]


def test_fit_scan_stores_summary(populated_session: BlueAPISession) -> None:
    populated_session.fit_scan("scan_1")
    summary = populated_session.scans["scan_1"].analysis["det1"]
    assert summary.x == "motor1"
    assert summary.y == "det1"
    assert summary.centre == pytest.approx(5.0, abs=0.2)
    assert summary.height == pytest.approx(100.0, abs=10.0)
    assert summary.com == pytest.approx(5.0, abs=0.2)
    assert summary.zero_crossing == [pytest.approx(5.0, abs=0.2)]
    assert summary.fwhm > 0
    assert summary.amplitude > 0
    assert summary.sigma > 0
    assert len(summary.d1) == len(X_VALS)
    assert len(summary.d2) == len(X_VALS)
    assert len(summary.gaussian) == len(X_VALS)


def test_fit_scan_failed_fit_gives_nan(session: BlueAPISession) -> None:
    session.scans["flat"] = ScanRecord(
        data={"m": list(X_VALS), "det": [3.0] * 10}, meta=_meta(["m"], ["det"])
    )
    session.fit_scan("flat")
    summary = session.scans["flat"].analysis["det"]
    assert summary.gaussian == []
    assert math.isnan(summary.centre)
    assert math.isnan(summary.fwhm)
    assert math.isnan(summary.height)
    assert math.isnan(summary.amplitude)
    assert math.isnan(summary.sigma)


def test_fit_scan_point_number_as_x(session: BlueAPISession) -> None:
    session.scans["one"] = ScanRecord(data={"det1": list(PEAK)})
    res = session.fit_scan("one")
    assert res.x == POINT_NUMBER
    assert res.gaussian.best_values["center"] == pytest.approx(5.0, abs=0.2)


def test_fit_scan_with_user_guess(populated_session: BlueAPISession) -> None:
    res = populated_session.fit_scan(scan_id="scan_1", guess=(90.0, 4.8, 1.0, 1.0))
    assert res.gaussian.best_values["center"] == pytest.approx(5.0, abs=0.2)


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
    if expected_log:
        assert res.df.d1 == expected_d1
    else:
        assert res.df.d1 != expected_d1


def test_fit_scan_no_scans_raises(session: BlueAPISession) -> None:
    with pytest.raises(ValueError, match="No scans available"):
        session.fit_scan()


def test_fit_scan_missing_scan_id_raises(populated_session: BlueAPISession) -> None:
    with pytest.raises(KeyError, match="non_existent_888"):
        populated_session.fit_scan(scan_id="non_existent_888")


def test_fit_scan_empty_scan_raises(session: BlueAPISession) -> None:
    session.scans["scan_empty"] = ScanRecord()
    with pytest.raises(ValueError, match="Scan has no data"):
        session.fit_scan(scan_id="scan_empty")


def test_auto_analyse_empty_scan_reports_failure(
    session: BlueAPISession, callback, mock_echo: MagicMock
) -> None:
    callback(_start("empty"))
    callback(_stop())
    mock_echo.assert_any_call("Auto-fit failed: Scan has no data")
    assert session.scans["empty"].analysis == {}


def test_auto_analyse_resets_last_fit_on_total_failure(
    session: BlueAPISession, callback
) -> None:
    initial_last_fit = session.last_fit
    _run_scan(
        callback,
        "good",
        {"det": PEAK, "motor-pos": X_VALS},
        START_HINTS,
        DESCRIPTOR_HINTS,
    )
    assert session.last_fit is initial_last_fit
    callback(_start("empty"))
    callback(_stop())
    assert session.last_fit == LastFit()


def test_auto_analyse_continues_after_channel_failure(
    session: BlueAPISession, callback, mock_echo: MagicMock
) -> None:
    real_fit = session._fit

    def failing_fit(scan_id: str, x_col: str, y_col: str, *args: Any):
        if y_col == "det":
            raise RuntimeError("boohoo")
        return real_fit(scan_id, x_col, y_col, *args)

    with patch.object(session, "_fit", side_effect=failing_fit):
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


def test_auto_analyse_disabled_skips_fit(session: BlueAPISession, callback) -> None:
    session.auto_analyse = False
    _run_scan(callback, "off", {"m": X_VALS, "det": PEAK})
    assert session.last_fit == LastFit()
    assert session.scans["off"].analysis == {}


def test_cache_restores(mock_client_class: MagicMock, tmp_path: Path) -> None:
    config = ApplicationConfig()
    original = BlueAPISession(config=config, instrument_session="cache-test")
    callback = mock_client_class.from_config.return_value.add_callback.call_args[0][0]
    _run_scan(
        callback,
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


def _write_cache(tmp_path: Path, lines: list[str]) -> None:
    cache_dir = tmp_path / ".sm-bluesky" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "mixed_scans.jsonl").write_text("\n".join(lines) + "\n")


GOOD_RECORD = json.dumps(
    {
        "scan_id": "1",
        "data": {"m": [1.0]},
        "analysis": {},
        "meta": {"start": {"motors": ["m"]}, "descriptors": {}, "stop": {}},
    }
)
BAD_RECORDS = [
    pytest.param("invalid json {", id="invalid_json"),
    pytest.param(
        json.dumps({"scan_id": "2", "data": {}, "analysis": {}, "meta": {"x": 1}}),
        id="invalid_schema",
    ),
]


def test_cache_bad_line_is_reported(
    mock_client_class: MagicMock, mock_echo: MagicMock, tmp_path: Path
) -> None:
    _write_cache(tmp_path, [GOOD_RECORD, "invalid json {"])
    BlueAPISession(config=ApplicationConfig(), instrument_session="mixed")
    mock_echo.assert_any_call("Warning: Skipped 1 unreadable scan cache line(s).")


def test_cache_unreadable_file_is_reported(
    mock_client_class: MagicMock, mock_echo: MagicMock, tmp_path: Path
) -> None:
    _write_cache(tmp_path, [GOOD_RECORD])
    with patch("builtins.open", side_effect=OSError("denied")):
        BlueAPISession(config=ApplicationConfig(), instrument_session="mixed")
    mock_echo.assert_any_call("Warning: Could not read scan cache: denied")


def test_cache_undecodable_file_does_not_crash(
    mock_client_class: MagicMock, mock_echo: MagicMock, tmp_path: Path
) -> None:
    cache_dir = tmp_path / ".sm-bluesky" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "binary_scans.jsonl").write_bytes(b"\xff\xfe\x00invalid")

    session = BlueAPISession(config=ApplicationConfig(), instrument_session="binary")

    assert session.scans == {}
    assert any(
        "Warning: Could not read scan cache:" in str(call.args[0])
        for call in mock_echo.call_args_list
    )


def test_empty_refit_removes_previous_summary(
    populated_session: BlueAPISession,
) -> None:
    populated_session.fit_scan("scan_1")
    nan = math.nan
    empty = FitSummary(
        x="motor1",
        y="det1",
        gaussian=[],
        d1=[],
        d2=[],
        centre=nan,
        fwhm=nan,
        height=nan,
        amplitude=nan,
        sigma=nan,
        com=nan,
        zero_crossing=[],
        max_slope_x=nan,
        min_slope_x=nan,
    )
    with patch(
        "sm_bluesky.common.clients.blueapi_session._to_fit_summary", return_value=empty
    ):
        populated_session.fit_scan("scan_1")
    assert "det1" not in populated_session.scans["scan_1"].analysis


def test_resolve_fit_axes_no_y_channel_raises(session: BlueAPISession) -> None:
    session.scans["2"] = ScanRecord(data={"m": list(X_VALS)}, meta=_meta(["m"]))
    with pytest.raises(ValueError, match="Scan 2 has no channel to fit against m"):
        session._resolve_fit_axes("2", None, None)


@pytest.mark.parametrize(
    "success, params, expected",
    [
        (True, None, None),
        (True, {}, None),
        (True, {"fwhm": MagicMock(value=None)}, None),
        (False, {"fwhm": MagicMock(value=2.5)}, None),
        (True, {"fwhm": MagicMock(value=2.5)}, 2.5),
    ],
)
def test_get_fit_param_returns_value_or_nan(
    success: bool, params: dict | None, expected: float | None
) -> None:
    result = MagicMock(success=success, params=params)
    value = _get_fit_param(result, "fwhm")
    assert math.isnan(value) if expected is None else value == expected


def test_fit_scan_failed_gaussian_echo_omits_nan(
    session: BlueAPISession, mock_echo: MagicMock
) -> None:
    session.scans["flat"] = ScanRecord(
        data={"m": list(X_VALS), "det": [3.0] * 10}, meta=_meta(["m"], ["det"])
    )
    session.fit_scan("flat")
    echoed = mock_echo.call_args_list[-1].args[0]
    assert "centre=" not in echoed
    assert "FWHM=" not in echoed
    assert "height=" not in echoed
    assert "amplitude=" not in echoed
    assert "nan" not in echoed


def test_fit_scan_refreshes_open_plot_windows(
    populated_session: BlueAPISession,
) -> None:
    win = MagicMock()
    win.fig.number = 1
    populated_session._active_plot_windows = [win]

    with patch(
        "sm_bluesky.common.clients.blueapi_session.plt.fignum_exists",
        return_value=True,
    ):
        populated_session.fit_scan("scan_1")

    win.update_plot.assert_called_once()
    win.fig.canvas.flush_events.assert_called_once()
