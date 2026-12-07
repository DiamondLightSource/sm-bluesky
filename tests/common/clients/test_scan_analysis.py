import math
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sm_bluesky.common.clients.scan_analysis import (
    FitResult,
    LastFit,
    ScanFitter,
)
from sm_bluesky.common.clients.scan_models import (
    POINT_NUMBER,
    ScanMeta,
    ScanRecord,
)

X_VALS = [float(i) for i in range(1, 11)]
PEAK = [2.0, 5.0, 15.0, 45.0, 100.0, 45.0, 15.0, 5.0, 2.0, 1.0]
SMALL_PEAK = [10.5, 11.0, 11.0, 12.5, 17.5, 32.5, 60.0, 32.5, 17.5, 12.5]


def _meta(
    motors: list[str] | None = None, detectors: list[str] | None = None
) -> ScanMeta:
    start = {"motors": motors} if motors else {}
    descriptors = (
        {"primary": {"hints": {"det": {"fields": detectors}}}} if detectors else {}
    )
    return ScanMeta(start=start, descriptors=descriptors)


@pytest.fixture
def mock_echo():
    with patch("sm_bluesky.common.clients.scan_analysis.click.echo") as echo:
        yield echo


@pytest.fixture
def fitter(mock_echo: MagicMock) -> ScanFitter:
    scans = {
        "scan_1": ScanRecord(
            data={"motor1": list(X_VALS), "det1": list(PEAK)},
            meta=_meta(["motor1"], ["det1"]),
        )
    }
    return ScanFitter(scans)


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
def test_resolve_axes(
    scan: dict[str, list[float]],
    meta: ScanMeta,
    x: str | None,
    y: str | None,
    preferred: tuple[str | None, str | None],
    expected: tuple[str, list[str]],
) -> None:
    sf = ScanFitter({"888": ScanRecord(data=scan, meta=meta)})
    sf.set_axes(*preferred)
    assert sf.resolve_axes("888", x, y) == expected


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
    scans: dict[str, ScanRecord],
    scan_id: str | None,
    x: str | None,
    y: str | None,
    exc: type[Exception],
    match: str,
) -> None:
    sf = ScanFitter(scans)
    with pytest.raises(exc, match=match):
        sf.fit_scan(scan_id, x=x, y=y)


def test_fit_scan_populates_result_summary_and_last_fit(
    fitter: ScanFitter, mock_echo: MagicMock
) -> None:
    initial_last_fit = fitter.last_fit
    res = fitter.fit_scan(guess=(90.0, 4.8, 1.0, 1.0))

    assert isinstance(res, FitResult)
    summary = fitter.scans["scan_1"].analysis["det1"]
    assert (summary.x, summary.y) == ("motor1", "det1")
    assert summary.centre == pytest.approx(5.0, abs=0.2)
    assert summary.com == pytest.approx(5.0, abs=0.2)
    assert summary.zero_crossing == [pytest.approx(5.0, abs=0.2)]
    assert len(summary.gaussian) == len(X_VALS)
    assert fitter.last_fit is initial_last_fit
    assert fitter.last_fit.centre == pytest.approx(5.0, abs=0.2)
    assert any(
        "Fit scan scan_1 [det1 vs motor1]:" in c.args[0]
        for c in mock_echo.call_args_list
    )


def test_fit_scan_failed_gaussian_gives_nan_and_omits_from_echo(
    mock_echo: MagicMock,
) -> None:
    sf = ScanFitter(
        {
            "flat": ScanRecord(
                data={"m": list(X_VALS), "det": [3.0] * 10},
                meta=_meta(["m"], ["det"]),
            )
        }
    )
    sf.fit_scan("flat")

    summary = sf.scans["flat"].analysis["det"]
    assert summary.gaussian == []
    assert math.isnan(summary.centre)
    echoed = mock_echo.call_args_list[-1].args[0]
    assert "nan" not in echoed
    assert "centre=" not in echoed


def test_fit_scan_point_number_and_empty_refit_cleanup(mock_echo: MagicMock) -> None:
    sf = ScanFitter({"one": ScanRecord(data={"det1": list(PEAK)})})
    res = sf.fit_scan("one")
    assert res.x == POINT_NUMBER
    assert "det1" in sf.scans["one"].analysis

    sf.scans["one"].data = {"det1": [5.0]}
    sf.fit_scan("one")
    assert "det1" not in sf.scans["one"].analysis


@pytest.mark.parametrize(
    "session_log_df, call_log_df, expected_log",
    [
        pytest.param(True, None, True, id="default_true"),
        pytest.param(True, False, False, id="call_override_false"),
        pytest.param(False, True, True, id="call_override_true"),
    ],
)
def test_fit_scan_log_df(
    mock_echo: MagicMock,
    session_log_df: bool,
    call_log_df: bool | None,
    expected_log: bool,
) -> None:
    sf = ScanFitter(
        {
            "exp": ScanRecord(
                data={"m": list(X_VALS), "det": [math.exp(2.0 * x) for x in X_VALS]},
                meta=_meta(["m"], ["det"]),
            )
        }
    )
    sf.set_axes(log_df=session_log_df)
    res = sf.fit_scan("exp", log_df=call_log_df)
    expected_d1 = pytest.approx([2.0] * len(X_VALS))
    assert (res.df.d1 == expected_d1) is expected_log
    assert sf.scans["exp"].analysis["det"].log_df is expected_log


@pytest.mark.parametrize(
    "order",
    [
        ("det", "fluo", "mon", "motor-pos"),
        ("motor-pos", "det", "fluo", "mon"),
        ("fluo", "motor-pos", "mon", "det"),
    ],
)
def test_auto_analyse_fits_all_hinted_detectors(
    mock_echo: MagicMock, order: tuple[str, ...]
) -> None:
    source = {
        "motor-pos": X_VALS,
        "det": PEAK,
        "fluo": SMALL_PEAK,
        "mon": [5.0] * 10,
    }
    meta = ScanMeta(
        start={"hints": {"dimensions": [[["motor-pos"], "primary"]]}},
        descriptors={
            "primary": {
                "hints": {
                    "scalers": {"fields": ["det", "fluo"]},
                    "motor": {"fields": ["motor-pos"]},
                }
            }
        },
    )
    sf = ScanFitter({"47": ScanRecord(data={k: source[k] for k in order}, meta=meta)})
    sf.auto_analyse("47")

    record = sf.scans["47"]
    assert list(record.analysis) == ["det", "fluo"]
    assert record.analysis["det"].centre == pytest.approx(5.0, abs=0.2)
    assert record.analysis["fluo"].centre == pytest.approx(7.0, abs=0.2)
    assert (sf.last_fit.x, sf.last_fit.y) == ("motor-pos", "det")


def test_auto_analyse_handles_partial_and_empty_failures(
    mock_echo: MagicMock,
) -> None:
    sf = ScanFitter(
        {
            "47": ScanRecord(
                data={"det": PEAK, "fluo": SMALL_PEAK, "motor-pos": X_VALS},
                meta=_meta(["motor-pos"], ["det", "fluo"]),
            ),
            "empty": ScanRecord(),
        }
    )
    initial_last_fit = sf.last_fit
    real_fit = sf.fit_channel

    def failing_det(scan_id: str, x_col: str, y_col: str, *args: Any):
        if y_col == "det":
            raise RuntimeError("boohoo")
        return real_fit(scan_id, x_col, y_col, *args)

    with patch.object(sf, "fit_channel", side_effect=failing_det):
        sf.auto_analyse("47")
    mock_echo.assert_any_call("Auto-fit failed for det: boohoo")
    assert list(sf.scans["47"].analysis) == ["fluo"]
    assert sf.last_fit.y == "fluo"

    sf.auto_analyse("empty")
    mock_echo.assert_any_call("Auto-fit failed: Scan has no data")
    assert sf.last_fit is initial_last_fit
    assert sf.last_fit == LastFit()
