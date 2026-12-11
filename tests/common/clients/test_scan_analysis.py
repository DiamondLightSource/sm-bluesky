import math
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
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
            {
                "hint_x": X_VALS,
                "pref_x": X_VALS,
                "arg_x": X_VALS,
                "hint_y": PEAK,
                "pref_y": SMALL_PEAK,
                "arg_y": PEAK,
            },
            _meta(["hint_x"], ["hint_y"]),
            "arg_x",
            "arg_y",
            ("pref_x", "pref_y"),
            ("arg_x", ["arg_y"]),
            id="args_over_preferences_and_hints",
        ),
        pytest.param(
            {
                "hint_x": X_VALS,
                "pref_x": X_VALS,
                "hint_y": PEAK,
                "pref_y": SMALL_PEAK,
            },
            _meta(["hint_x"], ["hint_y"]),
            None,
            None,
            ("pref_x", "pref_y"),
            ("pref_x", ["pref_y"]),
            id="preferences_over_hints",
        ),
        pytest.param(
            {"hint_x": X_VALS, "hint_y": PEAK},
            _meta(["hint_x"], ["hint_y"]),
            None,
            None,
            ("absent_x", "absent_y"),
            ("hint_x", ["hint_y"]),
            id="absent_preferences_fall_back_to_hints",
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
        pytest.param(
            {
                "stage2-diode-value": PEAK,
                "diode-value": SMALL_PEAK,
                "stage2-rbv": X_VALS,
            },
            ScanMeta(
                start={"motors": ["stage2"], "detectors": ["stage2-diode", "diode"]},
                descriptors={
                    "primary": {
                        "object_keys": {
                            "stage2": ["stage2-rbv"],
                            "stage2-diode": ["stage2-diode-value"],
                            "diode": ["diode-value"],
                        }
                    }
                },
            ),
            None,
            None,
            (None, None),
            ("stage2-rbv", ["stage2-diode-value", "diode-value"]),
            id="unhinted_motor_with_prefixed_detector",
        ),
        pytest.param(
            {"stage-rbv": X_VALS, "det": PEAK},
            ScanMeta(
                start={"hints": {"dimensions": [[["stage"], "primary"]]}},
                descriptors={
                    "primary": {
                        "hints": {"det": {"fields": ["det"]}},
                        "object_keys": {"stage": ["stage-rbv"], "det": ["det"]},
                    }
                },
            ),
            None,
            None,
            (None, None),
            ("stage-rbv", ["det"]),
            id="dimensions_device_name_resolved_via_object_keys",
        ),
        pytest.param(
            {"stage-diode-value": PEAK, "stage-rbv": X_VALS},
            ScanMeta(
                start={"motors": ["stage"], "detectors": ["stage-diode"]},
            ),
            None,
            None,
            (None, None),
            ("stage-rbv", ["stage-diode-value"]),
            id="prefix_fallback_skips_detector_with_motor_prefix",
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


def test_fit_scan_selects_latest_and_accepts_int_id(mock_echo: MagicMock) -> None:
    sf = ScanFitter(
        {
            "1": ScanRecord(
                data={"m": list(X_VALS), "det": list(PEAK)},
                meta=_meta(["m"], ["det"]),
            ),
            "2": ScanRecord(
                data={"m": list(X_VALS), "det": list(SMALL_PEAK)},
                meta=_meta(["m"], ["det"]),
            ),
        }
    )

    sf.fit_scan()
    assert sf.last_fit.centre == pytest.approx(7.0, abs=0.2)

    sf.fit_scan(1)
    assert sf.last_fit.centre == pytest.approx(5.0, abs=0.2)


@pytest.mark.parametrize(
    "det_data, fluo_data, expected_y",
    [
        pytest.param([3.0] * 10, PEAK, "fluo", id="skips_failed_gaussian"),
        pytest.param(
            [3.0] * 10, [4.0] * 10, "det", id="falls_back_to_first_if_all_fail"
        ),
    ],
)
def test_fit_scan_prefers_successful_gaussian_when_y_omitted(
    mock_echo: MagicMock,
    det_data: list[float],
    fluo_data: list[float],
    expected_y: str,
) -> None:
    sf = ScanFitter(
        {
            "1": ScanRecord(
                data={"m": list(X_VALS), "det": det_data, "fluo": fluo_data},
                meta=_meta(["m"], ["det", "fluo"]),
            )
        }
    )

    res = sf.fit_scan("1")

    assert res.y == expected_y
    assert sf.last_fit.y == expected_y


FALLBACK_PAST_RAISING_CHANNEL = [
    pytest.param({"a": [3.0] * 10, "b": ["OPEN"] * 10}, "a", id="no_channel_fits"),
    pytest.param(
        {"a": [3.0] * 10, "b": ["OPEN"] * 10, "c": PEAK},
        "c",
        id="later_channel_fits",
    ),
    pytest.param({"b": ["OPEN"] * 10, "c": PEAK}, "c", id="first_channel_raises"),
]


def _fit_past_raising_channel(channels: dict[str, list[Any]]) -> ScanFitter:
    data: dict[str, list[Any]] = {"m": list(X_VALS), **channels}
    sf = ScanFitter({"1": ScanRecord(data=data, meta=_meta(["m"], list(channels)))})
    sf.fit_scan("1")
    return sf


@pytest.mark.parametrize("channels, expected_y", FALLBACK_PAST_RAISING_CHANNEL)
def test_fit_scan_fallback_skips_channel_that_raises(
    mock_echo: MagicMock, channels: dict[str, list[Any]], expected_y: str
) -> None:
    assert _fit_past_raising_channel(channels).last_fit.y == expected_y


@pytest.mark.parametrize("channels, expected_y", FALLBACK_PAST_RAISING_CHANNEL)
def test_fit_scan_fallback_reports_skipped_channel(
    mock_echo: MagicMock, channels: dict[str, list[Any]], expected_y: str
) -> None:
    _fit_past_raising_channel(channels)
    assert any(c.args[0].startswith("Skipping b:") for c in mock_echo.call_args_list)


def test_fit_scan_point_number_and_empty_refit_cleanup(mock_echo: MagicMock) -> None:
    sf = ScanFitter({"one": ScanRecord(data={"det1": list(PEAK)})})
    res = sf.fit_scan("one")
    assert res.x == POINT_NUMBER
    assert "det1" in sf.scans["one"].analysis
    previous_centre = sf.last_fit.centre

    sf.scans["one"].data = {"det1": [5.0]}
    sf.fit_scan("one")
    assert "det1" not in sf.scans["one"].analysis
    assert sf.last_fit.centre == previous_centre


def test_fit_scan_string_data_raises_without_updating_last_fit(
    mock_echo: MagicMock,
) -> None:
    sf = ScanFitter(
        {
            "bad": ScanRecord(
                data={"m": list(X_VALS), "s": ["a"] * len(X_VALS)},
                meta=_meta(["m"], ["s"]),
            )
        }
    )

    with pytest.raises(ValueError):
        sf.fit_scan("bad", y="s")

    assert "s" not in sf.scans["bad"].analysis
    assert sf.last_fit == LastFit()


@pytest.mark.parametrize(
    "failing_fn, expected_msg, check_failed, check_kept",
    [
        pytest.param(
            "fit_gaussian",
            "Gaussian fit failed for det1: boo",
            lambda s: s.gaussian == [] and math.isnan(s.centre),
            lambda s: not math.isnan(s.com) and bool(s.d1),
            id="gaussian_raises",
        ),
        pytest.param(
            "calculate_com",
            "COM calculation failed for det1: boo",
            lambda s: math.isnan(s.com),
            lambda s: bool(s.gaussian) and bool(s.d1),
            id="com_raises",
        ),
        pytest.param(
            "calculate_derivatives",
            "Derivative calculation failed for det1: boo",
            lambda s: s.d1 == [] and math.isnan(s.max_slope_x),
            lambda s: bool(s.gaussian) and not math.isnan(s.com),
            id="derivatives_raises",
        ),
    ],
)
def test_fit_channel_isolates_step_failures(
    fitter: ScanFitter,
    mock_echo: MagicMock,
    failing_fn: str,
    expected_msg: str,
    check_failed: Any,
    check_kept: Any,
) -> None:
    with patch(
        f"sm_bluesky.common.clients.scan_analysis.{failing_fn}",
        side_effect=ValueError("boo"),
    ):
        _, summary = fitter.fit_channel("scan_1", "motor1", "det1")

    assert check_failed(summary)
    assert check_kept(summary)
    assert fitter.scans["scan_1"].analysis["det1"] is summary
    mock_echo.assert_any_call(expected_msg)


def test_fit_channel_nan_in_y_echoes_and_keeps_derivatives(
    mock_echo: MagicMock,
) -> None:
    y_with_nan = [float("nan"), *PEAK[1:]]
    sf = ScanFitter(
        {
            "nan_y": ScanRecord(
                data={"m": list(X_VALS), "det": y_with_nan},
                meta=_meta(["m"], ["det"]),
            )
        }
    )

    _, summary = sf.fit_channel("nan_y", "m", "det")

    assert summary.gaussian == []
    assert len(summary.d1) == len(X_VALS)
    assert any(
        "Gaussian fit failed for det:" in c.args[0] for c in mock_echo.call_args_list
    )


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
    y_vals = [math.exp(2.0 * x) for x in X_VALS]
    sf = ScanFitter(
        {
            "exp": ScanRecord(
                data={"m": list(X_VALS), "det": y_vals},
                meta=_meta(["m"], ["det"]),
            )
        }
    )
    sf.set_axes(log_df=session_log_df)
    res = sf.fit_scan("exp", log_df=call_log_df)
    expected_d1 = [2.0] * len(X_VALS) if expected_log else np.gradient(y_vals, X_VALS)
    assert res.df.d1 == pytest.approx(expected_d1)
    assert sf.scans["exp"].analysis["det"].log_df is expected_log


@pytest.mark.parametrize(
    "order",
    [
        ("det", "fluo", "mon", "motor-pos"),
        ("motor-pos", "det", "fluo", "mon"),
        ("fluo", "motor-pos", "mon", "det"),
    ],
    ids=["det_first", "motor_first", "fluo_first"],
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
                    "scalers": {"fields": ["fluo", "det"]},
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


@pytest.mark.parametrize(
    "det_data, fluo_data, expected_y",
    [
        pytest.param([3.0] * 10, PEAK, "fluo", id="skips_failed_gaussian"),
        pytest.param(
            [3.0] * 10, [4.0] * 10, "det", id="falls_back_to_first_if_all_fail"
        ),
    ],
)
def test_auto_analyse_last_fit_prefers_successful_gaussian(
    mock_echo: MagicMock,
    det_data: list[float],
    fluo_data: list[float],
    expected_y: str,
) -> None:
    sf = ScanFitter(
        {
            "1": ScanRecord(
                data={"m": list(X_VALS), "det": det_data, "fluo": fluo_data},
                meta=_meta(["m"], ["det", "fluo"]),
            )
        }
    )

    sf.auto_analyse("1")

    assert sf.last_fit.y == expected_y


@pytest.mark.parametrize(
    "dimensions, expected_x, expected_y",
    [
        pytest.param(
            [[["m1"], "primary"], [["m2"], "primary"]],
            None,
            None,
            id="2d_grid_skipped",
        ),
        pytest.param(
            [[["m1", "m2"], "primary"]],
            "m1",
            "det",
            id="1d_multi_motor_fitted",
        ),
    ],
)
def test_auto_analyse_dimension_handling(
    mock_echo: MagicMock,
    dimensions: list[Any],
    expected_x: str | None,
    expected_y: str | None,
) -> None:
    meta = ScanMeta(
        start={
            "hints": {"dimensions": dimensions},
            "motors": ["m1", "m2"],
            "detectors": ["det"],
        }
    )
    sf = ScanFitter(
        {
            "scan": ScanRecord(
                data={"m1": list(X_VALS), "m2": list(X_VALS), "det": list(PEAK)},
                meta=meta,
            )
        }
    )

    sf.auto_analyse("scan")

    assert (sf.last_fit.x, sf.last_fit.y) == (expected_x, expected_y)
    assert bool(sf.scans["scan"].analysis) is (expected_y is not None)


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
