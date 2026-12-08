import json
import math
from typing import Any

import pytest

from sm_bluesky.common.clients.scan_models import FitSummary, ScanMeta, ScanRecord


@pytest.mark.parametrize(
    "start, expected",
    [
        pytest.param(
            {"hints": {"dimensions": [[["m1"], "primary"]]}},
            [["m1"]],
            id="1d_scan",
        ),
        pytest.param(
            {"hints": {"dimensions": [[["m1", "m2"], "primary"]]}},
            [["m1", "m2"]],
            id="1d_multi_motor_scan",
        ),
        pytest.param(
            {"hints": {"dimensions": [[["m1"], "primary"], [["m2"], "primary"]]}},
            [["m1"], ["m2"]],
            id="2d_grid_scan",
        ),
        pytest.param(
            {"hints": {"dimensions": [[["t"], "baseline"], [["m1"], "primary"]]}},
            [["m1"]],
            id="baseline_ignored",
        ),
        pytest.param({}, [], id="empty"),
    ],
)
def test_scan_meta_primary_dimensions(
    start: dict[str, Any], expected: list[list[str]]
) -> None:
    assert ScanMeta(start=start).primary_dimensions == expected


@pytest.mark.parametrize(
    "doc, primary, expected",
    [
        pytest.param(
            {"hints": {"dimensions": [[["m1"], "primary"]]}, "motors": ["dev"]},
            {},
            ["m1"],
            id="dimensions_over_motors",
        ),
        pytest.param(
            {"hints": {"dimensions": [[["m1", "m2"], "primary"]]}},
            {},
            ["m1", "m2"],
            id="multi_motor_dimensions",
        ),
        pytest.param(
            {"hints": {"dimensions": [[["t"], "baseline"]]}, "motors": ["m1"]},
            {},
            ["m1"],
            id="baseline_dimensions_ignored",
        ),
        pytest.param(
            {"motors": ["stage"]},
            {
                "hints": {"stage": {"fields": ["stage-user_readback"]}},
                "object_keys": {
                    "stage": ["stage-user_setpoint", "stage-user_readback"]
                },
            },
            ["stage-user_readback"],
            id="motor_descriptor_hints_over_object_keys",
        ),
        pytest.param(
            {"motors": ["motor"]},
            {
                "hints": {},
                "object_keys": {"motor": ["motor_setpoint", "motor_readback"]},
            },
            ["motor_readback", "motor_setpoint"],
            id="motor_object_keys_prefers_non_setpoint",
        ),
        pytest.param({"motors": ["m1"]}, {}, ["m1"], id="motors_fallback"),
        pytest.param(
            {"motors": ["m1"]}, {"hints": None}, ["m1"], id="non_dict_hints_fallback"
        ),
        pytest.param({}, {}, [], id="empty"),
    ],
)
def test_scan_meta_scan_axes(doc: dict, primary: dict, expected: list[str]) -> None:
    descriptors = {"primary": primary} if primary else {}
    assert ScanMeta(start=doc, descriptors=descriptors).scan_axes == expected


@pytest.mark.parametrize(
    "field, expected",
    [
        pytest.param("dcm", True, id="exact_device"),
        pytest.param("dcm-energy", True, id="prefixed_field"),
        pytest.param("energy", True, id="descriptor_hinted_field"),
        pytest.param("det", False, id="detector"),
        pytest.param("dcm-diode", False, id="detector_device_with_motor_prefix"),
        pytest.param("dcm-diode-value", False, id="detector_key_with_motor_prefix"),
    ],
)
def test_scan_meta_is_scan_axis_without_object_keys(field: str, expected: bool) -> None:
    meta = ScanMeta(
        start={"motors": ["dcm"], "detectors": ["det", "dcm-diode"]},
        descriptors={"primary": {"hints": {"dcm": {"fields": ["energy"]}}}},
    )
    assert meta.is_scan_axis(field) is expected


@pytest.mark.parametrize(
    "field, expected",
    [
        pytest.param("stage-user_readback", True, id="motor_readback"),
        pytest.param("stage_setpoint", True, id="ophyd_underscore_setpoint"),
        pytest.param("stage-diode-value", False, id="detector_key_with_motor_prefix"),
        pytest.param("diode-value", False, id="other_detector_key"),
    ],
)
def test_scan_meta_is_scan_axis_with_object_keys(field: str, expected: bool) -> None:
    meta = ScanMeta(
        start={
            "hints": {"dimensions": [[["stage-user_readback"], "primary"]]},
            "motors": ["stage"],
            "detectors": ["stage-diode", "diode"],
        },
        descriptors={
            "primary": {
                "object_keys": {
                    "stage": ["stage-user_readback", "stage_setpoint"],
                    "stage-diode": ["stage-diode-value"],
                    "diode": ["diode-value"],
                }
            }
        },
    )
    assert meta.is_scan_axis(field) is expected


@pytest.mark.parametrize(
    "field, expected",
    [
        pytest.param("m1-sp", True, id="sibling_motor_key"),
        pytest.param("m1-diode-value", False, id="prefixed_detector_key"),
    ],
)
def test_scan_meta_is_scan_axis_infers_motor_device_from_dimensions(
    field: str, expected: bool
) -> None:
    meta = ScanMeta(
        start={"hints": {"dimensions": [[["m1-rbv"], "primary"]]}},
        descriptors={
            "primary": {
                "object_keys": {
                    "m1": ["m1-rbv", "m1-sp"],
                    "m1-diode": ["m1-diode-value"],
                }
            }
        },
    )
    assert meta.is_scan_axis(field) is expected


@pytest.mark.parametrize(
    "start, primary, expected",
    [
        pytest.param(
            {},
            {"hints": {"a": {"fields": ["Itot", "det"]}, "b": {"fields": ["b1"]}}},
            ["det", "Itot", "b1"],
            id="primary_hints_sorted_case_insensitively",
        ),
        pytest.param(
            {"motors": ["dcm"]},
            {"hints": {"group": {"fields": ["dcm-energy", "det"]}}},
            ["det"],
            id="motor_prefixed_field_excluded",
        ),
        pytest.param(
            {"motors": ["dcm"]},
            {"hints": {"dcm": {"fields": ["energy"]}, "det": {"fields": ["i0"]}}},
            ["i0"],
            id="motor_descriptor_hint_excluded",
        ),
        pytest.param(
            {"motors": ["m1"], "detectors": ["det1"]},
            {
                "hints": {},
                "object_keys": {"det1": ["det1-val", "det1-aux"], "m1": ["m1-rbv"]},
            },
            ["det1-val", "det1-aux"],
            id="object_keys_fallback",
        ),
        pytest.param(
            {"motors": ["m1"], "detectors": ["diode", "ring_current"]},
            {
                "hints": {"diode": {"fields": ["diode-val"]}},
                "object_keys": {
                    "diode": ["diode-val"],
                    "ring_current": ["ring_current-val"],
                    "m1": ["m1-rbv"],
                },
            },
            ["diode-val", "ring_current-val"],
            id="mixed_hinted_and_unhinted_detectors",
        ),
        pytest.param(
            {"motors": ["stage"], "detectors": ["stage-diode", "diode"]},
            {
                "hints": {
                    "stage-diode": {"fields": ["stage-diode-value"]},
                    "diode": {"fields": ["diode-value"]},
                },
                "object_keys": {
                    "stage": ["stage-rbv"],
                    "stage-diode": ["stage-diode-value"],
                    "diode": ["diode-value"],
                },
            },
            ["stage-diode-value", "diode-value"],
            id="detector_named_after_motor_kept",
        ),
        pytest.param(
            {"motors": ["m1"], "detectors": ["det1", "m1"]},
            {},
            ["det1"],
            id="start_detectors_fallback",
        ),
        pytest.param(
            {"detectors": ["det1", "det1"]},
            {"hints": {"det1": {"fields": ["val"]}}},
            ["val"],
            id="duplicate_fields_deduplicated",
        ),
        pytest.param({}, {"hints": {"a": {}}}, [], id="empty_device_hint"),
        pytest.param({}, {"hints": {"a": "junk"}}, [], id="invalid_hint_shape"),
        pytest.param({}, {}, [], id="empty"),
    ],
)
def test_scan_meta_detector_fields(
    start: dict, primary: dict, expected: list[str]
) -> None:
    descriptors = {"primary": primary} if primary else {}
    assert ScanMeta(start=start, descriptors=descriptors).detector_fields == expected


def test_scan_record_json_round_trip() -> None:
    summary = FitSummary(
        x="m1",
        y="det",
        gaussian=[1.0, 2.0],
        d1=[0.5, 0.5],
        d2=[0.0, 0.0],
        centre=1.5,
        fwhm=0.8,
        height=2.0,
        amplitude=3.0,
        sigma=0.34,
        com=1.5,
        zero_crossing=[1.5],
        max_slope_x=1.0,
        min_slope_x=2.0,
    )
    original = ScanRecord(
        data={"m1": [1.0, 2.0], "det": [1.0, 2.0]},
        analysis={"det": summary},
        meta=ScanMeta(
            start={"scan_id": "1", "motors": ["m1"]},
            descriptors={"primary": {"hints": {"d": {"fields": ["det"]}}}},
            stop={"exit_status": "success"},
        ),
    )

    payload = json.loads(json.dumps(original.to_dict(), allow_nan=False))
    assert ScanRecord.from_dict(payload) == original


def test_scan_record_json_round_trip_with_non_finite() -> None:
    nan = float("nan")
    summary = FitSummary(
        x="m1",
        y="det",
        gaussian=[],
        d1=[1.0, nan, float("inf")],
        d2=[0.0, nan, float("-inf")],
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
    original = ScanRecord(
        data={"m1": [1.0, 2.0, 3.0], "det": [1.0, 2.0, 3.0]},
        analysis={"det": summary},
    )

    raw_dict = original.to_dict()
    assert raw_dict["analysis"]["det"]["centre"] is None
    assert raw_dict["analysis"]["det"]["d1"] == [1.0, None, None]
    assert raw_dict["analysis"]["det"]["d2"] == [0.0, None, None]

    loaded = ScanRecord.from_dict(json.loads(json.dumps(raw_dict, allow_nan=False)))
    restored = loaded.analysis["det"]
    assert math.isnan(restored.centre)
    assert math.isnan(restored.com)
    assert math.isnan(restored.d1[1])
    assert math.isnan(restored.d1[2])
    assert math.isnan(restored.d2[1])
    assert math.isnan(restored.d2[2])
    assert restored.d1[0] == 1.0


@pytest.mark.parametrize(
    "raw, exc",
    [
        pytest.param({"analysis": {}, "meta": {}}, KeyError, id="missing_data"),
        pytest.param(
            {"data": {}, "analysis": {"det": {"x": "m"}}, "meta": {}},
            TypeError,
            id="incomplete_fit_summary",
        ),
        pytest.param(
            {"data": {}, "analysis": {}, "meta": {"unknown": 1}},
            TypeError,
            id="unknown_meta_key",
        ),
        pytest.param(
            {"data": {}, "analysis": "bad", "meta": {}},
            AttributeError,
            id="bad_analysis",
        ),
    ],
)
def test_scan_record_from_dict_invalid_raises(
    raw: dict[str, Any], exc: type[Exception]
) -> None:
    with pytest.raises(exc):
        ScanRecord.from_dict(raw)


@pytest.mark.parametrize(
    "values, index",
    [
        pytest.param([1.0, None], (1,), id="flat"),
        pytest.param([[1.0, None]], (0, 1), id="nested"),
    ],
)
def test_scan_record_from_dict_restores_nan_in_data(
    values: list[Any], index: tuple[int, ...]
) -> None:
    record = ScanRecord.from_dict({"data": {"d": values}, "analysis": {}, "meta": {}})
    value: Any = record.data["d"]
    for i in index:
        value = value[i]
    assert math.isnan(value)
