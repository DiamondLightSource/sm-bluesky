from dataclasses import asdict
from typing import Any

import pytest

from sm_bluesky.common.clients.scan_models import FitSummary, ScanMeta, ScanRecord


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
            {"hints": {"stage": {"fields": ["stage-user_readback"]}}},
            ["stage-user_readback"],
            id="motor_descriptor_hints_over_motor",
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
        pytest.param("dcm-diode", False, id="detector_with_motor_prefix"),
    ],
)
def test_scan_meta_is_scan_axis(field: str, expected: bool) -> None:
    meta = ScanMeta(
        start={"motors": ["dcm"], "detectors": ["det", "dcm-diode"]},
        descriptors={"primary": {"hints": {"dcm": {"fields": ["energy"]}}}},
    )
    assert meta.is_scan_axis(field) is expected


@pytest.mark.parametrize(
    "start, primary, expected",
    [
        pytest.param(
            {},
            {"hints": {"a": {"fields": ["a1", "a2"]}, "b": {"fields": ["b1"]}}},
            ["a1", "a2", "b1"],
            id="primary_hints",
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
            {"motors": ["m1"], "detectors": ["det1", "m1"]},
            {},
            ["det1"],
            id="start_detectors_fallback",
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


def test_scan_record_from_dict_round_trip() -> None:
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

    assert ScanRecord.from_dict(asdict(original)) == original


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
