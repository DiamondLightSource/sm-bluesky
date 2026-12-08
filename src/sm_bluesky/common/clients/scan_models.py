"""Data models shared by the BlueAPI session and the interactive plot window."""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

POINT_NUMBER = "Point number"

_FLOAT_FIELDS = frozenset(
    {
        "centre",
        "fwhm",
        "height",
        "amplitude",
        "sigma",
        "com",
        "max_slope_x",
        "min_slope_x",
    }
)
_FLOAT_LIST_FIELDS = frozenset({"gaussian", "d1", "d2", "zero_crossing"})


def _non_finite_to_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, list):
        return [_non_finite_to_none(v) for v in value]
    if isinstance(value, dict):
        return {k: _non_finite_to_none(v) for k, v in value.items()}
    return value


def _none_to_nan(value: Any) -> Any:
    return float("nan") if value is None else value


def _restore_nan(value: Any) -> Any:
    """Undo ``_non_finite_to_none`` for data values, including nested lists."""
    if isinstance(value, list):
        return [_restore_nan(v) for v in value]
    return _none_to_nan(value)


@dataclass
class ScanMeta:
    """Bluesky metadata documents collected for a single run.

    Attributes
    ----------
    start : dict[str, Any]
        Full copy of the run's ``start`` document.
    descriptors : dict[str, dict[str, Any]]
        Descriptor documents keyed by stream name (e.g. ``"primary"``,
        ``"baseline"``).
    stop : dict[str, Any]
        Full copy of the run's ``stop`` document (empty until the run stops).
    """

    start: dict[str, Any] = field(default_factory=dict)
    descriptors: dict[str, dict[str, Any]] = field(default_factory=dict)
    stop: dict[str, Any] = field(default_factory=dict)

    def _primary_mapping(self, key: str) -> dict[str, Any]:
        value = self.descriptors.get("primary", {}).get(key, {})
        return value if isinstance(value, dict) else {}

    @property
    def primary_dimensions(self) -> list[list[str]]:
        """Primary-stream dimension groups from ``start['hints']['dimensions']``."""
        dimensions = self.start.get("hints", {}).get("dimensions") or []
        return [list(fields) for fields, stream in dimensions if stream == "primary"]

    @property
    def scan_axes(self) -> list[str]:
        """Primary-stream axis keys from ``start`` and descriptor metadata."""
        axes = [f for fields in self.primary_dimensions for f in fields]
        if axes:
            return axes
        start_motors = [str(m) for m in self.start.get("motors", [])]
        primary_hints = self._primary_mapping("hints")
        object_keys = self._primary_mapping("object_keys")
        resolved: list[str] = []
        for motor in start_motors:
            hint = primary_hints.get(motor)
            hint_fields = hint.get("fields", []) if isinstance(hint, dict) else []
            obj_fields = object_keys.get(motor, [])
            if hint_fields:
                resolved.extend(hint_fields)
            elif isinstance(obj_fields, list) and obj_fields:
                resolved.extend(
                    sorted(obj_fields, key=lambda k: k.endswith("setpoint"))
                )
            else:
                resolved.append(motor)
        return resolved

    def _field_owner(self, name: str) -> tuple[str, list[str]] | None:
        for device, keys in self._primary_mapping("object_keys").items():
            if isinstance(keys, list) and name in keys:
                return device, keys
        return None

    def is_scan_axis(self, name: str) -> bool:
        """Return whether ``name`` is a scan motor or one of its data fields."""
        axes = set(self.scan_axes)
        motors = {str(m) for m in self.start.get("motors", [])}
        if name in axes or name in motors:
            return True

        owner = self._field_owner(name)
        if owner is not None:
            device, device_keys = owner
            return device in motors or any(k in axes for k in device_keys)

        detectors = {str(d) for d in self.start.get("detectors", [])}
        if name in detectors or any(name.startswith(f"{d}-") for d in detectors):
            return False
        return any(name.startswith(f"{a}-") for a in axes | motors)

    @property
    def detector_fields(self) -> list[str]:
        """Detector data keys resolved per detector from
        hints, object_keys, or names."""
        primary_hints = self._primary_mapping("hints")
        object_keys = self._primary_mapping("object_keys")
        detectors = [str(d) for d in self.start.get("detectors", [])]

        candidates: list[str] = []
        if detectors:
            for det in detectors:
                hint = primary_hints.get(det)
                hint_fields = hint.get("fields", []) if isinstance(hint, dict) else []
                obj_fields = object_keys.get(det, [])
                if hint_fields:
                    candidates.extend(sorted(hint_fields, key=str.casefold))
                elif isinstance(obj_fields, list) and obj_fields:
                    candidates.extend(obj_fields)
                else:
                    candidates.append(det)
        else:
            for hint in primary_hints.values():
                if isinstance(hint, dict):
                    candidates.extend(sorted(hint.get("fields", []), key=str.casefold))

        seen: set[str] = set()
        fields: list[str] = []
        for field_name in candidates:
            if field_name not in seen and not self.is_scan_axis(field_name):
                seen.add(field_name)
                fields.append(field_name)
        return fields


@dataclass
class FitSummary:
    """Result of analysing one Y channel against one X channel of a scan.

    ``gaussian``, ``d1`` and ``d2`` are evaluated at the scan points of ``x``
    (or point number when ``x`` is ``POINT_NUMBER``). ``gaussian`` is empty when
    failed; ``d1`` and ``d2`` are empty when differentiation produced no finite values.
    """

    x: str
    y: str
    gaussian: list[float]
    d1: list[float]
    d2: list[float]
    centre: float
    fwhm: float
    height: float
    amplitude: float
    sigma: float
    com: float
    zero_crossing: list[float]
    max_slope_x: float
    min_slope_x: float
    log_df: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "FitSummary":
        """Make FitSummary from a JSON dictionary, restoring ``None`` as ``NaN``."""
        converted: dict[str, Any] = {}
        for key, value in raw.items():
            if key in _FLOAT_FIELDS:
                converted[key] = _none_to_nan(value)
            elif key in _FLOAT_LIST_FIELDS and isinstance(value, list):
                converted[key] = [_none_to_nan(v) for v in value]
            else:
                converted[key] = value
        return cls(**converted)


@dataclass
class ScanRecord:
    """Collected data, fit summaries, and Bluesky metadata for one scan.

    ``analysis`` is keyed by Y channel name; refitting a Y channel against a
    different X channel overwrites its stored :class:`FitSummary` (whose ``x``
    attribute records the X channel used).
    """

    data: dict[str, list[Any]] = field(default_factory=dict)
    analysis: dict[str, FitSummary] = field(default_factory=dict)
    meta: ScanMeta = field(default_factory=ScanMeta)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-safe dictionary (non-finite floats become ``None``)."""
        return _non_finite_to_none(asdict(self))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ScanRecord":
        """Make ScanRecord from a JSON dictionary.

        ``None`` values in ``data`` (written by ``to_dict`` for NaN or infinite
        readings) are restored as ``NaN``.
        """
        return cls(
            data={name: _restore_nan(values) for name, values in raw["data"].items()},
            analysis={
                name: FitSummary.from_dict(summary)
                for name, summary in raw["analysis"].items()
            },
            meta=ScanMeta(**raw["meta"]),
        )
