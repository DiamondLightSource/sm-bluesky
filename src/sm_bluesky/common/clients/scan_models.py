"""Data models shared by the BlueAPI session and the interactive plot window."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

POINT_NUMBER = "Point number"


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

    @property
    def motors(self) -> list[str]:
        """Data keys of the primary stream's scanned axes from ``start``."""
        dimensions = self.start.get("hints", {}).get("dimensions") or []
        motors = [
            f for fields, stream in dimensions if stream == "primary" for f in fields
        ]
        return motors or [str(m) for m in self.start.get("motors", [])]

    @property
    def detector_fields(self) -> list[str]:
        """Detector data keys from primary descriptor hints, or start detectors."""
        primary = self.descriptors.get("primary", {})
        motors = set(self.motors)
        hinted = [
            f
            for hint in primary.get("hints", {}).values()
            if isinstance(hint, dict)
            for f in hint.get("fields", [])
            if f not in motors
        ]
        if hinted:
            return hinted
        detectors = [str(d) for d in self.start.get("detectors", [])]
        object_keys = primary.get("object_keys", {})
        if isinstance(object_keys, dict):
            from_objects = [
                f for d in detectors for f in object_keys.get(d, []) if f not in motors
            ]
            if from_objects:
                return from_objects
        return [d for d in detectors if d not in motors]


@dataclass
class FitSummary:
    """Result of analysing one Y channel against one X channel of a scan.

    ``gaussian``, ``d1`` and ``d2`` are evaluated at the scan points of ``x``
    (or point number when ``x`` is ``POINT_NUMBER``). ``gaussian`` is empty when
    the fit did not succeed; ``d1`` and ``d2`` are empty when there were too few
    points to differentiate.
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


@dataclass
class ScanRecord:
    """Collected data, fit summaries, and Bluesky metadata for one scan."""

    data: dict[str, list[Any]] = field(default_factory=dict)
    analysis: dict[str, FitSummary] = field(default_factory=dict)
    meta: ScanMeta = field(default_factory=ScanMeta)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ScanRecord":
        """Make ScanRecord from a JSON dictionary."""
        return cls(
            data=raw["data"],
            analysis={
                name: FitSummary(**summary) for name, summary in raw["analysis"].items()
            },
            meta=ScanMeta(**raw["meta"]),
        )
