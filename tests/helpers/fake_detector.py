from unittest.mock import Mock

from ophyd_async.core import StandardReadable, set_mock_value, soft_signal_rw
from ophyd_async.core import StandardReadableFormat as Format
from ophyd_async.epics.motor import Motor


class FakeDetector(StandardReadable):
    """Readable with a single settable `value` signal, for feeding known data
    into plans under test."""

    def __init__(self, name: str = "") -> None:
        with self.add_children_as_readables(Format.HINTED_SIGNAL):
            self.value = soft_signal_rw(float)
        super().__init__(name=name)


def move_and_update_detector(motor: Motor, det: FakeDetector, det_values: Mock):
    """Mock put callback that instantly moves the motor readback to the
    setpoint and updates the detector with the next value."""

    def _callback(value: float, *_, **__) -> None:
        set_mock_value(motor.user_readback, value)
        set_mock_value(det.value, det_values.get())

    return _callback
