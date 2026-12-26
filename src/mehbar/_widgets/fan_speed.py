from pathlib import Path

from ._sensors import SensorWidget, read_int


class WidgetFanSpeed(SensorWidget):
    """Shows fan speeds in RPM. Without `path`, the `rpm` field is the speed
    of the fastest fan."""

    TYPE = "fan_speed"

    KIND = "fan"
    VALUE_FIELD = "rpm"
    MAX_OPTION = "max_speed"
    DEFAULT_MAX = 5000
    MAX_LIMIT = 8000

    def read_path(self, path: Path) -> int:
        return read_int(path)
