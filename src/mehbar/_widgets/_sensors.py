from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import anyio

from mehbar.exceptions import BarConfigError
from mehbar.resource_manager import ResourceManager
from mehbar.widget import WidgetBase

PATH_SYS = Path("/sys")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def find_sensors(kind: str) -> dict[str, Path]:
    """Maps sensors of the `kind`, `temp` or `fan`, to the files with their
    values. Sensors are named as `psutil` reports them, `<chip>/<label>`, or
    `<chip>` if there is no label. Repeated names, e.g. of two NVMe drives,
    get a `#<n>` suffix, `nvme/Composite`, `nvme/Composite#2`, in the order
    of hwmon devices.

    Values are not read: that may take milliseconds and wake up a drive."""
    found = []

    # some old drivers have the files in the device directory
    for pattern in (f"hwmon*/{kind}*_input", f"hwmon*/device/{kind}*_input"):
        for path in PATH_SYS.glob(f"class/hwmon/{pattern}"):
            label = path.with_name(path.name.removesuffix("_input") + "_label")
            found.append((path, path.with_name("name"), label))

    if not found and kind == "temp":
        for path in PATH_SYS.glob("class/thermal/thermal_zone*/temp"):
            found.append((path, path.with_name("type"), None))

    # numbered like by psutil: temp1, temp10, temp2
    found.sort(key=lambda item: str(item[0]).removesuffix("_input"))

    sensors: dict[str, Path] = {}

    for path, name_path, label_path in found:
        if not (name := _read_text(name_path)):
            continue
        if label_path is not None and (label := _read_text(label_path)):
            name = f"{name}/{label}"

        unique = name
        num = 1

        while unique in sensors:
            num += 1
            unique = f"{name}#{num}"

        sensors[unique] = path

    return sensors


class SensorReadings(Mapping[str, int]):
    """Values of `sensors`, each is read when it is needed. Sensors that
    cannot be read are missing."""

    def __init__(self, sensors: dict[str, Path], read: Callable[[Path], int]):
        self._sensors = sensors
        self._read = read
        self._values: dict[str, int | None] = {}

    def __getitem__(self, name: str) -> int:
        if name not in self._values:
            try:
                self._values[name] = self._read(self._sensors[name])
            except (OSError, ValueError):
                self._values[name] = None

        if (value := self._values[name]) is None:
            raise KeyError(name)
        return value

    def __iter__(self) -> Iterator[str]:
        return (name for name in self._sensors if name in self)

    def __len__(self) -> int:
        return sum(1 for _ in self)


def check_fields(
    fields: Iterable[str], expected: Iterable[str], extra: Iterable[str] = ("ramp",)
) -> list[str]:
    """Raises `BarConfigError` for unknown fields, returns the expected ones."""
    expected = set(expected)
    allowed = expected | set(extra)

    if unknown := set(fields) - allowed:
        unk_s = ", ".join(sorted(repr(fld) for fld in unknown))
        exp_s = ", ".join(sorted(repr(fld) for fld in expected))
        raise BarConfigError(
            f"unknown fields: {unk_s}; expected one or more of: {exp_s}"
        )

    return [fld for fld in set(fields) if fld in expected]


def get_source_path(source: Any) -> Path | None:
    # TOML does not have a proper 'null' value
    if not isinstance(source, str) or source.lower() in ("", "none", "null"):
        return None

    path = Path(source)

    if not path.is_file():
        raise BarConfigError(f"source file does not exist: {path}")

    return path


def read_int(path: Path) -> int:
    with open(path, "r", encoding="ascii") as fhandle:
        return int(fhandle.readline())


class SensorWidget(WidgetBase):
    """Shows readings of hardware sensors, as `<chip>/<label>` fields, or of
    the `path` file. The `VALUE_FIELD` field is the reading of the file, or
    `auto_value()` of the sensors. The ramp follows the highest value shown,
    or of all sensors if the label has none. The widget is hidden while the
    sensors cannot be read."""

    UNIQUE = False
    POLLING = True

    # see `find_sensors()`
    KIND: str
    VALUE_FIELD: str
    # the option setting the value of the last ramp entry
    MAX_OPTION: str
    DEFAULT_MAX: int
    MAX_LIMIT: int

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        max_value = self.cfg.get(self.MAX_OPTION, self.DEFAULT_MAX)

        if not isinstance(max_value, (int, float)):
            raise BarConfigError(f"'{self.MAX_OPTION}' must be a number")

        self.max_value = max(min(max_value, self.MAX_LIMIT), 1)
        self.max_ramp_level = self.cfg.get("max_ramp_level", self.max_value)

        self.path = get_source_path(self.cfg.get("path"))

        label_fields = self.label_fields()

        if self.path is None:
            expected = [*find_sensors(self.KIND), self.VALUE_FIELD]
        else:
            expected = [self.VALUE_FIELD]

        self.fields = check_fields(label_fields, expected)

    def read_path(self, path: Path) -> int:
        """Reads the file of a sensor."""
        raise NotImplementedError()

    @classmethod
    def auto_value(cls, values: Mapping[str, int]) -> int | None:
        return max(values.values(), default=None)

    def _read(self) -> tuple[int, dict[str, int]] | None:
        """Returns the highest value and the values of label fields, `None`
        if there are none. Reads only the sensors needed for that."""
        if self.path is not None:
            value = self.read_path(self.path)
            return value, {self.VALUE_FIELD: value}

        # found anew each time, drivers may be reloaded
        values = SensorReadings(find_sensors(self.KIND), self.read_path)
        shown = {fld: values[fld] for fld in self.fields if fld in values}

        if self.VALUE_FIELD in self.fields:
            if (value := self.auto_value(values)) is not None:
                shown[self.VALUE_FIELD] = value

        highest = max((shown if self.fields else values).values(), default=None)
        return None if highest is None else (highest, shown)

    async def run(self):
        seen = False

        while await self.sleep_interval():
            try:
                # reading some sensors takes a while
                reading = await anyio.to_thread.run_sync(self._read)
            except (OSError, ValueError):
                # a wrong path disables the widget
                if not seen:
                    raise
                reading = None

            if reading is None:
                # e.g. the sensor driver is reloaded
                self.set_available_i(False)
                continue

            seen = True
            highest, values = reading
            self.set_available_i(True)
            self.set_new_content_i(min(max(highest, 0), self.max_value), **values)
