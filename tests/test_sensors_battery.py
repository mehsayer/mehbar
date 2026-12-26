import anyio
import pytest

from mehbar._widgets import _sensors
from mehbar._widgets._sensors import find_sensors
from mehbar._widgets.battery import read_batteries
from mehbar.exceptions import BarConfigError


@pytest.fixture
def chips(tmp_path, monkeypatch):
    """Returns a function adding a hwmon device, `sensors` are its labels and
    values."""
    monkeypatch.setattr(_sensors, "PATH_SYS", tmp_path)

    def _add(num, name, kind="temp", **sensors):
        path = tmp_path / "class" / "hwmon" / f"hwmon{num}"
        path.mkdir(parents=True)
        (path / "name").write_text(f"{name}\n")
        for idx, (label, value) in enumerate(sensors.items(), start=1):
            if label != "none":
                (path / f"{kind}{idx}_label").write_text(f"{label}\n")
            (path / f"{kind}{idx}_input").write_text(f"{value}\n")
            (path / f"{kind}{idx}_max").write_text("90000\n")
        return path

    return _add


def _values(kind="temp"):
    return dict(_sensors.SensorReadings(find_sensors(kind), _sensors.read_int))


def test_sensors_of_same_named_chips_are_kept(chips):
    # e.g. two NVMe drives
    chips(2, "nvme", Composite=2)
    chips(1, "nvme", Composite=1)
    chips(3, "k10temp", Tctl=3)
    chips(0, "acpitz", none=4)
    chips(4, "nct6775", "fan", none=1200, CPU=900)

    assert _values() == {
        "nvme/Composite": 1,
        "nvme/Composite#2": 2,
        "k10temp/Tctl": 3,
        "acpitz": 4,
    }
    assert _values("fan") == {"nct6775": 1200, "nct6775/CPU": 900}


def test_sensors_are_numbered_like_by_psutil(chips):
    path = chips(0, "chip")
    for num in (1, 2, 10):
        (path / f"temp{num}_input").write_text(f"{num}\n")

    assert _values() == {"chip": 1, "chip#2": 10, "chip#3": 2}


def test_thermal_zones_are_used_without_hwmon_sensors(chips, tmp_path):
    zone = tmp_path / "class" / "thermal" / "thermal_zone0"
    zone.mkdir(parents=True)
    (zone / "type").write_text("cpu-thermal\n")
    (zone / "temp").write_text("41000\n")

    assert _values() == {"cpu-thermal": 41000}
    assert _values("fan") == {}

    chips(0, "k10temp", Tctl=3)
    assert _values() == {"k10temp/Tctl": 3}


def test_unreadable_sensors_are_missing(chips):
    path = chips(0, "iwlwifi", none=1, other=2)
    # like a wireless adapter that is off
    (path / "temp1_input").write_text("")
    assert _values() == {"iwlwifi/other": 2}


@pytest.fixture
def make_temperature(make_res_mgr, monkeypatch):
    """Returns a function making a widget, and a list of the files it reads."""
    from mehbar._widgets.temperature import WidgetTemperature

    reads = []
    read_path = WidgetTemperature.read_path

    def _read_path(self, path):
        reads.append(path.parent.name)
        return read_path(self, path)

    monkeypatch.setattr(WidgetTemperature, "read_path", _read_path)

    def _make(label):
        res_mgr = make_res_mgr(
            f'[end.t]\ntype = "temperature"\nlabel = "{label}"\ntooltip = ""'
        )
        return WidgetTemperature("t", res_mgr), reads

    return _make


@pytest.mark.display
@pytest.mark.parametrize(
    ("label", "expected", "files"),
    [
        ("{k10temp/Tctl}", (40, {"k10temp/Tctl": 40}), ["hwmon1"]),
        # the CPU sensor is known
        ("{temp}", (40, {"temp": 40}), ["hwmon1"]),
        ("{temp} {acpitz}", (40, {"temp": 40, "acpitz": 27}), ["hwmon0", "hwmon1"]),
        # the ramp follows the highest value of all
        ("{ramp}", (60, {}), ["hwmon0", "hwmon1", "hwmon2"]),
    ],
)
def test_only_needed_sensors_are_read(chips, make_temperature, label, expected, files):
    chips(0, "acpitz", none=27000)
    chips(1, "k10temp", Tctl=40000)
    # sleeps, unless it is read
    chips(2, "nvme", Composite=60000)

    widget, reads = make_temperature(label)
    # not even at the start
    assert not reads
    assert widget._read() == expected
    assert sorted(reads) == files


@pytest.mark.display
def test_temperature_is_hidden_while_the_sensor_is_missing(
    chips, make_temperature, tmp_path, caplog
):
    caplog.set_level("INFO")
    chips(0, "acpitz", none=27000)
    path = chips(1, "k10temp", Tctl=40000)
    widget, _ = make_temperature("{k10temp/Tctl}")
    states = []

    # the driver is reloaded, the device gets another number
    changes = [
        lambda: path.rename(tmp_path / "gone"),
        lambda: chips(5, "k10temp", Tctl=45000),
    ]

    async def _sleep_interval():
        if states:
            states[-1] = widget._available
            if not changes:
                return False
            changes.pop(0)()
        states.append(None)
        return True

    widget.sleep_interval = _sleep_interval
    anyio.run(widget.run)

    assert states == [True, False, True]
    assert "widget 't' is not available" in caplog.text
    assert "widget 't' is available" in caplog.text


@pytest.mark.display
def test_temperature_is_hidden_without_sensors(chips, make_temperature):
    widget, _ = make_temperature("{temp}")
    anyio.run(widget.run)
    assert not widget._available


def test_cpu_temperature_is_preferred():
    from mehbar._widgets.temperature import WidgetTemperature

    auto_value = WidgetTemperature.auto_value
    values = {"nvme/Composite": 45, "k10temp/Tctl": 38, "acpitz": 27}

    assert auto_value(values) == 38
    # the hottest sensor, if the CPU sensor is not known
    assert auto_value({"nvme/Composite": 45, "foo/bar": 50}) == 50
    assert auto_value({}) is None


def _supply(root, name, **attrs):
    path = root / name
    path.mkdir()
    for attr, value in attrs.items():
        (path / attr).write_text(f"{value}\n")


def test_no_batteries(tmp_path):
    _supply(tmp_path, "AC", type="Mains", online=1)
    assert read_batteries(tmp_path) is None


def test_two_batteries_are_combined(tmp_path):
    _supply(tmp_path, "AC", type="Mains", online=0)
    common = {"type": "Battery", "status": "Discharging", "energy_full": 50_000_000}
    _supply(tmp_path, "BAT0", **common, energy_now=10_000_000, power_now=5_000_000)
    _supply(tmp_path, "BAT1", **common, energy_now=40_000_000, power_now=5_000_000)

    info = read_batteries(tmp_path)

    assert info.percent == 50
    assert info.status == "discharging"
    assert not info.plugged
    # 50 Wh left at 10 W
    assert info.secsleft == 5 * 3600


def test_peripheral_batteries_are_ignored(tmp_path):
    _supply(tmp_path, "BAT0", type="Battery", status="Full", capacity=100)
    _supply(tmp_path, "hidpp_battery_0", type="Battery", scope="Device", capacity=5)

    assert read_batteries(tmp_path).percent == 100


@pytest.mark.parametrize(("online", "plugged"), [(0, False), (1, True), (2, True)])
def test_usb_pd_adapters_are_plugged(tmp_path, online, plugged):
    # 2 is 'online programmable', e.g. a USB PD charger
    _supply(tmp_path, "ucsi-source-psy-USBC000:001", type="USB", online=online)
    _supply(tmp_path, "BAT0", type="Battery", status="Not charging", capacity=80)

    assert read_batteries(tmp_path).plugged is plugged


# Reading


def test_old_drivers(tmp_path, monkeypatch):
    # their files are in the directory of the device
    device = tmp_path / "class/hwmon/hwmon0/device"
    device.mkdir(parents=True)
    (device / "name").write_text("old")
    (device / "temp1_input").write_text("41000")
    # without a name
    unnamed = tmp_path / "class/hwmon/hwmon1"
    unnamed.mkdir()
    (unnamed / "temp1_input").write_text("99000")
    monkeypatch.setattr(_sensors, "PATH_SYS", tmp_path)

    assert list(find_sensors("temp")) == ["old"]


def test_readings_are_read_once():
    reads = []

    def _read(path):
        reads.append(path)
        if path == "bad":
            raise OSError("cannot read")
        return 5

    readings = _sensors.SensorReadings({"a": "good", "b": "bad"}, _read)
    assert readings["a"] == readings["a"] == 5
    assert "b" not in readings and "b" not in readings
    assert dict(readings) == {"a": 5} and len(readings) == 1
    assert reads == ["good", "bad"]


@pytest.mark.parametrize("source", [None, 5, "", "none", "NULL"])
def test_no_source_path(source):
    assert _sensors.get_source_path(source) is None


def test_source_path(tmp_path):
    (tmp_path / "temp").touch()
    assert _sensors.get_source_path(str(tmp_path / "temp")) == tmp_path / "temp"
    with pytest.raises(BarConfigError, match="source file does not exist"):
        _sensors.get_source_path(str(tmp_path))


@pytest.mark.display
def test_temperature_of_a_file(new_widget, poll, tmp_path):
    path = tmp_path / "temp"
    path.write_text("41600\n")
    options = f'interval = 3\nlabel = "{{temp}}"\npath = "{path}"\n'
    contents = ["41600", "strange", "-5000", "999000"]

    def _write(idx):
        path.write_text(contents[idx])

    widget = new_widget("temperature", options)
    levels = []
    apply = widget.set_new_content_i
    widget.set_new_content_i = lambda lvl, **f: (levels.append(lvl), apply(lvl, **f))
    states = poll(widget, 4, _write)
    assert [available for available, _ in states] == [True, False, True, True]
    assert [states[idx][1]["temp"] for idx in (0, 2, 3)] == [42, -5, 999]
    # within the ramp
    assert levels == [42, 0, 100]

    # a wrong file
    path.write_text("strange")
    with pytest.raises(ValueError):
        poll(new_widget("temperature", options))

    # sensors are not fields of a file
    with pytest.raises(BarConfigError, match="unknown fields: 'k10temp/Tctl'"):
        new_widget("temperature", options + 'tooltip = "{k10temp/Tctl}"')


@pytest.mark.display
def test_invalid_maximum(new_widget):
    with pytest.raises(BarConfigError, match="'max_temp' must be a number"):
        new_widget("temperature", 'interval = 3\nlabel = "x"\nmax_temp = "hot"')
