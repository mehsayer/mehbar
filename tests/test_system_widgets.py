"""Widgets showing the state of the system."""

import logging
import socket
import threading
from types import SimpleNamespace

import psutil
import pytest
from gi.repository import Gio, GLib, Gtk

from mehbar._widgets import WIDGET_TYPES, get_widget_class
from mehbar.exceptions import BarConfigError
from mehbar.tools import FormattableTimeDelta

pytestmark = pytest.mark.display

POLLING = 'interval = 3\nlabel = "x"\n'


# Types


def test_only_one_cpu_usage_widget():
    """`psutil` measures the CPU usage since the previous call, by anyone."""
    unique = set()
    for wtype in WIDGET_TYPES:
        try:
            if get_widget_class(wtype).UNIQUE:
                unique.add(wtype)
        except BarConfigError:  # an optional dependency is missing
            pass
    assert unique == {"cpu_usage"}


def test_unknown_type():
    with pytest.raises(BarConfigError, match="'clock' is not one of: application, "):
        get_widget_class("clock")


def test_missing_dependency(monkeypatch):
    from mehbar import _widgets

    monkeypatch.setitem(WIDGET_TYPES, "missing", ("no_such_module", "Widget"))
    with pytest.raises(BarConfigError, match="'missing' is not available"):
        _widgets.get_widget_class("missing")


def test_wrong_type_of_a_class(monkeypatch):
    monkeypatch.setitem(WIDGET_TYPES, "other", ("static", "WidgetStatic"))
    with pytest.raises(RuntimeError, match="not of type 'other'"):
        get_widget_class("other")


# CPU and memory


def test_cpu_usage(new_widget, poll, monkeypatch):
    values = iter([0.0, 12.4, 250.0])
    monkeypatch.setattr(psutil, "cpu_percent", lambda: next(values))
    widget = new_widget("cpu_usage", POLLING)
    widget.FIRST_SAMPLE = 0

    # the first value is meaningless
    assert poll(widget, 2) == [(True, {"percent": 12}), (True, {"percent": 100})]


def test_memory_usage(new_widget, poll, monkeypatch):
    gib = 1024**3
    memory = SimpleNamespace(
        percent=40.6, used=5 * gib, total=16 * gib, available=9.5 * gib
    )
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)

    ((_, fields),) = poll(new_widget("memory_usage", POLLING))
    assert fields == {
        "percent": 41,
        "used_mib": 5120,
        "used_gib": 5.0,
        "total_mib": 16384,
        "total_gib": 16.0,
        "avail_mib": 9728,
        "avail_gib": 9.5,
    }


@pytest.mark.parametrize(
    ("current", "maximum", "percent"),
    [(2000, 4000, 50), (4500, 4000, 100), (800, 0, 100), (0, 0, 0)],
)
def test_cpu_frequency(new_widget, poll, monkeypatch, current, maximum, percent):
    frequency = SimpleNamespace(current=current, min=400, max=maximum)
    monkeypatch.setattr(psutil, "cpu_freq", lambda: frequency)

    ((_, fields),) = poll(new_widget("cpu_fq", POLLING))
    assert fields == {
        "percent": percent,
        "fq": current / 1000,
        "fq_min": 0.4,
        "fq_max": maximum / 1000,
    }


@pytest.mark.parametrize("failure", [None, OSError("cannot read")])
def test_cpu_frequency_that_is_missing_for_a_while(
    new_widget, poll, monkeypatch, failure
):
    frequency = SimpleNamespace(current=2000, min=400, max=4000)
    replies = []

    def _cpu_freq():
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(psutil, "cpu_freq", _cpu_freq)

    replies[:] = [frequency, failure, frequency]
    states = poll(new_widget("cpu_fq", POLLING), 3)
    assert [available for available, _ in states] == [True, False, True]

    # not supported at all
    replies[:] = [failure]
    with pytest.raises(OSError):
        poll(new_widget("cpu_fq", POLLING))


# Disk


def test_disk_usage(new_widget, poll, monkeypatch):
    from mehbar._widgets import disk

    gib = 1024**3
    usage = SimpleNamespace(percent=25.4, used=25 * gib, total=100 * gib, free=75 * gib)
    failures = [None, OSError("unmounted"), None]
    paths = []

    def _disk_usage(path):
        paths.append(path)
        if (failure := failures.pop(0)) is not None:
            raise failure
        return usage

    monkeypatch.setattr(disk, "disk_usage", _disk_usage)

    states = poll(new_widget("disk_usage", POLLING + 'path = "/home"'), 3)
    assert paths == ["/home"] * 3
    assert [available for available, _ in states] == [True, False, True]
    assert states[0][1] == {
        "path": "/home",
        "percent": 25,
        "used_gib": 25.0,
        "total_gib": 100.0,
        "avail_gib": 75.0,
    }

    # a wrong path
    failures[:] = [FileNotFoundError("/nonexistent")]
    with pytest.raises(FileNotFoundError):
        poll(new_widget("disk_usage", POLLING))


# Network rate


def test_network_rate(new_widget, poll, monkeypatch):
    import anyio

    clock = [100.0]
    monkeypatch.setattr(anyio, "current_time", lambda: clock[0])

    def _counters(sent, received):
        return SimpleNamespace(bytes_sent=sent, bytes_recv=received)

    counters = [
        _counters(1000, 0),
        _counters(1000 + 4096, 6 << 20),
        # the interface was recreated
        _counters(0, 0),
        # and is gone
        None,
    ]
    monkeypatch.setattr(
        psutil, "net_io_counters", lambda pernic: {"eth0": counters.pop(0)}
    )

    def _tick(_idx):
        clock[0] += 2

    widget = new_widget("network_rate", POLLING + 'iface = "eth0"')
    rates = [
        (f["rate_tx"], f["unit_tx"], f["rate_rx"], f["unit_rx"])
        for _, f in poll(widget, 4, _tick)
    ]
    idle = (0, "B/s", 0, "B/s")
    assert rates == [idle, (2, "KiB/s", 3, "MiB/s"), idle, idle]


def test_network_rate_of_all_interfaces(new_widget, monkeypatch):
    monkeypatch.setattr(psutil, "net_io_counters", lambda: "total")
    for option in ("", 'iface = "all"'):
        assert new_widget("network_rate", POLLING + option)._read() == "total"


@pytest.mark.parametrize(
    "conv_map", ["5", "{a = 0}", '{a = "1"}', "{a = inf}", "{a = nan}"]
)
def test_invalid_units(new_widget, conv_map):
    with pytest.raises(BarConfigError, match="'conv_map' must map unit names"):
        new_widget("network_rate", f"{POLLING}conv_map = {conv_map}")


# Battery


def test_battery(new_widget, poll, monkeypatch):
    from mehbar._widgets import battery

    info = battery.BatteryInfo(50, False, "discharging", 30 * 3600)
    states = [info, None, battery.BatteryInfo(100, True, "full", 0)]
    monkeypatch.setattr(battery, "read_batteries", lambda: states.pop(0))

    widget = new_widget("battery", 'interval = 3\nlabel = "{percent}"')
    first, missing, full = poll(widget, 3)

    assert first == (
        True,
        {
            "percent": 50,
            "timeleft": FormattableTimeDelta(30 * 3600),
            "status": "discharging",
            "plugged": False,
        },
    )
    assert not missing[0]
    assert full[0] and full[1]["timeleft"] is None

    # more than a day
    widget._fields = first[1]
    label = widget.build_tooltip().get_first_child()
    assert label.get_label() == "Battery: 50%, discharging 30:00"


@pytest.mark.parametrize(
    ("options", "level", "index"),
    [
        ("", 0, None),
        ('ramp = ["0", "0+", "1", "1+"]', -1, None),
        ('ramp = ["0", "0+", "1", "1+"]', 49, 0),
        ('ramp = ["0", "0+", "1", "1+"]', 50, 2),
        ('ramp = ["0", "0+", "1", "1+"]', 1049, 1),
        ('ramp = ["0", "0+", "1", "1+"]', 1100, 3),
        # full at 80 %, e.g. charging is limited
        ('ramp = ["0", "0+", "1", "1+"]\nmax_ramp_level = 80', 40, 2),
        ('ramp = ["0"]', 1100, 0),
    ],
)
def test_battery_ramp(new_widget, options, level, index):
    assert new_widget("battery", POLLING + options).ramp_index(level) == index


def _supply(root, name, **attrs):
    (root / name).mkdir(parents=True)
    for attr, value in attrs.items():
        (root / name / attr).write_text(f"{value}\n")


@pytest.mark.parametrize(
    ("batteries", "status", "secsleft"),
    [
        # reported by the driver, one after another when discharging
        (
            [
                {"status": "Discharging", "capacity": 50, "time_to_empty_now": 600},
                {"status": "Discharging", "capacity": 70, "time_to_empty_avg": 300},
            ],
            "discharging",
            900,
        ),
        (
            [
                {"status": "Charging", "capacity": 50, "time_to_full_now": 600},
                {"status": "Charging", "capacity": 70, "time_to_full_avg": 300},
            ],
            "charging",
            600,
        ),
        # from the rate
        (
            [
                {
                    "status": "Charging",
                    "energy_now": 30_000_000,
                    "energy_full": 50_000_000,
                    "power_now": 10_000_000,
                }
            ],
            "charging",
            7200,
        ),
        ([{"status": "Discharging", "capacity": 60}], "discharging", None),
        ([{"status": "Charging", "capacity": 60}], "charging", None),
        ([{"status": "Not charging", "capacity": 60}], "not charging", None),
        ([{"status": "Strange", "capacity": 60}], "unknown", None),
        ([{"capacity": "strange"}], "unknown", None),
    ],
)
def test_battery_times(tmp_path, batteries, status, secsleft):
    from mehbar._widgets.battery import read_batteries

    for idx, attrs in enumerate(batteries):
        _supply(tmp_path, f"BAT{idx}", type="Battery", **attrs)

    info = read_batteries(tmp_path)
    assert (info.status, info.secsleft) == (status, secsleft)
    # without an adapter that says so
    assert info.plugged == (status in ("charging", "not charging"))
    assert info.percent == (0 if batteries[0].get("capacity") == "strange" else 60)


# Fans


def test_fan_speed(new_widget, poll, monkeypatch, tmp_path):
    from mehbar._widgets import _sensors

    hwmon = tmp_path / "class/hwmon/hwmon0"
    hwmon.mkdir(parents=True)
    for name, value in {
        "name": "nct6798",
        "fan1_input": 900,
        "fan2_input": 1500,
        "fan2_label": "CPU",
    }.items():
        (hwmon / name).write_text(f"{value}\n")
    monkeypatch.setattr(_sensors, "PATH_SYS", tmp_path)

    widget = new_widget("fan_speed", 'interval = 3\nlabel = "{rpm} {nct6798}"')
    assert poll(widget) == [(True, {"rpm": 1500, "nct6798": 900})]

    path = hwmon / "fan1_input"
    widget = new_widget(
        "fan_speed", f'interval = 3\nlabel = "{{rpm}}"\npath = "{path}"'
    )
    assert poll(widget) == [(True, {"rpm": 900})]


# Session


def test_session(new_widget, poll, monkeypatch):
    monkeypatch.setattr(socket, "getfqdn", lambda: "host.example.org")
    ((_, fields),) = poll(new_widget("session", POLLING))

    assert fields["fqdn"] == "host.example.org"
    assert fields["hostname"] == socket.gethostname()
    assert int(fields["uptime"]) > 0
    assert fields["username"]


def test_session_without_a_user_name(new_widget, monkeypatch):
    import getpass

    def _fail():
        raise OSError("no such user")

    monkeypatch.setattr(getpass, "getuser", _fail)
    widget = new_widget("session", POLLING)
    assert widget.username == str(widget.uid)


# Clock


def test_datetime_ramp_is_for_hours(new_widget):
    ramp = "ramp = ['night', 'morning', 'day', 'evening']"
    widget = new_widget("datetime", POLLING + ramp)
    assert [widget.ramp_index(hour) for hour in (0, 5, 6, 12, 23)] == [0, 0, 1, 2, 3]


def test_datetime_tooltip_option(new_widget):
    widget = new_widget("datetime", POLLING + 'tooltip = "today"')
    assert isinstance(widget.build_tooltip(), Gtk.Box)


# Static text


def test_static(new_widget):
    assert new_widget("static", 'label = "|"').label.get_label() == "|"


# Applications


class _App:
    def __init__(self, name="Editor", app_id="editor.desktop", icon=None):
        self.name, self.app_id, self.icon = name, app_id, icon
        self.launched = []
        self.error = None

    def get_name(self):
        return self.name

    def get_display_name(self):
        return self.name

    def get_id(self):
        return self.app_id

    def get_icon(self):
        return self.icon

    def launch(self, files, _context):
        if self.error is not None:
            raise self.error
        self.launched.append(files)


@pytest.fixture
def apps(monkeypatch):
    from mehbar._widgets.application import WidgetApplication

    apps = [_App("Browser", "browser.desktop"), _App()]

    def _new(app_id):
        for app in apps:
            if app.app_id == app_id:
                return app
        raise TypeError("constructor returned NULL")

    monkeypatch.setattr(Gio, "DesktopAppInfo", SimpleNamespace(new=_new), raising=False)
    monkeypatch.setattr(Gio.AppInfo, "get_all", lambda: apps)
    monkeypatch.setattr(WidgetApplication, "_app_list", None)
    return apps


@pytest.mark.parametrize(
    "option", ['app_id = "editor"', 'app_id = "editor.desktop"', 'app_name = "Editor"']
)
def test_application(new_widget, apps, option):
    apps[1].icon = Gio.ThemedIcon.new("editor-icon")
    widget = new_widget("application", f'{option}\nlabel = "{{name}} {{id}}"')

    assert widget.app is apps[1]
    assert widget.label.get_label() == "Editor editor.desktop"
    assert widget._shown_icon == "icontheme://editor-icon"

    widget._launch()
    assert apps[1].launched == [None]


@pytest.mark.parametrize(
    ("icon", "label", "shown"),
    [
        (Gio.FileIcon.new(Gio.File.new_for_path("/i.png")), "", "file:///i.png"),
        (None, "", "icontheme://application-x-executable"),
        (Gio.ThemedIcon.new("editor-icon"), "[icon=cpu;]", "cpu"),
    ],
)
def test_application_icons(new_widget, apps, icon, label, shown):
    apps[1].icon = icon
    widget = new_widget("application", f'app_name = "Editor"\nlabel = "{label}"')
    assert widget._shown_icon == shown


def test_application_opens_files(new_widget, apps):
    widget = new_widget("application", 'app_name = "Editor"\nfiles = ["/a", "/b"]')
    widget._launch()
    ((files),) = apps[1].launched
    assert [file.get_path() for file in files] == ["/a", "/b"]


def test_application_that_does_not_start(new_widget, apps, caplog):
    apps[1].error = GLib.Error("no such program")
    new_widget("application", 'app_name = "Editor"')._launch()
    assert "cannot launch 'editor.desktop': no such program" in caplog.text


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("", "name or ID must be specified"),
        ('app_name = "None"', "application 'None' not found"),
        ('app_id = "none"', "application 'none' not found"),
        ('app_name = "Editor"\nfiles = "/a"', "'files' must be a list"),
    ],
)
def test_invalid_applications(new_widget, apps, options, message):
    with pytest.raises(BarConfigError, match=message):
        new_widget("application", options)


# Idle inhibitor


class _Application:
    """A stand-in for `Gtk.Application`, of a window."""

    def __init__(self, works=True):
        self.cookies = []
        self.works = works

    def get_application(self):
        return self

    def inhibit(self, _window, flags, _reason):
        assert flags == Gtk.ApplicationInhibitFlags.IDLE
        if not self.works:
            return 0
        self.cookies.append(7)
        return 7

    def uninhibit(self, cookie):
        self.cookies.remove(cookie)


@pytest.fixture
def inhibitor(new_widget, monkeypatch):
    from mehbar._widgets import idle_inhibitor

    def _new(options="", works=True):
        widget = new_widget("idle_inhibitor", f'label = "{{status}}"\n{options}')
        app = _Application(works)
        monkeypatch.setattr(idle_inhibitor.Gtk, "Window", _Application, raising=False)
        widget.get_root = lambda: app
        return widget, app

    return _new


def test_idle_inhibitor(inhibitor):
    widget, app = inhibitor()
    assert widget.label.get_label() == "off"

    widget.toggle()
    assert widget.active and app.cookies == [7]
    assert widget.label.get_label() == "on"

    widget.toggle()
    assert not widget.active and not app.cookies

    # e.g. the widget is disabled
    widget.toggle()
    widget.teardown()
    assert not app.cookies


def test_idle_inhibitor_that_does_not_work(inhibitor, caplog):
    widget, app = inhibitor(works=False)
    widget.toggle()
    assert not widget.active and widget.label.get_label() == "off"
    assert "idle cannot be inhibited" in caplog.text


def test_idle_inhibitor_that_starts_active(inhibitor, monkeypatch):
    from mehbar._widgets.idle_inhibitor import WidgetIdleInhibitor

    handlers = {}

    def _connect(self, signal, handler):
        if signal != "map":
            return Gtk.Box.connect(self, signal, handler)
        handlers[7] = handler
        return 7

    monkeypatch.setattr(WidgetIdleInhibitor, "connect", _connect)
    monkeypatch.setattr(
        WidgetIdleInhibitor, "disconnect", lambda _, id_: handlers.pop(id_)
    )

    # once the window is there, and only then
    widget, app = inhibitor("active = true")
    assert not widget.active
    handlers[7]()
    assert widget.active and not handlers

    # turned on by a click meanwhile
    widget, app = inhibitor("active = true")
    widget.toggle()
    handlers[7]()
    assert app.cookies == [7]


def test_invalid_idle_inhibitor(new_widget):
    with pytest.raises(BarConfigError, match="'active' must be true or false"):
        new_widget("idle_inhibitor", 'active = "yes"')


def test_logging_does_not_need_the_main_thread(new_widget, caplog):
    """`widget_name` is used by the worker instead of `get_name()`."""
    caplog.set_level(logging.INFO)
    widget = new_widget("static", 'label = "x"')
    thread = threading.Thread(target=widget.set_available_i, args=(False,))
    thread.start()
    thread.join()
    assert "widget 'w' is not available" in caplog.text
