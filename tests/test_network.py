import copy
from types import SimpleNamespace

import pytest
from gi.repository import Gio, GLib

from mehbar._widgets import _dbus_facade, _net, _wifi, wired
from mehbar._widgets._bluetooth import BluezBackend
from mehbar._widgets._dbus_facade import DBusFacade, DBusUnavailable
from mehbar._widgets._net import NetOptions
from mehbar._widgets._wifi import rssi_to_strength, strength_to_rssi
from mehbar._widgets.network_rate import WidgetNetworkRate


@pytest.mark.parametrize(
    ("rssi", "percent"),
    # as NetworkManager maps them
    [(-30, 100), (-40, 100), (-65, 59), (-70, 50), (-100, 0), (-110, 0)],
)
def test_rssi_to_strength(rssi, percent):
    assert rssi_to_strength(rssi) == percent


@pytest.mark.parametrize("percent", [0, 25, 50, 75, 100])
def test_strength_to_rssi_is_the_inverse(percent):
    assert rssi_to_strength(strength_to_rssi(percent)) == percent


WIRELESS = """\
Inter-| sta-|   Quality        |   Discarded packets               | Missed | WE
 face | tus | link level noise |  nwid  crypt   frag  retry   misc | beacon | 22
wlan0: 0000   45.  -65.  -256        0      0      0      0      0        0
wlan1: 0000    0.    0.  -256        0      0      0      0      0        0
"""


@pytest.mark.parametrize(("iface", "rssi"), [("wlan0", -65), ("wlan1", None)])
def test_unmanaged_wifi_signal(tmp_path, monkeypatch, iface, rssi):
    # the level is 0 while disconnected, which is not a signal of 0 dBm
    (tmp_path / "wireless").write_text(WIRELESS)
    monkeypatch.setattr(_wifi.UnmanagedBackend, "PATH_WIRELESS", tmp_path / "wireless")

    info = _wifi.UnmanagedBackend().get_info(iface, NetOptions.SIGNAL)

    assert info.rssi == rssi
    assert info.percent == (None if rssi is None else rssi_to_strength(rssi))


def test_unmanaged_wired_missing_interface_is_down(tmp_path, monkeypatch):
    monkeypatch.setattr(wired.UnmanagedBackend, "PATH_NET", tmp_path)

    info = wired.UnmanagedBackend().get_info("enx0", NetOptions.NONE)

    assert not info.powered and not info.connected


class _Rate:
    _conv_rate = WidgetNetworkRate._conv_rate

    def __init__(self, conv_map):
        self.conv_map = sorted(conv_map.items(), key=lambda kv: kv[1], reverse=True)


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (0, (0, "B/s")),
        (500, (500, "B/s")),
        (2048, (2, "KiB/s")),
        (3 << 20, (3, "MiB/s")),
    ],
)
def test_network_rate_units(rate, expected):
    assert _Rate(WidgetNetworkRate.DEFAULT_CONVERSIONS)._conv_rate(rate) == expected


def test_network_rate_below_the_smallest_unit():
    # 500 B/s is not 500 KiB/s
    assert _Rate({"KiB/s": 1024, "MiB/s": 1 << 20})._conv_rate(500) == (0, "KiB/s")


@pytest.fixture
def system_bus():
    try:
        return Gio.bus_get_sync(Gio.BusType.SYSTEM, None)
    except GLib.Error:
        pytest.skip("no system bus")


def test_missing_service_is_unavailable(system_bus):
    facade = DBusFacade(system_bus, "org.example.MehbarTest")

    with pytest.raises(DBusUnavailable, match="org.example.MehbarTest"):
        facade.call("/", "org.example.MehbarTest", "Method")


def test_missing_object_is_unavailable(system_bus):
    with pytest.raises(DBusUnavailable):
        DBusFacade(system_bus).get_all_props("/org/example/none", "org.example.None")


def test_other_errors_are_raised_as_is(system_bus):
    with pytest.raises(GLib.Error) as exc_info:
        DBusFacade(system_bus).call(
            "/org/freedesktop/DBus", "org.freedesktop.DBus", "NoSuchMethod"
        )
    assert not isinstance(exc_info.value, DBusUnavailable)


def test_bus_does_not_exit_on_close(system_bus):
    facade = DBusFacade()
    assert facade.bus.get_exit_on_close() is False


@pytest.mark.parametrize(
    ("flags", "carrier", "operstate", "powered", "connected"),
    [
        ("0x1003", "1", "up", True, True),
        # no cable: the state is 'down', but the interface is up
        ("0x1003", "0", "down", True, False),
        ("0x1002", None, "down", False, False),
        # drivers not reporting the state
        ("0x1003", "1", "unknown", True, True),
        # e.g. 802.1X authentication
        ("0x1003", "1", "dormant", True, False),
    ],
)
def test_unmanaged_wired_states(
    tmp_path, monkeypatch, flags, carrier, operstate, powered, connected
):
    iface = tmp_path / "eth0"
    iface.mkdir()
    (iface / "flags").write_text(flags + "\n")
    (iface / "operstate").write_text(operstate + "\n")
    if carrier is not None:
        (iface / "carrier").write_text(carrier + "\n")
    monkeypatch.setattr(wired.UnmanagedBackend, "PATH_NET", tmp_path)

    info = wired.UnmanagedBackend().get_info("eth0", NetOptions.NONE)

    assert (info.powered, info.connected) == (powered, connected)


def _iface(root, name, type_="1", device=True, wireless=False):
    path = root / name
    path.mkdir()
    (path / "type").write_text(type_ + "\n")
    if device:
        (path / "device").mkdir()
    if wireless:
        (path / "wireless").mkdir()


def test_interface_detection(tmp_path, monkeypatch):
    _iface(tmp_path, "lo", type_="772", device=False)
    _iface(tmp_path, "docker0", device=False)
    _iface(tmp_path, "enp3s0")
    _iface(tmp_path, "eno1")
    _iface(tmp_path, "wlan0", wireless=True)
    monkeypatch.setattr(_net, "PATH_NET", tmp_path)

    assert _net.ethernet_interfaces() == ["eno1", "enp3s0"]
    assert _net.wireless_interfaces() == ["wlan0"]


def test_backend_detection(monkeypatch):
    running = {"net.connman.iwd"}

    def _call(self, obj, iface, method, args=None, reply_type=None):
        return (args.unpack()[0] in running,)

    monkeypatch.setattr(DBusFacade, "call", _call)
    services = {
        "org.freedesktop.NetworkManager": "NetworkManager",
        "net.connman.iwd": "iwd",
    }

    assert _net.detect_backend(services, "unmanaged") == "iwd"

    running.clear()
    assert _net.detect_backend(services, "unmanaged") == "unmanaged"


@pytest.mark.parametrize(
    ("uuid", "volume", "percent"),
    [
        # A2DP
        ("0000110b-0000-1000-8000-00805f9b34fb", 127, 100),
        ("0000110B-0000-1000-8000-00805F9B34FB", 64, 50),
        # LE Audio
        ("00008f01-0000-1000-8000-00805f9b34fb", 255, 100),
        ("00008f01-0000-1000-8000-00805f9b34fb", 64, 25),
    ],
)
def test_bluetooth_volume_percent(uuid, volume, percent):
    assert BluezBackend.volume_percent({"UUID": uuid, "Volume": volume}) == percent
    assert BluezBackend.volume_percent({"UUID": uuid}) is None


STATION = "/net/connman/iwd/0/3"
NETWORK = f"{STATION}/abc_psk"


@pytest.fixture
def iwd(monkeypatch):
    """An iwd backend with a fake station. Diagnostics are an interface of
    connected stations only."""
    station = {
        _wifi.IWDBackend.DEVICE_IFACE: {"Name": "wlan0", "Powered": True},
    }
    backend = _wifi.IWDBackend(bus=object())
    backend.diagnostics = {"RSSI": -50}
    backend.calls = []

    def _call(self, obj, iface, method, args=None, reply_type=None):
        self.calls.append(method)
        if method == "GetManagedObjects":
            networks = {
                f"{STATION}/{name}_psk": {self.NETWORK_IFACE: {"Name": name}}
                for name in ("abc", "def")
            }
            return (copy.deepcopy({STATION: station, **networks}),)
        if method == "GetAll":
            if (props := station.get(args.unpack()[0])) is None:
                raise DBusUnavailable("no such interface")
            return (dict(props),)
        if method == "GetOrderedNetworks":
            return ([(NETWORK, -7000)],)
        assert method == "GetDiagnostics"
        if isinstance(self.diagnostics, Exception):
            raise self.diagnostics
        return (self.diagnostics,)

    def _set_connected(state, network=NETWORK):
        station[backend.STATION_IFACE] = {
            "State": "connected" if state else "connecting",
            "ConnectedNetwork": network,
        }
        if state:
            station[backend.STATION_DIAG_IFACE] = {}
        else:
            station.pop(backend.STATION_DIAG_IFACE, None)

    def _power_off():
        station[backend.DEVICE_IFACE]["Powered"] = False
        del station[backend.STATION_IFACE], station[backend.STATION_DIAG_IFACE]

    monkeypatch.setattr(_wifi.IWDBackend, "call", _call)
    _set_connected(True)
    backend.set_connected = _set_connected
    backend.power_off = _power_off
    return backend


def _iwd_rssi(backend):
    return backend.get_info("wlan0", NetOptions.SIGNAL).rssi


def test_iwd_signal_while_connecting(iwd):
    iwd.set_connected(False)
    assert _iwd_rssi(iwd) == -70  # of the last scan

    iwd.set_connected(True)
    assert _iwd_rssi(iwd) == -50


def test_iwd_signal_recovers_from_an_error(iwd):
    diagnostics = iwd.diagnostics
    iwd.diagnostics = GLib.Error("disconnected meanwhile")
    assert _iwd_rssi(iwd) == -70

    iwd.diagnostics = diagnostics
    assert _iwd_rssi(iwd) == -50


def test_iwd_objects_are_requested_after_changes_only(iwd):
    def _query():
        iwd.calls.clear()
        info = iwd.get_info("wlan0", NetOptions.SIGNAL | NetOptions.SSID)
        return info.ssid, info.rssi, "GetManagedObjects" in iwd.calls

    assert _query() == ("abc", -50, True)
    iwd.diagnostics = {"RSSI": -60}
    assert _query() == ("abc", -60, False)

    # roamed to another network
    iwd.set_connected(True, f"{STATION}/def_psk")
    assert _query() == ("def", -60, True)
    assert _query() == ("def", -60, False)

    iwd.power_off()
    assert _query() == (None, None, True)
    assert _query() == (None, None, True)


@pytest.mark.parametrize(
    "code",
    # of a missing or a not yet listening socket of a bus that restarts
    [Gio.IOErrorEnum.NOT_FOUND, Gio.IOErrorEnum.CONNECTION_REFUSED],
)
def test_missing_bus_is_unavailable(monkeypatch, code):
    def _fail(*_):
        raise GLib.Error.new_literal(Gio.io_error_quark(), "no bus", code)

    monkeypatch.setattr(Gio, "bus_get_sync", _fail)

    with pytest.raises(DBusUnavailable, match="no bus"):
        DBusFacade().call("/", "org.example.Test", "Method")


@pytest.mark.parametrize(
    ("backend", "name", "unavailable"),
    [
        (_wifi.IWDBackend, "org.freedesktop.DBus.Error.NotFound", True),
        (_wifi.NetworkManagerBackend, "org.freedesktop.DBus.Error.UnknownMethod", True),
        (_wifi.WPASupplicantBackend, "org.freedesktop.DBus.Error.UnknownMethod", True),
        (_wifi.WPASupplicantBackend, "fi.w1.wpa_supplicant1.InterfaceUnknown", True),
        (DBusFacade, "org.freedesktop.DBus.Error.ServiceUnknown", True),
        (DBusFacade, "org.freedesktop.DBus.Error.UnknownMethod", False),
        (_wifi.IWDBackend, "org.freedesktop.DBus.Error.AccessDenied", False),
    ],
)
def test_vanished_objects_are_unavailable(backend, name, unavailable):
    error = Gio.DBusError.new_for_dbus_error(name, "message")
    assert backend(bus=object()).is_unavailable(error) is unavailable


def test_iwd_station_that_vanishes_is_unavailable(iwd):
    iwd.diagnostics = DBusUnavailable("not found")
    # of the last scan
    assert _iwd_rssi(iwd) == -70


# The facade, with a fake connection


class _Bus:
    def __init__(self, reply=None, closed=False):
        self.reply = reply
        self.closed = closed
        self.exit_on_close = True
        self.calls = []
        self.handlers = {}

    def is_closed(self):
        return self.closed

    def set_exit_on_close(self, state):
        self.exit_on_close = state

    def call_sync(self, svc, obj, iface, method, args, reply_type, _flags, timeout, _):
        assert timeout == DBusFacade.CALL_TIMEOUT_MS
        self.calls.append((svc, obj, iface, method, args and args.unpack()))
        if self.reply is not None and reply_type is not None:
            assert self.reply.is_of_type(reply_type)
        return self.reply

    def signal_subscribe(self, svc, iface, member, obj, arg0, _flags, handler):
        self.handlers[5] = ((svc, iface, member, obj, arg0), handler)
        return 5

    def signal_unsubscribe(self, sub_id):
        del self.handlers[sub_id]


def test_facade_calls():
    bus = _Bus(GLib.Variant("(v)", (GLib.Variant("i", 5),)))
    facade = DBusFacade(bus, "org.example.Test")
    assert facade.get_prop("/a", "org.example.I", "P") == 5
    assert bus.calls == [
        (
            "org.example.Test",
            "/a",
            "org.freedesktop.DBus.Properties",
            "Get",
            ("org.example.I", "P"),
        )
    ]

    objects = {"/a": {"org.example.I": {"P": GLib.Variant("i", 5)}}}
    bus.reply = GLib.Variant("(a{oa{sa{sv}}})", (objects,))
    assert facade.get_managed_objects() == {"/a": {"org.example.I": {"P": 5}}}

    bus.reply = None
    assert facade.call("/a", "org.example.I", "M") == ()


def test_facade_signals():
    bus = _Bus()
    facade = DBusFacade(bus, "org.example.Test")
    received = []

    sub_id = facade.signal_subscribe(
        lambda *args: received.append(args), "I", "M", "/a"
    )
    match, handler = bus.handlers[sub_id]
    assert match == ("org.example.Test", "I", "M", "/a", None)
    handler(bus, ":1.1", "/a", "I", "M", GLib.Variant("(i)", (5,)))
    assert received == [("/a", "I", "M", (5,))]

    facade.signal_unsubscribe(sub_id)
    assert not bus.handlers
    # once
    facade.signal_unsubscribe(sub_id)


def test_facade_reconnects(monkeypatch):
    """GLib hands out the closed connection for ever."""
    new, addresses = _Bus(), []

    def _new_for_address_sync(address, _flags, _observer, _cancellable):
        addresses.append(address)
        return new

    fake = SimpleNamespace(
        bus_get_sync=lambda *_: _Bus(closed=True),
        dbus_address_get_for_bus_sync=lambda *_: "unix:path=/bus",
        DBusConnection=SimpleNamespace(new_for_address_sync=_new_for_address_sync),
        DBusConnectionFlags=Gio.DBusConnectionFlags,
    )
    monkeypatch.setattr(_dbus_facade, "Gio", fake)
    facade = DBusFacade(_Bus(closed=True))
    assert facade.bus is new and facade.bus is new
    assert addresses == ["unix:path=/bus"]
    # the bar does not exit with it
    assert not new.exit_on_close


@pytest.mark.parametrize("path", [None, "", "/"])
def test_null_paths(path):
    assert _dbus_facade.is_null_path(path)
    assert not _dbus_facade.is_null_path("/a")


def test_ssids_of_any_encoding():
    assert _wifi.decode_ssid(b"") is None
    assert _wifi.decode_ssid(None) is None
    assert _wifi.decode_ssid(b"Z\xfcrich") == "Z\ufffdrich"


def test_errors_of_other_domains_are_not_unavailable():
    error = GLib.Error.new_literal(GLib.quark_from_string("other"), "bad", 1)
    assert not DBusFacade(bus=object()).is_unavailable(error)
