"""Backends of the `wifi` and `wired` widgets with fake services, and the
widgets with fake backends."""

import socket
from types import SimpleNamespace

import psutil
import pytest

from mehbar._widgets import _net, _wifi, wifi, wired
from mehbar._widgets._dbus_facade import DBusUnavailable
from mehbar._widgets._net import NetOptions
from mehbar.exceptions import BarConfigError, CapabilityError

ALL = ~NetOptions.NONE


@pytest.fixture(autouse=True)
def addresses(monkeypatch):
    """What the kernel knows."""

    def _address(family, address):
        return SimpleNamespace(family=family, address=address)

    addresses = {
        "wlan0": [
            _address(socket.AF_INET, "10.0.0.5"),
            _address(socket.AF_INET, "10.0.0.6"),
            _address(socket.AF_INET6, "fe80::1%wlan0"),
            _address(psutil.AF_LINK, "aa:bb:cc:dd:ee:ff"),
        ],
        "eth0": [_address(psutil.AF_LINK, None)],
    }
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: addresses)
    return addresses


@pytest.fixture
def service(monkeypatch):
    """Returns a function that makes a backend reply with `objects`: object
    path -> interface -> properties, and `replies` of its methods."""

    def _make(backend_cls, objects=None, **replies):
        def _call(self, obj, iface, method, args=None, reply_type=None):
            if method == "Get":
                iface, prop = args.unpack()
                return (objects[obj][iface][prop],)
            if method == "GetAll":
                (iface,) = args.unpack()
                return (objects[obj][iface],)
            reply = replies[method]
            return (reply(*args.unpack()) if callable(reply) else reply,)

        monkeypatch.setattr(backend_cls, "call", _call)
        return backend_cls(bus=object())

    return _make


# NetworkManager


NM = "org.freedesktop.NetworkManager"


def _nm_objects(**device):
    return {
        "/dev": {
            f"{NM}.Device": {
                "HwAddress": "AA:AA:AA:AA:AA:AA",
                "Ip4Config": "/ip4",
                "Ip6Config": "/",
                "ActiveConnection": "/active",
                "State": 100,
            }
            | device,
            f"{NM}.Device.Wireless": {"ActiveAccessPoint": "/ap"},
        },
        "/ip4": {f"{NM}.IP4Config": {"AddressData": [{"address": "192.168.1.2"}]}},
        "/ap": {f"{NM}.AccessPoint": {"Strength": 70, "Ssid": list(b"Z\xc3\xbcrich")}},
        "/active": {
            f"{NM}.Connection.Active": {"Connection": "/settings", "Id": "Office"}
        },
    }


SETTINGS = {
    "802-11-wireless": {"security": "802-11-wireless-security"},
    "802-11-wireless-security": {"key-mgmt": "wpa-psk"},
}


def test_network_manager_wifi(service):
    backend = service(
        _wifi.NetworkManagerBackend,
        _nm_objects(),
        GetDeviceByIpIface={"wlan0": "/dev"}.get,
        GetSettings=SETTINGS,
    )

    assert backend.get_info("wlan0", ALL) == _wifi.WifiInfo(
        "wlan0",
        "Zürich",
        rssi=_wifi.strength_to_rssi(70),
        percent=70,
        hwaddr="AA:AA:AA:AA:AA:AA",
        security="WPA-PSK",
        ipv4="192.168.1.2",
        # NetworkManager has none
        ipv6="fe80::1",
    )
    # only what is needed
    info = backend.get_info("wlan0", NetOptions.SSID)
    assert (info.ssid, info.hwaddr, info.security) == ("Zürich", None, None)


def test_network_manager_wifi_that_is_not_connected(service):
    objects = _nm_objects(ActiveConnection="/", Ip4Config="/")
    objects["/dev"][f"{NM}.Device.Wireless"]["ActiveAccessPoint"] = "/"
    backend = service(
        _wifi.NetworkManagerBackend, objects, GetDeviceByIpIface=lambda _: "/dev"
    )

    info = backend.get_info(
        "wlan0", NetOptions.SSID | NetOptions.SIGNAL | NetOptions.SECURITY
    )
    assert (info.ssid, info.percent, info.rssi, info.security) == (None,) * 4


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"802-11-wireless": {}},
        {"802-11-wireless": {"security": "gone"}},
        {"802-11-wireless": {"security": "s"}, "s": {}},
    ],
)
def test_network_manager_wifi_without_security(service, settings):
    backend = service(
        _wifi.NetworkManagerBackend,
        _nm_objects(),
        GetDeviceByIpIface=lambda _: "/dev",
        GetSettings=settings,
    )
    assert backend.get_info("wlan0", NetOptions.SECURITY).security is None


@pytest.mark.parametrize(
    ("state", "powered", "connected"),
    [(10, False, False), (20, True, False), (100, True, True)],
)
def test_network_manager_wired(service, state, powered, connected):
    backend = service(
        wired.NetworkManagerBackend,
        _nm_objects(State=state),
        GetDeviceByIpIface=lambda _: "/dev",
    )

    info = backend.get_info("eth0", ALL)
    assert (info.powered, info.connected) == (powered, connected)
    assert info.name == ("Office" if connected else None)
    assert info.ipv4 == ("192.168.1.2" if connected else None)


# ConnMan


def _connman_services(svc_type, **props):
    return [
        ("/other", {"Type": svc_type, "State": "idle"}),
        ("/type", {"Type": "vpn", "State": "online"}),
        (
            "/iface",
            {"Type": svc_type, "State": "ready", "Ethernet": {"Interface": "x"}},
        ),
        (
            "/svc",
            {
                "Type": svc_type,
                "State": "online",
                "Name": "Home",
                "Ethernet": {"Interface": "wlan0", "Address": "BB:BB:BB:BB:BB:BB"},
                "IPv4": {"Address": "192.168.1.3"},
                "IPv6": {"Address": "2001:db8::1"},
            }
            | props,
        ),
    ]


def test_connman_wifi(service):
    services = _connman_services("wifi", Security=["psk", "wps"], Strength=60)
    backend = service(_wifi.ConnManBackend, GetServices=services)

    assert backend.get_info("wlan0", ALL) == _wifi.WifiInfo(
        "wlan0",
        "Home",
        rssi=_wifi.strength_to_rssi(60),
        percent=60,
        hwaddr="BB:BB:BB:BB:BB:BB",
        security="PSK, WPS",
        ipv4="192.168.1.3",
        ipv6="2001:db8::1",
    )

    info = backend.get_info("wlan1", NetOptions.SSID)
    assert info == _wifi.WifiInfo("wlan1", None, None, None)


def test_connman_wired(service):
    backend = service(
        wired.ConnManBackend,
        GetServices=_connman_services("ethernet", IPv4={}, IPv6=None),
        GetProperties={"Powered": True},
    )

    info = backend.get_info("wlan0", ALL)
    assert info.powered and info.connected and info.name == "Home"
    # ConnMan has none, the kernel does
    assert (info.ipv4, info.ipv6) == ("10.0.0.5", "fe80::1")

    assert not backend.get_info("wlan1", ALL).connected

    backend = service(wired.ConnManBackend, GetProperties={"Powered": False})
    assert not backend.get_info("wlan0", ALL).powered


# wpa_supplicant and iwd


WPA = "fi.w1.wpa_supplicant1"


def test_wpa_supplicant(service):
    objects = {
        "/iface": {
            f"{WPA}.Interface": {
                "MACAddress": [0xAA, 0xBB, 0xCC, 0, 1, 2],
                "CurrentBSS": "/bss",
                "CurrentNetwork": "/network",
            }
        },
        "/bss": {f"{WPA}.BSS": {"SSID": list(b"Home"), "Signal": -70}},
        "/network": {
            f"{WPA}.Network": {
                "Enabled": True,
                "Properties": {"key_mgmt": "WPA-PSK  SAE"},
            }
        },
    }
    backend = service(
        _wifi.WPASupplicantBackend, objects, GetInterface=lambda _: "/iface"
    )

    info = backend.get_info("wlan0", ALL)
    assert (info.ssid, info.rssi, info.percent) == ("Home", -70, 50)
    assert (info.hwaddr, info.security) == ("AA:BB:CC:00:01:02", "WPA-PSK, SAE")

    # no key management, or not enabled
    objects["/network"][f"{WPA}.Network"]["Properties"] = {}
    assert backend.get_info("wlan0", ALL).security is None
    objects["/network"][f"{WPA}.Network"]["Enabled"] = False
    assert backend.get_info("wlan0", ALL).security is None

    # not connected
    objects["/iface"][f"{WPA}.Interface"] = {}
    info = backend.get_info("wlan0", ALL)
    assert (info.ssid, info.rssi, info.security) == (None, None, None)
    # of the kernel
    assert info.hwaddr == "AA:BB:CC:DD:EE:FF"


def test_iwd_details(service):
    iwd = _wifi.IWDBackend
    objects = {
        "/station": {
            iwd.DEVICE_IFACE: {"Name": "wlan0", "Powered": True, "Address": "aa:bb"},
            iwd.STATION_IFACE: {"State": "connected", "ConnectedNetwork": "/network"},
        },
        "/network": {iwd.NETWORK_IFACE: {"Name": "Home", "Type": "psk"}},
    }
    # the network is not in the list
    backend = service(iwd, objects, GetManagedObjects=objects, GetOrderedNetworks=[])

    info = backend.get_info("wlan0", ALL)
    assert (info.ssid, info.security, info.hwaddr) == ("Home", "PSK", "AA:BB")
    assert info.rssi is None and info.percent is None

    info = backend.get_info("wlan1", NetOptions.SSID)
    assert info.ssid is None

    backend = service(iwd, {}, GetManagedObjects={})
    with pytest.raises(CapabilityError):
        backend.get_info("wlan0", ALL)


@pytest.mark.parametrize(
    "line",
    ["wlan0: 0000 45. strange. -256 0 0", "wlan0:", "eth9: 0000 1. -5. -256 0 0"],
)
def test_unmanaged_wifi_without_a_signal(tmp_path, monkeypatch, line):
    (tmp_path / "wireless").write_text(f"header\n{line}\n")
    monkeypatch.setattr(_wifi.UnmanagedBackend, "PATH_WIRELESS", tmp_path / "wireless")
    info = _wifi.UnmanagedBackend().get_info("wlan0", NetOptions.SIGNAL)
    assert info.rssi is None


def test_unmanaged_wired_with_strange_flags(tmp_path, monkeypatch):
    (tmp_path / "eth0").mkdir()
    (tmp_path / "eth0/flags").write_text("strange")
    monkeypatch.setattr(wired.UnmanagedBackend, "PATH_NET", tmp_path)
    assert not wired.UnmanagedBackend().get_info("eth0", NetOptions.NONE).powered


def test_interfaces_of_a_container(tmp_path, monkeypatch):
    # no sysfs
    monkeypatch.setattr(_net, "PATH_NET", tmp_path / "none")
    assert _net.wireless_interfaces() == [] == _net.ethernet_interfaces()


def test_backend_detection_without_a_bus(monkeypatch):
    def _call(*_):
        raise DBusUnavailable("no bus")

    monkeypatch.setattr(_net.DBusFacade, "call", _call)
    assert _net.detect_backend({"a": "A", "b": "B"}, "unmanaged") == "unmanaged"


def test_backends_are_abstract():
    for query in (_wifi.WifiInfoQuery(), wired.WiredInfoQuery()):
        with pytest.raises(NotImplementedError):
            query.get_info("eth0", NetOptions.NONE)


# The widgets


class _Backend:
    """Replies with `infos`, one after another."""

    infos = []

    def get_info(self, iface, _options):
        reply = self.infos.pop(0) if len(self.infos) > 1 else self.infos[0]
        if isinstance(reply, Exception):
            raise reply
        return reply(iface)


def _wifi_info(ssid, percent=70):
    return lambda iface: _wifi.WifiInfo(iface, ssid, -50, percent)


@pytest.fixture
def running(monkeypatch):
    """Names of running services: 'A' and 'B' are backends of the widgets."""
    running = []
    backends = {
        name: type(name, (_Backend,), {"infos": [_wifi_info(name)]})
        for name in ("A", "B", "unmanaged")
    }
    monkeypatch.setattr(wifi.WidgetWifi, "BACKEND_MAP", backends)
    monkeypatch.setattr(wifi.WidgetWifi, "BACKEND_SERVICES", {"a": "A", "b": "B"})
    monkeypatch.setattr(
        _net,
        "detect_backend",
        lambda services, default: next(
            (name for name in services.values() if name in running), default
        ),
    )
    return running


WIFI = 'interval = 3\nlabel = "{ssid}"\n'


@pytest.mark.display
def test_service_that_starts_after_the_bar(new_widget, poll, running):
    def _start(idx):
        if idx == 2:
            running.append("B")

    widget = new_widget("wifi", WIFI + 'iface = "wlan0"')
    backends = []

    def _before(idx):
        backends.append(widget.backend)
        _start(idx)

    states = poll(widget, 5, _before)
    assert [f["ssid"] for _, f in states] == ["unmanaged"] * 2 + ["B"] * 3
    # it is not made anew each time, nor looked for once it is found
    assert backends[1] is backends[2] and backends[3] is backends[4]
    assert not widget._detect_needed


@pytest.mark.display
def test_service_that_is_replaced(new_widget, poll, running):
    running.append("B")
    widget = new_widget("wifi", WIFI + 'iface = "wlan0"')
    services = widget.BACKEND_MAP
    unavailable = DBusUnavailable("stopped")

    def _before(idx):
        if idx == 1:
            services["B"].infos[:] = [unavailable]
            running[:] = ["A"]

    states = poll(widget, 3, _before)
    assert [f["ssid"] for _, f in states] == ["B", None, "A"]


@pytest.mark.display
def test_configured_backend_is_kept(new_widget, poll, running):
    running.append("B")
    options = WIFI + 'iface = "wlan0"\nbackend = "A"'
    widget = new_widget("wifi", options)
    widget.BACKEND_MAP["A"].infos[:] = [DBusUnavailable("not running"), _wifi_info("A")]

    states = poll(widget, 3)
    assert [f["ssid"] for _, f in states] == [None, "A", "A"]


@pytest.mark.display
def test_interface_that_is_plugged_in_later(new_widget, poll, running, monkeypatch):
    interfaces = []
    monkeypatch.setattr(wifi, "wireless_interfaces", lambda: interfaces)

    def _before(idx):
        interfaces[:] = ["wlan1"] if idx == 1 else []

    states = poll(new_widget("wifi", WIFI + 'backend = "A"'), 3, _before)
    assert [available for available, _ in states] == [False, True, False]
    assert states[1][1]["iface"] == "wlan1"


@pytest.mark.display
@pytest.mark.parametrize(
    ("percent", "ramp", "index"),
    [
        (None, 5, 0),
        (0, 5, 1),
        (24, 5, 1),
        (25, 5, 2),
        (100, 5, 4),
        (50, 1, 0),
        (50, 0, None),
    ],
)
def test_wifi_ramp(new_widget, percent, ramp, index):
    widget = new_widget("wifi", f"{WIFI}ramp = {[str(i) for i in range(ramp)]}")
    level = widget.info_ramp_level(_wifi_info("x", percent)("wlan0"))
    assert widget.ramp_index(level) == index


@pytest.mark.display
def test_wifi_queries_what_is_shown(new_widget):
    def _options(options):
        return new_widget("wifi", 'interval = 3\ntooltip = ""\n' + options).qry_options

    assert _options('label = "{ssid}"') == NetOptions.SSID
    # also if it is only shown in a tooltip
    label = 'label = "[tooltip={hwaddr};]{ssid}"\nramp = ["[tooltip={security};]", "x"]'
    assert _options(label) == (
        NetOptions.SSID | NetOptions.HWADDR | NetOptions.SECURITY | NetOptions.SIGNAL
    )


@pytest.mark.display
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('label = "{sid}"', "unknown fields: 'sid'"),
        ('label = "[tooltip={sid};]{ssid}"', "unknown fields: 'sid'"),
        ('label = "x"\ntooltip = ""', "no known format fields"),
        (
            'label = "{ssid}"\nbackend = "wicd"',
            "unknown backend 'wicd', not one of: 'auto'",
        ),
        ('label = "{ssid}"\niface = 5', "'iface' must be a network interface name"),
    ],
)
def test_invalid_wifi_options(new_widget, options, message):
    with pytest.raises(BarConfigError, match=message):
        new_widget("wifi", "interval = 3\n" + options)


@pytest.mark.display
def test_wired_widget(new_widget, poll, monkeypatch):
    infos = [
        lambda iface: wired.WiredInfo(iface, None, False, False),
        lambda iface: wired.WiredInfo(iface, None, True, False),
        lambda iface: wired.WiredInfo(iface, "Office", True, True),
        DBusUnavailable("restarting"),
    ]
    backend = type("Fake", (_Backend,), {"infos": infos})
    monkeypatch.setattr(wired.WidgetWired, "BACKEND_MAP", {"fake": backend})
    monkeypatch.setattr(wired, "ethernet_interfaces", lambda: ["eth0"])

    widget = new_widget(
        "wired",
        'interval = 3\nbackend = "fake"\nlabel = "{ramp} {name}"\n'
        'ramp = ["down", "no link", "up"]',
    )
    labels = [f"{f['ramp']} {f['name']}" for _, f in poll(widget, 4)]
    assert labels == ["down None", "no link None", "up Office", "down None"]
