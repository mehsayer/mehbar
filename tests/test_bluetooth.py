import anyio
import pytest

from mehbar._widgets._bluetooth import BluetoothInfo, BluetoothStatus
from mehbar._widgets._dbus_facade import DBusUnavailable

pytestmark = pytest.mark.display


class _Bus:
    def __init__(self):
        self.closed = False
        self.handlers = {}

    def connect(self, signal, handler):
        assert signal == "closed"
        self.handlers[len(self.handlers) + 1] = handler
        return len(self.handlers)

    def disconnect(self, handler_id):
        del self.handlers[handler_id]

    def is_closed(self):
        return self.closed

    def close(self):
        self.closed = True
        for handler in list(self.handlers.values()):
            handler(self, True, None)


class _Backend:
    """As `BluezBackend`: connects again once the connection is closed."""

    def __init__(self):
        self.available = True
        self.current = None
        self.status = BluetoothStatus.ON
        # subscription ID -> (bus, callback)
        self.subscriptions = {}

    @property
    def bus(self):
        if self.current is None or self.current.closed:
            if not self.available:
                raise DBusUnavailable("no bus")
            self.current = _Bus()
        return self.current

    def get_info(self):
        return BluetoothInfo(self.status)

    def subscribe(self, callback):
        self.subscriptions[id(self.current)] = (self.current, callback)
        return [id(self.current)]

    def unsubscribe(self, sub_ids):
        for sub_id in sub_ids:
            del self.subscriptions[sub_id]

    def signal(self, status):
        """Only reaches subscriptions of the current connection."""
        self.status = status
        for bus, callback in self.subscriptions.values():
            if bus is self.current and not bus.closed:
                callback()


@pytest.fixture
def widget(make_res_mgr, monkeypatch):
    from mehbar._widgets.bluetooth import WidgetBluetoothStatus

    monkeypatch.setattr(WidgetBluetoothStatus, "DEBOUNCE", 0)
    monkeypatch.setattr(WidgetBluetoothStatus, "RECONNECT_DELAY", 0.01, raising=False)

    # no interval, updated on signals only
    widget = WidgetBluetoothStatus("b", make_res_mgr('[start.b]\ntype = "static"'))
    widget.backend = _Backend()
    widget.shown = []
    widget._show = lambda info: widget.shown.append(info.status)
    widget.res_mgr.loop.call_soon = lambda func, *args: func(*args)
    return widget


async def _shows(widget, status):
    with anyio.fail_after(2):
        while not widget.shown or widget.shown[-1] != status:
            await anyio.sleep(0.001)


def test_updates_after_the_bus_was_restarted(widget):
    backend = widget.backend

    async def _test():
        async with anyio.create_task_group() as grp:
            grp.start_soon(widget.run)
            await _shows(widget, BluetoothStatus.ON)

            for _ in range(3):
                backend.available = False
                backend.current.close()
                await _shows(widget, BluetoothStatus.OFF)

                backend.available = True
                backend.status = BluetoothStatus.ON
                await _shows(widget, BluetoothStatus.ON)

                # subscribed again, once
                await anyio.sleep(0.02)
                assert len(backend.subscriptions) == 1
                assert len(backend.current.handlers) == 1
                backend.signal(BluetoothStatus.CONNECTED)
                await _shows(widget, BluetoothStatus.CONNECTED)

            grp.cancel_scope.cancel()

    anyio.run(_test)
    assert not backend.subscriptions and not backend.current.handlers


def test_no_bus_at_the_start_disables_the_widget(widget):
    widget.backend.available = False

    with pytest.raises(BaseExceptionGroup) as exc_info:
        anyio.run(widget.run)

    assert exc_info.group_contains(DBusUnavailable)


# BlueZ


HEADSET = "/org/bluez/hci0/dev_1"


@pytest.fixture
def bluez(monkeypatch):
    """The backend, with an adapter and two devices."""
    from mehbar._widgets._bluetooth import BluezBackend

    backend = BluezBackend(bus=object())
    backend.objects = {
        "/org/bluez/hci0": {backend.ADAPTER_IFACE: {"Powered": True}},
        "/org/bluez/hci0/dev_0": {backend.DEVICE_IFACE: {"Connected": False}},
        HEADSET: {
            backend.DEVICE_IFACE: {
                "Connected": True,
                "Name": "Headset",
                "Alias": "Mine",
            },
        },
    }
    monkeypatch.setattr(BluezBackend, "get_managed_objects", lambda self: self.objects)
    return backend


def test_connected_device(bluez):
    device = bluez.objects[HEADSET]
    connected = BluetoothInfo(BluetoothStatus.CONNECTED, "Headset", "Mine")
    assert bluez.get_info() == connected

    device[bluez.BATTERY_IFACE] = {"Percentage": 80}
    bluez.objects["/fd0"] = {bluez.MTRANS_IFACE: {"Device": "/other", "Volume": 1}}
    bluez.objects["/fd1"] = {
        bluez.MTRANS_IFACE: {
            "Device": HEADSET,
            "Volume": 127,
            "UUID": "0000110b-0000-1000-8000-00805f9b34fb",
        }
    }
    info = bluez.get_info()
    assert (info.battery_percent, info.volume_percent) == (80, 100)

    device[bluez.DEVICE_IFACE]["Connected"] = False
    assert bluez.get_info() == BluetoothInfo(BluetoothStatus.ON)


def test_bluetooth_is_off(bluez, monkeypatch):
    off = BluetoothInfo(BluetoothStatus.OFF)

    bluez.objects["/org/bluez/hci0"][bluez.ADAPTER_IFACE]["Powered"] = False
    assert bluez.get_info() == off

    bluez.objects = {}
    assert bluez.get_info() == off

    def _fail(_self):
        raise DBusUnavailable("bluetoothd is restarting")

    monkeypatch.setattr(type(bluez), "get_managed_objects", _fail)
    assert bluez.get_info() == off


def test_bluetooth_signals(monkeypatch):
    from gi.repository import GLib

    from mehbar._widgets._bluetooth import BluezBackend

    handlers = {}

    class _SignalBus:
        def is_closed(self):
            return False

        def signal_subscribe(self, _svc, _iface, member, _obj, arg0, _flags, handler):
            handlers[len(handlers) + 1] = (member, arg0, handler)
            return len(handlers)

        def signal_unsubscribe(self, sub_id):
            del handlers[sub_id]

    backend = BluezBackend(bus=_SignalBus())
    calls = []
    sub_ids = backend.subscribe(lambda: calls.append(1))

    def _emit(member, arg0=None, args=("()", ())):
        for member_, arg0_, handler in list(handlers.values()):
            if (member_, arg0_) == (member, arg0):
                handler(None, "", "/", "", member, GLib.Variant(*args))
        count = len(calls)
        calls.clear()
        return count

    def _changed(iface, changed, invalidated=()):
        changed = {prop: GLib.Variant("n", -50) for prop in changed}
        args = ("(sa{sv}as)", (iface, changed, invalidated))
        return _emit("PropertiesChanged", iface, args)

    assert _emit("InterfacesAdded") == 1
    assert _emit("InterfacesRemoved") == 1
    # BlueZ starts or stops
    assert _emit("NameOwnerChanged", "org.bluez") == 1

    assert _changed(backend.ADAPTER_IFACE, ["Powered"]) == 1
    assert _changed(backend.DEVICE_IFACE, ["Connected"]) == 1
    # often, while scanning
    assert _changed(backend.DEVICE_IFACE, ["RSSI"]) == 0
    assert _changed(backend.DEVICE_IFACE, ["RSSI", "Name"]) == 1
    assert _changed(backend.DEVICE_IFACE, [], ["Name"]) == 1

    backend.unsubscribe(sub_ids)
    assert not handlers


def test_bluetooth_widget_fields(new_widget):
    widget = new_widget(
        "bluetooth-status",
        'label = "{ramp} {alias}"\nramp = ["off", "on", "connected"]',
    )

    def _label(info):
        widget._show(info)
        widget._updater._flush()
        return widget.label.get_label()

    assert _label(BluetoothInfo(BluetoothStatus.CONNECTED, "a", "b")) == "connected b"
    assert _label(BluetoothInfo(BluetoothStatus.ON)) == "on"
    assert _label(BluetoothInfo(BluetoothStatus.OFF)) == "off"


def test_bluetooth_is_polled_if_there_is_an_interval(widget):
    widget._period = 0.01

    async def _test():
        async with anyio.create_task_group() as grp:
            grp.start_soon(widget.run)
            await _shows(widget, BluetoothStatus.ON)
            # without a signal
            widget.backend.status = BluetoothStatus.CONNECTED
            await _shows(widget, BluetoothStatus.CONNECTED)
            grp.cancel_scope.cancel()

    anyio.run(_test)
