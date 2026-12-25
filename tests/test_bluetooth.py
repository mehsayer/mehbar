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
    widget.call_soon = lambda func, *args: func(*args)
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
