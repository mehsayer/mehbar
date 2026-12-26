import asyncio
from types import SimpleNamespace

import anyio
import pytest

pulse_volume = pytest.importorskip(
    "mehbar._widgets.pulse_volume", exc_type=(ImportError, OSError)
)

from pulsectl import (  # noqa: E402
    PulseDisconnected,
    PulseIndexError,
    PulseOperationFailed,
    PulseOperationInvalid,
)
from pulsectl_asyncio import pulsectl_async  # noqa: E402


@pytest.mark.parametrize("finished", range(4))
def test_disconnect_wakes_up_all_operations(monkeypatch, finished):
    """Also if the reply to one of them has just arrived."""

    async def _test():
        loop = asyncio.get_running_loop()
        pulse = pulse_volume.Pulse("test")
        operations = [loop.create_future() for _ in range(4)]
        pulse.waiting_futures.update(operations)
        operations[finished].set_result(None)

        with monkeypatch.context() as patch:
            patch.setattr(
                pulsectl_async.c.pa,
                "context_get_state",
                lambda _ctx: pulsectl_async.c.PA_CONTEXT_FAILED,
            )
            pulse._pulse_state_cb(None, None)

        assert not pulse.connected
        for idx, operation in enumerate(operations):
            assert operation.done()
            if idx != finished:
                assert isinstance(operation.exception(), PulseDisconnected)

        pulse.close()

    asyncio.run(_test())


class _Server:
    """Changes fail with `error`, if it is set."""

    def __init__(self):
        self.error = None
        self.calls = []

    async def get_sink_by_name(self, _name):
        return SimpleNamespace(mute=False, volume=SimpleNamespace(values=[0.5]))

    async def _change(self, name):
        self.calls.append(name)
        if self.error is not None:
            raise self.error

    async def volume_set(self, _sink, _volume):
        await self._change("volume")

    async def mute(self, _sink, _state):
        await self._change("mute")


@pytest.fixture
def change(make_res_mgr):
    """Returns a function that makes requests to the server."""
    res_mgr = make_res_mgr('[end.v]\ntype = "pulse_volume"')
    widget = pulse_volume.WidgetPulseVolume("v", res_mgr)

    def _change(server, *requests):
        async def _main():
            send, receive = anyio.create_memory_object_stream(len(requests))

            async with anyio.create_task_group() as grp:
                grp.start_soon(widget._consume, server, receive)
                await anyio.wait_all_tasks_blocked()
                for request in requests:
                    send.send_nowait(request)
                send.close()

        anyio.run(_main)

    return _change


@pytest.mark.display
def test_rejected_change_keeps_the_connection(change, caplog):
    server = _Server()
    server.error = PulseOperationFailed()
    change(server, 0.1, None, -0.1)

    assert server.calls == ["volume", "mute", "volume"]
    assert "rejected the change" in caplog.text


@pytest.mark.display
@pytest.mark.parametrize("error", [PulseOperationInvalid(), PulseDisconnected()])
def test_change_while_disconnected_ends_the_session(change, error):
    server = _Server()
    server.error = error

    with pytest.raises(ExceptionGroup) as info:
        change(server, 0.1, 0.1)

    assert server.calls == ["volume"]
    assert info.value.subgroup(pulse_volume.WidgetPulseVolume.SERVER_ERRORS)


# A session with a fake sound server


class _Sink:
    def __init__(self, index, name, volumes=(0.5, 0.5), mute=False):
        self.index, self.name, self.mute = index, name, mute
        self.values = list(volumes)

    @property
    def volume(self):
        return SimpleNamespace(
            values=self.values, value_flat=sum(self.values) / len(self.values)
        )


class _Pulse:
    """Connections to the server: `sinks`, the first one is the default."""

    sinks = []
    connections = []
    # of connecting
    errors = []

    def __init__(self, _name):
        self.connections.append(self)
        self.send, self.events = anyio.create_memory_object_stream(100)
        self.closed = False

    async def connect(self, timeout):
        assert timeout == pulse_volume.WidgetPulseVolume.CONNECT_TIMEOUT
        if self.errors and (error := self.errors.pop(0)) is not None:
            raise error

    def close(self):
        self.closed = True
        self.send.close()

    async def subscribe_events(self, *_facilities):
        async for event in self.events:
            yield event

    async def get_sink_by_name(self, name):
        for sink in self.sinks:
            if name in ("@DEFAULT_SINK@", sink.name):
                return sink
        raise PulseIndexError(name)

    async def sink_info(self, index):
        for sink in self.sinks:
            if sink.index == index:
                return sink
        raise PulseIndexError(index)

    async def volume_set(self, sink, volume):
        sink.values = list(volume.values)
        self.emit("change", sink.index)

    async def mute(self, sink, state):
        sink.mute = state
        self.emit("change", sink.index)

    # tests

    def emit(self, kind, index=0, facility="sink"):
        event = SimpleNamespace(facility=facility, t=kind, index=index)
        self.send.send_nowait(event)


@pytest.fixture
def run_volume(new_widget, monkeypatch):
    """Runs the widget during `scenario(widget, shown)`, `shown()` is the text
    of the volume, or `None` while the widget is hidden."""
    monkeypatch.setattr(pulse_volume, "Pulse", _Pulse)
    monkeypatch.setattr(pulse_volume.WidgetPulseVolume, "RECONNECT_DELAY", 0.01)
    for name in ("connections", "errors", "sinks"):
        monkeypatch.setattr(_Pulse, name, [])
    _Pulse.sinks.append(_Sink(1, "speakers"))

    def _run(scenario, options=""):
        widget = new_widget("pulse_volume", f'label = "{{percent}}"\n{options}')

        def _shown():
            if not widget._available:
                return None
            fields = widget._fields
            return f"{fields['percent']}{' muted' if fields['muted'] else ''}"

        async def _main():
            widget.res_mgr.loop.attach()
            async with anyio.create_task_group() as grp:
                grp.start_soon(widget.run)
                await anyio.wait_all_tasks_blocked()
                await scenario(widget, _shown)
                grp.cancel_scope.cancel()
            assert all(pulse.closed for pulse in _Pulse.connections)

        anyio.run(_main)
        return widget

    return _run


async def _until(condition):
    with anyio.fail_after(5):
        while not condition():
            await anyio.sleep(0.002)


@pytest.mark.display
def test_volume_changes(run_volume):
    sink = _Pulse.sinks[0]

    async def _scenario(widget, shown):
        assert shown() == "50"
        widget.requests.put(widget.vol_delta)
        await _until(lambda: shown() == "60")
        widget.requests.put(None)
        await _until(lambda: shown() == "60 muted")
        widget.requests.put(-0.45)
        await _until(lambda: shown() == "15 muted")
        assert sink.values == pytest.approx([0.15, 0.15])

        # raised elsewhere, above the limit
        sink.values, sink.mute = [1.3, 1.3], False
        _Pulse.connections[-1].emit("change", 1)
        await _until(lambda: shown() == "80")

        # of another sink, or of none
        _Pulse.connections[-1].emit("change", 7)
        # nothing to do: it is at the limit
        widget.requests.put(widget.vol_delta)
        await anyio.sleep(0.02)
        assert shown() == "80" and sink.values == [1.3, 1.3]

    run_volume(_scenario, "max_volume = 80")


@pytest.mark.display
def test_sinks_come_and_go(run_volume):
    speakers = _Pulse.sinks[0]

    async def _scenario(widget, shown):
        pulse = _Pulse.connections[-1]

        # another default sink
        headset = _Sink(2, "headset", [0.3])
        _Pulse.sinks.insert(0, headset)
        pulse.emit("change", facility="server")
        await _until(lambda: shown() == "30")

        # it is gone
        _Pulse.sinks[:] = []
        pulse.emit("remove", 2)
        await _until(lambda: shown() is None)
        # requests do nothing
        widget.requests.put(0.1)
        await anyio.sleep(0.02)

        _Pulse.sinks[:] = [speakers]
        pulse.emit("new", 1)
        await _until(lambda: shown() == "50")

    run_volume(_scenario)


@pytest.mark.display
def test_sink_that_vanishes_while_it_is_read(run_volume, monkeypatch):
    async def _scenario(_widget, shown):
        sinks = _Pulse.sinks.copy()
        _Pulse.sinks.clear()
        # the 'remove' event follows
        _Pulse.connections[-1].emit("change", 1)
        await anyio.sleep(0.02)
        assert shown() == "50"
        _Pulse.sinks[:] = sinks

    run_volume(_scenario)


@pytest.mark.display
def test_configured_sink(run_volume):
    _Pulse.sinks.append(_Sink(2, "headset", [0.2]))

    async def _scenario(_widget, shown):
        assert shown() == "20"

    run_volume(_scenario, 'sink_name = "headset"')


@pytest.mark.display
def test_sound_server_that_restarts(run_volume, caplog):
    async def _scenario(widget, shown):
        assert len(_Pulse.connections) == 3
        assert shown() == "50"

        _Pulse.errors.extend([TimeoutError()])
        # made while disconnected: it is stale
        _Pulse.connections[-1].send.close()
        await _until(lambda: shown() is None)
        widget.requests.put(0.4)
        await _until(lambda: shown() is not None)
        await anyio.sleep(0.02)
        assert shown() == "50"

    async def _wait(widget, shown):
        await _until(lambda: shown() is not None)
        await _scenario(widget, shown)

    # it starts after the bar
    _Pulse.errors.extend([PulseDisconnected(), ConnectionRefusedError()])
    run_volume(_wait)
    # once for each outage
    assert caplog.text.count("sound server is not available") == 2


@pytest.mark.display
def test_volume_actions(new_widget, monkeypatch):
    requests = []
    monkeypatch.setattr(
        pulse_volume, "RequestQueue", lambda _loop: SimpleNamespace(put=requests.append)
    )
    widget = new_widget("pulse_volume", "volume_delta = 5")

    for controller in list(widget.observe_controllers()):
        if hasattr(controller, "get_button"):
            assert controller.get_button() == 3
            controller.emit("pressed", 1, 0.0, 0.0)
        else:
            controller.emit("scroll", 0.0, -1.0)
            controller.emit("scroll", 0.0, 1.0)

    assert sorted(requests, key=str) == sorted([None, 0.05, -0.05], key=str)


@pytest.mark.display
def test_muted_ramp(new_widget):
    widget = new_widget(
        "pulse_volume", 'max_volume = 150\nramp = ["muted", "low", "high"]'
    )
    assert [widget.ramp_index(level) for level in (-1, 0, 74, 75, 150)] == [
        0,
        1,
        1,
        2,
        2,
    ]


@pytest.mark.display
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('max_volume = "loud"', "'max_volume' must be a number"),
        ("volume_delta = 0", "'volume_delta' must be a number in 0.1..100"),
    ],
)
def test_invalid_volume_options(new_widget, options, message):
    from mehbar.exceptions import BarConfigError

    with pytest.raises(BarConfigError, match=message):
        new_widget("pulse_volume", options)


@pytest.mark.display
def test_many_events_are_handled_once(run_volume):
    async def _scenario(_widget, shown):
        _Pulse.sinks[0].values = [0.9]
        # e.g. while a volume slider is moved
        for _ in range(20):
            _Pulse.connections[-1].emit("change", 1)
        await _until(lambda: shown() == "90")

    run_volume(_scenario)
