import asyncio
from types import SimpleNamespace

import anyio
import pytest

pulse_volume = pytest.importorskip(
    "mehbar._widgets.pulse_volume", exc_type=(ImportError, OSError)
)

from pulsectl import (  # noqa: E402
    PulseDisconnected,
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
