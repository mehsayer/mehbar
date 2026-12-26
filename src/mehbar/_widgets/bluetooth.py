import anyio

from mehbar.resource_manager import ResourceManager
from mehbar.widget import RequestQueue, WidgetBase

from ._bluetooth import BluetoothInfo, BluetoothStatus, BluezBackend
from ._dbus_facade import DBusUnavailable


class WidgetBluetoothStatus(WidgetBase):
    """Shows Bluetooth status, updated on BlueZ D-Bus signals. Ramp entries
    are for the status: off, on, connected. If the interval is set, the
    status is polled as well."""

    TYPE = "bluetooth-status"
    RAMP_BY_STATE = True

    # coalesce bursts of signals, e.g. when a device connects
    DEBOUNCE = 0.2
    # while the system bus is restarting
    RECONNECT_DELAY = 2.0

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        self.backend = BluezBackend()
        # to query the status
        self.requests = RequestQueue(res_mgr.loop, size=1)

    def _show(self, info: BluetoothInfo):
        self.set_new_content_i(
            int(info.status),
            status=info.status.name.lower(),
            name=info.name,
            alias=info.alias,
            battery_percent=info.battery_percent,
            volume_percent=info.volume_percent,
        )

    def _changed(self, *_):
        self.requests.put(None)

    async def _poll(self):
        # the first iteration does not sleep, the status is queried anyway
        await self.sleep_interval()

        while await self.sleep_interval():
            self.requests.put(None)

    async def run(self):
        bus = None
        sub_ids: list[int] = []
        closed_id = 0

        with self.requests.receive() as requests:
            try:
                async with anyio.create_task_group() as grp:
                    grp.start_soon(self._poll)

                    while True:
                        try:
                            # connects, also after the bus was restarted, which blocks
                            new_bus = await anyio.to_thread.run_sync(
                                lambda: self.backend.bus
                            )
                        except DBusUnavailable:
                            if bus is None:
                                raise
                            self._show(BluetoothInfo(BluetoothStatus.OFF))
                            await anyio.sleep(self.RECONNECT_DELAY)
                            continue

                        if new_bus is not bus:
                            # subscriptions are lost with the connection
                            if bus is not None:
                                bus.disconnect(closed_id)
                                self.backend.unsubscribe(sub_ids)

                            bus = new_bus
                            closed_id = bus.connect("closed", self._changed)
                            sub_ids = self.backend.subscribe(self._changed)

                            # before the handler was connected
                            if bus.is_closed():
                                continue

                        self._show(
                            await anyio.to_thread.run_sync(self.backend.get_info)
                        )

                        await requests.receive()
                        await anyio.sleep(self.DEBOUNCE)
            finally:
                if bus is not None:
                    bus.disconnect(closed_id)
                    self.backend.unsubscribe(sub_ids)
