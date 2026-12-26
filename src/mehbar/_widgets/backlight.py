import logging
from functools import partial

import anyio
from anyio.abc import ObjectReceiveStream

from mehbar.exceptions import BarConfigError
from mehbar.resource_manager import ResourceManager
from mehbar.tools import number_option
from mehbar.widget import RequestQueue, WidgetBase

from ._backlight import BacklightACPI, BacklightDDCCI, BacklightInterface


class WidgetBacklight(WidgetBase):
    """Shows and, on scroll, changes the display brightness in percent. The
    widget is hidden while the display does not respond, e.g. it is off."""

    DRIVERS = {"acpi": BacklightACPI, "ddcci": BacklightDDCCI}
    TYPE = "backlight"
    # until the display is tried again, if there is no interval
    RETRY_DELAY = 10

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        driver = self.cfg.get("driver")
        device = self.cfg.get("device")

        if driver is None:
            raise BarConfigError("no driver specified in configuration")

        if driver not in self.DRIVERS:
            drivers = ", ".join([f"'{s}'" for s in self.DRIVERS.keys()])
            raise BarConfigError(f"{driver}: unknown driver, not one of: {drivers}.")

        self.driver = self.DRIVERS[driver](device)

        # percent
        self.step = number_option(self.cfg, "step", 1, 1, 100, clamp=True)

        # brightness changes by a delta, 0 refreshes
        self.requests = RequestQueue(res_mgr.loop)

        self.onscroll_call(
            partial(self.requests.put, self.step),
            partial(self.requests.put, -self.step),
        )

    async def _poll(self):
        while await self.sleep_interval():
            self.requests.put(0)

    async def _consume(
        self, driver: BacklightInterface, rstream: ObjectReceiveStream[int]
    ):
        seen = False
        failing = False

        async with rstream:
            async for delta in rstream:
                try:
                    if failing:
                        await driver.reopen()

                    if delta == 0:
                        level = await driver.get_level()
                    else:
                        level = await driver.change_level(delta)
                except (OSError, ValueError) as ex:
                    # a device that never worked disables the widget
                    if not seen:
                        raise
                    if not failing:
                        failing = True
                        logging.warning(
                            "widget '%s': no response from the display: %s",
                            self.widget_name,
                            ex,
                        )
                    self.set_available_i(False)

                    if not self.interval:
                        await anyio.sleep(self.RETRY_DELAY)
                        self.requests.put(0)
                    continue

                seen = True
                failing = False
                self.set_available_i(True)

                percent = round(max(0, min(level, 100)))
                self.set_new_content_i(percent, percent=percent)

    async def run(self):
        with self.requests.receive() as rstream:
            async with self.driver as driver, anyio.create_task_group() as grp:
                grp.start_soon(self._poll)
                grp.start_soon(self._consume, driver, rstream)
