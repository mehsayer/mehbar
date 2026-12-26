from i3ipc import Event, InputEvent, InputReply

from mehbar.resource_manager import ResourceManager
from mehbar.widget import RewriteMixin, WidgetBase

from ._i3 import I3Connection, I3WidgetMixin


class WidgetI3KeyboardLayout(I3WidgetMixin, RewriteMixin, WidgetBase):
    """Shows the layout of the keyboard whose layout was switched last, of
    the first one until then. Each keyboard has a layout of its own, and
    devices like power buttons are keyboards too. Sway only."""

    TYPE = "i3_kblayout"

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        # event loop thread only
        # the shown keyboard, identifiers may be shared by several ones
        self._keyboard: str | None = None
        # of the latest update or request
        self._seq = 0

    @staticmethod
    def _has_layout(device: InputReply) -> bool:
        return device.type == "keyboard" and bool(device.xkb_active_layout_name)

    def _show_layout(self, keyboard: InputReply):
        self._seq += 1
        self._keyboard = keyboard.identifier
        self.set_new_content_i(layout=self.rewrite(keyboard.xkb_active_layout_name))

    async def i3_start(self, conn: I3Connection):
        async def _show_current():
            self._seq += 1
            seq = self._seq
            keyboards = [
                dev for dev in await conn.get_inputs() if self._has_layout(dev)
            ]

            # an event that arrived meanwhile is newer
            if seq != self._seq:
                return

            if keyboards:
                # the first one, if the shown keyboard is gone
                self._show_layout(
                    min(keyboards, key=lambda dev: dev.identifier != self._keyboard)
                )
            else:
                self._keyboard = None

        async def _callback_input(event: InputEvent):
            if not self._has_layout(event.input):
                return

            is_shown = self._keyboard in (None, event.input.identifier)

            if event.change == "removed":
                if is_shown:
                    await _show_current()
            elif event.change == "xkb_layout" or is_shown:
                self._show_layout(event.input)

        self.i3_on(conn, Event.INPUT, _callback_input)

        await _show_current()
