import logging
import re
from dataclasses import dataclass

from gi.repository import Gdk, Gtk  # type: ignore
from i3ipc import Event, WorkspaceEvent

from mehbar.exceptions import BarConfigError
from mehbar.resource_manager import ResourceManager
from mehbar.tools import number_option
from mehbar.widget import (
    BarWidget,
    HorizontalScroller,
    IdleUpdater,
    RewriteMixin,
    WidgetBase,
)

from ._i3 import I3Connection, I3WidgetMixin


@dataclass(frozen=True)
class WorkspaceState:
    name: str
    num: int
    label: str
    exists: bool = True
    focused: bool = False
    visible: bool = False
    urgent: bool = False
    previous: bool = False

    @property
    def ramp_level(self) -> int:
        """Ramp entries are for: empty, normal, focused, urgent."""
        if self.urgent:
            return 3
        if self.focused:
            return 2
        return 1 if self.exists else 0

    @property
    def css_classes(self) -> dict[str, bool]:
        return {
            "focused": self.focused,
            "visible": self.visible,
            "urgent": self.urgent,
            "previous": self.previous,
            "empty": not self.exists,
        }


class I3WorkspaceButton(WidgetBase):
    def __init__(self, parent: "WidgetI3Workspaces"):
        super().__init__(
            "",
            parent.res_mgr,
            {"label": parent.button_label, "ramp": parent.button_ramp},
        )

        self.add_css_class("i3-workspace")

        # unless there is an 'onclick' command for it
        if Gdk.BUTTON_PRIMARY not in parent.command_buttons:
            self.onclick_call(
                Gdk.BUTTON_PRIMARY,
                lambda: self.run_soon(parent.switch_to, self.widget_name),
            )

    RAMP_BY_STATE = True

    def update(self, state: WorkspaceState):
        """Must be called from GTK main thread."""
        if state.name != self.widget_name:
            self.widget_name = state.name
            self.set_name(state.name)

        self.apply_content(
            self.get_content(state.ramp_level, name=state.label, num=state.num)
        )

        for css_class, enabled in state.css_classes.items():
            if enabled:
                self.add_css_class(css_class)
            else:
                self.remove_css_class(css_class)


class WidgetI3Workspaces(I3WidgetMixin, RewriteMixin, BarWidget):
    """Shows workspace buttons. Button labels are formatted using `label`
    with `name` (rewritten) and `num` fields, ramp entries are for workspace
    states: empty, normal, focused, urgent. Workspaces listed in
    `always_show` are shown even if they do not exist."""

    MAX_WORKSPACE_CNT = 20
    DEFAULT_MAX_WORKSPACES = 10

    TYPE = "i3_workspaces"

    RE_NUM = re.compile(r"^(\d+)")

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        always_show = self.cfg.get("always_show") or []

        if not isinstance(always_show, list):
            raise BarConfigError("'always_show' must be a list of workspace names")

        self.always_show = [str(ws_name) for ws_name in always_show]

        self.max_workspaces = int(
            number_option(
                self.cfg,
                "max_workspaces",
                self.DEFAULT_MAX_WORKSPACES,
                1,
                self.MAX_WORKSPACE_CNT,
                clamp=True,
            )
        )

        self.button_label = self.cfg.get("label", "{name}")
        self.button_ramp = self.cfg.get("ramp") or []

        self.box = Gtk.Box.new(Gtk.Orientation.HORIZONTAL, 0)
        self.scroller = HorizontalScroller.from_options(
            self.box, self.cfg, self.guard, wheel=not self.has_scroll_command
        )
        self.viewport = self.scroller.viewport
        self.append(self.scroller)

        # GTK main thread only
        self._buttons: dict[str, I3WorkspaceButton] = {}
        # of removed workspaces, reused for new ones: event controllers keep
        # their button alive, and without them Python might free the button on
        # the event loop thread
        self._spare_buttons: list[I3WorkspaceButton] = []
        # the first one is made here, it reports e.g. an invalid label
        self._spare_buttons.append(I3WorkspaceButton(self))
        self._updater = IdleUpdater(self.guard(self._apply_states))

        # event loop thread only
        self._i3_conn = None
        # the previously focused workspace
        self._prev_focus: str | None = None
        self._prev_focus_id: int | None = None
        self._refresh_seq = 0
        self._too_many_logged = False

    def _num_for_name(self, ws_name: str) -> int:
        match = self.RE_NUM.match(ws_name)
        return int(match.group(1)) if match else -1

    # Event loop thread

    async def switch_to(self, ws_name: str):
        i3_conn, _ = await self.res_mgr.get_i3_connection_async()
        escaped = ws_name.replace("\\", "\\\\").replace('"', '\\"')
        await i3_conn.command(f'workspace "{escaped}"')

    async def _refresh(self):
        self._refresh_seq += 1
        seq = self._refresh_seq

        workspaces = await self._i3_conn.get_workspaces()

        # a later refresh has finished first
        if seq != self._refresh_seq:
            return

        states = {}

        for ws in workspaces:
            states[ws.name] = WorkspaceState(
                ws.name,
                ws.num,
                self.rewrite(ws.name),
                focused=ws.focused,
                visible=ws.visible and not ws.focused,
                urgent=ws.urgent,
                previous=ws.name == self._prev_focus and not ws.focused,
            )

        for ws_name in self.always_show:
            if ws_name not in states:
                states[ws_name] = WorkspaceState(
                    ws_name,
                    self._num_for_name(ws_name),
                    self.rewrite(ws_name),
                    exists=False,
                    previous=ws_name == self._prev_focus,
                )

        # numbered workspaces first, like i3 does
        def _order(state: WorkspaceState):
            return (state.num < 0, state.num, state.name)

        ordered = sorted(states.values(), key=_order)

        if len(ordered) > self.max_workspaces:
            if not self._too_many_logged:
                self._too_many_logged = True
                logging.warning(
                    "widget '%s': showing only %d workspaces",
                    self.widget_name,
                    self.max_workspaces,
                )
            # the focused and urgent workspaces are always shown
            shown = [s for s in ordered if s.focused or s.urgent]
            shown += [s for s in ordered if s not in shown][
                : max(self.max_workspaces - len(shown), 0)
            ]
            ordered = sorted(shown, key=_order)

        self._updater.submit(tuple(ordered))

    async def i3_start(self, conn: I3Connection):
        self._i3_conn = conn

        async def _callback_workspace(event: WorkspaceEvent):
            if event.change == "focus" and event.old is not None:
                self._prev_focus = event.old.name
                self._prev_focus_id = event.old.id
            elif event.change == "rename" and event.current is not None:
                # the event does not have the old name
                if event.current.id == self._prev_focus_id:
                    self._prev_focus = event.current.name
            await self._refresh()

        self.i3_on(conn, Event.WORKSPACE, _callback_workspace)

        await self._refresh()

    # GTK main thread

    def _apply_states(self, states: tuple[WorkspaceState, ...]):
        wanted = {state.name for state in states}

        for ws_name in list(self._buttons):
            if ws_name not in wanted:
                button = self._buttons.pop(ws_name)
                self.box.remove(button)
                self._spare_buttons.append(button)

        prev_button = None
        focused_button = None

        for state in states:
            if (button := self._buttons.get(state.name)) is None:
                if self._spare_buttons:
                    button = self._spare_buttons.pop()
                else:
                    button = I3WorkspaceButton(self)

                self._buttons[state.name] = button
                self.box.insert_child_after(button, prev_button)
            elif button.get_prev_sibling() is not prev_button:
                self.box.reorder_child_after(button, prev_button)

            button.update(state)

            if state.focused:
                focused_button = button

            prev_button = button

        if self.viewport is not None and focused_button is not None:
            self.viewport.scroll_to(focused_button, None)
