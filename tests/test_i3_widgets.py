import json

import anyio
import pytest

pytest.importorskip("i3ipc")

from i3ipc import events  # noqa: E402

from mehbar._widgets._i3 import I3Connection  # noqa: E402

pytestmark = pytest.mark.display


class _Sway(I3Connection):
    """A connection that is not connected: replies are `replies`, events are
    emitted by `emit()`."""

    EVENTS = {
        "window": lambda data, conn: events.WindowEvent(data, conn),
        "workspace": lambda data, conn: events.WorkspaceEvent(data, conn),
        "mode": lambda data, _conn: events.ModeEvent(data),
        "input": lambda data, _conn: events.InputEvent(data),
    }

    def __init__(self, **replies):
        super().__init__()
        self.replies = replies
        # replies wait for it, if it is set
        self.hold: anyio.Event | None = None

    async def subscribe(self, events, force=False):
        pass

    async def _message(self, message_type, payload=""):
        # the state at the time of the request
        reply = json.dumps(self.replies[message_type.name]).encode()
        if self.hold is not None:
            await self.hold.wait()
        return reply

    async def emit(self, name, **data):
        self._pubsub.emit(name, self.EVENTS[name](data, self))
        await anyio.wait_all_tasks_blocked()

    async def release(self):
        self.hold.set()
        self.hold = None
        await anyio.wait_all_tasks_blocked()


@pytest.fixture
def run_widget(make_res_mgr):
    """Runs a widget connected to `sway` during `scenario(shown)`, `shown` is
    updated with its fields and `visible`."""

    def _run(cls, sway, scenario, options=""):
        res_mgr = make_res_mgr(f'[start.w]\ntype = "{cls.TYPE}"\n{options}')
        widget = cls("w", res_mgr)
        shown = {}
        widget.set_new_content_i = lambda *_, **fields: shown.update(fields)
        widget.set_visible_i = lambda state: shown.update(visible=state)

        async def _main():
            lost = anyio.Event()

            async def _get_connection():
                return sway, lost

            res_mgr.get_i3_connection_async = _get_connection

            async with anyio.create_task_group() as grp:
                grp.start_soon(widget.run)
                await anyio.wait_all_tasks_blocked()
                await scenario(shown)
                grp.cancel_scope.cancel()

        anyio.run(_main)

    return _run


def _con(name, type_="con", focused=False, nodes=(), floating=(), id_=1):
    return {
        "id": id_,
        "name": name,
        "rect": {"x": 0, "y": 0, "width": 1, "height": 1},
        "type": type_,
        "focused": focused,
        "nodes": list(nodes),
        "floating_nodes": list(floating),
    }


def _tree(*nodes):
    return _con("root", "root", nodes=nodes)


# Window title


def test_window_title_follows_the_focus(run_widget):
    from mehbar._widgets.i3_window import WidgetI3Window

    sway = _Sway(GET_TREE=_tree(_con("first", focused=True)))

    async def _scenario(shown):
        assert shown == {"title": "first", "visible": True}

        await sway.emit("window", change="focus", container=_con("second"))
        assert shown["title"] == "second"

        await sway.emit("window", change="title", container=_con("other"))
        assert shown["title"] == "second"
        renamed = _con("renamed", focused=True)
        await sway.emit("window", change="title", container=renamed)
        assert shown["title"] == "renamed"

        # the last window is closed, the workspace has the focus
        sway.replies["GET_TREE"] = _tree(_con("1", "workspace", focused=True))
        await sway.emit("window", change="close", container=renamed)
        assert shown == {"title": "", "visible": False}

        # to a workspace with a window
        sway.replies["GET_TREE"] = _tree(_con("third", focused=True))
        await sway.emit("workspace", change="focus", current=_con("2", "workspace"))
        assert shown == {"title": "third", "visible": True}

    run_widget(WidgetI3Window, sway, _scenario, "always_show = false")


def test_window_title_ignores_outdated_replies(run_widget):
    from mehbar._widgets.i3_window import WidgetI3Window

    sway = _Sway(GET_TREE=_tree(_con("old", focused=True)))

    async def _scenario(shown):
        # the window is focused after sway has replied
        sway.hold = anyio.Event()
        await sway.emit("window", change="close", container=_con("closed"))
        await sway.emit("window", change="focus", container=_con("new"))
        await sway.release()
        assert shown["title"] == "new"

        # of two requests, the later one counts
        sway.hold = first = anyio.Event()
        await sway.emit("window", change="close", container=_con("closed"))
        sway.hold = anyio.Event()
        sway.replies["GET_TREE"] = _tree(_con("newer", focused=True))
        await sway.emit("window", change="move", container=_con("moved"))
        await sway.release()
        first.set()
        await anyio.wait_all_tasks_blocked()
        assert shown["title"] == "newer"

    run_widget(WidgetI3Window, sway, _scenario)


# Binding mode


def test_mode(run_widget):
    from mehbar._widgets.i3_mode import WidgetI3Mode

    sway = _Sway()

    async def _scenario(shown):
        assert shown == {"mode": "default", "visible": False}

        await sway.emit("mode", change="resize", pango_markup=False)
        assert shown == {"mode": "resize", "visible": True}

        # other workspace events do not matter
        await sway.emit("workspace", change="init", current=_con("2", "workspace"))
        assert shown["mode"] == "resize"

        # there is no mode event
        await sway.emit("workspace", change="reload", current=None, old=None)
        assert shown == {"mode": "default", "visible": False}

    run_widget(WidgetI3Mode, sway, _scenario, "always_show = false")


# Scratchpad


def test_scratchpad_count(run_widget):
    from mehbar._widgets.i3_scratchpad import WidgetI3Scratchpad

    def _scratchpad(*windows):
        scratch = _con("__i3_scratch", "workspace", floating=windows)
        return _tree(_con("__i3", "output", nodes=[scratch]))

    sway = _Sway(GET_TREE=_scratchpad())

    async def _scenario(shown):
        assert shown == {"count": 0, "visible": False}

        sway.replies["GET_TREE"] = _scratchpad(_con("a"), _con("b", id_=2))
        await sway.emit("window", change="move", container=_con("b"))
        assert shown == {"count": 2, "visible": True}

    run_widget(WidgetI3Scratchpad, sway, _scenario, "always_show = false")


# Keyboard layout


def _keyboard(identifier, layout):
    return {
        "identifier": identifier,
        "name": identifier,
        "type": "keyboard",
        "xkb_active_layout_name": layout,
    }


MOUSE = {"identifier": "mouse", "name": "mouse", "type": "pointer"}


def test_keyboard_layout(run_widget):
    from mehbar._widgets.i3_keyboard import WidgetI3KeyboardLayout

    sway = _Sway(GET_INPUTS=[MOUSE, _keyboard("a", "English"), _keyboard("b", "Czech")])

    async def _switch(name, layout, change="xkb_layout"):
        await sway.emit("input", change=change, input=_keyboard(name, layout))

    async def _scenario(shown):
        assert shown["layout"] == "English"

        await _switch("a", "German")
        assert shown["layout"] == "German"
        await sway.emit("input", change="libinput_config", input=MOUSE)

        # others do not hide it: plugged in, configured, or removed
        for change in ("added", "xkb_keymap", "removed"):
            await _switch("c", "French", change)
            assert shown["layout"] == "German"

        # the configuration was changed
        await _switch("a", "Austrian", "xkb_keymap")
        assert shown["layout"] == "Austrian"

        # until another one is used
        await _switch("b", "Slovak")
        assert shown["layout"] == "Slovak"

        sway.replies["GET_INPUTS"] = [_keyboard("d", "Dutch"), _keyboard("a", "German")]
        await _switch("b", "Slovak", "removed")
        assert shown["layout"] == "Dutch"

        # no keyboard is left, the next one is shown
        sway.replies["GET_INPUTS"] = [MOUSE]
        await _switch("d", "Dutch", "removed")
        await _switch("e", "Polish", "added")
        assert shown["layout"] == "Polish"

    run_widget(WidgetI3KeyboardLayout, sway, _scenario)


def test_keyboard_with_several_interfaces(run_widget):
    from mehbar._widgets.i3_keyboard import WidgetI3KeyboardLayout

    sway = _Sway(GET_INPUTS=[_keyboard("a", "English")])

    async def _scenario(shown):
        await sway.emit("input", change="xkb_layout", input=_keyboard("b", "German"))

        # one of two interfaces with the same identifier is removed
        sway.replies["GET_INPUTS"].append(_keyboard("b", "German"))
        await sway.emit("input", change="removed", input=_keyboard("b", "English"))
        assert shown["layout"] == "German"

        # the layout is switched after sway has replied
        sway.hold = anyio.Event()
        await sway.emit("input", change="removed", input=_keyboard("b", "German"))
        await sway.emit("input", change="xkb_layout", input=_keyboard("a", "Czech"))
        await sway.release()
        assert shown["layout"] == "Czech"

    run_widget(WidgetI3KeyboardLayout, sway, _scenario)


# Workspaces


def test_renamed_workspace_stays_the_previous_one(run_widget):
    from mehbar._widgets.i3_workspaces import WidgetI3Workspaces

    def _workspaces(**names):
        return [
            {
                "id": id_,
                "name": name,
                "num": -1,
                "focused": focused,
                "visible": focused,
                "urgent": False,
            }
            for name, (id_, focused) in names.items()
        ]

    sway = _Sway(GET_WORKSPACES=_workspaces(web=(1, True)))
    submitted = []

    class _Widget(WidgetI3Workspaces):
        def __init__(self, *args):
            super().__init__(*args)
            self._updater.submit = submitted.append

    def _previous():
        return [state.name for state in submitted[-1] if state.previous]

    async def _scenario(_shown):
        web, mail = _con("web", "workspace"), _con("mail", "workspace", id_=2)
        sway.replies["GET_WORKSPACES"] = _workspaces(web=(1, False), mail=(2, True))
        await sway.emit("workspace", change="focus", current=mail, old=web)
        assert _previous() == ["web"]

        sway.replies["GET_WORKSPACES"] = _workspaces(www=(1, False), mail=(2, True))
        await sway.emit(
            "workspace", change="rename", current=_con("www", "workspace"), old=None
        )
        assert _previous() == ["www"]

        # not the previous one
        sway.replies["GET_WORKSPACES"] = _workspaces(www=(1, False), post=(2, True))
        await sway.emit(
            "workspace", change="rename", current=_con("post", "workspace", id_=2)
        )
        assert _previous() == ["www"]

    run_widget(_Widget, sway, _scenario)


# Connections


@pytest.fixture
def window_widget(new_widget, monkeypatch):
    """A window title widget and what it shows. `connect(reply, ...)` sets the
    replies of attempts to connect: connections or errors."""
    from mehbar._widgets.i3_window import WidgetI3Window

    monkeypatch.setattr(WidgetI3Window, "I3_RECONNECT_DELAY", 0)
    widget = new_widget("i3_window", 'label = "{title}"')
    widget.titles, widget.lost, widget.dropped = [], [], []
    widget.set_new_content_i = lambda *_, **fields: widget.titles.append(
        fields["title"]
    )

    def _connect(*replies):
        replies = list(replies)

        async def _get():
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            widget.lost.append(anyio.Event())
            return reply, widget.lost[-1]

        widget.res_mgr.get_i3_connection_async = _get

    def _drop(conn, _reason=None):
        widget.dropped.append(conn)
        widget.lost[-1].set()

    widget.res_mgr.drop_i3_connection = _drop
    widget.connect_to = _connect
    return widget


def test_widget_reconnects(window_widget):
    first = _Sway(GET_TREE=_tree(_con("first", focused=True)))
    second = _Sway(GET_TREE=_tree(_con("second", focused=True)))
    # while i3 restarts
    window_widget.connect_to(first, ConnectionRefusedError(), second)

    async def _main():
        async with anyio.create_task_group() as grp:
            grp.start_soon(window_widget.run)
            await anyio.wait_all_tasks_blocked()
            assert window_widget.titles == ["first"]

            window_widget.lost[0].set()
            with anyio.fail_after(5):
                while len(window_widget.titles) < 2:
                    await anyio.sleep(0)
            await anyio.wait_all_tasks_blocked()

            # handlers of the first one are gone
            await first.emit("window", change="focus", container=_con("old"))
            assert window_widget.titles == ["first", "second"]
            await second.emit("window", change="focus", container=_con("new"))
            assert window_widget.titles[-1] == "new"
            grp.cancel_scope.cancel()

    anyio.run(_main)


def test_connection_that_breaks_during_a_request(window_widget):
    broken = _Sway()

    async def _fail(*_):
        raise ConnectionError("sway did not reply")

    broken._message = _fail
    good = _Sway(GET_TREE=_tree(_con("good", focused=True)))
    window_widget.connect_to(broken, good, good)

    async def _main():
        async with anyio.create_task_group() as grp:
            grp.start_soon(window_widget.run)
            with anyio.fail_after(5):
                while not window_widget.titles:
                    await anyio.sleep(0)
            await anyio.wait_all_tasks_blocked()
            assert window_widget.dropped == [broken]

            # in a handler of an event
            message = good._message

            async def _fail_once(*_):
                good._message = message
                raise ConnectionError("sway did not reply")

            good._message = _fail_once
            await good.emit("window", change="close", container=_con("x"))
            assert window_widget.dropped == [broken, good]
            assert window_widget.titles == ["good", "good"]
            grp.cancel_scope.cancel()

    anyio.run(_main)


def test_failing_handler_disables_the_widget(window_widget):
    sway = _Sway(GET_TREE=_tree(_con("first", focused=True)))
    window_widget.connect_to(sway)
    window_widget.set_new_content_i = lambda *_, **fields: fields["title"].index("f")

    async def _emit():
        await anyio.wait_all_tasks_blocked()
        await sway.emit("window", change="focus", container=_con("bad"))

    async def _main():
        async with anyio.create_task_group() as grp:
            grp.start_soon(_emit)
            await window_widget.run()

    with pytest.raises(ExceptionGroup) as info:
        anyio.run(_main)
    assert info.group_contains(ValueError, match="substring not found")


def test_widget_without_i3(window_widget, caplog):
    caplog.set_level("INFO")
    window_widget.connect_to(FileNotFoundError())
    anyio.run(window_widget.run)
    assert not window_widget._available
    assert "i3/sway is not running" in caplog.text

    window_widget.connect_to(PermissionError("denied"))
    with pytest.raises(PermissionError):
        anyio.run(window_widget.run)
