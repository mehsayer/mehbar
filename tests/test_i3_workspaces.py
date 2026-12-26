from types import SimpleNamespace

import anyio
import pytest

pytest.importorskip("i3ipc")

pytestmark = pytest.mark.display


def _workspace(num, focused=False, urgent=False):
    return SimpleNamespace(
        name=str(num), num=num, focused=focused, visible=focused, urgent=urgent
    )


class _Connection:
    def __init__(self, workspaces):
        self.workspaces = workspaces

    async def get_workspaces(self):
        return self.workspaces


def _shown(make_res_mgr, workspaces, options=""):
    from mehbar._widgets.i3_workspaces import WidgetI3Workspaces

    res_mgr = make_res_mgr(f'[start.ws]\ntype = "i3_workspaces"\n{options}')
    widget = WidgetI3Workspaces("ws", res_mgr)

    submitted = []
    widget._updater.submit = submitted.append
    widget._i3_conn = _Connection(workspaces)

    anyio.run(widget._refresh)

    return [state.name for state in submitted[-1]]


def test_workspaces_are_ordered_by_number(make_res_mgr):
    workspaces = [_workspace(3), _workspace(1, focused=True), _workspace(2)]
    assert _shown(make_res_mgr, workspaces) == ["1", "2", "3"]


def test_focused_and_urgent_workspaces_are_never_cut(make_res_mgr):
    workspaces = [_workspace(n) for n in range(1, 10)]
    workspaces[8] = _workspace(9, focused=True)
    workspaces[6] = _workspace(7, urgent=True)

    shown = _shown(make_res_mgr, workspaces, "max_workspaces = 4")

    assert shown == ["1", "2", "7", "9"]


def test_buttons_are_reused(make_res_mgr, monkeypatch):
    """Removed ones would never be freed."""
    from mehbar._widgets import i3_workspaces

    created = []
    init = i3_workspaces.I3WorkspaceButton.__init__

    def _init(self, *args):
        created.append(self)
        init(self, *args)

    monkeypatch.setattr(i3_workspaces.I3WorkspaceButton, "__init__", _init)
    res_mgr = make_res_mgr('[start.ws]\ntype = "i3_workspaces"')
    widget = i3_workspaces.WidgetI3Workspaces("ws", res_mgr)
    State = i3_workspaces.WorkspaceState

    for num in range(2, 50):
        widget._apply_states(
            (State("1", 1, "one"), State(str(num), num, f"label {num}", urgent=num < 9))
        )

    assert len(created) == 2

    first, second = widget._buttons.values()
    assert (first.get_name(), second.get_name()) == ("1", "49")
    assert second.label.get_label() == "label 49"
    assert not second.has_css_class("urgent")
    assert first.get_next_sibling() is second and second.get_next_sibling() is None

    # it switches to its current workspace
    calls = []
    second.run_soon = lambda *args: calls.append(args)
    (click,) = second.observe_controllers()
    click.emit("pressed", 1, 0, 0)
    assert calls == [(widget.switch_to, "49")]


@pytest.fixture
def widget(new_widget):
    def _new(options=""):
        return new_widget("i3_workspaces", options)

    return _new


def _state(num, **kwargs):
    from mehbar._widgets.i3_workspaces import WorkspaceState

    return WorkspaceState(str(num), num, str(num), **kwargs)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('always_show = "1"', "'always_show' must be a list"),
        ('max_workspaces = "5"', "'max_workspaces' must be a number"),
        # reported when the bar starts, not once there is a workspace
        ('label = "{"', "invalid format"),
        ("scroll_width = 'a'", "'scroll_width' must be a number"),
    ],
)
def test_invalid_options(widget, options, message):
    from mehbar.exceptions import BarConfigError

    with pytest.raises(BarConfigError, match=message):
        widget(options)


def test_button_states(widget):
    ws = widget(
        'ramp = ["empty", "normal", "focused", "urgent"]\nlabel = "{ramp} {num}"'
    )
    states = (
        _state(1, exists=False),
        _state(2, visible=True),
        _state(3, focused=True),
        _state(4, urgent=True, previous=True),
    )
    ws._apply_states(states)

    buttons = ws._buttons.values()
    labels = [button.label.get_label() for button in buttons]
    assert labels == ["empty 1", "normal 2", "focused 3", "urgent 4"]
    names = ("empty", "visible", "focused", "urgent", "previous")
    classes = [[n for n in names if button.has_css_class(n)] for button in buttons]
    assert classes == [["empty"], ["visible"], ["focused"], ["urgent", "previous"]]


def test_buttons_are_reordered(widget):
    ws = widget()
    ws._apply_states((_state(1), _state(2), _state(3)))
    ws._apply_states((_state(3), _state(1)))

    names, child = [], ws.box.get_first_child()
    while child is not None:
        names.append(child.get_name())
        child = child.get_next_sibling()
    assert names == ["3", "1"]


def test_focused_button_is_scrolled_to(widget):
    ws = widget("scroll_width = 50")
    scrolled = []
    ws.viewport = SimpleNamespace(scroll_to=lambda child, _info: scrolled.append(child))
    ws._apply_states((_state(1), _state(2, focused=True)))
    assert scrolled == [ws._buttons["2"]]


def test_shown_workspaces_without_windows(make_res_mgr):
    options = 'always_show = ["1", "2: web", "mail"]\nrewrite = {"mail" = "M"}'
    workspaces = [_workspace(1, focused=True), _workspace(5)]
    assert _shown(make_res_mgr, workspaces, options) == ["1", "2: web", "5", "mail"]


def test_too_many_workspaces_are_reported_once(widget, caplog):
    ws = widget("max_workspaces = 1")
    ws._i3_conn = _Connection([_workspace(n) for n in range(3)])

    async def _refresh():
        await ws._refresh()
        await ws._refresh()

    anyio.run(_refresh)
    assert caplog.text.count("showing only 1 workspaces") == 1


def test_outdated_replies_are_ignored(widget):
    ws = widget()
    submitted = []
    ws._updater.submit = submitted.append
    waiting = anyio.Event()

    class _Slow(_Connection):
        async def get_workspaces(self):
            reply, self.workspaces = self.workspaces, [_workspace(2)]
            if reply[0].num == 1:
                await waiting.wait()
            return reply

    async def _main():
        ws._i3_conn = _Slow([_workspace(1)])
        async with anyio.create_task_group() as grp:
            grp.start_soon(ws._refresh)
            await anyio.wait_all_tasks_blocked()
            await ws._refresh()
            waiting.set()

    anyio.run(_main)
    assert [[state.name for state in states] for states in submitted] == [["2"]]


def test_switching(widget):
    ws = widget()
    commands = []

    async def _command(command):
        commands.append(command)

    async def _get():
        return SimpleNamespace(command=_command), None

    ws.res_mgr.get_i3_connection_async = _get
    anyio.run(ws.switch_to, 'a "b" \\c')
    assert commands == ['workspace "a \\"b\\" \\\\c"']


def test_command_replaces_switching(widget):
    ws = widget('onclick = ["true"]\nonscroll = ["true", "true"]\nscroll_width = 50')
    ws._apply_states((_state(1),))
    (button,) = ws._buttons.values()
    # the click is for the widget
    assert not list(button.observe_controllers())

    # its other buttons do not matter
    ws = widget('onclick = ["", "", "true"]')
    ws._apply_states((_state(1),))
    (button,) = ws._buttons.values()
    assert len(list(button.observe_controllers())) == 1
