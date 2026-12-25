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
