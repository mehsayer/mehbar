"""What all widgets have in common, on GTK main thread."""

import json
import logging
import math
from types import SimpleNamespace

import anyio
import pytest
from gi.repository import Gdk, GLib, Gtk, Pango

from mehbar.exceptions import BarConfigError
from mehbar.widget import (
    BarWidget,
    HorizontalScroller,
    IdleUpdater,
    JSONInputMixin,
    RewriteMixin,
    WidgetBase,
    WidgetContent,
)

pytestmark = pytest.mark.display


def _pump():
    context = GLib.MainContext.default()
    while context.pending():
        context.iteration(False)


def _controllers(widget, kind):
    model = widget.observe_controllers()
    found = [model.get_item(idx) for idx in range(model.get_n_items())]
    return [ctrl for ctrl in found if isinstance(ctrl, kind)]


def _click(widget, button=1):
    """Clicks on the widget, returns the number of handlers called."""
    gestures = [
        gesture
        for gesture in _controllers(widget, Gtk.GestureClick)
        if gesture.get_button() == button
    ]
    for gesture in gestures:
        gesture.emit("pressed", 1, 0.0, 0.0)
    return len(gestures)


def _scroll(widget, dy):
    controllers = _controllers(widget, Gtk.EventControllerScroll)
    for controller in controllers:
        controller.emit("scroll", 0.0, float(dy))
    return len(controllers)


@pytest.fixture
def commands(monkeypatch):
    """The commands that were run."""
    from mehbar.actions import ExecAction

    run = []
    monkeypatch.setattr(ExecAction, "run", lambda self: run.append(self.args))
    return run


class _Widget(JSONInputMixin, RewriteMixin, WidgetBase):
    pass


@pytest.fixture
def make(make_res_mgr):
    def _make(options="", cls=_Widget, bar=""):
        return cls("w", make_res_mgr(f"[bar]\n{bar}\n[start.w]\n{options}"))

    return _make


# Options


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('interval = "5"', "'interval' must be a number"),
        ("interval = -1", "'interval' must be a number in 0"),
        ("interval = nan", "'interval' must be a number"),
        ("interval = 1e300", "'interval' must be a number in 0"),
        ("relax_interval = 5", "'relax_interval' must be true or false"),
        ("max_ramp_level = 0", "'max_ramp_level' must be a number of at least 1"),
        ("max_ramp_level = nan", "'max_ramp_level' must be a number"),
        ('width_chars = "5"', "'width_chars' must be a number"),
        ("label = 5", "'label' must be a string"),
        ("tooltip = 5", "'tooltip' must be a string"),
        ("ramp = [5]", "'ramp' must be a list of strings"),
        ('ramp = "a"', "'ramp' must be a list of strings"),
        ('onclick = "true"', "'onclick' must be a list of commands"),
        ('onscroll = ["true"]', "'onscroll' must be a list of two commands"),
        ("rewrite = 5", "'rewrite' must be a mapping"),
        ("rewrite = {a = 5}", "'rewrite' must map strings to strings"),
        ('rewrite = {"[" = "b"}', "'rewrite' of '\\['"),
        # replacements are checked too
        ("rewrite = {a = '\\3'}", "'rewrite' of 'a': invalid group reference 3"),
        ("rewrite = {a = '\\g<x>'}", "'rewrite' of 'a': unknown group name 'x'"),
        # formats of all texts, not only once they are shown
        ('label = "{a"', "invalid format '{a'"),
        ('label = "[tooltip={a;]b"', "invalid format '{a'"),
        ('tooltip = "{a!x}"', "invalid format '{a!x}'"),
        ('ramp = ["ok", "[tooltip={a;]b"]', "invalid format '{a'"),
    ],
)
def test_invalid_options(make, options, message):
    with pytest.raises(BarConfigError, match=message):
        make(options)


def test_label_width(make):
    widget = make("width_chars = 5\nmax_width_chars = 8.7")
    assert widget.label.get_width_chars() == 5
    assert widget.label.get_max_width_chars() == 8
    assert widget.label.get_ellipsize() == Pango.EllipsizeMode.END

    # as if not set
    widget = make("width_chars = -1\nmax_width_chars = -1")
    assert widget.label.get_width_chars() == -1
    assert widget.label.get_max_width_chars() == -1


@pytest.mark.parametrize(
    ("options", "period"),
    [
        ("interval = 3\nrelax_interval = false", 3.0),
        ("interval = 0.25\nrelax_interval = false", 0.25),
        # a prime number of milliseconds
        ("interval = 3", 3.001),
        ("", 0.0),
    ],
)
def test_interval(make, options, period):
    assert make(options)._period == period


@pytest.mark.parametrize(
    "name",
    [
        "cpu",
        "a-b_c.svg",
        "file:///a%20b+c.svg",
        "icontheme://org.app~1@2x",
        "theme://ä",
    ],
)
def test_icon_names(name):
    content = WidgetContent.parse(f"[icon={name}>;]x")
    assert (content.icon, content.label) == (name, "x")


@pytest.mark.parametrize("icon", ["", ">", "a b", '"cpu"', "{name}", "a>b"])
def test_invalid_icon_names(icon):
    with pytest.raises(BarConfigError, match="invalid icon"):
        WidgetContent.parse(f"[icon={icon};]x")


@pytest.mark.parametrize(
    "text",
    [
        "[classes:widget=a, b;]",
        "[classes:widget=a, widget=b;]",
        "[classes:widget=1;]",
        "[classes:body=a;]",
        "[classes=a\nb;]",
        "[classes;]",
        "[classes=;]",
    ],
)
def test_invalid_classes(text):
    # an unfinished specification is a text
    if text == "[classes;]":
        assert WidgetContent.parse(text).label == text
        return
    with pytest.raises(BarConfigError, match="classes|CSS class"):
        WidgetContent.parse(text)


def test_no_content():
    assert WidgetContent.parse(None).label is None


# Labels and ramps


def _children(widget):
    children, child = [], widget.get_first_child()
    while child is not None:
        children.append(child)
        child = child.get_next_sibling()
    return children


@pytest.mark.parametrize(
    ("options", "order"),
    [
        ('label = "x"', ["label"]),
        ('label = "[icon=a;]x"', ["icon", "label"]),
        ('label = "[icon=a>;]x"', ["label", "icon"]),
        ('label = "x"\nramp = ["[icon=a>;]"]', ["label", "icon"]),
        ('label = "{ramp}x"\nramp = ["[icon=a>;]"]', ["icon", "label"]),
        ('label = "x {ramp}"\nramp = ["[icon=a;]"]', ["label", "icon"]),
        ('label = "x {ramp} y"\nramp = ["[icon=a;]"]', ["label", "icon", "label_end"]),
        # a ramp without icons is a text
        ('label = "x {ramp} y"\nramp = ["a"]', ["label"]),
    ],
)
def test_layout(make, options, order):
    widget = make(options)
    assert _children(widget) == [getattr(widget, name) for name in order]


def test_icon_position_of_other_texts(make_res_mgr):
    widget = WidgetBase(
        "w", make_res_mgr(), {"label": "x"}, layout_specs=("", "[icon=a>;]")
    )
    assert _children(widget) == [widget.label, widget.icon]


def test_ramp_icon_in_the_middle(make):
    widget = make(
        'label = "cpu {ramp} {percent}%"\nramp = ["[icon=cpu;]low", "[icon=gauge;]high"]'
    )

    widget.apply_content(widget.get_content(80, percent=80))
    assert widget.label.get_label() == "cpu"
    assert widget.label_end.get_label() == "high 80%"
    assert widget.icon.get_visible()

    widget.apply_content(widget.get_content(10, percent=10))
    assert widget.label_end.get_label() == "low 10%"


@pytest.mark.parametrize(
    ("attrs", "level", "index"),
    [
        ({}, -1, None),
        ({}, 0, 0),
        ({}, 100, 2),
        ({"RAMP_BY_STATE": True}, 1, 1),
        ({"RAMP_BY_STATE": True}, 7, 2),
        ({"RAMP_BY_STATE": True}, -1, None),
        # e.g. muted, then two levels of volume
        ({"RAMP_FIRST_OFF": True}, -1, 0),
        ({"RAMP_FIRST_OFF": True}, 0, 1),
        ({"RAMP_FIRST_OFF": True}, 49, 1),
        ({"RAMP_FIRST_OFF": True}, 50, 2),
        ({"RAMP_FIRST_OFF": True}, 100, 2),
    ],
)
def test_ramp_index(make, attrs, level, index):
    widget = make('ramp = ["a", "b", "c"]')
    for name, value in attrs.items():
        setattr(widget, name, value)
    assert widget.ramp_index(level) == index


def test_ramps_without_or_with_one_entry(make):
    widget = make()
    widget.RAMP_FIRST_OFF = True
    assert widget.ramp_index(50) is None
    assert widget.get_ramp(50) is None

    widget = make('ramp = ["a"]')
    widget.RAMP_FIRST_OFF = True
    assert widget.ramp_index(50) == 0


def test_last_ramp_entry_is_for_the_maximum(make):
    # more entries than levels
    widget = make('label = "{ramp}"\nramp = ["a", "b", "c"]\nmax_ramp_level = 2')
    shown = [widget.get_content(level).label for level in (0, 1, 2, 3)]
    assert shown == ["a", "b", "c", "c"]


def test_classes_and_icons_follow_the_ramp(make):
    widget = make(
        'label = "[icon=cpu; classes:widget=base, icon=dim;]x"\n'
        "ramp = ["
        '"[icon=!none; classes=good;]", '
        '"[icon=gauge; classes:widget=!none, icon=hot, label=bold; tooltip=t {n};]", '
        '"[icon=!default;]"]'
    )

    widget.apply_content(widget.get_content(0))
    assert widget.has_css_class("good") and not widget.has_css_class("base")
    assert widget.icon.has_css_class("dim")
    assert not widget.icon.get_visible()

    widget.apply_content(widget.get_content(50, n=5))
    assert not widget.has_css_class("good") and not widget.has_css_class("!none")
    assert widget.icon.has_css_class("hot") and not widget.icon.has_css_class("dim")
    assert widget.label.has_css_class("bold")
    assert widget.icon.get_visible()
    assert widget._shown_tooltip == "t 5"

    widget.apply_content(widget.get_content(100))
    assert widget.has_css_class("base") and widget.icon.get_visible()
    assert not widget.label.has_css_class("bold")
    assert widget._shown_tooltip is None


def test_used_fields(make):
    widget = make(
        'label = "[tooltip={b};]{a} {ramp}"\ntooltip = "{c}"\n'
        'ramp = ["[tooltip={d};]{not a field}"]'
    )
    assert widget.used_fields(["a", "b", "c", "d", "e"]) == ["a", "b", "c", "d"]

    with pytest.raises(BarConfigError, match="unknown fields: 'b', 'd'; .* 'a', 'c'"):
        widget.used_fields(["a", "c"])


def test_long_labels_do_not_widen_the_bar(make):
    """The graphics driver fails to show a bar that is much too wide."""
    widget = make('label = "{text}"')

    def _min_width(text):
        widget.apply_content(widget.get_content(text=text))
        return widget.measure(Gtk.Orientation.HORIZONTAL, -1).minimum

    normal = _min_width("W" * 100)
    assert _min_width("W" * 101) < normal / 10
    assert _min_width("W" * 100_000) < normal / 10
    assert len(widget.label.get_label()) == widget.MAX_TEXT_LEN
    # shown in full again
    assert _min_width("W" * 100) == normal


# Output of scripts


@pytest.mark.parametrize(
    ("line", "label"),
    [
        ("plain", "plain"),
        ('{"label": "json"}', "json"),
        # not an object
        ("[1]", "[1]"),
        ("{broken", "{broken"),
        ('{"label": "a\\ud83d"}', "a?"),
        ('{"label": 5}', "5"),
        ('{"other": 5}', ""),
        # too long a number, and too many levels
        ('{"a": ' + "9" * 5000 + "}", None),
        ('{"a":' * 50000, None),
    ],
)
def test_script_output(make, line, label):
    widget = make('label = "{label}"')
    widget.set_content_from_line_i(line)
    _pump()

    assert not widget._failed
    assert widget.label.get_label() == (
        line[: widget.MAX_TEXT_LEN] if label is None else label
    )


@pytest.mark.parametrize(
    ("level", "shown"),
    [
        (0, "a"),
        (100, "b"),
        ("100", "b"),
        (1e400, ""),
        ("x", ""),
        (None, ""),
        (10**400, "b"),
    ],
)
def test_script_ramp_level(make, caplog, level, shown):
    widget = make('label = "{ramp}"\nramp = ["a", "b"]')
    widget.set_content_from_line_i(json.dumps({"ramp_level": level}))
    _pump()

    assert widget.label.get_label() == shown
    assert ("invalid 'ramp_level'" in caplog.text) == (shown == "")


def test_empty_lines_are_ignored(make):
    widget = make('label = "{label}"')
    widget.set_content_from_line_i("shown")
    widget.set_content_from_line_i("  \n")
    _pump()
    assert widget.label.get_label() == "shown"


# Input


def test_onclick_commands(make, commands):
    widget = make('onclick = ["left \'a b\'", "", ["right"]]')

    assert [_click(widget, button) for button in (1, 2, 3)] == [1, 0, 1]
    assert commands == [["left", "a b"], ["right"]]
    assert widget.has_primary_click


def test_onclick_replaces_the_action_of_the_button(make, commands):
    actions = []
    widget = make('onclick = ["", "", "mine"]')
    widget.onclick_call(1, actions.append, "left")
    widget.onclick_call(3, actions.append, "right")

    assert _click(widget, 1) == 1 and _click(widget, 3) == 1
    assert actions == ["left"]
    assert commands == [["mine"]]


@pytest.mark.parametrize(
    ("onscroll", "actions", "run"),
    [
        ("", ["up", "down"], []),
        ('onscroll = ["a", "b"]', [], [["a"], ["b"]]),
        # does nothing in one direction
        ('onscroll = ["", "b"]', [], [["b"]]),
        ('onscroll = ["", ""]', [], []),
    ],
)
def test_onscroll_replaces_the_actions(make, commands, onscroll, actions, run):
    called = []
    widget = make(onscroll)
    widget.onscroll_call(lambda: called.append("up"), lambda: called.append("down"))

    _scroll(widget, -1)
    _scroll(widget, 0)
    _scroll(widget, 1)

    assert called == actions and commands == run


@pytest.mark.parametrize(
    ("widget_type", "options"),
    [
        ("pulse_volume", ""),
        ("backlight", 'driver = "acpi"'),
        ("idle_inhibitor", ""),
    ],
)
def test_commands_replace_what_widgets_do(new_widget, commands, widget_type, options):
    if widget_type == "pulse_volume":
        pytest.importorskip("pulsectl_asyncio")

    widget = new_widget(
        widget_type,
        f'{options}\nonclick = ["one", "two", "three"]\nonscroll = ["up", "down"]',
    )

    assert [_click(widget, button) for button in (1, 2, 3)] == [1, 1, 1]
    assert _scroll(widget, -1) == 1
    assert commands == [["one"], ["two"], ["three"], ["up"]]


# A label that is wider than the space for it


def test_scroller():
    label = Gtk.Label.new("W" * 200)
    scroller = HorizontalScroller.from_options(
        label, {"scroll_width": 50, "scroll_speed": 500}, lambda func: func
    )

    adjustment = scroller.get_hadjustment()
    adjustment.configure(0, 0, 1000, 1, 1, 50)
    assert _scroll(scroller.viewport, 1) == 1
    # the speed is limited
    assert adjustment.get_value() == HorizontalScroller.MAX_SPEED
    _scroll(scroller.viewport, -1)
    assert adjustment.get_value() == 0

    minimum = scroller.measure(Gtk.Orientation.HORIZONTAL, -1).minimum
    assert minimum == 50


def test_scroller_leaves_the_wheel_to_commands():
    scroller = HorizontalScroller.from_options(
        Gtk.Label.new("x"), {"scroll_width": 50}, lambda func: func, wheel=False
    )
    assert not _controllers(scroller.viewport, Gtk.EventControllerScroll)


def test_scroller_without_a_width_has_no_viewport():
    scroller = HorizontalScroller.from_options(
        Gtk.Label.new("x"), {}, lambda func: func
    )
    assert scroller.viewport is None

    with pytest.raises(BarConfigError, match="scroll_width"):
        HorizontalScroller.from_options(
            Gtk.Label.new("x"), {"scroll_width": "wide"}, lambda func: func
        )


# Tooltips


def test_tooltip_follows_the_pointer(make, monkeypatch):
    widget = make('label = "x"\ntooltip = "tip"')
    widget._setup_tooltip()
    # once only
    popover = widget._popover
    widget._setup_tooltip()
    assert widget._popover is popover

    timers = {}

    def _timeout_add(delay, func):
        timers[len(timers) + 1] = (delay, func)
        return len(timers)

    removed = []
    monkeypatch.setattr(GLib, "timeout_add", _timeout_add)
    monkeypatch.setattr(GLib, "source_remove", removed.append)
    monkeypatch.setattr(BarWidget, "tooltip_hidden_at", -math.inf)

    shown = []
    monkeypatch.setattr(widget, "_is_on_screen", lambda: True)
    monkeypatch.setattr(popover, "popup", lambda: shown.append(True))
    monkeypatch.setattr(popover, "popdown", lambda: shown.append(False))
    monkeypatch.setattr(popover, "get_visible", lambda: bool(shown and shown[-1]))

    # left before it is shown
    widget._on_enter()
    widget._on_leave()
    assert removed == [1] and not shown

    widget._on_enter()
    delay, show = timers[2]
    assert delay == widget.TOOLTIP_DELAY_MS
    assert show() == GLib.SOURCE_REMOVE
    assert shown == [True]
    widget._on_leave()
    assert shown == [True, False]

    # moving on to the next widget
    widget._on_enter()
    assert timers[3][0] == 0

    widget.teardown()
    assert removed == [1, 3]
    assert widget._popover is None
    # too late
    assert widget._show_tooltip() == GLib.SOURCE_REMOVE


def test_tooltip_is_not_shown_off_screen(make, monkeypatch):
    """That would be a protocol error, which ends the process."""
    widget = make('label = "x"\ntooltip = "tip"')
    widget._setup_tooltip()
    monkeypatch.setattr(widget._popover, "popup", lambda: pytest.fail("shown"))

    # not in a window
    widget._show_tooltip()

    window = SimpleNamespace(get_surface=lambda: "surface")
    monitors = {}
    display = SimpleNamespace(get_monitor_at_surface=monitors.get)
    monkeypatch.setattr(widget, "get_mapped", lambda: True)
    monkeypatch.setattr(widget, "get_native", lambda: window)
    monkeypatch.setattr(widget, "get_display", lambda: display)

    # the output is disabled, the window is still mapped
    assert not widget._is_on_screen()
    widget._show_tooltip()

    monitors["surface"] = "monitor"
    assert widget._is_on_screen()

    monkeypatch.setattr(widget, "get_native", lambda: None)
    assert not widget._is_on_screen()


def test_click_toggles_the_tooltip(make, monkeypatch):
    widget = make(
        'label = "x"\ntooltip = "tip"\ntooltip_trigger = "click"',
        bar='position = "bottom"',
    )
    widget._setup_tooltip()
    popover = widget._popover
    assert popover.get_position() == Gtk.PositionType.TOP

    shown = []
    monkeypatch.setattr(widget, "_is_on_screen", lambda: True)
    monkeypatch.setattr(popover, "popup", lambda: shown.append(True))
    monkeypatch.setattr(popover, "popdown", lambda: shown.append(False))
    monkeypatch.setattr(popover, "get_visible", lambda: bool(shown and shown[-1]))

    _click(widget)
    _click(widget)
    assert shown == [True, False]


def _tooltip_parts(widget):
    box = widget.build_tooltip()
    return [
        child.get_label() if isinstance(child, Gtk.Label) else "icon"
        for child in _children(box)
    ]


@pytest.mark.parametrize(
    ("options", "parts"),
    [
        (
            'tooltip = "[icon=cpu; classes:widget=a, icon=b, label=c;]tip {n}"',
            ["icon", "tip 5"],
        ),
        ('tooltip = "[icon=cpu>;]tip"', ["tip", "icon"]),
        ('tooltip = "[icon=!none;]tip"', ["tip"]),
        # the label or the ramp comes first
        ('tooltip = "tip"\nlabel = "[tooltip=spec {n};]x"', ["spec 5"]),
        ('tooltip = "tip"\nramp = ["[tooltip=ramp {n};]"]', ["ramp 5"]),
    ],
)
def test_tooltip_content(make, options, parts):
    widget = make(options)
    assert widget._may_show_tooltip()
    widget.apply_content(widget.get_content(0, n=5))
    assert _tooltip_parts(widget) == parts


def test_empty_tooltips_are_not_shown(make):
    widget = make('tooltip = "{missing}"')
    widget.apply_content(widget.get_content())
    assert widget.build_tooltip() is None

    widget = make('label = "x"')
    assert not widget._may_show_tooltip()
    assert widget.build_tooltip() is None


def test_long_tooltips_are_wrapped(make):
    widget = make('tooltip = "{text}"')
    widget.apply_content(widget.get_content(text="W" * 100_000))
    label = _children(widget.build_tooltip())[0]

    natural = label.measure(Gtk.Orientation.HORIZONTAL, -1).natural
    label.set_label("W" * widget.TOOLTIP_WIDTH_CHARS)
    line = label.measure(Gtk.Orientation.HORIZONTAL, -1).natural
    assert natural <= line


# Updates and failures


def test_only_the_latest_value_is_applied():
    applied = []
    updater = IdleUpdater(applied.append)

    updater.submit(1)
    updater.submit(2)
    _pump()
    assert applied == [2]

    # the same again
    updater.submit(2)
    _pump()
    assert applied == [2]

    updater.submit(3)
    _pump()
    assert applied == [2, 3]
    # nothing is left
    assert updater._flush() == GLib.SOURCE_REMOVE
    assert applied == [2, 3]


def test_failing_widget_is_stopped_once(make, caplog):
    widget = make('label = "x"')
    cancelled = []
    widget.cancel_scope = SimpleNamespace(cancel=lambda: None)
    widget.call_soon = cancelled.append

    widget.fail(ValueError("first"))
    widget.fail(ValueError("second"))

    assert cancelled == [widget.cancel_scope.cancel]
    assert "first" in caplog.text and "second" not in caplog.text


def test_calls_from_other_threads(make):
    widget = make('label = "x"')

    widget.set_visible_i(False)
    assert widget.get_visible()
    _pump()
    assert not widget.get_visible()

    calls = []
    widget.res_mgr.loop = SimpleNamespace(
        call_soon=lambda func, *args: calls.append((func, args)),
        run_soon=lambda func, *args: calls.append((func, args)),
    )
    widget.call_soon(print, 1)
    widget.run_soon(anyio.sleep, 2)
    assert calls == [(print, (1,)), (anyio.sleep, (2,))]


def test_availability_is_logged(make, caplog):
    caplog.set_level(logging.INFO)
    widget = make('label = "x"')

    assert not widget.set_available_i(True)
    assert widget.set_available_i(False)
    assert not widget.set_available_i(False)
    _pump()
    assert not widget.get_visible()
    assert widget.set_available_i(True)

    assert [record.getMessage() for record in caplog.records] == [
        "widget 'w' is not available, hiding it",
        "widget 'w' is available",
    ]


def test_running(make):
    widget = make('label = "x"')
    with pytest.raises(NotImplementedError):
        anyio.run(widget.run_wrapper)

    widget.STATIC = True
    anyio.run(widget.run_wrapper)


def test_interval_is_kept(make, monkeypatch):
    widget = make("interval = 0.02\nrelax_interval = false")

    async def _run():
        assert await widget.sleep_interval()
        started = anyio.current_time()
        for _ in range(3):
            assert await widget.sleep_interval()
        elapsed = anyio.current_time() - started
        # fell behind: it does not catch up
        await anyio.sleep(0.1)
        assert await widget.sleep_interval()
        late = anyio.current_time()
        assert await widget.sleep_interval()
        return elapsed, anyio.current_time() - late

    elapsed, after = anyio.run(_run)
    assert 0.055 < elapsed < 0.5 and after > 0.015


def test_without_an_interval_it_is_updated_once(make):
    widget = make()

    async def _run():
        return [await widget.sleep_interval() for _ in range(2)]

    assert anyio.run(_run) == [True, False]


def test_secondary_buttons_are_not_primary(make):
    widget = make()
    widget.onclick_call(Gdk.BUTTON_SECONDARY, lambda: None)
    assert not widget.has_primary_click


def test_failed_widget_is_removed(make, monkeypatch):
    widget = make('label = "x"')
    box = Gtk.Box()
    box.append(widget)
    torn_down = []
    monkeypatch.setattr(widget, "teardown", lambda: torn_down.append(1))

    def _fail():
        raise ValueError("in a callback")

    assert widget.guard(_fail)() is None
    assert box.get_first_child() is None and torn_down == [1]


def test_icon_is_cleared(make):
    widget = make('label = "x"\nramp = ["[icon=cpu;]", "text"]')
    widget.apply_content(widget.get_content(0))
    assert widget.icon.get_paintable() is not None
    widget.apply_content(widget.get_content(100))
    assert widget.icon.get_paintable() is None and not widget.icon.get_visible()
