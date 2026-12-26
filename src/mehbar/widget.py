from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Coroutine, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache, wraps
from typing import Any

import anyio
from anyio.abc import ObjectReceiveStream, ObjectSendStream
from gi.repository import Gdk, GLib, Gtk, Pango  # type: ignore

from .actions import ActionInterface, CallableAction, ExecAction
from .exceptions import BarConfigError
from .resource_manager import EventLoopBridge, ResourceManager
from .tools import (
    OptionalFormatter,
    bool_option,
    check_format,
    describe_exception,
    next_boundary,
    next_prime,
    number_option,
    split_format,
    valid_text,
)


class IconPosition(Enum):
    START = 0
    END = 1
    NONE = 2
    # between two labels, only set by `{ramp}` in the middle of a label
    MIDDLE = 3


# hides the icon, unlike `!default` which keeps the label icon
NO_ICON = "!none"


@dataclass(frozen=True)
class WidgetContent:
    # a bracketed list of `;`-terminated fields, each starting with a known key
    RE_SPEC = re.compile(r"\[\s*((?:(?:icon|classes|tooltip)\s*[=:][^;\]]*;\s*)+)\]")
    # quotes and braces are likely mistakes, neither is allowed there
    RE_ICON = re.compile(r"icon\s*=\s*([^\s<>{}\"']+)\s*([<>]?)")
    RE_CLASSES = re.compile(r"classes\s*(?:=\s*(?P<widget>.*)|:\s*(?P<parts>.*))")
    RE_CLASSES_PART = re.compile(r"(widget|icon|label)\s*=\s*(.*)")
    RE_CLASS_NAME = re.compile(r"-?[A-Za-z_][\w\-]*|!none")
    RE_TOOLTIP = re.compile(r"tooltip\s*=\s*(.*)")

    icon: str | None
    icon_position: IconPosition
    label: str | None
    tooltip_text: str | None
    icon_classes: frozenset[str] | None
    label_classes: frozenset[str] | None
    widget_classes: frozenset[str] | None
    # text after the icon, when it is between two labels
    label_end: str | None = None

    @classmethod
    def _parse_class_names(cls, text: str, spec: str) -> frozenset[str]:
        names = text.split()

        if not names or not all(cls.RE_CLASS_NAME.fullmatch(n) for n in names):
            raise BarConfigError(f"invalid CSS class names '{text}' in '{spec}'")

        return frozenset(names)

    @classmethod
    @lru_cache(maxsize=256)
    def parse(cls, text: str | None) -> WidgetContent:
        """
        Parses the string of the following format, returns a `WidgetContent` instance:
            [<ICON SPECIFICATION>;<CSS CLASSES>;<TOOLTIP TEXT>;] <TEXT>
        Where:
            ICON SPECIFICATION
                icon=<ICON NAME><ICON POSITION>
                    ICON NAME
                        The name of the icon as specified in the configuration,
                        `!none` hides the icon, `!default` keeps the label icon
                        (useful in ramps)
                    ICON POSITION
                        `>`, to the right, or `<`, to the left from the label.
                        Optional, defaults to `<` if not specified. A `{ramp}`
                        field in the label places ramp icons instead.
            CSS CLASSES
                classes:widget=<CLASS 1> ... <CLASS N>, icon=..., label=...
                    widget=<CLASS 1> ... <CLASS N>
                        Space-separated list of CSS classes to be applied to the widget
                    icon=<CLASS 1> ... <CLASS N>
                        Space-separated list of CSS classes to be applied to the icon
                    label=<CLASS 1> ... <CLASS N>
                        Space-separated list of CSS classes to be applied to the label
                classes=<CLASS 1> ... <CLASS N>
                    Same as `classes:widget=...`
                `!none` instead of class names removes the classes
            TOOLTIP
                tooltip=<TOOLTIP TEXT>
                    Tooltip text, may contain format fields, but not `;` or `]`
            TEXT
                Label text

            Fields may come in any order and are all optional. Each field must
            end with `;`. Empty, repeating and malformed fields, as well as
            more than one specification, raise `BarConfigError`. Brackets that
            do not start with a known field are left in the text as is.
        """

        icon = None
        icon_position = IconPosition.NONE
        classes: dict[str, frozenset[str]] = {}
        tooltip_text = None

        if text is None:
            return cls(None, icon_position, None, None, None, None, None)

        specs = list(cls.RE_SPEC.finditer(text))

        if len(specs) > 1:
            raise BarConfigError(f"more than one specification in '{text}'")

        if specs:
            seen = set()

            for field in specs[0].group(1).split(";")[:-1]:
                field = field.strip()
                key = field.partition("=")[0].partition(":")[0].strip()

                if key in seen:
                    raise BarConfigError(f"repeating '{key}' field in '{text}'")
                seen.add(key)

                if key == "icon":
                    if (m := cls.RE_ICON.fullmatch(field)) is None:
                        raise BarConfigError(f"invalid icon '{field}' in '{text}'")

                    icon = None if m.group(1) == "!default" else m.group(1)
                    icon_position = (
                        IconPosition.END if m.group(2) == ">" else IconPosition.START
                    )

                elif key == "classes":
                    if (m := cls.RE_CLASSES.fullmatch(field)) is None:
                        raise BarConfigError(f"invalid classes '{field}' in '{text}'")

                    if (widget := m.group("widget")) is not None:
                        classes["widget"] = cls._parse_class_names(widget, text)
                    else:
                        for part in m.group("parts").split(","):
                            m_part = cls.RE_CLASSES_PART.fullmatch(part.strip())

                            if m_part is None:
                                raise BarConfigError(
                                    f"invalid classes '{part.strip()}' in '{text}'"
                                )

                            target, names = m_part.groups()

                            if target in classes:
                                raise BarConfigError(
                                    f"repeating '{target}' classes in '{text}'"
                                )

                            classes[target] = cls._parse_class_names(names, text)

                else:  # tooltip, the only other key RE_SPEC accepts
                    m = cls.RE_TOOLTIP.fullmatch(field)

                    if m is None or not (tooltip_text := m.group(1).strip()):
                        raise BarConfigError(f"invalid tooltip '{field}' in '{text}'")

            text = text[: specs[0].start()] + text[specs[0].end() :]

        return cls(
            icon,
            icon_position,
            text,
            tooltip_text,
            classes.get("icon"),
            classes.get("label"),
            classes.get("widget"),
        )


def spread_index(level: float, max_level: float, count: int) -> int:
    """Maps `level` in 0..`max_level` to one of `count` equal ranges, the
    last one includes `max_level`."""
    if level >= max_level:
        return count - 1
    return min(int(max(level, 0) * count / max_level), count - 1)


class RequestQueue:
    """Passes requests, e.g. of input handlers on GTK main thread, to the
    widget event loop. Requests are dropped while nothing receives them or
    while the queue is full."""

    def __init__(self, loop: EventLoopBridge, size: int = 8):
        self._loop = loop
        self._size = size
        self._send: ObjectSendStream | None = None

    def put(self, request: Any):
        """Safe to call from any thread."""
        self._loop.call_soon(self._put, request)

    def _put(self, request: Any):
        if self._send is not None:
            try:
                self._send.send_nowait(request)
            except (anyio.WouldBlock, anyio.ClosedResourceError):
                pass

    @contextmanager
    def receive(self) -> Iterator[ObjectReceiveStream]:
        """Yields the stream of requests, event loop thread only."""
        send, receive = anyio.create_memory_object_stream[Any](self._size)
        self._send = send

        try:
            yield receive
        finally:
            self._send = None
            send.close()
            receive.close()


class IdleUpdater:
    """Calls `apply` with the most recently submitted value on GTK main
    thread. Values superseded before GTK main thread catches up are dropped,
    as are values equal to the previously submitted one. `submit()` is safe
    to call from any thread."""

    _NOTHING = object()

    def __init__(self, apply: Callable[[Any], None]):
        self._apply = apply
        self._lock = threading.Lock()
        self._last: Any = self._NOTHING
        self._pending: Any = self._NOTHING

    def submit(self, value: Any):
        with self._lock:
            if value == self._last:
                return

            self._last = value
            scheduled = self._pending is not self._NOTHING
            self._pending = value

        if not scheduled:
            GLib.idle_add(self._flush)

    def _flush(self) -> bool:
        with self._lock:
            value, self._pending = self._pending, self._NOTHING

        if value is not self._NOTHING:
            self._apply(value)

        return GLib.SOURCE_REMOVE


class RewriteMixin:
    """Rewrites text using the `rewrite` mapping of regular expressions to
    replacements. The first expression matching at the start of the text
    wins, the text it matches is replaced."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        rules = self.cfg.get("rewrite") or {}  # type: ignore[attr-defined]

        if not isinstance(rules, dict):
            raise BarConfigError("'rewrite' must be a mapping")

        self._rewrite_rules: list[tuple[re.Pattern, str]] = []

        for expr, repl in rules.items():
            if not isinstance(expr, str) or not isinstance(repl, str):
                raise BarConfigError("'rewrite' must map strings to strings")

            try:
                pattern = re.compile(expr)
                # checks the replacement too, e.g. for unknown groups
                pattern.sub(repl, "")
            except (re.error, IndexError) as ex:
                raise BarConfigError(f"'rewrite' of '{expr}': {ex}") from ex

            self._rewrite_rules.append((pattern, repl))

        self.rewrite = lru_cache(maxsize=64)(self._rewrite)

    def _rewrite(self, text: str) -> str:
        if text is not None:
            for pattern, repl in self._rewrite_rules:
                if pattern.match(text) is not None:
                    # the first occurrence is the match at the start
                    return pattern.sub(repl, text, count=1)
        return text


class JSONInputMixin:
    """Sets widget content from text lines. A line containing a JSON object
    provides format fields, `ramp_level` selects the ramp. Any other line is
    available as the `label` field."""

    def set_content_from_line_i(self, line: str):
        if not (line := line.strip()):
            return

        values = None

        if line.startswith("{"):
            try:
                values = json.loads(line)
            except (ValueError, RecursionError) as ex:
                # also numbers that are too long, and too many levels
                logging.warning("failed to parse JSON input: %s", ex)

        if not isinstance(values, dict):
            values = {"label": line}

        # 'ramp_level' is also available as a label field
        ramp_level = values.get("ramp_level", -1)

        try:
            ramp_level = int(ramp_level)
        except (TypeError, ValueError, OverflowError):
            logging.warning("invalid 'ramp_level' value: %r", ramp_level)
            ramp_level = -1

        self.set_content_i(self.format_content(ramp_level, values))  # type: ignore[attr-defined]


class HorizontalScroller(Gtk.ScrolledWindow):
    """Shows `child` in at most `width` pixels, scrolled by the mouse wheel
    at `speed` pixels per step, or in its full width if `width` is 0.
    `guard` wraps the scroll handler, see `BarWidget.guard()`. The mouse wheel
    is left to the `onscroll` commands of the widget if `wheel` is not set."""

    DEFAULT_SPEED = 10
    MIN_SPEED = 1
    MAX_SPEED = 100
    MAX_WIDTH = 10000

    def __init__(
        self,
        child: Gtk.Widget,
        width: int,
        speed: float,
        guard: Callable,
        wheel: bool = True,
    ):
        super().__init__()

        self.set_propagate_natural_height(True)
        self.set_has_frame(False)
        self.set_kinetic_scrolling(False)

        self.viewport: Gtk.Viewport | None = None

        if width <= 0:
            self.set_propagate_natural_width(True)
            self.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.NEVER)
            self.set_child(child)
            return

        self.set_min_content_width(width)
        self.set_size_request(width, -1)
        self.set_policy(Gtk.PolicyType.EXTERNAL, Gtk.PolicyType.NEVER)

        self.viewport = Gtk.Viewport.new()
        self.viewport.set_child(child)
        # long labels are not ellipsized, see `WidgetBase._set_label()`
        self.viewport.set_hscroll_policy(Gtk.ScrollablePolicy.NATURAL)
        self.viewport.set_scroll_to_focus(False)

        self.set_child(self.viewport)

        if not wheel:
            return

        h_adj = self.get_hadjustment()

        def _scroll(_ctrl, _dx, dy):
            h_adj.set_value(h_adj.get_value() + dy * speed)
            return True

        scroll_ctrl = Gtk.EventControllerScroll.new(
            Gtk.EventControllerScrollFlags.VERTICAL
        )
        scroll_ctrl.connect("scroll", guard(_scroll))
        self.viewport.add_controller(scroll_ctrl)

    @classmethod
    def from_options(
        cls,
        child: Gtk.Widget,
        cfg: dict[str, Any],
        guard: Callable,
        wheel: bool = True,
    ) -> HorizontalScroller:
        """Uses the `scroll_width` and `scroll_speed` options."""
        width = number_option(cfg, "scroll_width", 0, 0, cls.MAX_WIDTH, clamp=True)
        speed = number_option(
            cfg,
            "scroll_speed",
            cls.DEFAULT_SPEED,
            cls.MIN_SPEED,
            cls.MAX_SPEED,
            clamp=True,
        )
        return cls(child, int(width), speed, guard, wheel)


class BarWidget(Gtk.Box):
    """Base class of all bar widgets.

    Widgets are constructed on GTK main thread, their `run()` coroutine runs
    on a separate event loop thread. Methods ending with `_i` are safe to call
    from any thread, they schedule GTK updates on the main thread.
    """

    TYPE: str
    # there may be only one widget of the type
    UNIQUE = False
    STATIC = False
    # spread wake-ups of widgets over time, see `ResourceManager.relax_interval()`
    RELAX_INTERVAL = True
    # wake up at wall clock multiples of the interval
    ALIGN_INTERVAL = False
    # updated only every interval, a warning is logged if it is not set
    POLLING = False
    # seconds, a year
    MAX_INTERVAL = 365 * 86400
    # steps of sleeps of aligned widgets, see `sleep_interval()`
    MIN_ALIGNED_STEP = 1.0
    MAX_ALIGNED_STEP = 15.0
    TOOLTIP_TRIGGERS = ("hover", "click")
    # when the latest tooltip was hidden, of any widget
    tooltip_hidden_at = 0.0

    def __init__(
        self, name: str, res_mgr: ResourceManager, cfg: dict[str, Any] | None = None
    ):
        super().__init__()

        self.res_mgr = res_mgr
        # for use outside of GTK main thread
        self.widget_name = name
        self.set_name(name)
        self.add_css_class("bar-widget")

        # lets themes style widgets by type, e.g. `.bar-widget.i3_mode`
        if wtype := getattr(self, "TYPE", None):
            self.add_css_class(wtype)

        self.cfg = res_mgr.get_cfg_for_name(name) if cfg is None else cfg

        interval = number_option(self.cfg, "interval", 0, 0, self.MAX_INTERVAL)
        relax = bool_option(self.cfg, "relax_interval", True) and self.RELAX_INTERVAL
        phase = 0.0

        if interval > 0:
            if relax:
                interval, phase = res_mgr.relax_interval(interval)
                self._period = next_prime(int(interval * 1000)) / 1000
            else:
                self._period = max(float(interval), 0.001)
        else:
            self._period = 0.0

            if self.POLLING:
                logging.warning(
                    "widget '%s' has no 'interval', it is never updated", name
                )

        self.interval = interval
        # delay of wake-ups after the first one, a fraction of the period
        self._phase = phase * self._period
        self._deadline: float | None = None

        # set by the bar while `run()` is running
        self.cancel_scope: anyio.CancelScope | None = None
        # GTK main thread only
        self.has_primary_click = False
        # commands of the configuration replace what the widget does itself
        self.command_buttons: set[int] = set()
        self.has_scroll_command = False
        # event loop thread only
        self._available = True
        # GTK main thread only
        self._failed = False

        if (onclick := self.cfg.get("onclick")) is not None:
            if not isinstance(onclick, list):
                raise BarConfigError("'onclick' must be a list of commands")

            # the first command is for the primary (left) button
            for button, cmdline in enumerate(onclick, start=1):
                if cmdline:
                    self.onclick_exec(button, cmdline, f"'onclick' {button}")

        if (onscroll := self.cfg.get("onscroll")) is not None:
            self.has_scroll_command = True

            if not isinstance(onscroll, list) or len(onscroll) != 2:
                raise BarConfigError("'onscroll' must be a list of two commands")
            self.onscroll_exec(*onscroll)

    # Lifecycle

    async def sleep_interval(self) -> bool:
        """Returns immediately when called for the first time, then sleeps for
        the configured interval. Returns `False` if the widget should stop."""

        if self._deadline is None:
            self._deadline = anyio.current_time() + self._phase
            return True

        if self._period <= 0:
            return False

        if self.ALIGN_INTERVAL:
            # wake up just after the boundary, never before it
            target = next_boundary(time.time(), self._period) + 0.005

            # the event loop clock stops while the system is suspended, the
            # wall clock does not: sleep in steps of a quarter of the period,
            # to catch up soon after resume without waking up too often
            step = max(
                self.MIN_ALIGNED_STEP, min(self._period / 4, self.MAX_ALIGNED_STEP)
            )

            # no longer than a period: if the clock is set back, the boundary is
            # that much further away
            while 0 < (remaining := target - time.time()) <= self._period + 1:
                await anyio.sleep(min(remaining, step))
        else:
            now = anyio.current_time()
            # do not try to catch up if the widget fell behind
            self._deadline = max(self._deadline + self._period, now)
            await anyio.sleep_until(self._deadline)

        return True

    async def run_wrapper(self):
        if not self.STATIC:
            await self.run()

    async def run(self):
        raise NotImplementedError()

    # Failures, GTK main thread

    def fail(self, ex: BaseException):
        """Disables the widget because of `ex`: removes it from the bar and
        stops `run()`."""
        if self._failed:
            return

        self._failed = True

        logging.error(
            "disabling widget '%s': %s",
            self.widget_name,
            describe_exception(ex),
            extra={"exception": ex},
        )

        self.teardown()

        if (parent := self.get_parent()) is not None:
            parent.remove(self)

        if (scope := self.cancel_scope) is not None:
            self.call_soon(scope.cancel)

    def teardown(self):
        """Called when the widget is disabled, e.g. to remove GLib sources."""

    def guard(self, func: Callable) -> Callable:
        """Wraps a GTK main thread callback, e.g. a signal handler: if it
        raises, the widget is disabled. Once the widget is disabled, the
        callback is not called and returns `None`, which also removes GLib
        timeout and idle sources."""

        @wraps(func)
        def _guarded(*args, **kwargs):
            if self._failed:
                return None
            try:
                return func(*args, **kwargs)
            except Exception as ex:
                self.fail(ex)
                return None

        return _guarded

    # Thread helpers

    def idle_add(self, func: Callable, *args: Any):
        """Calls `func` on GTK main thread."""
        guarded = self.guard(func)

        def _run():
            guarded(*args)
            return GLib.SOURCE_REMOVE

        GLib.idle_add(_run)

    def call_soon(self, func: Callable, *args: Any):
        """Calls `func` on the widget event loop thread."""
        self.res_mgr.loop.call_soon(func, *args)

    def run_soon(self, coro_func: Callable[..., Coroutine], *args: Any):
        """Starts `coro_func` as a task on the widget event loop."""
        self.res_mgr.loop.run_soon(coro_func, *args)

    def set_visible_i(self, state: bool):
        self.idle_add(self.set_visible, state)

    def set_available_i(self, state: bool) -> bool:
        """Hides the widget while its source is temporarily unavailable, e.g.
        a device is unplugged or a service is restarting. Returns whether that
        has changed. Event loop thread only."""
        if state == self._available:
            return False

        self._available = state
        logging.info(
            "widget '%s' is %s",
            self.widget_name,
            "available" if state else "not available, hiding it",
        )
        self.set_visible_i(state)
        return True

    # Input

    def _onclick(self, button: int, action: ActionInterface):
        if button == Gdk.BUTTON_PRIMARY:
            self.has_primary_click = True

        def _pressed(gesture: Gtk.GestureClick, *_):
            # the widget around it, if any, does not get the click as well
            gesture.set_state(Gtk.EventSequenceState.CLAIMED)
            action.run()

        controller = Gtk.GestureClick.new()
        controller.set_button(button)
        controller.connect("pressed", self.guard(_pressed))
        self.add_controller(controller)

    def _onscroll(
        self, action_up: ActionInterface | None, action_down: ActionInterface | None
    ):
        def _scroll(_ctrl, _dx: float, dy: float) -> bool:
            if dy < 0 and action_up is not None:
                action_up.run()
            elif dy > 0 and action_down is not None:
                action_down.run()
            return True

        if action_up is not None or action_down is not None:
            controller = Gtk.EventControllerScroll.new(
                Gtk.EventControllerScrollFlags.VERTICAL
                | Gtk.EventControllerScrollFlags.DISCRETE
            )
            controller.connect("scroll", self.guard(_scroll))
            self.add_controller(controller)

    def onclick_call(self, button: int, func: Callable, *args, **kwargs):
        """`func` is called on GTK main thread, unless there is an `onclick`
        command for the button."""
        if button not in self.command_buttons:
            self._onclick(button, CallableAction(func, *args, **kwargs))

    def onclick_exec(
        self, button: int, cmdline: str | list[str], option: str = "command"
    ):
        self.command_buttons.add(button)
        self._onclick(button, ExecAction(cmdline, option))

    def onscroll_call(self, func_up: Callable, func_down: Callable):
        """Functions are called on GTK main thread, unless there are
        `onscroll` commands."""
        if not self.has_scroll_command:
            self._onscroll(CallableAction(func_up), CallableAction(func_down))

    def onscroll_exec(self, cmdline_up: str | list[str], cmdline_down: str | list[str]):
        """An empty command does nothing."""
        self._onscroll(
            ExecAction(cmdline_up, "'onscroll' up") if cmdline_up else None,
            ExecAction(cmdline_down, "'onscroll' down") if cmdline_down else None,
        )


class WidgetBase(BarWidget):
    """A widget showing a label and, optionally, an icon. The icon is laid out
    according to the first icon specification found in the label, the ramp
    or `layout_specs`, texts the widget may show otherwise."""

    # the value the last ramp entry is for, unless `max_ramp_level` is set
    DEFAULT_MAX_RAMP_LEVEL = 100
    MAX_WIDTH_CHARS = 1000
    # characters, the rest is cut off
    MAX_TEXT_LEN = 1000
    # characters, longer labels give way to other widgets
    LONG_LABEL_LEN = 100
    # characters in a line of a tooltip
    TOOLTIP_WIDTH_CHARS = 100
    # formatted like the label, see `build_tooltip()`
    DEFAULT_TOOLTIP: str | None = None
    TOOLTIP_DELAY_MS = 500
    # seconds after a tooltip is hidden in which the next one shows at once
    TOOLTIP_BROWSE_TIME = 0.5
    # ramp entries are for states, e.g. off, on, connected: the ramp level is
    # the index of the entry
    RAMP_BY_STATE = False
    # the first ramp entry is for negative ramp levels, e.g. muted or not
    # connected, the others are spread over the rest
    RAMP_FIRST_OFF = False

    def __init__(
        self,
        name: str,
        res_mgr: ResourceManager,
        cfg: dict[str, Any] | None = None,
        layout_specs: Iterable[str] = (),
    ):
        super().__init__(name, res_mgr, cfg)

        self.label = Gtk.Label.new()
        self.label.add_css_class("bar-widget-label")

        self.icon = Gtk.Image.new()
        self.icon.add_css_class("bar-widget-icon")

        if not isinstance(label := self.cfg.get("label", ""), str):
            raise BarConfigError("'label' must be a string")

        self.content = WidgetContent.parse(label)

        self.ramp: list[str] = self.cfg.get("ramp") or []

        if not isinstance(self.ramp, list) or not all(
            isinstance(r, str) for r in self.ramp
        ):
            raise BarConfigError("'ramp' must be a list of strings")

        # parsed upfront to report invalid entries on startup
        self._ramp_contents = [WidgetContent.parse(r) for r in self.ramp]

        self.max_ramp_level = number_option(
            self.cfg, "max_ramp_level", self.DEFAULT_MAX_RAMP_LEVEL, 1
        )

        tooltip = self.cfg.get("tooltip", self.DEFAULT_TOOLTIP)

        if tooltip is not None and not isinstance(tooltip, str):
            raise BarConfigError("'tooltip' must be a string")

        # an empty string disables the default tooltip
        self.tooltip_content = WidgetContent.parse(tooltip) if tooltip else None

        self.formatter = OptionalFormatter()

        for format_string in self._format_strings():
            check_format(format_string)

        # format strings of the labels before and after the icon
        self._label_fmt = self.content.label
        self._label_end_fmt: str | None = None
        self.label_end: Gtk.Label | None = None

        icon_position = self._icon_position(layout_specs)

        if icon_position == IconPosition.START:
            self.icon.add_css_class("bar-widget-icon-start")
            self.append(self.icon)
            self.append(self.label)
        elif icon_position == IconPosition.END:
            self.icon.add_css_class("bar-widget-icon-end")
            self.append(self.label)
            self.append(self.icon)
        elif icon_position == IconPosition.MIDDLE:
            self.label_end = Gtk.Label.new()
            self.label_end.add_css_class("bar-widget-label")
            self.icon.add_css_class("bar-widget-icon-middle")
            self.append(self.label)
            self.append(self.icon)
            self.append(self.label_end)
        else:
            self.append(self.label)

        labels = (
            [self.label] if self.label_end is None else [self.label, self.label_end]
        )

        # shown once there is an icon to show
        self.icon.set_visible(False)

        self.set_halign(Gtk.Align.CENTER)
        self.set_valign(Gtk.Align.FILL)
        self.set_homogeneous(False)

        self.icon.set_pixel_size(self.res_mgr.pixel_size)

        width_chars, max_width_chars = (
            int(number_option(self.cfg, opt, 0, 0, self.MAX_WIDTH_CHARS, clamp=True))
            for opt in ("width_chars", "max_width_chars")
        )

        for label_ in labels:
            label_.set_xalign(0.5)
            label_.set_yalign(0.5)
            label_.set_single_line_mode(True)

            if width_chars > 0:
                label_.set_width_chars(width_chars)

            if max_width_chars > 0:
                label_.set_max_width_chars(max_width_chars)
                label_.set_ellipsize(Pango.EllipsizeMode.END)

        self._has_max_width = max_width_chars > 0

        self._updater = IdleUpdater(self.guard(self.apply_content))

        trigger = self.cfg.get(
            "tooltip_trigger", self.res_mgr.bar_cfg.get("tooltip_trigger", "hover")
        )

        if trigger not in self.TOOLTIP_TRIGGERS:
            triggers = ", ".join(repr(t) for t in self.TOOLTIP_TRIGGERS)
            raise BarConfigError(f"'tooltip_trigger' must be one of: {triggers}")

        self._tooltip_trigger = trigger
        self._popover: Gtk.Popover | None = None
        self._tooltip_timer = 0
        # the fields of the latest content, for the tooltip
        self._fields: dict[str, Any] = {}

        # once subclasses have set up their click actions
        self.connect("realize", self._setup_tooltip)

        # State of GTK widgets, GTK main thread only
        self._shown_icon: str | None = None
        self._shown_label: str | None = None
        self._shown_label_end: str | None = None
        self._shown_tooltip: str | None = None
        self._shown_classes: dict[Gtk.Widget, frozenset[str]] = {
            self: frozenset(),
            self.icon: frozenset(),
        }
        self._shown_classes.update((label_, frozenset()) for label_ in labels)

    def _icon_position(self, layout_specs: Iterable[str]) -> IconPosition:
        """A `{ramp}` field places ramp icons, otherwise the first icon
        position found in the label, the ramp or `layout_specs` is used.
        Sets up label format strings."""

        ramp_has_icons = any(
            r.icon_position != IconPosition.NONE for r in self._ramp_contents
        )

        if (
            ramp_has_icons
            and (parts := split_format(self.content.label, "ramp")) is not None
        ):
            before, ramp_field, after = parts

            # the ramp label, if any, goes after the icon
            if not before.strip():
                return IconPosition.START
            if not after.strip():
                return IconPosition.END

            self._label_fmt = before
            self._label_end_fmt = ramp_field + after
            return IconPosition.MIDDLE

        if self.content.icon_position != IconPosition.NONE:
            return self.content.icon_position

        for content in (*self._ramp_contents, *map(WidgetContent.parse, layout_specs)):
            if content.icon_position != IconPosition.NONE:
                return content.icon_position

        return IconPosition.NONE

    def _format_strings(self) -> list[str | None]:
        """The label and all tooltips the widget may show."""
        contents = (self.content, *self._ramp_contents)
        tooltips = [content.tooltip_text for content in contents]

        if self.tooltip_content is not None:
            tooltips.append(self.tooltip_content.label)

        return [self.content.label, *tooltips]

    def used_fields(self, known: Iterable[str]) -> list[str]:
        """Returns the fields used by the label and the tooltips. Raises
        `BarConfigError` if any of them is not one of `known`, or `ramp`."""
        known = set(known)
        used = {
            field
            for format_string in self._format_strings()
            for field in self.formatter.get_fields(format_string)
        } - {"ramp"}

        if unknown := used - known:
            unk_s, exp_s = (", ".join(map(repr, sorted(s))) for s in (unknown, known))
            raise BarConfigError(
                f"unknown fields: {unk_s}; expected one or more of: {exp_s}"
            )

        return sorted(used)

    # Tooltips, GTK main thread

    def _setup_tooltip(self, *_):
        """Tooltips are popovers of their widgets: GTK shows all tooltips in
        one window, which it resizes while the pointer moves from widget to
        widget, and which may then keep the size of the previous one."""
        if self._popover is not None or not self._may_show_tooltip():
            return

        self._popover = Gtk.Popover()
        self._popover.add_css_class("bar-tooltip-popover")
        self._popover.set_has_arrow(False)
        self._popover.set_parent(self)

        if self.res_mgr.bar_cfg.get("position") == "bottom":
            self._popover.set_position(Gtk.PositionType.TOP)

        # the primary button may be taken, e.g. by an 'onclick' command
        if self._tooltip_trigger == "click" and not self.has_primary_click:
            self.onclick_call(Gdk.BUTTON_PRIMARY, self._toggle_popover)
            return

        # a tooltip does not take the pointer or the keyboard
        self._popover.set_autohide(False)
        self._popover.set_can_target(False)

        motion = Gtk.EventControllerMotion.new()
        motion.connect("enter", self.guard(self._on_enter))
        motion.connect("leave", self.guard(self._on_leave))
        self.add_controller(motion)

    def _may_show_tooltip(self) -> bool:
        """Whether there is a tooltip option or specification, or a widget
        type specific tooltip, e.g. the calendar."""
        if type(self).build_tooltip is not WidgetBase.build_tooltip:
            return True

        contents = (self.content, *self._ramp_contents)
        return self.tooltip_content is not None or any(
            content.tooltip_text for content in contents
        )

    def _on_enter(self, *_):
        # moving on from a widget that showed its tooltip shows the next one
        # at once, as GTK does
        recent = (
            time.monotonic() - BarWidget.tooltip_hidden_at < self.TOOLTIP_BROWSE_TIME
        )
        delay = 0 if recent else self.TOOLTIP_DELAY_MS

        self._cancel_tooltip_timer()
        self._tooltip_timer = GLib.timeout_add(delay, self.guard(self._show_tooltip))

    def _on_leave(self, *_):
        self._cancel_tooltip_timer()

        if self._popover is not None and self._popover.get_visible():
            self._popover.popdown()
            BarWidget.tooltip_hidden_at = time.monotonic()

    def _cancel_tooltip_timer(self):
        if self._tooltip_timer:
            GLib.source_remove(self._tooltip_timer)
            self._tooltip_timer = 0

    def _show_tooltip(self) -> bool:
        self._tooltip_timer = 0

        if self._popover is not None and self._is_on_screen():
            if (content := self.build_tooltip()) is not None:
                self._popover.set_child(content)
                self._popover.popup()

        return GLib.SOURCE_REMOVE

    def _is_on_screen(self) -> bool:
        """Popping up outside of a mapped window crashes GTK. The window stays
        mapped when its output is disabled, but is on no output then: popping
        up is a protocol error, which ends the process."""
        if not self.get_mapped() or (native := self.get_native()) is None:
            return False

        return (
            self.get_display().get_monitor_at_surface(native.get_surface()) is not None
        )

    def _toggle_popover(self):
        if self._popover is not None and self._popover.get_visible():
            self._popover.popdown()
        else:
            self._show_tooltip()

    def build_tooltip(self) -> Gtk.Widget | None:
        """Builds the tooltip when it is shown, from the fields of the latest
        content: a tooltip of the label or ramp specification, otherwise
        the `tooltip` option, or the `DEFAULT_TOOLTIP`."""
        if self._shown_tooltip:
            return self._tooltip_box(WidgetContent.parse(None), self._shown_tooltip)

        if self.tooltip_content is None:
            return None

        text = self.formatter.vformat(
            self.tooltip_content.label, (), self._fields
        ).strip()

        if not text and self.tooltip_content.icon is None:
            return None

        return self._tooltip_box(self.tooltip_content, text)

    def _tooltip_box(self, content: WidgetContent, text: str) -> Gtk.Widget:
        box = Gtk.Box.new(Gtk.Orientation.HORIZONTAL, 0)
        box.add_css_class("bar-tooltip")

        for class_name in content.widget_classes or ():
            box.add_css_class(class_name)

        label = Gtk.Label.new(valid_text(text[: self.MAX_TEXT_LEN]))
        label.set_xalign(0)
        label.set_wrap(True)
        label.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        label.set_max_width_chars(self.TOOLTIP_WIDTH_CHARS)
        label.add_css_class("bar-tooltip-label")

        for class_name in content.label_classes or ():
            label.add_css_class(class_name)

        if content.icon is not None and content.icon != NO_ICON:
            icon = Gtk.Image.new_from_paintable(
                self.res_mgr.get_paintable(content.icon)
            )
            icon.set_pixel_size(self.res_mgr.pixel_size)
            icon.add_css_class("bar-tooltip-icon")

            for class_name in content.icon_classes or ():
                icon.add_css_class(class_name)

            if content.icon_position == IconPosition.END:
                box.append(label)
                box.append(icon)
            else:
                box.append(icon)
                box.append(label)
        else:
            box.append(label)

        return box

    def teardown(self):
        self._cancel_tooltip_timer()

        if self._popover is not None:
            self._popover.unparent()
            self._popover = None

    # Ramps

    def ramp_index(self, ramp_level: int) -> int | None:
        """Maps `ramp_level` to an index in `self.ramp`."""
        if (count := len(self.ramp)) == 0:
            return None

        if self.RAMP_FIRST_OFF:
            if ramp_level < 0 or count == 1:
                return 0
            return 1 + spread_index(ramp_level, self.max_ramp_level, count - 1)

        if ramp_level < 0:
            return None

        if self.RAMP_BY_STATE:
            return min(ramp_level, count - 1)

        return spread_index(ramp_level, self.max_ramp_level, count)

    def get_ramp(self, ramp_level: int = -1) -> WidgetContent | None:
        if (idx := self.ramp_index(ramp_level)) is None:
            return None
        return self._ramp_contents[idx]

    # Content

    def get_content(self, ramp_level: int = -1, **fields: Any) -> WidgetContent:
        return self.format_content(ramp_level, fields)

    def format_content(self, ramp_level: int, fields: dict[str, Any]) -> WidgetContent:
        """Formats the label using `fields` and picks the ramp entry for
        `ramp_level`, the `ramp` field is set to the ramp entry label."""
        base = self.content
        ramp = self.get_ramp(ramp_level)

        icon = base.icon
        tooltip = base.tooltip_text
        icon_classes = base.icon_classes
        label_classes = base.label_classes
        widget_classes = base.widget_classes

        if ramp is not None:
            fields = {"ramp": ramp.label} | fields

            if ramp.icon is not None:
                icon = ramp.icon
            if ramp.tooltip_text is not None:
                tooltip = ramp.tooltip_text
            if ramp.icon_classes is not None:
                icon_classes = ramp.icon_classes
            if ramp.label_classes is not None:
                label_classes = ramp.label_classes
            if ramp.widget_classes is not None:
                widget_classes = ramp.widget_classes

        self._fields = fields

        label = self.formatter.vformat(self._label_fmt, (), fields).strip()
        label_end = None

        if self._label_end_fmt is not None:
            label_end = self.formatter.vformat(self._label_end_fmt, (), fields).strip()

        if tooltip is not None:
            tooltip = self.formatter.vformat(tooltip, (), fields).strip() or None

        return WidgetContent(
            icon,
            base.icon_position,
            label,
            tooltip,
            icon_classes,
            label_classes,
            widget_classes,
            label_end,
        )

    def set_new_content_i(self, ramp_level: int = -1, **fields: Any):
        """Formats the label using `fields`, picks the ramp for `ramp_level`
        and schedules the widget update."""
        self.set_content_i(self.format_content(ramp_level, fields))

    def set_content_i(self, content: WidgetContent):
        """Schedules the widget update. Updates are coalesced: if GTK main
        thread did not catch up yet, only the latest content is shown."""
        self._updater.submit(content)

    def _sync_css_classes(self, widget: Gtk.Widget, classes: frozenset[str] | None):
        wanted = frozenset() if classes is None else classes - {"!none"}
        shown = self._shown_classes[widget]

        if wanted != shown:
            for class_name in shown - wanted:
                widget.remove_css_class(class_name)
            for class_name in wanted - shown:
                widget.add_css_class(class_name)
            self._shown_classes[widget] = wanted

    def _set_label(self, label: Gtk.Label, text: str):
        """The bar is as wide as its widgets need, if necessary wider than the
        output, and the graphics driver fails if it is very wide. So long
        texts, e.g. a window title or the output of a script, are ellipsized
        if there is not enough space for them."""
        text = valid_text(text[: self.MAX_TEXT_LEN])

        if not self._has_max_width:
            is_long = len(text) > self.LONG_LABEL_LEN
            mode = Pango.EllipsizeMode.END if is_long else Pango.EllipsizeMode.NONE
            label.set_ellipsize(mode)

        label.set_label(text)

    def apply_content(self, content: WidgetContent):
        """Updates GTK widgets, must be called from GTK main thread."""

        icon = None if content.icon == NO_ICON else content.icon

        if icon != self._shown_icon:
            self._shown_icon = icon

            # e.g. ramp entries having only CSS classes
            if icon is None:
                self.icon.clear()
            else:
                self.icon.set_from_paintable(self.res_mgr.get_paintable(icon))

            self.icon.set_visible(icon is not None)

        if content.label is not None and content.label != self._shown_label:
            self._shown_label = content.label
            self._set_label(self.label, content.label)

        if self.label_end is not None and content.label_end != self._shown_label_end:
            self._shown_label_end = content.label_end
            self._set_label(self.label_end, content.label_end or "")

        # shown by `build_tooltip()`
        self._shown_tooltip = content.tooltip_text

        self._sync_css_classes(self, content.widget_classes)
        self._sync_css_classes(self.label, content.label_classes)
        self._sync_css_classes(self.icon, content.icon_classes)

        if self.label_end is not None:
            self._sync_css_classes(self.label_end, content.label_classes)
