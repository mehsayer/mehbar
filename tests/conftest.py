import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")

import anyio  # noqa: E402
import pytest  # noqa: E402

# importing Gtk initializes it, opening the default display
from gi.repository import Gdk, Gtk  # noqa: E402, F401


def pytest_collection_modifyitems(config, items):
    if Gdk.Display.get_default() is not None:
        return

    skip = pytest.mark.skip(reason="needs a Wayland display")

    for item in items:
        if "display" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def make_res_mgr(tmp_path):
    """Returns a function creating a `ResourceManager` for a configuration
    directory containing `config_toml`."""
    from mehbar.resource_manager import ResourceManager

    def _make(config_toml: str = "", theme=None, color_scheme=None):
        (tmp_path / "config.toml").write_text(config_toml)
        return ResourceManager(tmp_path, theme, color_scheme)

    return _make


@pytest.fixture
def new_widget(make_res_mgr):
    """Returns a function creating the widget 'w' of the type, in a box. `options`
    are those of the widget, `bar` those of the bar."""
    from mehbar._widgets import get_widget_class

    boxes = []

    def _new(widget_type, options="", bar=""):
        res_mgr = make_res_mgr(
            f'[bar]\n{bar}\n[start.w]\ntype = "{widget_type}"\n{options}'
        )
        widget = get_widget_class(widget_type)("w", res_mgr)
        boxes.append(Gtk.Box())
        boxes[-1].append(widget)
        return widget

    return _new


@pytest.fixture
def poll():
    """Returns a function that runs a polling widget for `count` intervals.
    `before(idx)` is called before each of them. Returns what the widget has
    shown after each: whether it is available, and its fields."""

    def _poll(widget, count=1, before=None):
        states = []
        started = 0

        async def _sleep_interval():
            nonlocal started

            if started:
                states.append((widget._available, dict(widget._fields)))
            if started == count:
                return False
            if before is not None:
                before(started)

            started += 1
            return True

        widget.sleep_interval = _sleep_interval
        anyio.run(widget.run)
        return states

    return _poll


@pytest.fixture
def local_time(monkeypatch):
    """Returns a function that sets the time zone."""
    import time

    def _set(zone):
        monkeypatch.setenv("TZ", zone)
        time.tzset()

    yield _set

    monkeypatch.undo()
    time.tzset()
