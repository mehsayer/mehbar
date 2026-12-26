"""The bar window and the application. The window is never shown."""

import logging
import os
import signal
import threading
from types import SimpleNamespace

import pytest
from gi.repository import GLib, Gtk, Gtk4LayerShell

from mehbar import _main, resource_manager
from mehbar._main import MehBar, MehBarGUI
from mehbar.exceptions import BarConfigError
from mehbar.widget import WidgetBase

pytestmark = pytest.mark.display

EDGE = Gtk4LayerShell.Edge
LAYER = Gtk4LayerShell.Layer

WIDGETS = '[start.a]\ntype = "static"\nlabel = "a"\n'


class _LayerShell:
    """Records what the window asks for."""

    Edge = EDGE
    Layer = LAYER

    def __init__(self):
        self.anchors = set()
        self.margins = {}
        self.layer = None
        self.exclusive = False

    def init_for_window(self, _window):
        pass

    def set_namespace(self, _window, name):
        assert name == "mehbar"

    def set_layer(self, _window, layer):
        self.layer = layer

    def set_anchor(self, _window, edge, state):
        assert state
        self.anchors.add(edge)

    def set_margin(self, _window, edge, margin):
        self.margins[edge] = margin

    def auto_exclusive_zone_enable(self, _window):
        self.exclusive = True


@pytest.fixture
def layer_shell(monkeypatch):
    shell = _LayerShell()
    monkeypatch.setattr(_main, "Gtk4LayerShell", shell)
    return shell


@pytest.fixture
def make_window(tmp_path, layer_shell):
    """Returns a function creating a window for the configuration."""
    windows = []

    def _make(config="", cls=MehBarGUI):
        (tmp_path / "config.toml").write_text(config)
        window = cls(cfg_dir=tmp_path, theme=None, color_scheme="dark")
        windows.append(window)
        return window

    yield _make

    for window in windows:
        # style sheets are of the display
        for provider in window._css_providers:
            Gtk.StyleContext.remove_provider_for_display(window.get_display(), provider)
        window.destroy()


# Placement


def test_defaults(make_window, layer_shell, caplog):
    window = make_window(WIDGETS)

    assert layer_shell.anchors == {EDGE.TOP, EDGE.LEFT, EDGE.RIGHT}
    assert layer_shell.layer == LAYER.TOP
    assert set(layer_shell.margins.values()) == {0}
    assert layer_shell.exclusive
    assert window.main_box.has_css_class("bar-top")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_placement(make_window, layer_shell):
    window = make_window(
        '[bar]\nposition = "bottom"\nlayer = "bottom"\nheight = 40\nwidth = 900\n'
        f"gaps = [1, 2, 3, 4]\nhomogeneous = false\n{WIDGETS}"
    )

    # centered
    assert layer_shell.anchors == {EDGE.BOTTOM}
    assert layer_shell.layer == LAYER.BOTTOM
    assert tuple(window.get_default_size()) == (900, 40)
    assert layer_shell.margins == {
        EDGE.TOP: 1,
        EDGE.LEFT: 2,
        EDGE.BOTTOM: 3,
        EDGE.RIGHT: 4,
    }
    assert window.main_box.has_css_class("bar-bottom")
    assert not window.main_box.get_homogeneous()
    assert window.boxes["center"].get_hexpand()


@pytest.mark.parametrize("width", [-5, 0, 256])
def test_narrow_bars_are_stretched(make_window, layer_shell, width):
    make_window(f"[bar]\nwidth = {width}\n{WIDGETS}")
    assert {EDGE.LEFT, EDGE.RIGHT} < layer_shell.anchors


@pytest.mark.parametrize(
    ("gaps", "margins", "warning"),
    [
        ("[5, 9]", (5, 9, 5, 9), None),
        ("[5]", (0, 0, 0, 0), "either 2 or 4"),
        ("[1, 2, -3, 4]", (0, 0, 0, 0), "non-negative integers"),
        ("[1.5, 2]", (0, 0, 0, 0), "non-negative integers"),
        ("[99999, 2]", (0, 0, 0, 0), "non-negative integers"),
        ("5", (0, 0, 0, 0), "non-negative integers"),
    ],
)
def test_gaps(make_window, layer_shell, caplog, gaps, margins, warning):
    make_window(f"[bar]\ngaps = {gaps}\n{WIDGETS}")
    edges = (EDGE.TOP, EDGE.LEFT, EDGE.BOTTOM, EDGE.RIGHT)
    assert tuple(layer_shell.margins[edge] for edge in edges) == margins
    assert warning is None or warning in caplog.text


@pytest.mark.parametrize(
    ("options", "warning"),
    [
        ('position = "left"', "unknown bar position 'left'"),
        ("position = []", "unknown bar position '[]'"),
        ('layer = "overlay"', "unknown bar layer 'overlay'"),
        ("layer = 5", "unknown bar layer '5'"),
        ("colour = 1\nsize = 2", "unknown [bar] options: colour, size"),
    ],
)
def test_tolerated_options(make_window, layer_shell, caplog, options, warning):
    make_window(f"[bar]\n{options}\n{WIDGETS}")
    assert warning in caplog.text
    assert EDGE.TOP in layer_shell.anchors and layer_shell.layer == LAYER.TOP


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("height = 0", r"'height' must be an integer in 1\.\.32767"),
        ("height = 99999", "'height' must be an integer in"),
        ("height = 24.5", "'height' must be an integer"),
        ('height = "24"', "'height' must be an integer"),
        ("width = nan", "'width' must be an integer"),
        ('homogeneous = "no"', "'homogeneous' must be true or false"),
        ('tooltip_trigger = "never"', "'tooltip_trigger' must be 'hover' or 'click'"),
        ("icon_size = true", "'icon_size' must be a number"),
    ],
)
def test_invalid_options(make_window, options, message):
    with pytest.raises(BarConfigError, match=message):
        make_window(f"[bar]\n{options}\n{WIDGETS}")


# Widgets


def _names(window):
    names = {}
    for section, box in window.boxes.items():
        names[section] = []
        child = box.get_first_child()
        while child is not None:
            names[section].append(child.get_name())
            child = child.get_next_sibling()
    return names


def test_widgets_are_in_their_sections(make_window):
    window = make_window(
        '[end.z]\ntype = "static"\nlabel = "z"\n'
        '[start.b]\ntype = "static"\nlabel = "b"\n'
        '[start.a]\ntype = "static"\nlabel = "a"\n'
    )
    assert _names(window) == {"start": ["b", "a"], "center": [], "end": ["z"]}
    assert [name for name, _ in window.widgets] == ["b", "a", "z"]


def test_failing_widgets_do_not_stop_the_others(make_window, monkeypatch, caplog):
    collected = []
    monkeypatch.setattr(_main.gc, "collect", lambda: collected.append(1))

    window = make_window(
        '[start.none]\nlabel = "x"\n'
        '[start.typo]\ntype = "clock"\n'
        '[start.bad]\ntype = "static"\nlabel = "{"\n'
        '[start.good]\ntype = "static"\nlabel = "x"\n'
    )

    assert _names(window)["start"] == ["good"]
    assert "disabling widget 'none' of type 'unknown': widget type not" in caplog.text
    assert "disabling widget 'typo' of type 'clock'" in caplog.text
    assert "disabling widget 'bad' of type 'static': invalid format" in caplog.text
    # not left to another thread
    assert collected == [1]


def test_failed_widgets_are_freed_by_the_main_thread(make_window, monkeypatch):
    """The worker would free them later otherwise, and GTK is not thread-safe."""
    created, freed = [], []
    new = Gtk.Label.new

    def _new(*args):
        label = new(*args)
        created.append(1)
        label.weak_ref(lambda: freed.append(threading.current_thread()))
        return label

    monkeypatch.setattr(Gtk.Label, "new", _new)
    # fails once its label exists
    make_window(
        '[start.bad]\ntype = "temperature"\ninterval = 3\nlabel = "{no_such_sensor}"'
    )
    assert created and freed == [threading.main_thread()] * len(created)


def test_garbage_is_not_collected_without_need(make_window, monkeypatch):
    monkeypatch.setattr(_main.gc, "collect", lambda: pytest.fail("collected"))
    make_window(WIDGETS)


def test_several_widgets_of_a_type(make_window, caplog):
    window = make_window(
        "".join(
            f'[start.{name}]\ntype = "{wtype}"\ninterval = 5\nlabel = "x"\n'
            for name, wtype in {
                "m1": "memory_usage",
                "m2": "memory_usage",
                "w1": "i3_workspaces",
                "w2": "i3_workspaces",
                # fails, which does not count
                "c0": 'cpu_usage"\ntooltip = "{',
                "c1": "cpu_usage",
                "c2": "cpu_usage",
            }.items()
        )
    )
    names = _names(window)["start"]
    assert [n for n in names if n[0] in "mc"] == ["m1", "m2", "c1"]
    assert "disabling widget 'c2' of type 'cpu_usage': widget of type" in caplog.text


# Style sheets


def test_style_sheet_errors_are_located(make_window, tmp_path, caplog):
    (tmp_path / "style.css").write_text("label { color: red; }\nlabel { colour: red; }")
    window = make_window(WIDGETS)

    assert f"{tmp_path}/style.css:2:9: " in caplog.text
    assert len(window._css_providers) == len(window.res_mgr.get_css())


@pytest.fixture
def desktop(monkeypatch):
    """The color scheme of the desktop."""
    desktop = SimpleNamespace(color_scheme="dark")
    monkeypatch.setattr(
        resource_manager, "detect_color_scheme", lambda: desktop.color_scheme
    )
    settings = Gtk.Settings.get_default()
    prop = "gtk-application-prefer-dark-theme"
    before = settings.get_property(prop)

    def _change(color_scheme):
        desktop.color_scheme = color_scheme
        settings.set_property(prop, not settings.get_property(prop))

    desktop.change = _change
    yield desktop
    settings.set_property(prop, before)


def test_color_scheme_of_the_desktop_is_followed(
    make_window, tmp_path, desktop, caplog, monkeypatch
):
    caplog.set_level(logging.INFO)
    (tmp_path / "style-light.css").write_text("label { color: red; }")

    class _Window(MehBarGUI):
        def __init__(self, **kwargs):
            super().__init__(**kwargs | {"color_scheme": None})

    window = make_window(WIDGETS, _Window)

    def _labels():
        return [label for label, _ in window.res_mgr.get_css()]

    loaded = window._css_providers.copy()
    assert f"{tmp_path}/style-light.css" not in _labels()

    # another setting
    desktop.change("dark")
    assert window._css_providers == loaded

    desktop.change("light")
    assert "color scheme changed to 'light'" in caplog.text
    assert f"{tmp_path}/style-light.css" in _labels()
    assert not set(window._css_providers) & set(loaded)

    # e.g. the file is being replaced: the bar keeps its style
    loaded = window._css_providers.copy()

    def _fail():
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(window.res_mgr, "get_css", _fail)
    desktop.change("dark")
    assert window._css_providers == loaded
    assert "the style sheets stay as they are" in caplog.text


def test_configured_color_scheme_is_kept(make_window, desktop):
    window = make_window(WIDGETS)
    loaded = window._css_providers.copy()
    desktop.change("light")
    assert window._css_providers == loaded


def test_glyphs_are_on_whole_pixels(monkeypatch):
    class _Settings:
        def __init__(self, *properties):
            self.properties = properties
            self.values = {}

        def find_property(self, name):
            return name if name in self.properties else None

        def set_property(self, name, value):
            self.values[name] = value

    def _values(settings):
        fake = SimpleNamespace(get_default=lambda: settings)
        monkeypatch.setattr(_main.Gtk, "Settings", fake, raising=False)
        MehBarGUI._round_glyph_positions()
        return settings and settings.values

    assert _values(_Settings("gtk-font-rendering"))["gtk-hint-font-metrics"] is True
    # before GTK 4.16
    assert _values(_Settings()) == {}
    assert _values(None) is None


# Watchdogs


def test_watchdogs(make_window, monkeypatch, caplog):
    window = make_window(WIDGETS)
    committer = SimpleNamespace(commit=lambda _window: None)
    monkeypatch.setattr(_main, "SurfaceCommitter", lambda: committer)

    window.start_watchdogs()
    loop, frames = window._watchdogs
    sources = [loop._source, frames._source]
    assert all(sources)
    window.stop_watchdogs()
    assert not window._watchdogs and not loop._source and not frames._source

    # e.g. without libwayland-client: still notices a blocked event loop
    def _fail():
        raise OSError("no library")

    monkeypatch.setattr(_main, "SurfaceCommitter", _fail)
    window.start_watchdogs()
    assert len(window._watchdogs) == 1
    assert "will not be noticed: no library" in caplog.text
    window.stop_watchdogs()


def test_widgets_run_until_they_are_stopped(make_window):
    window = make_window(WIDGETS)
    # not started
    assert window.stop_widgets()

    window.start_widgets()
    assert window._worker.is_alive()
    assert window.stop_widgets()
    assert not window._worker.is_alive()


def test_widgets_that_do_not_stop(make_window, caplog):
    window = make_window(WIDGETS)
    joined = []
    window._worker = SimpleNamespace(is_alive=lambda: True, join=joined.append)

    assert not window.stop_widgets()
    assert joined == [window.STOP_TIMEOUT]
    assert "widgets did not stop in 3 seconds" in caplog.text


def test_bar_quits_if_its_widgets_failed(make_window, monkeypatch):
    window = make_window(WIDGETS)
    app = SimpleNamespace(exit_status=0, quits=0)
    app.quit = lambda: setattr(app, "quits", app.quits + 1)

    monkeypatch.setattr(window, "get_application", lambda: None)
    assert window._quit_on_failure() is GLib.SOURCE_REMOVE
    monkeypatch.setattr(window, "get_application", lambda: app)
    window._quit_on_failure()
    assert (app.exit_status, app.quits) == (os.EX_SOFTWARE, 1)


# The application


class _Window:
    """A stand-in for the bar window."""

    def __init__(self, error=None):
        self.calls = []
        self.error = error
        self.stops = True

    def __call__(self, **kwargs):
        if self.error is not None:
            raise self.error
        self.kwargs = kwargs
        return self

    def present(self):
        self.calls.append("present")

    def start_widgets(self):
        self.calls.append("start_widgets")

    def start_watchdogs(self):
        self.calls.append("start_watchdogs")

    def stop_watchdogs(self):
        self.calls.append("stop_watchdogs")

    def stop_widgets(self):
        self.calls.append("stop_widgets")
        return self.stops


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    def _make(window):
        monkeypatch.setattr(_main, "MehBarGUI", window)
        monkeypatch.setattr(Gtk.Application, "do_shutdown", lambda _self: None)
        app = MehBar(tmp_path, "theme", "light")
        app.quits = []
        app.quit = lambda: app.quits.append(1)
        return app

    return _make


def test_activation(make_app, tmp_path):
    window = _Window()
    app = make_app(window)

    app.do_activate()
    assert window.kwargs == {
        "cfg_dir": tmp_path,
        "theme": "theme",
        "color_scheme": "light",
        "application": app,
    }
    assert window.calls == ["present", "start_widgets", "start_watchdogs"]

    # by a second instance
    window.calls.clear()
    app.do_activate()
    assert window.calls == ["present"]

    window.calls.clear()
    window.stops = False
    app.do_shutdown()
    assert window.calls == ["stop_watchdogs", "stop_widgets"]
    assert not app.widgets_stopped


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (BarConfigError("wrong"), os.EX_CONFIG, "configuration error: wrong"),
        (ValueError("bad"), os.EX_SOFTWARE, "initialization failed: ValueError: bad"),
    ],
)
def test_failing_activation(make_app, caplog, error, status, message):
    app = make_app(_Window(error))
    app.do_activate()
    assert app.exit_status == status and app.quits
    assert message in caplog.text
    # there is nothing to stop
    app.do_shutdown()
    assert app.widgets_stopped


class _App:
    """A stand-in for the application, for `entrypoint()`."""

    def __init__(self, remote=False, status=0, exit_status=0, stopped=True):
        self.remote, self.status = remote, status
        self.exit_status, self.widgets_stopped = exit_status, stopped
        self.quits = 0

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return self

    def register(self, _cancellable):
        pass

    def get_is_remote(self):
        return self.remote

    def run(self):
        assert not self.remote
        return self.status

    def quit(self):
        self.quits += 1


@pytest.fixture
def run_app(monkeypatch):
    """Runs `entrypoint()`, returns its status and handlers of signals."""

    def _run(app):
        handlers = {}
        monkeypatch.setattr(_main, "MehBar", app)
        monkeypatch.setattr(_main.faulthandler, "register", lambda _signum: None)
        monkeypatch.setattr(
            GLib,
            "unix_signal_add",
            lambda _prio, signum, handler: handlers.update({signum: handler}),
        )
        return _main.entrypoint(theme="t"), handlers

    return _run


def test_entrypoint(run_app):
    app = _App()
    status, handlers = run_app(app)
    assert status == 0
    assert app.kwargs["theme"] == "t"

    assert set(handlers) == {signal.SIGINT, signal.SIGTERM}
    for handler in handlers.values():
        assert handler() is GLib.SOURCE_REMOVE
    assert app.quits == 2


def test_exit_status(run_app):
    assert run_app(_App(status=1))[0] == 1
    assert run_app(_App(exit_status=os.EX_CONFIG))[0] == os.EX_CONFIG


def test_second_instance(run_app, caplog):
    assert run_app(_App(remote=True))[0] == os.EX_OK
    assert "already running" in caplog.text


def test_exit_with_a_blocked_worker(run_app, monkeypatch):
    """The interpreter is not finalized under native code."""

    def _exit(status):
        raise SystemExit(status)

    monkeypatch.setattr(_main.os, "_exit", _exit)
    monkeypatch.setattr(_main.logging, "shutdown", lambda: None)
    with pytest.raises(SystemExit) as info:
        run_app(_App(exit_status=3, stopped=False))
    assert info.value.code == 3


def test_widgets_are_kept_apart(make_window):
    """Each has its own configuration and name."""
    window = make_window(WIDGETS + '[end.b]\ntype = "static"\nlabel = "b"\n')
    (_, first), (_, second) = window.widgets
    assert isinstance(first, WidgetBase) and first.cfg is not second.cfg
    assert (first.widget_name, second.widget_name) == ("a", "b")
