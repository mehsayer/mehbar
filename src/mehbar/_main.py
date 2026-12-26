#!/usr/bin/env python3
# ruff: noqa: E402

from __future__ import annotations

import asyncio
import ctypes
import faulthandler
import gc
import logging
import os
import signal
import sys
import threading
from pathlib import Path

try:
    import anyio
except ImportError:
    logging.critical("AnyIO (anyio) module is not found")
    sys.exit(1)
try:
    import gi
except ImportError:
    logging.critical("PyGObject (PyGObject) module is not found")
    sys.exit(1)

# GTK4 layer shell library must be loaded before libwayland-client, that is
# before GTK is imported
cdll_failed = []

for soname in ["libgtk4-layer-shell.so.0", "libgtk4-layer-shell.so.1"]:
    try:
        ctypes.CDLL(soname)
        cdll_failed.clear()
        break
    except OSError as ex:
        cdll_failed.append((soname, ex))

if cdll_failed:
    logging.critical("failed to load GTK4 layer shell library")
    for soname, ex in cdll_failed:
        logging.critical("tried '%s': %s", soname, ex)
    sys.exit(1)
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk4LayerShell", "1.0")
except ValueError as ex:
    logging.critical(str(ex))
    sys.exit(1)

from gi.repository import Gdk, Gio, GLib, Gtk, Gtk4LayerShell  # type: ignore

from . import _widgets
from .exceptions import BarConfigError
from .resource_manager import ResourceManager
from .tools import bool_option, describe_exception, number_option
from .watchdog import FrameWatchdog, LoopWatchdog, SurfaceCommitter
from .widget import BarWidget


class MehBarGUI(Gtk.ApplicationWindow):
    ANCHOR_MAP = {"top": Gtk4LayerShell.Edge.TOP, "bottom": Gtk4LayerShell.Edge.BOTTOM}
    LAYER_MAP = {
        "top": Gtk4LayerShell.Layer.TOP,
        "bottom": Gtk4LayerShell.Layer.BOTTOM,
    }
    MIN_HEIGHT = 24
    MIN_WIDTH = 256
    # of the bar and its gaps
    MAX_SIZE = 32767
    DEFAULT_ANCHOR = "top"
    DEFAULT_LAYER = "top"
    DEFAULT_HOMOGENEOUS = True
    SECTION_NAMES = ResourceManager.WIDGET_CFG_SECTIONS
    NAMESPACE = "mehbar"
    BAR_OPTIONS = frozenset(
        {
            "position",
            "layer",
            "height",
            "width",
            "gaps",
            "homogeneous",
            "icon_size",
            "theme",
            "color_scheme",
            "tooltip_trigger",
        }
    )
    STOP_TIMEOUT = 3

    def __init__(
        self,
        *args,
        cfg_dir: Path,
        theme: str | None,
        color_scheme: str | None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.res_mgr = ResourceManager(cfg_dir, theme, color_scheme)

        self._worker: threading.Thread | None = None
        self._cancel_scope: anyio.CancelScope | None = None
        # checked by the worker, in case it is stopped before it has started
        self._stop_requested = threading.Event()
        self._watchdogs: list[FrameWatchdog | LoopWatchdog] = []

        bar_cfg = self.res_mgr.bar_cfg

        # e.g. misspelled ones
        if unknown := sorted(map(str, set(bar_cfg) - self.BAR_OPTIONS)):
            logging.warning("unknown [bar] options: %s", ", ".join(unknown))

        if bar_cfg.get("tooltip_trigger", "hover") not in BarWidget.TOOLTIP_TRIGGERS:
            raise BarConfigError("'tooltip_trigger' must be 'hover' or 'click'")

        is_homogeneous = bool_option(bar_cfg, "homogeneous", self.DEFAULT_HOMOGENEOUS)

        self._setup_layer_shell(bar_cfg)

        self._round_glyph_positions()

        self._css_providers: list[Gtk.CssProvider] = []
        self._load_css()
        self._follow_color_scheme()

        self.main_box = Gtk.Box.new(Gtk.Orientation.HORIZONTAL, 0)
        self.main_box.set_homogeneous(is_homogeneous)
        self.main_box.set_valign(Gtk.Align.FILL)
        self.main_box.add_css_class("bar-horizontal")
        self.main_box.add_css_class(f"bar-{self.position}")

        self.boxes: dict[str, Gtk.Box] = {}

        for section in self.SECTION_NAMES:
            box = Gtk.Box.new(Gtk.Orientation.HORIZONTAL, 0)
            box.set_name(section)
            box.set_valign(Gtk.Align.FILL)
            self.boxes[section] = box
            self.main_box.append(box)

        self.boxes["start"].set_halign(Gtk.Align.START)
        self.boxes["end"].set_halign(Gtk.Align.END)

        if is_homogeneous:
            self.boxes["center"].set_halign(Gtk.Align.CENTER)
        else:
            self.boxes["center"].set_halign(Gtk.Align.START)
            self.boxes["center"].set_hexpand(True)

        self.set_child(self.main_box)

        self.widgets = self._create_widgets()

    def _setup_layer_shell(self, bar_cfg: dict):
        position = bar_cfg.get("position", self.DEFAULT_ANCHOR)
        if (
            not isinstance(position, str)
            or (anchor := self.ANCHOR_MAP.get(position)) is None
        ):
            logging.warning("unknown bar position '%s'", position)
            position = self.DEFAULT_ANCHOR
            anchor = self.ANCHOR_MAP[position]

        self.position = position

        layer_name = bar_cfg.get("layer", self.DEFAULT_LAYER)
        if (
            not isinstance(layer_name, str)
            or (layer := self.LAYER_MAP.get(layer_name)) is None
        ):
            logging.warning("unknown bar layer '%s'", layer_name)
            layer = self.LAYER_MAP[self.DEFAULT_LAYER]

        height = number_option(
            bar_cfg, "height", self.MIN_HEIGHT, 1, self.MAX_SIZE, integer=True
        )
        width = number_option(
            bar_cfg, "width", 0, None, self.MAX_SIZE, integer=True, clamp=True
        )
        gaps = bar_cfg.get("gaps", [0, 0, 0, 0])

        if not isinstance(gaps, list) or not all(
            isinstance(gap, int) and 0 <= gap <= self.MAX_SIZE for gap in gaps
        ):
            logging.warning("bar gaps must be a list of non-negative integers")
            gaps = [0, 0, 0, 0]
        elif len(gaps) == 2:
            # vertical, horizontal
            gaps = gaps * 2
        elif len(gaps) != 4:
            logging.warning("bar gaps must be a list of either 2 or 4 integers")
            gaps = [0, 0, 0, 0]

        Gtk4LayerShell.init_for_window(self)
        Gtk4LayerShell.set_namespace(self, self.NAMESPACE)
        Gtk4LayerShell.set_layer(self, layer)
        Gtk4LayerShell.set_anchor(self, anchor, True)
        Gtk4LayerShell.set_margin(self, Gtk4LayerShell.Edge.TOP, gaps[0])
        Gtk4LayerShell.set_margin(self, Gtk4LayerShell.Edge.LEFT, gaps[1])
        Gtk4LayerShell.set_margin(self, Gtk4LayerShell.Edge.BOTTOM, gaps[2])
        Gtk4LayerShell.set_margin(self, Gtk4LayerShell.Edge.RIGHT, gaps[3])
        Gtk4LayerShell.auto_exclusive_zone_enable(self)

        if width > self.MIN_WIDTH:
            # fixed width, centered horizontally
            self.set_default_size(width, height)
        else:
            # stretch over the whole output
            Gtk4LayerShell.set_anchor(self, Gtk4LayerShell.Edge.LEFT, True)
            Gtk4LayerShell.set_anchor(self, Gtk4LayerShell.Edge.RIGHT, True)
            self.set_default_size(-1, height)

    @staticmethod
    def _round_glyph_positions():
        # GTK 4.16+ renders text at fractional positions by default, and hinted
        # glyphs then overflow the bounds GTK computes for the text by a pixel:
        # changed labels leave descenders and underscores of their old text
        # behind, partial redraws do not cover them. Hinted font metrics put the
        # glyphs on whole pixels.
        settings = Gtk.Settings.get_default()
        if settings is None or settings.find_property("gtk-font-rendering") is None:
            return
        settings.set_property("gtk-font-rendering", Gtk.FontRendering.MANUAL)
        settings.set_property("gtk-hint-font-metrics", True)

    def _follow_color_scheme(self):
        if not self.res_mgr.follows_desktop:
            return

        def _changed(*_):
            if self.res_mgr.update_color_scheme():
                logging.info("color scheme changed to '%s'", self.res_mgr.color_scheme)
                try:
                    self._load_css()
                except OSError as ex:
                    logging.error("the style sheets stay as they are: %s", ex)

        # GTK 4.20 follows the color scheme of the desktop portal or GSettings
        settings = Gtk.Settings.get_default()
        for prop in ("gtk-interface-color-scheme", "gtk-application-prefer-dark-theme"):
            if settings.find_property(prop) is not None:
                settings.connect(f"notify::{prop}", _changed)

        schema_name = "org.gnome.desktop.interface"
        source = Gio.SettingsSchemaSource.get_default()

        if source is not None and (schema := source.lookup(schema_name, True)):
            if schema.has_key("color-scheme"):
                # kept, signals stop with the last reference
                self._gsettings = Gio.Settings.new(schema_name)
                self._gsettings.connect("changed::color-scheme", _changed)

    def _load_css(self):
        """Loads the style sheets of the color scheme, replacing loaded ones."""
        display = Gdk.Display.get_default()
        # read first, the loaded ones stay if that fails
        style_sheets = self.res_mgr.get_css()

        for provider in self._css_providers:
            Gtk.StyleContext.remove_provider_for_display(display, provider)

        self._css_providers.clear()

        # later style sheets take precedence
        for prio, (label, css) in enumerate(style_sheets):

            def _on_error(_provider, section, error, label=label):
                loc = section.get_start_location()
                logging.warning(
                    "%s:%d:%d: %s",
                    label,
                    loc.lines + 1,
                    loc.line_chars + 1,
                    error.message,
                )

            provider = Gtk.CssProvider()
            provider.connect("parsing-error", _on_error)
            provider.load_from_bytes(GLib.Bytes.new(css))

            Gtk.StyleContext.add_provider_for_display(
                display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION + prio
            )
            self._css_providers.append(provider)

    def _new_widget(self, name: str, unique_types: set[str]) -> BarWidget:
        widget_cfg = self.res_mgr.get_cfg_for_name(name)

        if (wtype := widget_cfg.get("type")) is None:
            raise BarConfigError("widget type not specified")

        widget_cls = _widgets.get_widget_class(wtype)

        if widget_cls.UNIQUE and wtype in unique_types:
            raise BarConfigError(f"widget of type '{wtype}' must be unique")

        widget = widget_cls(name, self.res_mgr)

        # a widget that failed to start does not count
        if widget_cls.UNIQUE:
            unique_types.add(wtype)

        return widget

    def _create_widgets(self) -> list[tuple[str, BarWidget]]:
        widgets = []
        unique_types: set[str] = set()
        failed = False

        for section in self.SECTION_NAMES:
            box = self.boxes[section]

            for name, widget_cfg in self.res_mgr.cfg.get(section, {}).items():
                try:
                    widget = self._new_widget(name, unique_types)
                except Exception as ex:
                    failed = True
                    logging.error(
                        "disabling widget '%s' of type '%s': %s",
                        name,
                        widget_cfg.get("type", "unknown"),
                        describe_exception(ex),
                    )
                else:
                    box.append(widget)
                    widgets.append((name, widget))

        # frees what is left of failed widgets here: garbage is otherwise
        # collected by any thread, and GTK is not thread-safe
        if failed:
            gc.collect()

        return widgets

    # Widget event loop, runs on its own thread

    def start_widgets(self):
        self._worker = threading.Thread(
            target=self._worker_main, name="AIO Worker", daemon=True
        )
        self._worker.start()

    def stop_widgets(self) -> bool:
        """Cancels widget tasks and waits for the event loop to finish.
        Returns `False` if it did not finish in time."""
        if self._worker is None or not self._worker.is_alive():
            return True

        self._stop_requested.set()

        if (scope := self._cancel_scope) is not None:
            self.res_mgr.loop.call_soon(scope.cancel)

        self._worker.join(self.STOP_TIMEOUT)

        if self._worker.is_alive():
            logging.warning("widgets did not stop in %d seconds", self.STOP_TIMEOUT)
            return False

        return True

    def _worker_main(self):
        try:
            anyio.run(self._run_widgets, backend="asyncio")
        except BaseException as ex:  # e.g. SystemExit
            logging.critical("widget event loop failed: %s", describe_exception(ex))
        else:
            if self._stop_requested.is_set():
                return
            logging.critical("widget event loop ended unexpectedly")

        # a bar that silently stopped updating is worse than no bar
        GLib.idle_add(self._quit_on_failure)

    def _quit_on_failure(self) -> bool:
        if (app := self.get_application()) is not None:
            app.exit_status = os.EX_SOFTWARE
            app.quit()
        return GLib.SOURCE_REMOVE

    async def _run_widgets(self):
        self.res_mgr.loop.attach()

        try:
            async with anyio.create_task_group() as grp:
                self._cancel_scope = grp.cancel_scope

                if self._stop_requested.is_set():
                    grp.cancel_scope.cancel()

                for name, widget in self.widgets:
                    grp.start_soon(self._run_widget, widget, name=name)

                # keep event driven widgets alive
                await anyio.sleep_forever()
        finally:
            self.res_mgr.loop.detach()

    async def _run_widget(self, widget: BarWidget):
        # lets the widget stop itself on errors in GTK main thread callbacks
        with anyio.CancelScope() as widget.cancel_scope:
            try:
                await widget.run_wrapper()
            except asyncio.CancelledError as ex:
                if (
                    widget.cancel_scope.cancel_called
                    or self._cancel_scope.cancel_called
                ):
                    raise
                # e.g. a library cancelled a task the widget was waiting for:
                # AnyIO would silently stop all widgets
                error = RuntimeError("cancelled from outside of the widget")
                error.__cause__ = ex
                GLib.idle_add(widget.fail, error)
            except Exception as ex:
                GLib.idle_add(widget.fail, ex)

    # Watchdogs, GTK main thread

    def start_watchdogs(self):
        self._watchdogs.append(LoopWatchdog(self.res_mgr.loop, self._worker))

        try:
            commit = SurfaceCommitter().commit
        except (OSError, AttributeError) as ex:
            logging.warning("a bar that is not drawn will not be noticed: %s", ex)
        else:
            self._watchdogs.append(FrameWatchdog(self, commit, self._quit_on_failure))

        for watchdog in self._watchdogs:
            watchdog.start()

    def stop_watchdogs(self):
        for watchdog in self._watchdogs:
            watchdog.stop()
        self._watchdogs.clear()


class MehBar(Gtk.Application):
    def __init__(
        self,
        cfg_dir: Path,
        theme: str | None = None,
        color_scheme: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.cfg_dir = cfg_dir
        self.theme = theme
        self.color_scheme = color_scheme
        self.win: MehBarGUI | None = None
        self.exit_status = os.EX_OK
        self.widgets_stopped = True

    def do_activate(self):
        if self.win is not None:
            self.win.present()
            return

        try:
            self.win = MehBarGUI(
                cfg_dir=self.cfg_dir,
                theme=self.theme,
                color_scheme=self.color_scheme,
                application=self,
            )
        except BarConfigError as ex:
            logging.critical("configuration error: %s", ex)
            self.exit_status = os.EX_CONFIG
            self.quit()
            return
        except Exception as ex:
            logging.critical("initialization failed: %s", describe_exception(ex))
            self.exit_status = os.EX_SOFTWARE
            self.quit()
            return

        self.win.present()
        self.win.start_widgets()
        self.win.start_watchdogs()

    def do_shutdown(self):
        if self.win is not None:
            self.win.stop_watchdogs()
            self.widgets_stopped = self.win.stop_widgets()
        Gtk.Application.do_shutdown(self)


def entrypoint(**kwargs) -> int:
    app = MehBar(
        application_id="org.codeberg.mehsayer.mehbar",
        flags=Gio.ApplicationFlags.DEFAULT_FLAGS,
        **kwargs,
    )

    # `kill -USR1` logs what all threads are doing, even if they are blocked
    if sys.stderr is not None:
        faulthandler.register(signal.SIGUSR1)

    def _quit():
        app.quit()
        return GLib.SOURCE_REMOVE

    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, _quit)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, _quit)

    # the application ID is unique: a second instance would only activate the
    # running one, ignoring its own options
    app.register(None)

    if app.get_is_remote():
        logging.warning("mehbar is already running, stop it to apply new options")
        return os.EX_OK

    status = app.run() or app.exit_status

    if not app.widgets_stopped:
        # the widget thread may be inside native code, e.g. of pulsectl, do
        # not finalize the interpreter under it
        logging.shutdown()
        os._exit(status)

    return status
