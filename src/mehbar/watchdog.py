"""Notices a bar that is still there, but stopped updating."""

import ctypes
import logging
import sys
import threading
import time
import traceback
from collections.abc import Callable, Generator, Iterator

from gi.repository import GLib, Gtk  # type: ignore

from .resource_manager import EventLoopBridge


class SurfaceCommitter:
    """Calls `wl_surface.commit` on the surface of a window, which GTK has no
    API for."""

    WL_SURFACE_COMMIT = 6

    def __init__(self):
        # both are loaded already
        gtk = ctypes.CDLL("libgtk-4.so.1")
        wayland = ctypes.CDLL("libwayland-client.so.0")

        self._get_wl_surface = gtk.gdk_wayland_surface_get_wl_surface
        self._get_wl_surface.argtypes = [ctypes.c_void_p]
        self._get_wl_surface.restype = ctypes.c_void_p

        self._get_version = wayland.wl_proxy_get_version
        self._get_version.argtypes = [ctypes.c_void_p]
        self._get_version.restype = ctypes.c_uint32

        self._marshal = wayland.wl_proxy_marshal_flags
        self._marshal.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self._marshal.restype = ctypes.c_void_p

    def commit(self, window: Gtk.Window):
        if (surface := window.get_surface()) is None:
            return

        # the hash of a GObject wrapper is the address of the object
        if wl_surface := self._get_wl_surface(hash(surface)):
            version = self._get_version(wl_surface)
            self._marshal(wl_surface, self.WL_SURFACE_COMMIT, None, version, 0)
            window.get_display().flush()


class FrameWatchdog:
    """Revives a window GTK stopped drawing, GTK main thread only.

    GTK draws a frame once the compositor asks for it, in reply to a request
    committed with the previous frame. If the graphics driver fails to present
    a frame, e.g. when an output is powered on, the request is never
    committed, and the window is not drawn again. Committing it by hand gets
    GTK going. It does nothing if the compositor just does not need frames,
    e.g. while the output is off or a fullscreen window covers the bar.

    If only the one requested frame follows, the driver keeps failing: the
    window is mapped again to get a new surface, `on_failure()` is called if
    that does not help either."""

    CHECK_INTERVAL = 30
    # time for a requested frame to be drawn
    FRAME_TIMEOUT = 2
    # checks in a row, before the window is mapped again
    MAX_FAILURES = 2

    def __init__(
        self,
        window: Gtk.Window,
        commit: Callable[[Gtk.Window], None],
        on_failure: Callable[[], object],
    ):
        self._window = window
        self._commit = commit
        self._on_failure = on_failure
        self._failures = 0
        self._last: int | None = None
        self._probe: Iterator[None] | None = None
        self._source = 0

    def start(self):
        self._schedule(self.CHECK_INTERVAL)

    def stop(self):
        if self._source:
            GLib.source_remove(self._source)
            self._source = 0

    def _schedule(self, seconds: int):
        self._source = GLib.timeout_add_seconds(seconds, self._step)

    def _step(self) -> bool:
        self._source = 0

        if self._probe is None:
            self._probe = self.check()
        try:
            next(self._probe)
        except StopIteration:
            self._probe = None
            self._schedule(self.CHECK_INTERVAL)
        else:
            self._schedule(self.FRAME_TIMEOUT)

        return GLib.SOURCE_REMOVE

    def _frames(self) -> int | None:
        clock = self._window.get_frame_clock()
        return None if clock is None else clock.get_frame_counter()

    def check(self) -> Iterator[None]:
        """Each `yield` waits for `FRAME_TIMEOUT`."""
        if not self._window.get_mapped():
            return

        last, self._last = self._last, self._frames()

        if last is None:
            return

        if self._last != last:
            self._failures = 0
            return

        # there may have been nothing to draw
        self._window.queue_draw()
        yield

        if self._frames() == last:
            self._commit(self._window)
            yield

            if self._frames() == last:
                # not shown at the moment
                return

            if not (yield from self._draws()):
                self._failures += 1

                if self._failures < self.MAX_FAILURES:
                    logging.error("the bar is not drawn, the graphics driver fails")
                    self._last = self._frames()
                    return

                logging.error("the bar is still not drawn, showing it again")
                self._window.set_visible(False)
                self._window.set_visible(True)
                yield

                # checked right away: a surface that never had a frame gets no
                # requests, as if it was not shown
                if not (yield from self._draws()):
                    logging.critical("the bar cannot be drawn")
                    self._on_failure()
                    return

            logging.warning("the bar was not drawn, probably a frame failed: fixed")

        self._failures = 0
        self._last = self._frames()

    def _draws(self) -> Generator[None, None, bool]:
        """Whether a frame follows the latest one."""
        frames = self._frames()
        self._window.queue_draw()
        yield
        return self._frames() != frames


class LoopWatchdog:
    """Logs what blocks the widget event loop, GTK main thread only."""

    CHECK_INTERVAL = 30

    def __init__(self, loop: EventLoopBridge, thread: threading.Thread):
        self._loop = loop
        self._thread = thread
        self._asked_at: float | None = None
        self._reported = False
        self._source = 0

    def start(self):
        self._source = GLib.timeout_add_seconds(self.CHECK_INTERVAL, self.check)

    def stop(self):
        if self._source:
            GLib.source_remove(self._source)
            self._source = 0

    def _answer(self):
        # event loop thread
        asked_at, self._asked_at = self._asked_at, None

        if self._reported and asked_at is not None:
            self._reported = False
            logging.warning(
                "widgets update again, after %d seconds", time.monotonic() - asked_at
            )

    def check(self) -> bool:
        if self._asked_at is None:
            self._asked_at = time.monotonic()

            if not self._loop.call_soon(self._answer):
                # not running
                self._asked_at = None
        elif not self._reported:
            self._reported = True
            frame = sys._current_frames().get(self._thread.ident or 0)
            stack = "".join(traceback.format_stack(frame)) if frame else "no stack"
            logging.error("widgets do not update, their event loop is at:\n%s", stack)

        return GLib.SOURCE_CONTINUE
