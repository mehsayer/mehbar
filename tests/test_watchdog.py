import logging
import threading
import time

import pytest
from gi.repository import Gtk

from mehbar.resource_manager import EventLoopBridge
from mehbar.watchdog import FrameWatchdog, LoopWatchdog, SurfaceCommitter


class _Window:
    """Draws like GTK: a frame needs a request, which is committed with the
    previous frame. `presents` tells for each frame if it can be presented."""

    def __init__(self, presents=None, displayed=True):
        self.presents = presents or (lambda frame: True)
        self.displayed = displayed
        self.frames = 0
        self.commits = 0
        self.shown = 0
        self.dirty = True
        self.requested = True
        self.draw()

    def draw(self):
        """Draws whatever can be drawn."""
        while self.dirty and self.requested and self.displayed:
            self.dirty = False
            self.frames += 1
            self.requested = self.presents(self.frames)

    def update(self):
        """A widget changes."""
        self.dirty = True
        self.draw()

    # as used by the watchdog

    def get_mapped(self):
        return True

    def get_frame_clock(self):
        return self

    def get_frame_counter(self):
        return self.frames

    def queue_draw(self):
        self.update()

    def commit(self, window):
        assert window is self
        self.commits += 1
        # the content that could not be drawn is still waiting
        self.dirty = self.requested = True
        self.draw()

    def set_visible(self, state):
        if state:
            # a new surface, its frames are counted anew
            self.shown += 1
            self.frames = 0
            self.requested = True
            self.update()


@pytest.fixture
def watch():
    def _make(window):
        failures = []
        watchdog = FrameWatchdog(window, window.commit, lambda: failures.append(1))

        def _check():
            for _ in watchdog.check():
                pass

        _check()  # the first one only takes note
        return _check, failures

    return _make


def test_a_drawn_bar_is_left_alone(watch, caplog):
    window = _Window()
    check, failures = watch(window)

    for _ in range(5):
        window.update()
        frames = window.frames
        check()
        # not even a redraw
        assert window.frames == frames

    assert (window.commits, window.shown, failures) == (0, 0, [])
    assert not caplog.records


def test_a_bar_without_changes_is_left_alone(watch, caplog):
    window = _Window()
    check, failures = watch(window)

    for _ in range(5):
        check()

    assert (window.commits, window.shown, failures) == (0, 0, [])
    assert not caplog.records


def test_a_failed_frame_is_recovered(watch, caplog):
    window = _Window(presents=lambda frame: frame != 2)
    check, failures = watch(window)

    window.update()
    window.update()
    assert window.frames == 2 and window.dirty  # stuck
    check()
    check()

    assert not window.dirty
    assert (window.commits, window.shown, failures) == (1, 0, [])
    assert [r.levelno for r in caplog.records] == [logging.WARNING]

    window.update()
    assert not window.dirty


def test_a_bar_that_is_not_displayed_is_left_alone(watch, caplog):
    """E.g. all night long, with the output powered off."""
    window = _Window()
    check, failures = watch(window)
    window.displayed = False
    window.update()

    for _ in range(100):
        check()

    assert (window.shown, failures) == (0, [])
    assert not caplog.records

    window.displayed = True
    window.draw()
    assert not window.dirty


def test_a_lost_surface_is_replaced(watch, caplog):
    window = _Window()
    window.presents = lambda frame: window.shown > 0
    window.update()
    check, failures = watch(window)

    for _ in range(4):
        window.update()
        check()

    assert not window.dirty
    assert (window.shown, failures) == (1, [])
    assert caplog.records[0].levelno == logging.ERROR
    assert "fixed" in caplog.records[-1].getMessage()


def test_a_bar_that_cannot_be_drawn_fails(watch, caplog):
    window = _Window(presents=lambda frame: False)
    check, failures = watch(window)
    checks = 0

    while not failures:
        window.update()
        check()
        checks += 1
        assert checks < 20

    # tried once
    assert window.shown == 1
    assert caplog.records[-1].levelno == logging.CRITICAL


@pytest.mark.display
def test_surface_can_be_committed():
    # not shown: there is no surface yet, then one without a role
    window = Gtk.Window()
    committer = SurfaceCommitter()
    committer.commit(window)

    window.realize()
    committer.commit(window)
    window.get_display().sync()
    window.destroy()


def test_blocked_event_loop_is_reported_once(caplog):
    release = threading.Event()

    def _block_here():
        release.wait(10)

    thread = threading.Thread(target=_block_here)
    thread.start()
    answers = []

    class _Loop(EventLoopBridge):
        def call_soon(self, func, *args):
            answers.append(func)
            return True

    watchdog = LoopWatchdog(_Loop(), thread)

    try:
        for _ in range(4):
            assert watchdog.check()
    finally:
        release.set()
        thread.join()

    (record,) = caplog.records
    assert "_block_here" in record.getMessage()

    answers.pop()()
    assert "widgets update again" in caplog.text
    assert not answers


def test_answering_event_loop_is_not_reported(caplog):
    class _Loop(EventLoopBridge):
        def call_soon(self, func, *args):
            func(*args)
            return True

    watchdog = LoopWatchdog(_Loop(), threading.current_thread())
    stopped = LoopWatchdog(EventLoopBridge(), threading.current_thread())

    for _ in range(3):
        watchdog.check()
        stopped.check()
        time.sleep(0.001)

    assert not caplog.records
