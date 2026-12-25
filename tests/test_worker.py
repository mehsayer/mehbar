"""The widget event loop: one widget must not stop the others."""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import anyio
import pytest
from gi.repository import GLib

from mehbar._main import MehBarGUI
from mehbar.resource_manager import EventLoopBridge


class _Widget:
    def __init__(self, run):
        self.run_wrapper = run
        self.cancel_scope = None
        self.errors = []

    def fail(self, ex):
        self.errors.append(ex)


class _Bar:
    """The parts of the window the worker uses."""

    _worker_main = MehBarGUI._worker_main
    _run_widgets = MehBarGUI._run_widgets
    _run_widget = MehBarGUI._run_widget
    start_widgets = MehBarGUI.start_widgets
    stop_widgets = MehBarGUI.stop_widgets
    STOP_TIMEOUT = MehBarGUI.STOP_TIMEOUT

    def __init__(self, *widgets):
        self.widgets = [(f"w{idx}", widget) for idx, widget in enumerate(widgets)]
        self.res_mgr = SimpleNamespace(loop=EventLoopBridge())
        self.failed = threading.Event()
        self._worker = None
        self._cancel_scope = None
        self._stop_requested = threading.Event()

    def _quit_on_failure(self):
        self.failed.set()


@pytest.fixture
def ticker():
    ticks = []

    async def _run():
        while True:
            ticks.append(time.monotonic())
            await anyio.sleep(0.005)

    widget = _Widget(_run)
    widget.ticks = ticks
    return widget


@pytest.fixture(autouse=True)
def idle_calls_run_at_once(monkeypatch):
    monkeypatch.setattr(GLib, "idle_add", lambda func, *args: func(*args))


def _wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def _ticks_on(ticker):
    count = len(ticker.ticks)
    _wait_for(lambda: len(ticker.ticks) > count + 2)


async def _leak_cancellation():
    task = asyncio.ensure_future(asyncio.sleep(10))
    task.cancel()
    await task


async def _cancel_itself():
    asyncio.current_task().cancel()
    await asyncio.sleep(10)


async def _raise():
    raise ValueError("boom")


@pytest.mark.parametrize(
    ("run", "error"),
    [
        (_leak_cancellation, RuntimeError),
        (_cancel_itself, RuntimeError),
        (_raise, ValueError),
    ],
)
def test_a_failing_widget_does_not_stop_others(ticker, run, error):
    failing = _Widget(run)
    bar = _Bar(ticker, failing)
    bar.start_widgets()

    _wait_for(lambda: failing.errors)
    _ticks_on(ticker)

    assert [type(ex) for ex in failing.errors] == [error]
    assert not ticker.errors and not bar.failed.is_set()
    assert bar.stop_widgets()


def test_a_finished_widget_does_not_stop_others(ticker):
    async def _finish():
        pass

    bar = _Bar(ticker, _Widget(_finish))
    bar.start_widgets()
    _wait_for(lambda: ticker.ticks)
    _ticks_on(ticker)
    assert bar.stop_widgets()


def test_stopping_is_not_a_failure(ticker, caplog):
    bar = _Bar(ticker)
    bar.start_widgets()
    _wait_for(lambda: ticker.ticks)

    assert bar.stop_widgets()
    assert not bar.failed.is_set() and not ticker.errors
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_disabling_a_widget_is_not_a_failure(ticker):
    async def _sleep():
        await anyio.sleep(10)

    disabled = _Widget(_sleep)
    bar = _Bar(ticker, disabled)
    bar.start_widgets()
    _wait_for(lambda: disabled.cancel_scope is not None)

    # as `BarWidget.fail()` does
    bar.res_mgr.loop.call_soon(disabled.cancel_scope.cancel)
    _wait_for(lambda: disabled.cancel_scope.cancelled_caught)
    _ticks_on(ticker)

    assert not disabled.errors
    assert bar.stop_widgets()


def test_an_unexpected_end_of_the_loop_is_reported(ticker, caplog):
    bar = _Bar(ticker)
    bar.start_widgets()
    _wait_for(lambda: ticker.ticks)

    # without `stop_widgets()`
    bar.res_mgr.loop.call_soon(bar._cancel_scope.cancel)

    assert bar.failed.wait(5)
    assert "ended unexpectedly" in caplog.text


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_an_exit_in_a_widget_is_reported(ticker, caplog):
    async def _exit():
        raise SystemExit(3)

    bar = _Bar(ticker, _Widget(_exit))
    bar.start_widgets()

    assert bar.failed.wait(5)
    assert "event loop failed: SystemExit" in caplog.text
