import math
from types import SimpleNamespace

import anyio
import pytest

from mehbar import widget as widget_module
from mehbar.widget import BarWidget


class _Clock:
    """Clocks that only move while the widget sleeps. `steps` maps the number
    of a sleep to how much the wall clock is changed by during it."""

    def __init__(self, wall, steps=None):
        self.wall = wall
        self.elapsed = 0.0
        self.sleeps = 0
        self.steps = steps or {}

    def time(self):
        return self.wall

    async def sleep(self, seconds):
        self.sleeps += 1
        self.elapsed += seconds
        self.wall += seconds + self.steps.get(self.sleeps, 0)
        assert self.sleeps < 10_000, "sleeps forever"


@pytest.fixture(autouse=True)
def utc(local_time):
    local_time("UTC")


@pytest.fixture
def make_clock(monkeypatch):
    def _make(wall=1000.0, steps=None):
        clock = _Clock(wall, steps)
        monkeypatch.setattr(widget_module, "time", clock)
        monkeypatch.setattr(anyio, "sleep", clock.sleep)
        return clock

    return _make


def _aligned(period):
    return SimpleNamespace(
        ALIGN_INTERVAL=True,
        MIN_ALIGNED_STEP=BarWidget.MIN_ALIGNED_STEP,
        MAX_ALIGNED_STEP=BarWidget.MAX_ALIGNED_STEP,
        _deadline=None,
        _phase=0.0,
        _period=float(period),
    )


def _wakeups(clock, period, count):
    """When the widget wakes up, by the wall clock and since the start."""
    widget = _aligned(period)
    wakeups = []

    async def _run():
        assert await BarWidget.sleep_interval(widget)

        for _ in range(count):
            assert await BarWidget.sleep_interval(widget)
            wakeups.append((clock.wall, clock.elapsed))

    anyio.run(_run)
    return wakeups


@pytest.mark.parametrize("period", [0.5, 1, 10, 60, 3600])
@pytest.mark.parametrize("wall", [1000.0, 1798236084.123, 1798236080.0])
def test_wakes_up_just_after_each_boundary(make_clock, period, wall):
    clock = make_clock(wall)
    boundary = math.floor(wall / period) * period

    for woken_at, _ in _wakeups(clock, period, 5):
        boundary += period
        assert boundary <= woken_at < boundary + 0.02


@pytest.mark.parametrize("step", [-5, -60, -3600, -86400 * 365])
def test_wakes_up_after_the_clock_is_set_back(make_clock, step):
    """Not once the wall clock is back at where it was."""
    clock = make_clock(steps={2: step})
    wakeups = _wakeups(clock, 10, 4)

    previous = 0
    for _, elapsed in wakeups:
        # set back within the same period, the next boundary is further away
        assert elapsed - previous < 2 * 10
        previous = elapsed

    # aligned to the new time
    for woken_at, _ in wakeups[-2:]:
        assert woken_at % 10 < 0.02


@pytest.mark.parametrize("step", [5, 3600])
def test_wakes_up_after_the_clock_is_set_forward(make_clock, step):
    # also what happens on resume, the event loop clock stops meanwhile
    clock = make_clock(steps={2: step})
    wakeups = _wakeups(clock, 10, 3)

    # at once, then on boundaries again
    assert wakeups[0][1] <= 5 + 0.02
    assert all(woken_at % 10 < 0.02 for woken_at, _ in wakeups[1:])
