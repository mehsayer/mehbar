import time

import anyio
import pytest

pytestmark = pytest.mark.display


def test_changed_time_zone_is_noticed(make_res_mgr, monkeypatch):
    from mehbar._widgets.datetime import WidgetDateTime

    monkeypatch.setenv("TZ", "UTC-1")
    time.tzset()

    widget = WidgetDateTime(
        "d", make_res_mgr('[end.d]\ntype = "datetime"\ninterval = 60')
    )
    hours = []
    widget.set_new_content_i = lambda _hour, datetime: hours.append(datetime.hour)

    async def _sleep_interval():
        if hours:
            monkeypatch.setenv("TZ", "UTC-9")
        return len(hours) < 2

    widget.sleep_interval = _sleep_interval

    try:
        anyio.run(widget.run)
        assert (hours[1] - hours[0]) % 24 in (8, 9)
    finally:
        monkeypatch.undo()
        time.tzset()
