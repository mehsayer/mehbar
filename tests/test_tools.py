import argparse
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import pytest

from mehbar.exceptions import BarConfigError
from mehbar.tools import (
    ArgumentsHelpFormatter,
    ExceptionInfoFilter,
    FormattableTimeDelta,
    LevelAwareLoggingFormatter,
    OptionalFormatter,
    bool_option,
    check_format,
    describe_exception,
    get_cache_home,
    get_config_home,
    next_boundary,
    next_prime,
    number_option,
    overlay_dict_r,
    read_attr,
    split_format,
    valid_text,
)


def test_next_prime():
    assert next_prime(3000) == 3001
    assert next_prime(3001) == 3001
    assert next_prime(0) == 2


def test_overlay_dict_r_merges_nested_values():
    bottom = {"a": 1, "b": {"c": 2, "d": 3}}
    overlay_dict_r(bottom, {"b": {"c": 20}, "e": 5})
    assert bottom == {"a": 1, "b": {"c": 20, "d": 3}, "e": 5}


def test_overlay_dict_r_limits_depth():
    deep = current = {}
    for _ in range(20):
        current["x"] = {}
        current = current["x"]

    with pytest.raises(BarConfigError, match="more than 10 levels"):
        overlay_dict_r({}, deep)


@pytest.mark.parametrize(
    ("seconds", "fmt", "expected"),
    [
        (3725, "%h:%M:%S", "1:02:05"),
        (3725, "%b min", "62 min"),
        (90061, "%dd %H:%M", "1d 01:01"),
        (5, "100%%", "100%"),
        (5, "%q", "%q"),
        # negative durations, e.g. clock skew, are shown as zero
        (-5, "%h:%M:%S", "0:00:00"),
    ],
)
def test_formattable_time_delta(seconds, fmt, expected):
    assert FormattableTimeDelta(seconds).strftime(fmt) == expected


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_formattable_time_delta_rejects_non_finite(value):
    with pytest.raises(ValueError):
        FormattableTimeDelta(value)


def test_optional_formatter_skips_missing_and_none_fields():
    fmt = OptionalFormatter()
    assert fmt.vformat("{a}-{b}-{c}", (), {"a": 1, "c": None}) == "1--"


def test_optional_formatter_falls_back_to_str_for_bad_specs():
    fmt = OptionalFormatter()
    assert fmt.vformat("{a:.1f}", (), {"a": "text"}) == "text"
    assert fmt.vformat("{a:.1f}", (), {"a": 1.25}) == "1.2"


def test_optional_formatter_accepts_sensor_names():
    fmt = OptionalFormatter()
    fields = {"k10temp/Tctl": 40, "nvme/Composite#2": 36}
    assert fmt.vformat("{k10temp/Tctl} {nvme/Composite#2}", (), fields) == "40 36"
    assert fmt.get_fields("{a} and {b:>3}") == ["a", "b"]


def test_split_format():
    assert split_format("cpu {ramp} {percent}%", "ramp") == (
        "cpu ",
        "{ramp}",
        " {percent}%",
    )
    assert split_format("{percent}", "ramp") is None
    assert split_format(None, "ramp") is None


def test_describe_exception():
    assert describe_exception(ValueError("bad")) == "ValueError: bad"
    assert describe_exception(TimeoutError()) == "TimeoutError"
    assert describe_exception(BarConfigError("wrong")) == "wrong"

    group = ExceptionGroup("group", [KeyError("k"), ValueError("v")])
    assert describe_exception(group) == "KeyError: 'k'"


@pytest.mark.parametrize(
    ("value", "limits", "expected"),
    [
        (5, {}, 5),
        (2.5, {}, 2.5),
        # huge, but a number
        (10**400, {}, 10**400),
        (5, {"low": 0, "high": 5}, 5),
        (-1, {"low": 0, "clamp": True}, 0),
        (9, {"low": 0, "high": 5, "clamp": True}, 5),
        (3, {"low": 0, "high": 5, "clamp": True}, 3),
        # the default
        (None, {}, 7),
    ],
)
def test_number_option(value, limits, expected):
    cfg = {} if value is None else {"size": value}
    assert number_option(cfg, "size", 7, **limits) == expected


@pytest.mark.parametrize(
    ("value", "limits", "message"),
    [
        ("5", {}, "must be a number"),
        (True, {}, "must be a number"),
        ([1], {}, "must be a number"),
        (math.nan, {}, "must be a number"),
        (math.inf, {"clamp": True, "high": 5}, "must be a number"),
        (2.5, {"integer": True}, "must be an integer"),
        (-1, {"low": 0}, "must be a number of at least 0"),
        (9, {"high": 5}, "must be a number of at most 5"),
        (9, {"low": 1, "high": 5}, r"must be a number in 1\.\.5"),
        (0, {"low": 1, "high": 5, "integer": True}, r"must be an integer in 1\.\.5"),
    ],
)
def test_invalid_number_options(value, limits, message):
    with pytest.raises(BarConfigError, match=f"^'size' {message}$"):
        number_option({"size": value}, "size", 7, **limits)


def test_bool_option():
    assert bool_option({}, "flag", True) is True
    assert bool_option({"flag": False}, "flag", True) is False

    for value in ("false", 0, None):
        with pytest.raises(BarConfigError, match="'flag' must be true or false"):
            bool_option({"flag": value}, "flag", True)


def test_read_attr(tmp_path):
    (tmp_path / "attr").write_bytes(b" Z\xfcrich \n")
    assert read_attr(tmp_path / "attr") == "Z\ufffdrich"
    assert read_attr(tmp_path / "none") is None
    assert read_attr(tmp_path) is None


def test_valid_text():
    assert valid_text("naïve 😀") == "naïve 😀"
    # half of an emoji, as cut off by a script
    assert valid_text("a\ud83d") == "a?"


@pytest.mark.parametrize(
    "format_string", [None, "", "plain", "{a} {b:>4} {c!r:{width}}", "{{", "{d:%H:%M}"]
)
def test_valid_formats(format_string):
    check_format(format_string)


@pytest.mark.parametrize("format_string", ["{a", "}", "{a!x}", "{a:{b}", "{a:{b!x}}"])
def test_invalid_formats(format_string):
    with pytest.raises(BarConfigError, match="invalid format"):
        check_format(format_string)


def test_optional_formatter_handles_specs_with_fields():
    fmt = OptionalFormatter()
    assert fmt.vformat("{a:>{width}}", (), {"a": 1, "width": 3}) == "  1"
    assert fmt.vformat("{a!r}", (), {"a": "x"}) == "'x'"
    # not a character
    assert fmt.vformat("{a:c}", (), {"a": 10**10}) == str(10**10)
    assert fmt.vformat(None, (), {}) == ""

    with pytest.raises(ValueError):
        fmt.vformat("{}", ("positional",), {})


def _boundary(now, period):
    boundary = next_boundary(datetime.fromisoformat(now).timestamp(), period)
    return datetime.fromtimestamp(boundary).isoformat()


@pytest.mark.parametrize(
    ("zone", "now", "period", "expected"),
    [
        ("UTC", "2026-01-02T03:04:05", 60, "2026-01-02T03:05:00"),
        ("UTC", "2026-01-02T03:04:00", 60, "2026-01-02T03:05:00"),
        # midnight, not 01:00 or 02:00
        ("Europe/Berlin", "2026-01-02T03:04:05", 86400, "2026-01-03T00:00:00"),
        ("Europe/Berlin", "2026-07-02T03:04:05", 86400, "2026-07-03T00:00:00"),
        ("America/New_York", "2026-07-02T22:04:05", 86400, "2026-07-03T00:00:00"),
        # the hour, not half past
        ("Asia/Kolkata", "2026-01-02T03:04:05", 3600, "2026-01-02T04:00:00"),
        # daylight saving time begins at 02:00 on 2026-03-29, ends on 2026-10-25
        ("Europe/Berlin", "2026-03-29T01:30:00", 86400, "2026-03-30T00:00:00"),
        ("Europe/Berlin", "2026-03-29T01:30:00", 3600, "2026-03-29T03:00:00"),
        ("Europe/Berlin", "2026-10-25T00:30:00", 86400, "2026-10-26T00:00:00"),
    ],
)
def test_next_boundary(local_time, zone, now, period, expected):
    if not Path("/usr/share/zoneinfo", zone).exists():
        pytest.skip("no time zone data")
    local_time(zone)
    assert _boundary(now, period) == expected


@pytest.mark.parametrize("period", [0.5, 60, 7200, 86400])
def test_next_boundary_is_later(local_time, period):
    if not Path("/usr/share/zoneinfo/Europe/Berlin").exists():
        pytest.skip("no time zone data")
    local_time("Europe/Berlin")

    # around both changes of daylight saving time
    for start in ("2026-03-28T20:00:00", "2026-10-24T20:00:00"):
        now = datetime.fromisoformat(start).timestamp()
        for step in range(120):
            later = now + step * 977
            # an hour more on the day that has one
            assert later < next_boundary(later, period) <= later + period + 3600


def test_formattable_time_delta_directives():
    delta = FormattableTimeDelta(200000)  # 2 days, 7:33:20

    text = delta.strftime("%s %S %a %A %m %M %b %B %h %H %i %I %d %D %")
    assert text == "20 20 200000 200000 33 33 3333 3333 7 07 55 55 2 02 %"

    assert f"{delta}" == str(delta) == "55:33:20"
    assert f"{delta:%i:%M}" == "55:33"
    assert int(delta) == 200000
    assert repr(delta) == "FormattableTimeDelta(seconds=200000)"
    assert delta == FormattableTimeDelta(200000.7)
    assert hash(delta) == hash(FormattableTimeDelta(200000))
    assert delta != 200000


@pytest.mark.parametrize(
    ("get_home", "variable", "default"),
    [
        (get_config_home, "XDG_CONFIG_HOME", ".config"),
        (get_cache_home, "XDG_CACHE_HOME", ".cache"),
    ],
)
def test_xdg_directories(monkeypatch, get_home, variable, default):
    monkeypatch.setenv(variable, "/xdg")
    assert get_home() == Path("/xdg/mehbar")

    monkeypatch.delenv(variable)
    monkeypatch.setenv("HOME", "/home/me")
    assert get_home() == Path("/home/me", default, "mehbar")


def test_help_shows_only_meaningful_defaults():
    parser = argparse.ArgumentParser(
        formatter_class=ArgumentsHelpFormatter, epilog="a\nb"
    )
    parser.add_argument("--level", default="debug", help="the level")
    parser.add_argument("--flag", action="store_true", help="the flag")
    parser.add_argument("--none", help="nothing")

    text = parser.format_help()

    assert "the level (default: debug)" in text
    assert "the flag\n" in text and "nothing\n" in text
    # line breaks are kept
    assert text.endswith("a\nb\n") or text.endswith("a\nb")


def _record(level, **kwargs):
    record = logging.LogRecord("name", level, "file", 1, "message", (), None)
    record.__dict__.update(kwargs)
    return record


def test_log_format_depends_on_the_level():
    formatter = LevelAwareLoggingFormatter()
    assert formatter.format(_record(logging.INFO)).endswith("*INFO*: message")
    assert "<name>" in formatter.format(_record(logging.DEBUG))
    # a level of its own
    assert formatter.format(_record(35)).endswith("message")


def test_exceptions_are_attached_to_records():
    formatter = LevelAwareLoggingFormatter()
    log_filter = ExceptionInfoFilter()

    record = _record(logging.ERROR)
    assert log_filter.filter(record) and not record.exc_info

    # reported outside of an except block
    record = _record(logging.ERROR, exception=ValueError("late"))
    assert log_filter.filter(record)
    assert "ValueError: late" in formatter.format(record)

    try:
        raise KeyError("current")
    except KeyError:
        record = _record(logging.ERROR)
        assert log_filter.filter(record)
        assert record.exc_info[1] is sys.exception()

        # its own one stays
        own = (ValueError, ValueError("own"), None)
        record = _record(logging.ERROR, exc_info=own)
        assert log_filter.filter(record) and record.exc_info is own

    record = _record(logging.ERROR, exc_info=(None, None, None))
    assert formatter.format(record).endswith("*ERROR*: message")
