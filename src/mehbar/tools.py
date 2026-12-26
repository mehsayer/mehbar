import argparse
import logging
import math
import os
import string
import sys
import time
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from .exceptions import BarConfigError


def describe_exception(ex: BaseException) -> str:
    # report the first actual error, not the group wrapping it
    while isinstance(ex, BaseExceptionGroup) and ex.exceptions:
        ex = ex.exceptions[0]

    if isinstance(ex, BarConfigError):
        return str(ex)

    if msg := str(ex):
        return f"{type(ex).__name__}: {msg}"

    return type(ex).__name__


def number_option(
    cfg: Mapping[str, Any],
    name: str,
    default: int | float,
    low: int | float | None = None,
    high: int | float | None = None,
    *,
    integer: bool = False,
    clamp: bool = False,
) -> int | float:
    """Returns the number `cfg` sets for the option `name`. Raises
    `BarConfigError` if it is not a number, or not in `low`..`high`: with
    `clamp`, it is moved into that range instead."""
    value = cfg.get(name, default)
    kind = "an integer" if integer else "a number"

    if (
        isinstance(value, bool)
        or not isinstance(value, int if integer else (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
    ):
        raise BarConfigError(f"'{name}' must be {kind}")

    if low is not None and value < low:
        if not clamp:
            limits = f"of at least {low}" if high is None else f"in {low}..{high}"
            raise BarConfigError(f"'{name}' must be {kind} {limits}")
        return low

    if high is not None and value > high:
        if not clamp:
            limits = f"of at most {high}" if low is None else f"in {low}..{high}"
            raise BarConfigError(f"'{name}' must be {kind} {limits}")
        return high

    return value


def bool_option(cfg: Mapping[str, Any], name: str, default: bool) -> bool:
    """Returns what `cfg` sets for the option `name`. Raises `BarConfigError`
    if it is neither true nor false."""
    if not isinstance(value := cfg.get(name, default), bool):
        raise BarConfigError(f"'{name}' must be true or false")
    return value


def read_attr(path: Path) -> str | None:
    """Returns the text of a sysfs attribute, or `None` if it cannot be read:
    e.g. there is no such file, or reading the device failed."""
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return None


def valid_text(text: str) -> str:
    """Replaces surrogates, which JSON may contain and GTK does not accept."""
    try:
        text.encode()
    except UnicodeEncodeError:
        return text.encode(errors="replace").decode()
    return text


def next_boundary(now: float, period: float) -> float:
    """Returns when the next `period` begins, in seconds since the epoch.
    Periods begin at multiples of their length in local time, e.g. those of a
    day at midnight."""
    offset = time.localtime(now).tm_gmtoff
    boundary = ((now + offset) // period + 1) * period - offset

    # daylight saving time may begin or end before that
    shift = time.localtime(boundary).tm_gmtoff - offset

    if shift % period and boundary - shift > now:
        boundary -= shift

    return boundary


def next_prime(num: int) -> int:
    while not is_prime(num):
        num += 1
    return num


def is_prime(num: int) -> bool:
    if num <= 1:
        return False

    for i in range(2, int(num**0.5) + 1):
        if num % i == 0:
            return False
    return True


def overlay_dict_r(
    bottom: dict[Any, Any], top: Mapping[Any, Any], max_depth: int = 10, depth: int = 0
):
    """Recursively merges `top` into `bottom` in place, values from `top` win."""
    if depth > max_depth:
        raise BarConfigError(f"more than {max_depth} levels of nested options")

    for ktop, vtop in top.items():
        if isinstance(vtop, Mapping):
            if not isinstance(bottom.get(ktop), dict):
                bottom[ktop] = {}
            overlay_dict_r(bottom[ktop], vtop, max_depth, depth + 1)
        else:
            bottom[ktop] = vtop


class ArgumentsHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Help message formatter which adds default values that aren't
    `NoneType` or `bool` to argument help."""

    def add_argument(self, action: argparse.Action):
        if action.default is None or isinstance(action.default, bool):
            action.default = argparse.SUPPRESS
        super().add_argument(action)

    def _fill_text(self, text, width, indent):
        return "".join(indent + line for line in text.splitlines(keepends=True))


class FormattableTimeDelta:
    """A duration formatted with `strftime()`-like directives. Negative
    durations are formatted as zero."""

    def __init__(self, seconds: float | int):
        if not math.isfinite(seconds):
            raise ValueError(f"not a finite duration: {seconds}")

        self.tot_secs = max(int(seconds), 0)
        self.tot_mins, self.secs = divmod(self.tot_secs, 60)
        self.tot_hrs, self.mins = divmod(self.tot_mins, 60)
        self.days, self.hrs = divmod(self.tot_hrs, 24)

    def strftime(self, format_str: str) -> str:
        fmt = []
        push = fmt.append

        i, n = 0, len(format_str)

        while i < n:
            ch = format_str[i]
            i += 1
            if ch == "%":
                if i < n:
                    ch = format_str[i]
                    i += 1
                    match ch:
                        case "s":
                            push("%d" % self.secs)
                        case "S":
                            push("%02d" % self.secs)
                        case "a":
                            push("%d" % self.tot_secs)
                        case "A":
                            push("%02d" % self.tot_secs)
                        case "m":
                            push("%d" % self.mins)
                        case "M":
                            push("%02d" % self.mins)
                        case "b":
                            push("%d" % self.tot_mins)
                        case "B":
                            push("%02d" % self.tot_mins)
                        case "h":
                            push("%d" % self.hrs)
                        case "H":
                            push("%02d" % self.hrs)
                        case "i":
                            push("%d" % self.tot_hrs)
                        case "I":
                            push("%02d" % self.tot_hrs)
                        case "d":
                            push("%d" % self.days)
                        case "D":
                            push("%02d" % self.days)
                        case "%":
                            push("%")
                        case _:
                            push("%")
                            push(ch)
                else:
                    push("%")
            else:
                push(ch)

        return "".join(fmt)

    def __format__(self, format_str: str) -> str:
        return self.strftime(format_str) if format_str else self.__str__()

    def __str__(self) -> str:
        return self.strftime("%I:%M:%S")

    def __int__(self) -> int:
        return self.tot_secs

    def __eq__(self, other) -> bool:
        if isinstance(other, FormattableTimeDelta):
            return self.tot_secs == other.tot_secs
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.tot_secs)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(seconds={self.tot_secs})"


def get_config_home() -> Path:
    if cfg_home := os.getenv("XDG_CONFIG_HOME"):
        return Path(cfg_home) / "mehbar"
    return Path.home() / ".config" / "mehbar"


def get_cache_home() -> Path:
    if cache_home := os.getenv("XDG_CACHE_HOME"):
        return Path(cache_home) / "mehbar"
    return Path.home() / ".cache" / "mehbar"


@lru_cache(maxsize=256)
def _parse_format(format_string: str) -> tuple[tuple[str, str | None, str, str], ...]:
    return tuple(string.Formatter().parse(format_string))


def _join_format(items: Sequence[tuple[str, str | None, str, str]]) -> str:
    out = []

    for literal, field, spec, conv in items:
        out.append(literal.replace("{", "{{").replace("}", "}}"))

        if field is not None:
            conv_ = f"!{conv}" if conv else ""
            spec_ = f":{spec}" if spec else ""
            out.append(f"{{{field}{conv_}{spec_}}}")

    return "".join(out)


def check_format(format_string: str | None):
    """Raises `BarConfigError` if the string cannot be formatted."""
    if not format_string:
        return

    try:
        for _, _, spec, conv in _parse_format(format_string):
            if conv and conv not in "rsa":
                raise ValueError(f"unknown conversion '!{conv}'")
            check_format(spec)
    except ValueError as ex:
        raise BarConfigError(f"invalid format '{format_string}': {ex}") from ex


def split_format(format_string: str | None, field: str) -> tuple[str, str, str] | None:
    """Splits `format_string` around the first replacement field named
    `field`, returns the text before it, the field itself and the text after
    it, or `None` if there is no such field."""

    if not format_string:
        return None

    items = _parse_format(format_string)

    for idx, (literal, field_, spec, conv) in enumerate(items):
        if field_ == field:
            return (
                _join_format((*items[:idx], (literal, None, "", ""))),
                _join_format((("", field_, spec, conv),)),
                _join_format(items[idx + 1 :]),
            )

    return None


class OptionalFormatter(string.Formatter):
    """Like the default string formatter that you know and love, but silently
    renders missing and `None` fields as empty strings. Values that do not
    accept the format specification are rendered with `str()`.
    """

    _MISSING = object()

    def get_fields(self, format_string: str | None) -> list[str]:
        if not format_string:
            return []
        return [fld for _, fld, _, _ in _parse_format(format_string) if fld]

    def _lookup(self, field: str, kwargs: Mapping[str, Any]) -> Any:
        # Plain keys first: sensor names like 'k10temp/Tctl' or ones containing
        # dots are not valid attribute paths
        if (value := kwargs.get(field, self._MISSING)) is not self._MISSING:
            return value
        try:
            return self.get_field(field, (), kwargs)[0]
        except (KeyError, AttributeError, IndexError, TypeError, ValueError):
            return None

    def vformat(
        self,
        format_string: str | None,
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> str:  # type: ignore[override]
        if args:
            raise ValueError("non-keyword arguments are not supported")

        if not format_string:
            return ""

        out = []

        for literal, field, spec, conv in _parse_format(format_string):
            out.append(literal)

            if field is None:
                continue

            if (value := self._lookup(field, kwargs)) is None:
                continue

            if conv:
                value = self.convert_field(value, conv)

            if spec and "{" in spec:
                spec = self.vformat(spec, args, kwargs)

            try:
                out.append(self.format_field(value, spec))
            except (ValueError, TypeError, OverflowError):
                out.append(str(value))

        return "".join(out)


class LevelAwareLoggingFormatter(logging.Formatter):
    DEFAULT_FORMAT = "[%(asctime)s] *%(levelname)s*: %(message)s"

    LEVEL_FORMATS = {
        logging.DEBUG: "[%(asctime)s] *%(levelname)s* <%(name)s> (<%(threadName)s> 0x%(thread)x): %(message)s"
    }

    NO_EXC_INFO = (None, None, None)

    def __init__(
        self, fmt=None, datefmt=None, style="%", validate=True, *, defaults=None
    ):
        super().__init__(
            self.DEFAULT_FORMAT, datefmt, style, validate, defaults=defaults
        )
        self._styles = {}

        for levelno in logging.getLevelNamesMapping().values():
            level_fmt = self.LEVEL_FORMATS.get(levelno, self.DEFAULT_FORMAT)
            level_style = logging.PercentStyle(level_fmt, defaults=defaults)

            if validate:
                level_style.validate()
            self._styles[levelno] = level_style

    def usesTime(self):
        return True

    def formatException(self, ei):
        return super().formatException(ei) if ei != self.NO_EXC_INFO else ""

    def formatMessage(self, record: logging.LogRecord):
        return self._styles.get(record.levelno, self._style).format(record)


class ExceptionInfoFilter(logging.Filter):
    """Attaches the exception currently being handled, if any, to every
    record that does not carry exception information already. Exceptions
    reported outside of `except` blocks can be passed in the `exception`
    record attribute, e.g. `logging.error(..., extra={"exception": ex})`."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.exc_info:
            exc = getattr(record, "exception", None) or sys.exception()
            if exc is not None:
                record.exc_info = (type(exc), exc, exc.__traceback__)
        return True
