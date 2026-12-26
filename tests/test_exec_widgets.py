"""The `exec_tail`, `exec_repeat` and `file` widgets."""

import logging
import subprocess
import time

import anyio
import pytest

from mehbar._widgets import exec as exec_module
from mehbar.exceptions import BarConfigError

pytestmark = pytest.mark.display


@pytest.fixture
def lines():
    """Returns a function that records the lines a widget shows."""

    def _record(widget):
        shown = []
        widget.set_content_from_line_i = shown.append
        return shown

    return _record


def _options(cmdline, options=""):
    return f"interval = 3\ncmdline = '''{cmdline}'''\nlabel = \"{{label}}\"\n{options}"


def _running(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    return out.stdout.split()


@pytest.mark.parametrize(
    ("widget_type", "options", "message"),
    [
        ("exec_repeat", "", "'cmdline' must be specified"),
        ("exec_repeat", "cmdline = 5", "'cmdline' must be specified"),
        ("exec_repeat", "cmdline = 'a'\ntimeout = 0", "'timeout' must be a number of"),
        ("exec_tail", "cmdline = 'a'\nmax_lps = 'x'", "'max_lps' must be a number"),
        ("exec_tail", "cmdline = 'a'\nhide_on_exit = 1", "'hide_on_exit' must be true"),
        ("file", "", "'path' must be specified"),
        ("file", "path = 5", "'path' must be specified"),
    ],
)
def test_invalid_options(new_widget, widget_type, options, message):
    with pytest.raises(BarConfigError, match=message):
        new_widget(widget_type, options)


def test_options(new_widget):
    assert new_widget("exec_tail", "cmdline = 'a'\nmax_lps = 99").max_lps == 10
    assert new_widget("exec_tail", "cmdline = 'a'\nmax_lps = 0").max_lps == 1
    assert new_widget("exec_repeat", 'cmdline = ["a", 5]').cmdline == ["a", "5"]


# exec_tail


@pytest.mark.parametrize("hide", [False, True])
@pytest.mark.parametrize(("status", "level"), [(0, logging.INFO), (3, logging.WARNING)])
def test_tail_after_the_command_has_ended(
    new_widget, lines, caplog, hide, status, level
):
    caplog.set_level(logging.INFO)
    widget = new_widget(
        "exec_tail",
        _options(
            f"echo one; echo two; exit {status}", f"hide_on_exit = {str(hide).lower()}"
        ),
    )
    shown = lines(widget)
    anyio.run(widget.run)

    # the last line stays, unless the widget is to be hidden
    assert shown[-1] == "two"
    assert widget._available is not hide
    (record,) = [r for r in caplog.records if "exited with status" in r.getMessage()]
    assert record.levelno == level and record.getMessage().endswith(str(status))


def test_tail_keeps_the_last_line_by_default(new_widget):
    assert not new_widget("exec_tail", _options("true")).hide_on_exit


def test_tail_shows_lines_as_they_come(new_widget, lines):
    widget = new_widget(
        "exec_tail", _options("echo a; sleep 0.2; echo b; exec sleep 30")
    )
    widget.max_lps = 1000
    shown = lines(widget)

    async def _main():
        async with anyio.create_task_group() as grp:
            grp.start_soon(widget.run)
            with anyio.fail_after(5):
                while len(shown) < 2:
                    await anyio.sleep(0.01)
            grp.cancel_scope.cancel()

    anyio.run(_main)
    assert shown == ["a", "b"]


def test_tail_skips_lines_that_come_too_fast(new_widget, lines):
    widget = new_widget(
        "exec_tail", _options("for i in 1 2 3 4 5 6 7 8 9; do echo $i; done")
    )
    shown = lines(widget)
    anyio.run(widget.run)
    assert shown[-1] == "9" and len(shown) <= 3


def test_stopping_the_tail_stops_what_the_command_left(new_widget, lines):
    # the command itself has exited, its output is still open
    widget = new_widget("exec_tail", _options("echo a; sleep 34.51 & exit 0"))
    shown = lines(widget)

    async def _main():
        async with anyio.create_task_group() as grp:
            grp.start_soon(widget.run)
            with anyio.fail_after(5):
                while not shown:
                    await anyio.sleep(0.01)
            await anyio.sleep(0.1)
            grp.cancel_scope.cancel()

    anyio.run(_main)
    assert not _running("^sleep 34.51")


def test_command_that_ignores_being_terminated():
    async def _main():
        proc = await exec_module.open_command(
            "trap '' TERM; echo a; while :; do sleep 0.05; done"
        )
        async with proc:
            await proc.stdout.receive()
            started = time.monotonic()
            await exec_module.stop_command(proc, timeout=0.1)
        return proc.returncode, time.monotonic() - started

    returncode, took = anyio.run(_main)
    assert returncode == -9 and took < 2


def test_commands_of_other_users_are_left_alone(monkeypatch):
    def _killpg(_pgid, _signum):
        raise PermissionError

    monkeypatch.setattr(exec_module.os, "killpg", _killpg)
    assert exec_module._signal_group(type("Proc", (), {"pid": 1}), 0)


# exec_repeat


def test_repeat_shows_the_first_line(new_widget, lines, poll):
    widget = new_widget("exec_repeat", _options("echo; echo first; echo second"))
    shown = lines(widget)
    poll(widget, 2)
    assert shown == ["first", "first"]


def test_repeat_without_output_keeps_the_line(new_widget, lines, poll, caplog):
    caplog.set_level(logging.DEBUG)
    widget = new_widget("exec_repeat", _options("exit 3"))
    shown = lines(widget)
    assert poll(widget)[0][0]
    assert not shown
    assert "command exited with status 3" in caplog.text


def test_repeat_with_a_child_that_keeps_the_output_open(new_widget, lines, poll):
    """It is not waited for, nor left behind."""
    widget = new_widget("exec_repeat", _options("echo shown; sleep 34.52 &"))
    widget.DRAIN_TIMEOUT = 0.1
    shown = lines(widget)

    started = time.monotonic()
    poll(widget, 2)
    assert shown == ["shown", "shown"]
    assert time.monotonic() - started < 5
    assert not _running("^sleep 34.52")


def test_repeat_leaves_daemons_running(new_widget, lines, poll):
    widget = new_widget(
        "exec_repeat", _options("echo shown; sleep 1.53 > /dev/null 2>&1 &")
    )
    shown = lines(widget)
    poll(widget)
    assert shown == ["shown"]
    assert _running("^sleep 1.53")


def test_repeat_with_a_lot_of_output(new_widget, lines, poll):
    # more than fits in a pipe
    widget = new_widget("exec_repeat", _options("echo first; seq 100000"))
    shown = lines(widget)
    poll(widget)
    assert shown == ["first"]


def test_repeat_with_a_timeout(new_widget, lines, poll, caplog):
    widget = new_widget(
        "exec_repeat", _options("echo a; exec sleep 34.54", "timeout = 0.2")
    )
    shown = lines(widget)
    assert poll(widget)[0][0]
    assert not shown
    assert "command timed out after 0.2 seconds" in caplog.text
    assert not _running("^sleep 34.54")


def test_repeat_with_a_command_that_is_replaced(
    new_widget, lines, poll, tmp_path, caplog
):
    script = tmp_path / "script"

    def _install(idx):
        script.unlink(missing_ok=True)
        if idx in (0, 3):
            script.write_text("#!/bin/sh\necho shown\n")
            script.chmod(0o755)

    widget = new_widget("exec_repeat", f'interval = 3\ncmdline = ["{script}"]')
    shown = lines(widget)
    states = poll(widget, 4, _install)

    assert [available for available, _ in states] == [True, False, False, True]
    assert shown == ["shown", "shown"]
    # once
    assert caplog.text.count("No such file or directory") == 1

    # a command that never worked
    with pytest.raises(FileNotFoundError):
        poll(new_widget("exec_repeat", 'interval = 3\ncmdline = ["/nonexistent"]'))


# file


def test_file(new_widget, lines, poll, tmp_path, caplog):
    path = tmp_path / "f"
    contents = [None, "one\ntwo\n", "", None, None, "three"]

    def _write(idx):
        path.unlink(missing_ok=True)
        if contents[idx] is not None:
            path.write_text(contents[idx])

    widget = new_widget("file", f'interval = 3\npath = "{path}"')
    shown = lines(widget)
    states = poll(widget, len(contents), _write)

    # hidden while there is no file, no matter for how long
    available = [available for available, _ in states]
    assert available == [False, True, True, False, False, True]
    assert shown == ["two", "three"]
    # once each time
    assert caplog.text.count("No such file or directory") == 2


def test_file_that_never_appears(new_widget, poll, tmp_path):
    widget = new_widget("file", f'interval = 3\npath = "{tmp_path / "none"}"')
    assert not any(available for available, _ in poll(widget, 20))


def test_file_with_a_wrong_path(new_widget, poll, tmp_path):
    with pytest.raises(IsADirectoryError):
        poll(new_widget("file", f'interval = 3\npath = "{tmp_path}"'))


def test_file_that_cannot_be_read_for_a_while(new_widget, lines, poll, monkeypatch):
    from mehbar._widgets import file

    replies = ["one", OSError("I/O error"), "two"]

    def _read(_path):
        reply = replies.pop(0)
        if isinstance(reply, OSError):
            raise reply
        return reply

    monkeypatch.setattr(file, "read_last_line", _read)
    widget = new_widget("file", 'interval = 3\npath = "/f"')
    shown = lines(widget)

    states = poll(widget, 3)
    assert [available for available, _ in states] == [True, False, True]
    assert shown == ["one", "two"]


def test_file_that_cannot_seek(tmp_path, monkeypatch):
    from mehbar._widgets import file

    class _Pipe:
        def __init__(self, *_):
            self.position = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def seek(self, _offset, whence=0):
            if whence:
                raise OSError("cannot seek")

        def read(self, _size):
            return b"one\ntwo\n"

    monkeypatch.setattr(file, "open", _Pipe, raising=False)
    assert file.read_last_line("f") == "two"


def test_last_line_is_shown_despite_the_rate_limit(new_widget, lines):
    # the command ends before the next line would be due
    widget = new_widget("exec_tail", _options("echo one; sleep 0.05; echo two"))
    widget.max_lps = 1
    shown = lines(widget)
    anyio.run(widget.run)
    assert shown == ["one", "two"]
