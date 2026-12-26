import time

import pytest

from mehbar.actions import ActionInterface, CallableAction, ExecAction
from mehbar.exceptions import BarConfigError


def test_string_is_split_like_a_shell():
    assert ExecAction("notify-send 'two words'").args == ["notify-send", "two words"]


def test_list_is_used_as_is():
    assert ExecAction(["a", "b c"]).args == ["a", "b c"]


@pytest.mark.parametrize("args", ["", [], ["cmd", 5], 5, "'unclosed"])
def test_invalid_commands_are_config_errors(args):
    with pytest.raises(BarConfigError, match="'onclick' 1"):
        ExecAction(args, "'onclick' 1")


def test_failing_command_is_logged(caplog):
    ExecAction(["/nonexistent/command"]).run()
    assert "cannot execute" in caplog.text


def test_command_is_run(tmp_path):
    ExecAction(["touch", str(tmp_path / "done")]).run()
    deadline = time.monotonic() + 5
    while not (tmp_path / "done").exists():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_function_is_called():
    calls = []
    CallableAction(lambda *args, **kwargs: calls.append((args, kwargs)), 1, a=2).run()
    assert calls == [((1,), {"a": 2})]


def test_actions_are_abstract():
    with pytest.raises(NotImplementedError):
        ActionInterface().run()


def test_impossible_command_is_logged(caplog):
    ExecAction(["a\0b"]).run()
    assert "cannot execute" in caplog.text
