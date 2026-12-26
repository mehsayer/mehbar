import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mehbar.tools import ExceptionInfoFilter, LevelAwareLoggingFormatter

SRC = Path(__file__).resolve().parent.parent / "src"


def _mehbar(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "mehbar", *args],
        cwd=SRC,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )


def test_help():
    result = _mehbar("--help")
    assert result.returncode == 0
    assert "configuration directory path" in result.stdout


def test_missing_explicit_config_dir_is_an_error():
    result = _mehbar("-c", "/nonexistent/mehbar")
    assert result.returncode == 2
    assert "'/nonexistent/mehbar' is not an existing directory" in result.stderr


def test_unknown_option_is_an_error():
    result = _mehbar("--colour-scheme", "dark")
    assert result.returncode == 2


# The same in this process


@pytest.fixture
def run_main(monkeypatch):
    """Runs `main()` without the application, returns what it is given."""
    from mehbar import __main__ as cli
    from mehbar import _main

    def _run(*args):
        given = {}

        def _entrypoint(**kwargs):
            given.update(kwargs)
            return 7

        monkeypatch.setattr(sys, "argv", ["mehbar", *args])
        monkeypatch.setattr(_main, "entrypoint", _entrypoint)
        # instead of those of pytest
        monkeypatch.setattr(logging.root, "handlers", [])
        monkeypatch.setattr(logging.root, "level", logging.root.level)
        assert cli.main() == 7
        return given

    return _run


def test_arguments(run_main, tmp_path):
    given = run_main("-c", str(tmp_path), "-t", "night", "-s", "light", "-L", "error")
    assert given == {"cfg_dir": tmp_path, "theme": "night", "color_scheme": "light"}
    assert logging.root.level == logging.ERROR
    (handler,) = logging.root.handlers
    assert isinstance(handler.formatter, LevelAwareLoggingFormatter)
    assert not handler.filters


def test_default_arguments(run_main, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", "/nonexistent")
    given = run_main("--exception-info")
    # it does not have to exist
    assert given["cfg_dir"] == Path("/nonexistent/mehbar")
    assert given["theme"] is None and given["color_scheme"] is None
    assert logging.root.level == logging.DEBUG
    assert isinstance(logging.root.handlers[0].filters[0], ExceptionInfoFilter)


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("sys.modules['anyio'] = None", "AnyIO (anyio) module is not found"),
        ("sys.modules['gi'] = None", "PyGObject (PyGObject) module is not found"),
        (
            "import ctypes\ndef fail(name): raise OSError(f'no {name}')\n"
            "ctypes.CDLL = fail",
            "tried 'libgtk4-layer-shell.so.1': no libgtk4-layer-shell.so.1",
        ),
        (
            "import gi\ndef fail(name, version): raise ValueError(f'no {name}')\n"
            "gi.require_version = fail",
            "no Gtk",
        ),
    ],
)
def test_missing_dependencies(setup, message):
    result = subprocess.run(
        [sys.executable, "-c", f"import sys\n{setup}\nimport mehbar._main"],
        cwd=SRC,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert message in result.stderr and "Traceback" not in result.stderr


def test_modules_of_the_current_directory_are_not_used(tmp_path):
    # the first dependency that is imported, it ends the process
    for name in ("cwd", "installed"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "anyio.py").write_text(f"raise SystemExit('{name}')")

    path = os.pathsep.join([str(tmp_path / "installed"), str(SRC)])
    result = subprocess.run(
        [sys.executable, "-m", "mehbar"],
        cwd=tmp_path / "cwd",
        env=os.environ | {"PYTHONPATH": path},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.stderr.strip().endswith("installed")
