"""The theme bundles in the package must be built from `examples/`."""

import shutil
import subprocess
from pathlib import Path

import pytest
from gi.repository import Gio

ROOT = Path(__file__).resolve().parent.parent
THEMES = ["_base", "tokyo-night"]


def _files(resource, path):
    for name in resource.enumerate_children(path, Gio.ResourceLookupFlags.NONE):
        if name.endswith("/"):
            yield from _files(resource, f"{path}/{name[:-1]}")
        else:
            yield f"{path}/{name}"


@pytest.mark.parametrize("theme", THEMES)
def test_bundle_has_the_files(theme):
    """Without the compiler, which few have installed."""
    prefix = f"/org/mehbar/themes/{theme}"
    path = ROOT / "src" / "mehbar" / "assets" / f"{theme}.gresource"
    resource = Gio.Resource.load(str(path))
    packaged = {
        name.removeprefix(prefix + "/"): resource.lookup_data(
            name, Gio.ResourceLookupFlags.NONE
        ).get_data()
        for name in _files(resource, prefix)
    }

    source = ROOT / "examples" / theme
    assert packaged == {
        str(path.relative_to(source)): path.read_bytes()
        for path in source.rglob("*")
        if path.is_file()
    }


@pytest.mark.skipif(
    shutil.which("glib-compile-resources") is None,
    reason="needs glib-compile-resources",
)
@pytest.mark.parametrize("theme", THEMES)
def test_bundle_is_up_to_date(tmp_path, theme):
    built = tmp_path / f"{theme}.gresource"

    subprocess.run(
        [
            ROOT / "compile-gresources.sh",
            f"/org/mehbar/themes/{theme}",
            ROOT / "examples" / theme,
            built,
        ],
        check=True,
        capture_output=True,
        # without user tools, e.g. an svgo installed with npm
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"},
    )

    packaged = ROOT / "src" / "mehbar" / "assets" / f"{theme}.gresource"

    assert built.read_bytes() == packaged.read_bytes(), (
        f"rebuild {packaged.relative_to(ROOT)} with compile-gresources.sh"
    )
