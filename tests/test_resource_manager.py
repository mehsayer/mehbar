import logging
import sys
from types import SimpleNamespace

import anyio
import pytest

from mehbar import resource_manager
from mehbar.exceptions import BarConfigError
from mehbar.resource_manager import EventLoopBridge, ResourceManager

pytestmark = pytest.mark.display


def test_base_widgets_are_used_without_user_widgets(make_res_mgr):
    res_mgr = make_res_mgr("[bar]\nheight = 30\n")

    assert res_mgr.bar_cfg["height"] == 30
    assert any(
        res_mgr.cfg.get(section) for section in ResourceManager.WIDGET_CFG_SECTIONS
    )


def test_user_widgets_replace_base_widgets(make_res_mgr):
    res_mgr = make_res_mgr('[end.clock]\ntype = "datetime"\ninterval = 60\n')

    sections = {s: res_mgr.cfg.get(s, {}) for s in ResourceManager.WIDGET_CFG_SECTIONS}
    assert sections == {
        "start": {},
        "center": {},
        "end": {"clock": res_mgr.get_cfg_for_name("clock")},
    }


def test_user_options_override_the_theme(make_res_mgr):
    res_mgr = make_res_mgr('[bar]\ntheme = "tokyo-night"\nheight = 31\n')

    assert res_mgr.theme == "tokyo-night"
    assert res_mgr.bar_cfg["height"] == 31


def test_unknown_theme_is_not_active(make_res_mgr, caplog):
    with caplog.at_level(logging.ERROR):
        res_mgr = make_res_mgr(theme="no-such-theme")

    assert "theme 'no-such-theme' not found" in caplog.text
    assert res_mgr.theme == ResourceManager.BASE_THEME


@pytest.mark.parametrize(
    ("argument", "expected"), [(None, "light"), ("dark", "dark"), ("system", "dark")]
)
def test_command_line_color_scheme_wins(make_res_mgr, monkeypatch, argument, expected):
    # 'system' follows the desktop, which prefers nothing here: dark is the default
    monkeypatch.setattr(resource_manager, "detect_color_scheme", lambda: None)

    res_mgr = make_res_mgr('[bar]\ncolor_scheme = "light"\n', color_scheme=argument)

    assert res_mgr.color_scheme == expected


def test_css_layers_are_in_order_of_precedence(make_res_mgr, tmp_path):
    (tmp_path / "style.css").write_text("/* user */")
    res_mgr = make_res_mgr('[bar]\ntheme = "tokyo-night"\n')

    labels = [label for label, _ in res_mgr.get_css()]

    assert labels[0].startswith("resource:///org/mehbar/themes/_base/")
    assert "tokyo-night" in labels[1]
    assert labels[-1] == f"{tmp_path}/style.css"


# Configuration files


@pytest.fixture
def load(tmp_path):
    """Returns a function that loads configuration from files."""

    def _load(files, theme=None, color_scheme="dark"):
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return ResourceManager(tmp_path, theme, color_scheme)

    return _load


def test_json_configuration(load):
    res_mgr = load({"config.json": '{"bar": {"height": 33}}'})
    assert res_mgr.bar_cfg["height"] == 33


def test_first_format_wins(load):
    files = {
        "config.json": '{"bar": {"height": 1}}',
        "config.toml": "[bar]\nheight = 2",
    }
    assert load(files).bar_cfg["height"] == 2


@pytest.mark.parametrize(
    ("name", "module"), [("config.yaml", "yaml"), ("config.json5", "json5")]
)
def test_formats_of_optional_modules(load, monkeypatch, caplog, name, module):
    import json

    if module == "yaml":
        parser = SimpleNamespace(safe_load=json.loads, loads=None)
    else:
        parser = SimpleNamespace(loads=json.loads)

    monkeypatch.setitem(sys.modules, module, parser)
    assert load({name: '{"bar": {"height": 34}}'}).bar_cfg["height"] == 34

    # not installed
    monkeypatch.setitem(sys.modules, "pyjson5", None)
    monkeypatch.setitem(sys.modules, module, None)
    assert load({}).bar_cfg.get("height") != 34
    assert "none of the modules is available: " + module in caplog.text


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "cannot parse .*config.json"),
        ("[1]", "configuration must be a mapping"),
        ('{"bar": 5}', "config.json': 'bar' must be a section"),
        ('{"start": []}', "'start' must be a section"),
        ('{"preload-icons": "x"}', "'preload-icons' must be a section"),
        ('{"start": {"a": 5}}', "widget 'a' must be a mapping"),
        ('{"start": {"a": {}}, "end": {"a": {}}}', "duplicate widget name 'a'"),
        ('{"bar": {"theme": 5}}', "'theme' must be the name of a theme"),
        ('{"bar": {"icon_size": "big"}}', "'icon_size' must be a number"),
    ],
)
def test_invalid_configuration(load, text, message):
    with pytest.raises(BarConfigError, match=message):
        load({"config.json": text})


def test_empty_configuration(load):
    # e.g. a YAML file with comments only
    res_mgr = load({"config.json": "null"})
    assert any(res_mgr.cfg.get(sect) for sect in ResourceManager.WIDGET_CFG_SECTIONS)
    # a section without options
    assert load({"config.json": '{"bar": null, "end": null}'}).bar_cfg


def test_widget_names_are_strings(load):
    # e.g. a number in YAML
    with pytest.raises(BarConfigError, match="widget name 5 must be a string"):
        load({})._index_widget_cfgs({"start": {5: {}}})


def test_missing_configuration_directory(tmp_path):
    res_mgr = ResourceManager(tmp_path / "none", None, "dark")
    assert res_mgr.get_cfg_for_name("none") == {}


def test_configuration_of_the_color_scheme(load):
    files = {
        "config.toml": "[bar]\nheight = 30\nwidth = 5",
        "config-light.toml": "[bar]\nheight = 31",
    }
    bar_cfg = load(files, color_scheme="light").bar_cfg
    assert (bar_cfg["height"], bar_cfg["width"]) == (31, 5)
    assert load({}, color_scheme="dark").bar_cfg["height"] == 30


def test_theme_directory(load, tmp_path, caplog):
    icon = '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>'
    res_mgr = load(
        {
            "themes/mine/config.toml": "[bar]\nheight = 40\nwidth = 700\n"
            'color_scheme = "light"',
            "themes/mine/style.css": "/* mine */",
            "themes/mine/style-light.css": "/* light */",
            "themes/mine/style-dark.css": "/* dark */",
            "themes/mine/icons/cpu.svg": icon,
            "config.toml": '[bar]\ntheme = "mine"\nheight = 41\n',
            # not a resource file
            "themes/broken.gresource": "broken",
        },
        color_scheme=None,
    )

    assert res_mgr.theme == "mine" and res_mgr.color_scheme == "light"
    assert (res_mgr.bar_cfg["height"], res_mgr.bar_cfg["width"]) == (41, 700)
    assert "cannot load resource file" in caplog.text

    sheets = [css for label, css in res_mgr.get_css() if "/mine/" in label]
    assert sheets == [b"/* mine */", b"/* light */"]

    # its icons come first
    paintable = res_mgr.get_paintable("theme://cpu.svg")
    assert paintable.get_file().get_path() == f"{tmp_path}/themes/mine/icons/cpu.svg"


def test_base_theme_by_name(load):
    for theme in ("", ResourceManager.BASE_THEME):
        assert load({}, theme=theme).theme == ResourceManager.BASE_THEME


def test_missing_base_resources(load, monkeypatch, tmp_path):
    monkeypatch.setattr(resource_manager.resources, "files", lambda _name: tmp_path)
    with pytest.raises(RuntimeError, match="_base.gresource' not found"):
        load({})


# Color schemes


def test_unknown_color_scheme(load, monkeypatch, caplog):
    monkeypatch.setattr(resource_manager, "detect_color_scheme", lambda: "light")
    res_mgr = load({"config.toml": '[bar]\ncolor_scheme = "pink"'}, color_scheme=None)
    assert "unknown color scheme 'pink'" in caplog.text
    assert res_mgr.color_scheme == "light" and res_mgr.follows_desktop


def test_following_the_desktop(load, monkeypatch):
    scheme = ["light"]
    monkeypatch.setattr(resource_manager, "detect_color_scheme", lambda: scheme[0])
    res_mgr = load({}, color_scheme="system")
    assert not res_mgr.update_color_scheme()

    scheme[0] = None
    assert res_mgr.update_color_scheme()
    assert res_mgr.color_scheme == "dark"

    # set explicitly
    res_mgr = load({}, color_scheme="light")
    assert not res_mgr.update_color_scheme()


@pytest.mark.parametrize(
    ("portal", "gsettings", "prefers_dark", "expected"),
    [
        ("DARK", "prefer-light", False, "dark"),
        ("LIGHT", "prefer-dark", True, "light"),
        ("DEFAULT", "prefer-light", True, "light"),
        # before GTK 4.20
        (None, "prefer-dark", False, "dark"),
        (None, "default", True, "dark"),
        (None, None, True, "dark"),
        (None, None, False, None),
        ("no settings", None, False, None),
    ],
)
def test_color_scheme_detection(monkeypatch, portal, gsettings, prefers_dark, expected):
    props = SimpleNamespace(
        gtk_interface_color_scheme=portal,
        gtk_application_prefer_dark_theme=prefers_dark,
    )
    settings = None if portal == "no settings" else SimpleNamespace(props=props)
    gtk = SimpleNamespace(Settings=SimpleNamespace(get_default=lambda: settings))
    if portal is not None:
        gtk.InterfaceColorScheme = SimpleNamespace(DARK="DARK", LIGHT="LIGHT")

    schema = SimpleNamespace(has_key=lambda _key: True)
    source = SimpleNamespace(lookup=lambda _name, _recursive: schema)
    gio = SimpleNamespace(
        SettingsSchemaSource=SimpleNamespace(
            get_default=lambda: None if gsettings is None else source
        ),
        Settings=SimpleNamespace(
            new=lambda _name: SimpleNamespace(get_string=lambda _key: gsettings)
        ),
    )
    monkeypatch.setattr(resource_manager, "Gtk", gtk)
    monkeypatch.setattr(resource_manager, "Gio", gio)

    assert resource_manager.detect_color_scheme() == expected


# Icons


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("nope", "no such preloaded icon"),
        ("theme://nope.svg", "icon 'nope.svg' not found in theme"),
        ("file:///nonexistent.svg", "file '/nonexistent.svg' does not exist"),
        ("http://example.org/a.svg", "unknown URL scheme 'http'"),
        # not a valid address
        ("http://[a", "Invalid IPv6 URL"),
    ],
)
def test_missing_icons(make_res_mgr, caplog, name, error):
    res_mgr = make_res_mgr()
    paintable = res_mgr.get_paintable(name)
    assert paintable is not None
    assert f"failed to load icon '{name}': {error}" in caplog.text

    # once
    caplog.clear()
    assert res_mgr.get_paintable(name) is paintable
    assert not caplog.records


def test_icon_sources(make_res_mgr, tmp_path, caplog):
    path = tmp_path / "i.svg"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"/>')
    res_mgr = make_res_mgr(
        f'[bar]\nicon_size = 4\n[preload-icons]\nmine = "file://{path}"\nbad = 5'
    )

    # limited
    assert res_mgr.pixel_size == res_mgr.MIN_ICON_SIZE
    assert res_mgr.get_paintable("mine").get_file().get_path() == str(path)
    assert "failed to load icon 'bad'" in caplog.text
    # one of the base theme
    uri = res_mgr.get_paintable("theme://app-window-symbolic.svg").get_file().get_uri()
    assert uri.startswith("resource:///org/mehbar/themes/_base/icons/")

    res_mgr.get_paintable("icontheme://no-such-icon")
    assert "icon 'no-such-icon' not found in icon theme" in caplog.text


def test_icons_are_sharp_on_the_densest_output(make_res_mgr, monkeypatch):
    monitors = [SimpleNamespace(get_scale_factor=lambda s=s: s) for s in (1, 3, 2)]
    display = SimpleNamespace(get_monitors=lambda: monitors)
    fake = SimpleNamespace(get_default=lambda: display)
    monkeypatch.setattr(resource_manager.Gdk, "Display", fake, raising=False)

    assert ResourceManager._get_icon_scale() == 3
    monitors.clear()
    assert ResourceManager._get_icon_scale() == 1


# The event loop


def test_calls_without_an_event_loop():
    bridge = EventLoopBridge()
    assert not bridge.call_soon(print)
    assert not bridge.run_soon(anyio.sleep, 0)

    async def _attach():
        bridge.attach()

    anyio.run(_attach)
    # it is closed
    assert not bridge.call_soon(print)
    bridge.detach()
    assert not bridge.call_soon(print)


def test_failures_of_background_tasks_are_logged(caplog):
    done = []

    async def _fail():
        raise ValueError("bad")

    async def _wait():
        await anyio.sleep_forever()

    async def _finish():
        done.append(1)

    async def _main():
        bridge = EventLoopBridge()
        bridge.attach()
        for func in (_fail, _finish, _wait):
            assert bridge.run_soon(func)
        await anyio.wait_all_tasks_blocked()
        (waiting,) = bridge._tasks
        waiting.cancel()
        while bridge._tasks:
            await anyio.sleep(0)

    anyio.run(_main)
    assert done == [1]
    assert [r.getMessage() for r in caplog.records] == ["_fail failed: ValueError: bad"]


# i3/sway connection


class _I3:
    """Connections that are lost once `lose()` is called."""

    connections = []

    async def connect(self):
        self.lost = anyio.Event()
        self.error = None
        self.closed = 0
        self.connections.append(self)
        await anyio.sleep(0)
        return self

    async def main(self):
        await self.lost.wait()
        if self.error is not None:
            raise self.error

    def lose(self, error=None):
        self.error = error
        self.lost.set()

    def main_quit(self):
        self.lost.set()

    def close(self):
        self.closed += 1


@pytest.mark.parametrize("error", [None, EOFError("closed")])
def test_i3_connection_is_shared(make_res_mgr, monkeypatch, caplog, error):
    _i3 = pytest.importorskip("mehbar._widgets._i3")
    monkeypatch.setattr(_i3, "I3Connection", _I3)
    monkeypatch.setattr(_I3, "connections", [])
    res_mgr = make_res_mgr()

    async def _main():
        res_mgr.loop.attach()
        results = []

        async def _connect():
            results.append(await res_mgr.get_i3_connection_async())

        async with anyio.create_task_group() as grp:
            for _ in range(3):
                grp.start_soon(_connect)

        (conn,) = _I3.connections
        assert [c for c, _ in results] == [conn] * 3
        lost = results[0][1]

        conn.lose(error)
        with anyio.fail_after(5):
            await lost.wait()
        assert conn.closed == 1
        # not the shared one any more
        res_mgr.drop_i3_connection(conn)
        assert conn.closed == 1

        new, new_lost = await res_mgr.get_i3_connection_async()
        assert new is not conn and not new_lost.is_set()
        new.lose()
        await new_lost.wait()

    anyio.run(_main)
    assert ("connection lost: EOFError: closed" in caplog.text) == (error is not None)
