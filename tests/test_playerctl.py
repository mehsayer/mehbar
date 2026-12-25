from types import SimpleNamespace

import pytest
from gi.repository import Gio, GLib

playerctl = pytest.importorskip(
    "mehbar._widgets.playerctl", exc_type=(ImportError, ValueError)
)
DBusUnavailable = playerctl.DBusUnavailable
Source = playerctl.Playerctl.Source


class _Props(SimpleNamespace):
    @property
    def metadata(self):
        raise AssertionError("this aborts the process if there is no metadata")


def _player(source=Source.DBUS_SESSION):
    return SimpleNamespace(props=_Props(player_instance="mpv.instance1", source=source))


@pytest.fixture
def reply(monkeypatch):
    calls = []

    def _set(result):
        def _call(self, obj, iface, method, args=None, reply_type=None):
            calls.append((self.BUS_TYPE, self.svc, obj, *args.unpack()))
            if isinstance(result, Exception):
                raise result
            return (result,)

        monkeypatch.setattr(playerctl.PlayerDBus, "call", _call)
        return calls

    return _set


@pytest.mark.parametrize(
    ("source", "bus_type"),
    [
        (Source.DBUS_SESSION, Gio.BusType.SESSION),
        (Source.DBUS_SYSTEM, Gio.BusType.SYSTEM),
    ],
)
def test_metadata_is_read_from_the_player(reply, source, bus_type):
    calls = reply({"xesam:title": "Title"})

    metadata = playerctl.PlayerDBus(_player(source)).get_metadata()

    assert metadata == {"xesam:title": "Title"}
    assert calls == [
        (
            bus_type,
            "org.mpris.MediaPlayer2.mpv.instance1",
            "/org/mpris/MediaPlayer2",
            "org.mpris.MediaPlayer2.Player",
            "Metadata",
        )
    ]


@pytest.mark.parametrize(
    "result",
    [
        # the player has exited, or does not answer
        DBusUnavailable("gone"),
        # there is no such property, or playerctld has no player
        GLib.Error.new_literal(
            Gio.DBusError.quark(), "no such property", Gio.DBusError.INVALID_ARGS
        ),
        "not a mapping",
    ],
)
def test_missing_metadata_is_empty(reply, result):
    reply(result)
    assert playerctl.PlayerDBus(_player()).get_metadata() == {}


def test_selecting_a_player_does_not_read_its_metadata_property(reply):
    reply(GLib.Error("gone"))
    shown = []
    player = _player()
    player.props.volume = 1.0
    player.props.shuffle = False
    player.props.playback_status = playerctl.Playerctl.PlaybackStatus.PLAYING

    widget = SimpleNamespace(
        _show_metadata=shown.append,
        _on_volume=lambda *_: None,
        _on_shuffle=lambda *_: None,
        _on_status=lambda *_: None,
    )
    playerctl.WidgetPlayerCtl._select(widget, player)

    assert shown == [{}]
    assert widget.player is player
