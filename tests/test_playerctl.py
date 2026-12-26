import time
from types import SimpleNamespace

import pytest
from gi.repository import Gio, GLib, Gtk

playerctl = pytest.importorskip(
    "mehbar._widgets.playerctl", exc_type=(ImportError, ValueError)
)
PlayerDBus = playerctl.PlayerDBus
Source = playerctl.Playerctl.Source
Status = playerctl.Playerctl.PlaybackStatus

PLAYER_XML = """<node><interface name="org.mpris.MediaPlayer2.Player">
<property name="Metadata" type="a{sv}" access="read"/>
<property name="Shuffle" type="b" access="readwrite"/>
<method name="PlayPause"/>
<method name="Seek"><arg type="x" direction="in"/></method>
</interface></node>"""


def _wait_for(condition, timeout=5):
    context = GLib.MainContext.default()
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        context.iteration(False)
        time.sleep(0.001)


# D-Bus calls, to a player at the other end of a private connection


@pytest.fixture
def bus_player(tmp_path, monkeypatch):
    """Records calls, and replies to them unless `hangs` is set."""
    player = SimpleNamespace(calls=[], hangs=False, pending=[], connection=None)
    interface = Gio.DBusNodeInfo.new_for_xml(PLAYER_XML).interfaces[0]

    def _on_call(_conn, _sender, _path, _iface, method, args, invocation):
        player.calls.append((method, *args.unpack()))
        if player.hangs:
            player.pending.append(invocation)
        else:
            invocation.return_value(None)

    def _on_get(_conn, _sender, _path, _iface, prop):
        if prop == "Shuffle":
            return GLib.Variant("b", False)
        return GLib.Variant("a{sv}", {"xesam:title": GLib.Variant("s", "Title")})

    def _on_set(_conn, _sender, _path, _iface, prop, value):
        player.calls.append((prop, value.unpack()))
        return True

    def _on_connection(_server, connection):
        connection.register_object(
            PlayerDBus.OBJ_PATH, interface, _on_call, _on_get, _on_set
        )
        player.connection = connection
        return True

    address = f"unix:path={tmp_path / 'bus'}"
    server = Gio.DBusServer.new_sync(
        address, Gio.DBusServerFlags.NONE, Gio.dbus_generate_guid(), None, None
    )
    server.connect("new-connection", _on_connection)
    server.start()

    # not synchronously, the server needs the main loop as well
    connected = []
    Gio.DBusConnection.new_for_address(
        address,
        Gio.DBusConnectionFlags.AUTHENTICATION_CLIENT,
        None,
        None,
        lambda _source, result: connected.append(result),
    )
    _wait_for(lambda: connected and player.connection is not None)
    client = Gio.DBusConnection.new_for_address_finish(connected[0])
    monkeypatch.setattr(Gio, "bus_get_sync", lambda *_: client)

    yield player

    client.close(None, None)
    server.stop()


def test_player_calls(bus_player, caplog):
    dbus = PlayerDBus("mpv", Source.DBUS_SESSION)
    replies = []

    dbus.get_props(lambda *reply: replies.append(reply))
    dbus.action("PlayPause")
    dbus.action("Seek", playerctl.WidgetPlayerCtl._seek_args(-2.5))
    dbus.set_shuffle(True)
    _wait_for(lambda: len(bus_player.calls) == 3 and replies)

    assert bus_player.calls == [("PlayPause",), ("Seek", -2500000), ("Shuffle", True)]
    assert replies == [({"Metadata": {"xesam:title": "Title"}, "Shuffle": False}, None)]
    assert not caplog.records


def test_hung_player_does_not_block(bus_player):
    bus_player.hangs = True
    dbus = PlayerDBus("mpv", Source.DBUS_SESSION)

    started = time.monotonic()
    dbus.action("PlayPause")
    assert time.monotonic() - started < 0.5

    _wait_for(lambda: bus_player.pending)
    bus_player.pending.pop().return_value(None)


def test_failed_calls_are_reported(bus_player, caplog):
    dbus = PlayerDBus("mpv", Source.DBUS_SESSION)
    dbus.OBJ_PATH = "/gone"
    replies = []

    dbus.get_props(lambda *reply: replies.append(reply))
    dbus.action("PlayPause")
    _wait_for(lambda: replies and caplog.records)

    ((props, error),) = replies
    assert props == {} and isinstance(error, GLib.Error)
    assert "cannot perform action PlayPause" in caplog.text


@pytest.mark.parametrize(
    ("source", "bus_type"),
    [
        (Source.DBUS_SESSION, Gio.BusType.SESSION),
        (Source.DBUS_SYSTEM, Gio.BusType.SYSTEM),
    ],
)
def test_player_address(source, bus_type):
    dbus = PlayerDBus("mpv.instance1", source)
    assert dbus.svc == "org.mpris.MediaPlayer2.mpv.instance1"
    assert dbus.bus_type == bus_type


# The widget, with fake players


class _Props(SimpleNamespace):
    @property
    def metadata(self):
        raise AssertionError("aborts the process if there is no metadata")


class _Player:
    def __init__(self, name, status, title="Title"):
        self.meta = {"xesam:title": title, "mpris:length": 60 * 10**6}
        self.handlers = {}
        self.props = _Props(
            player_instance=name,
            source=Source.DBUS_SESSION,
            playback_status=status,
            volume=0.5,
            shuffle=False,
            position=0,
            can_control=True,
        )

    def connect(self, signal, handler):
        self.handlers[signal] = handler

    def set_status(self, status):
        self.props.playback_status = status
        self.handlers["playback-status"](self, status)

    def set_metadata(self, meta):
        self.meta = meta
        self.handlers["metadata"](self, meta)


class _Session:
    """The session bus with its players, a stand-in for Playerctl."""

    PlaybackStatus = Status
    Source = Source

    def __init__(self):
        self.players = {}
        self.managed = []
        self.handlers = {}
        # calls to players: (player, callback)
        self.requests = []
        self.Player = SimpleNamespace(new_from_name=self._new_player)
        self.PlayerManager = lambda: self

    # Playerctl.PlayerManager

    @property
    def props(self):
        names = [
            SimpleNamespace(instance=n, name=n.partition(".")[0], source=p.props.source)
            for n, p in self.players.items()
        ]
        return SimpleNamespace(player_names=names, players=list(self.managed))

    def connect(self, signal, handler):
        self.handlers[signal] = handler

    def manage_player(self, player):
        self.managed.append(player)

    def _new_player(self, player_name):
        return self.players[player_name.instance]

    # tests

    def request(self, dbus, on_done):
        self.requests.append((dbus.svc.rpartition("MediaPlayer2.")[2], on_done))

    def answer(self, error=None):
        """Answers all requests."""
        requests, self.requests = self.requests, []
        for name, on_done in requests:
            if error is not None or name not in self.players:
                on_done({}, error or GLib.Error("gone"))
            else:
                on_done({"Metadata": self.players[name].meta}, None)

    def add(self, name, status, **kwargs):
        player = self.players[name] = _Player(name, status, **kwargs)
        if "name-appeared" in self.handlers:
            self.handlers["name-appeared"](self, self.props.player_names[-1])
        return player

    def remove(self, name):
        player = self.players.pop(name)
        self.managed.remove(player)
        self.handlers["player-vanished"](self, player)


@pytest.fixture
def session(monkeypatch):
    session = _Session()
    monkeypatch.setattr(playerctl, "Playerctl", session)
    monkeypatch.setattr(
        PlayerDBus, "get_props", lambda dbus, on_done: session.request(dbus, on_done)
    )
    return session


@pytest.fixture
def make_widget(make_res_mgr, session):
    def _make(options=""):
        res_mgr = make_res_mgr(
            f'[start.p]\ntype = "playerctl"\n{options}\n'
            '[[start.p.modules]]\ntype = "title"\nlabel_format = "{title}"\n'
            'label_empty = "---"\n'
            '[[start.p.modules]]\ntype = "time"\n'
        )
        return playerctl.WidgetPlayerCtl("p", res_mgr)

    return _make


def _shown(widget):
    return widget.btn_title.label.get_label(), widget.btn_time.label.get_label()


EMPTY = ("---", "--:--")


@pytest.mark.display
def test_player_is_shown_once_it_answers(session, make_widget):
    session.add("mpv", Status.PLAYING)
    widget = make_widget()
    # not even created: that blocks if it hangs
    assert not session.managed
    assert _shown(widget) == EMPTY

    session.answer()
    session.answer()
    assert _shown(widget) == ("Title", "0:00/1:00")


@pytest.mark.display
def test_player_that_is_not_ready_is_asked_again(session, make_widget, monkeypatch):
    retries = []
    widget = make_widget()
    monkeypatch.setattr(
        GLib, "timeout_add_seconds", lambda _delay, func: retries.append(func)
    )
    session.add("mpv", Status.PLAYING)
    session.answer(GLib.Error("no such object"))
    assert not session.managed

    retries.pop()()
    session.answer()
    session.answer()
    assert _shown(widget)[0] == "Title"

    # not forever
    session.add("hung", Status.PLAYING)
    session.answer(GLib.Error("timeout"))
    attempts = 1
    while retries:
        retries.pop()()
        session.answer(GLib.Error("timeout"))
        attempts += 1
    assert attempts == widget.PLAYER_ATTEMPTS

    # nor if it is gone
    session.add("short", Status.PLAYING)
    session.answer(GLib.Error("no such object"))
    del session.players["short"]
    retries.pop()()
    assert not session.requests


@pytest.mark.display
def test_player_without_metadata(session, make_widget):
    widget = make_widget()
    session.add("mpv", Status.PLAYING)
    session.answer()
    session.answer(GLib.Error("no such property"))

    assert widget.player is session.players["mpv"]
    assert _shown(widget)[0] == "Unknown Title"


@pytest.mark.display
def test_playing_the_same_track_again(session, make_widget):
    widget = make_widget()
    player = session.add("mpv", Status.PLAYING)
    session.answer()
    session.answer()

    player.set_status(Status.STOPPED)
    # some players clear it, that is not an unknown track
    player.handlers["metadata"](player, {})
    assert _shown(widget) == EMPTY

    # only the status changes
    player.set_status(Status.PLAYING)
    session.answer()
    assert _shown(widget) == ("Title", "0:00/1:00")


@pytest.mark.display
@pytest.mark.parametrize("status", [Status.PLAYING, Status.PAUSED])
def test_other_player_is_shown_when_one_stops(session, make_widget, status):
    widget = make_widget()
    other = session.add("other", status, title="Other")
    first = session.add("first", Status.PLAYING, title="First")
    session.answer()
    session.answer()
    first.set_status(Status.PAUSED)
    first.set_status(Status.PLAYING)
    session.answer()
    widget._select(first)
    session.answer()
    assert _shown(widget)[0] == "First"

    first.set_status(Status.STOPPED)
    session.answer()
    assert widget.player is other
    assert _shown(widget)[0] == "Other"


@pytest.mark.display
def test_stopped_and_paused_players(session, make_widget):
    widget = make_widget()
    stopped = session.add("stopped", Status.STOPPED)
    session.answer()
    assert widget.player is stopped
    assert not session.requests and _shown(widget) == EMPTY

    paused = session.add("paused", Status.PAUSED, title="Paused")
    session.answer()
    session.answer()
    assert widget.player is paused
    # there are no ticks while it is paused
    assert _shown(widget) == ("Paused", "0:00/1:00")

    # does not hide a paused one
    session.add("another", Status.STOPPED)
    session.answer()
    assert widget.player is paused

    session.remove("paused")
    assert widget.player in session.managed
    assert _shown(widget) == EMPTY


@pytest.mark.display
def test_late_metadata_of_another_player_is_ignored(session, make_widget):
    widget = make_widget()
    session.add("slow", Status.PLAYING, title="Slow")
    session.answer()
    slow_requests, session.requests = session.requests, []

    session.add("mpv", Status.PLAYING)
    session.answer()
    session.answer()
    slow_requests[0][1]({"Metadata": {"xesam:title": "Slow"}}, None)
    assert _shown(widget)[0] == "Title"


@pytest.mark.display
def test_ignored_players_are_not_asked(session, make_widget):
    make_widget('player_names = ["mpv"]')
    session.add("firefox.instance1", Status.PLAYING)
    assert not session.requests
    session.add("mpv.instance1", Status.PLAYING)
    assert len(session.requests) == 1


@pytest.mark.display
@pytest.mark.parametrize(
    ("meta", "shown"),
    [
        ({"xesam:artist": "Artist"}, ("Artist", "Unknown Title", "0:00")),
        ({"xesam:artist": ["Artist", "Other"]}, ("Artist", "Unknown Title", "0:00")),
        ({"xesam:artist": 5}, ("Unknown Artist", "Unknown Title", "0:00")),
        ({"xesam:artist": [5]}, ("Unknown Artist", "Unknown Title", "0:00")),
        ({"xesam:title": ["Title"]}, ("Unknown Artist", "Title", "0:00")),
        ({"xesam:title": {"a": 1}}, ("Unknown Artist", "Unknown Title", "0:00")),
        ({"mpris:length": "61000000"}, ("Unknown Artist", "Unknown Title", "1:01")),
        ({"mpris:length": 61e6}, ("Unknown Artist", "Unknown Title", "1:01")),
        ({"mpris:length": "long"}, ("Unknown Artist", "Unknown Title", "0:00")),
        ({"mpris:length": float("inf")}, ("Unknown Artist", "Unknown Title", "0:00")),
        ({"mpris:length": [1]}, ("Unknown Artist", "Unknown Title", "0:00")),
        ("metadata", ("Unknown Artist", "Unknown Title", "0:00")),
    ],
)
def test_metadata_of_wrong_types(session, make_res_mgr, caplog, meta, shown):
    res_mgr = make_res_mgr(
        '[start.p]\ntype = "playerctl"\n'
        '[[start.p.modules]]\ntype = "title"\nlabel_format = "{artist}|{title}"\n'
        '[[start.p.modules]]\ntype = "time"\nlabel_format = "{total}"\n'
        '[[start.p.modules]]\ntype = "volume"\n'
    )
    widget = playerctl.WidgetPlayerCtl("p", res_mgr)
    player = session.add("mpv", Status.PLAYING)
    session.answer()

    player.set_metadata(meta)
    player.handlers["volume"](player, float("nan"))

    artist, title, total = shown
    assert _shown(widget) == (f"{artist}|{title}", total)
    assert widget.btn_volume.label.get_label() == "50%"
    assert not caplog.records


@pytest.mark.display
def test_ticks_only_while_playing(session, make_widget, monkeypatch):
    ticks = {}

    def _timeout_add(_delay, func):
        source = len(ticks) + 1
        ticks[source] = func
        return source

    monkeypatch.setattr(GLib, "timeout_add", _timeout_add)
    monkeypatch.setattr(GLib, "source_remove", ticks.pop)

    widget = make_widget()
    assert not ticks

    player = session.add("mpv", Status.PLAYING)
    session.answer()
    session.answer()
    (tick,) = ticks.values()
    player.props.position = 5 * 10**6
    assert tick() is GLib.SOURCE_CONTINUE
    assert _shown(widget)[1] == "0:05/1:00"

    player.set_status(Status.PLAYING)
    assert len(ticks) == 1
    player.set_status(Status.PAUSED)
    assert not ticks
    player.set_status(Status.PLAYING)
    assert len(ticks) == 1
    player.set_status(Status.STOPPED)
    assert not ticks

    # another player takes over, then exits
    session.add("vlc", Status.PLAYING)
    session.answer()
    assert len(ticks) == 1
    session.remove("vlc")
    assert not ticks

    # disabled while playing
    player.set_status(Status.PLAYING)
    assert len(ticks) == 1
    widget.fail(ValueError("test"))
    assert not ticks


ALL_MODULES = "".join(
    f'[[start.p.modules]]\ntype = "{name}"\n'
    for name in (
        "previous",
        "seek_back",
        "shuffle",
        "play_pause",
        "seek_forward",
        "next",
        "title",
        "time",
        "volume",
    )
)


@pytest.fixture
def make_player_widget(make_res_mgr, session):
    def _make(options="", modules=ALL_MODULES):
        res_mgr = make_res_mgr(f'[start.p]\ntype = "playerctl"\n{options}\n{modules}')
        return playerctl.WidgetPlayerCtl("p", res_mgr)

    return _make


def _buttons(widget):
    buttons, child = {}, widget.get_first_child()
    while child is not None:
        buttons[child.get_name().removeprefix("playerctl-")] = child
        child = child.get_next_sibling()
    return buttons


def _click(button):
    for controller in list(button.observe_controllers()):
        if hasattr(controller, "get_button"):
            assert controller.get_button() == 1
            controller.emit("pressed", 1, 0.0, 0.0)


@pytest.mark.display
def test_buttons(session, make_player_widget, monkeypatch):
    calls = []
    monkeypatch.setattr(
        PlayerDBus,
        "action",
        lambda dbus, method, args=None: calls.append(
            (dbus.svc.rpartition(".")[2], method, args and args.unpack())
        ),
    )
    monkeypatch.setattr(
        PlayerDBus, "set_shuffle", lambda _dbus, state: calls.append(("shuffle", state))
    )
    # commands are for the widget, not for its buttons
    widget = make_player_widget('seek_offset = 2.5\nonclick = ["true"]')
    buttons = _buttons(widget)

    def _click_all():
        for name in ("previous", "seek-back", "shuffle", "play-pause"):
            _click(buttons[name])
        for name in ("seek-forward", "next"):
            _click(buttons[name])

    # no player
    _click_all()
    assert not calls

    player = session.add("mpv", Status.PLAYING)
    session.answer()
    _click_all()
    assert calls == [
        ("mpv", "Previous", None),
        ("mpv", "Seek", (-2500000,)),
        ("shuffle", True),
        ("mpv", "PlayPause", None),
        ("mpv", "Seek", (2500000,)),
        ("mpv", "Next", None),
    ]

    player.handlers["shuffle"](player, True)
    assert buttons["shuffle"].label.get_label() == "shuffle"
    player.handlers["shuffle"](player, False)
    assert buttons["shuffle"].label.get_label() == "no shuffle"

    assert buttons["play-pause"].label.get_label() == "pause"
    player.set_status(Status.PAUSED)
    assert buttons["play-pause"].label.get_label() == "play"

    player.handlers["volume"](player, 0.25)
    assert buttons["volume"].label.get_label() == "25%"

    player.props.position = 7 * 10**6
    player.handlers["seeked"](player, 7 * 10**6)
    assert buttons["time"].label.get_label().startswith("0:07/")


@pytest.mark.display
def test_signals_of_other_players_are_ignored(session, make_player_widget):
    widget = make_player_widget()
    session.add("mpv", Status.PLAYING)
    session.answer()
    other = session.add("other", Status.PAUSED)
    session.answer()

    other.handlers["shuffle"](other, True)
    other.handlers["volume"](other, 0.1)
    other.handlers["seeked"](other, 5)
    buttons = _buttons(widget)
    assert buttons["shuffle"].label.get_label() == "no shuffle"
    assert buttons["volume"].label.get_label() == "50%"

    session.remove("other")
    assert widget.player is session.players["mpv"]


@pytest.mark.display
def test_player_that_is_gone_while_its_time_is_read(session, make_player_widget):
    widget = make_player_widget()
    player = session.add("mpv", Status.PLAYING)
    session.answer()

    class _Gone:
        def __getattr__(self, name):
            if name == "position":
                raise GLib.Error("gone")
            return getattr(props, name)

    props, player.props = player.props, _Gone()
    before = _buttons(widget)["time"].label.get_label()
    player.handlers["seeked"](player, 5)
    assert _buttons(widget)["time"].label.get_label() == before


@pytest.mark.display
def test_player_that_cannot_be_created(session, make_player_widget, caplog):
    widget = make_player_widget()

    def _fail(_name):
        raise GLib.Error("exited")

    session.Player.new_from_name = _fail
    session.add("mpv", Status.PLAYING)
    session.answer()
    assert widget.player is None
    assert "player mpv: exited" in caplog.text


@pytest.mark.display
def test_player_that_cannot_be_controlled(session, make_player_widget, caplog):
    make_player_widget()
    session.add("tv", Status.PLAYING).props.can_control = False
    session.answer()
    assert "player tv cannot be controlled" in caplog.text

    # it appears twice
    session.handlers["name-appeared"](session, session.props.player_names[0])
    session.answer()
    assert len(session.managed) == 1


@pytest.mark.display
def test_widget_is_hidden_without_a_player(session, make_player_widget):
    widget = make_player_widget("always_show = false")
    assert not widget.get_visible()
    player = session.add("mpv", Status.PAUSED)
    session.answer()
    assert widget.get_visible()
    player.set_status(Status.STOPPED)
    assert not widget.get_visible()
    assert make_player_widget().get_visible()


@pytest.mark.display
def test_ticker(session, make_player_widget):
    modules = (
        '[[start.p.modules]]\ntype = "title"\nticker = true\nscroll_width = 100\n'
        'label_format = "{title}"\n'
    )
    widget = make_player_widget(modules=modules)
    player = session.add("mpv", Status.PLAYING, title="a long title")
    session.answer()
    session.answer()

    # instead of a layout
    adjustment = widget.h_adj
    adjustment.configure(0, 0, 125, 1, 1, 100)

    positions = []
    for _ in range(7):
        widget._tick()
        positions.append(adjustment.get_value())
    # there and back
    assert positions == [10, 20, 25, 15, 5, 0, 10]

    # a new title is shown from its start
    player.set_metadata({"xesam:title": "Other"})
    assert adjustment.get_value() == 0

    # not without a limited width
    widget = make_player_widget(modules=modules.replace("scroll_width = 100", ""))
    assert widget.h_adj is None
    widget._scroll_ticker()


@pytest.mark.display
def test_scroll_command_replaces_scrolling_the_title(make_player_widget):
    modules = '[[start.p.modules]]\ntype = "title"\nscroll_width = 100\n'

    def _controllers(options):
        scroller = _buttons(make_player_widget(options, modules))
        (scroller,) = scroller.values()
        return [
            ctrl
            for ctrl in list(scroller.viewport.observe_controllers())
            if isinstance(ctrl, Gtk.EventControllerScroll)
        ]

    assert len(_controllers("")) == 1
    assert not _controllers('onscroll = ["true", "true"]')


@pytest.mark.display
def test_default_modules(session, make_player_widget, caplog):
    widget = make_player_widget(modules="")
    assert len(_buttons(widget)) == len(widget.DEFAULT_MODULES)
    assert not caplog.records

    make_player_widget(modules='[[start.p.modules]]\ntype = "rewind"')
    assert "unknown module type 'rewind'" in caplog.text


@pytest.mark.display
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ('player_names = "mpv"', "'player_names' must be a list"),
        ('modules = "title"', "'modules' must be a list of tables"),
        ('modules = ["title"]', "'modules' must be a list of tables"),
        ("tick_ms = 'x'", "'tick_ms' must be a number"),
        ("seek_offset = nan", "'seek_offset' must be a number"),
        ("always_show = 1", "'always_show' must be true or false"),
        ("modules = [{type = 'title', ticker = 1}]", "'ticker' must be true or false"),
        ("modules = [{type = 'time', label_format = '{'}]", "invalid format"),
        ("modules = [{type = 'title', scroll_width = 'x'}]", "'scroll_width' must"),
    ],
)
def test_invalid_player_options(make_player_widget, options, message):
    from mehbar.exceptions import BarConfigError

    with pytest.raises(BarConfigError, match=message):
        make_player_widget(options, "")


@pytest.mark.display
def test_metadata_of_signals(session, make_player_widget):
    widget = make_player_widget()
    player = session.add("mpv", Status.PLAYING)
    session.answer()
    meta = {"xesam:title": GLib.Variant("s", "From a signal")}
    player.handlers["metadata"](player, GLib.Variant("a{sv}", meta))
    label = widget.btn_title.label.get_label()
    assert label == "Unknown Artist - Unknown Album - From a signal"


@pytest.mark.display
def test_player_that_starts_playing_takes_over(session, make_player_widget):
    widget = make_player_widget()
    first = session.add("first", Status.PAUSED)
    second = session.add("second", Status.STOPPED)
    session.answer()
    assert widget.player is first

    second.set_status(Status.PAUSED)
    assert widget.player is first
    second.set_status(Status.PLAYING)
    assert widget.player is second
