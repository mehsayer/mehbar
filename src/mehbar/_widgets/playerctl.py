# ruff: noqa: E402
import logging
import math
from collections.abc import Callable
from functools import partial
from typing import Any

import gi

gi.require_version("Playerctl", "2.0")

from gi.repository import Gio, GLib, Gtk, Playerctl  # type: ignore

from mehbar.exceptions import BarConfigError
from mehbar.resource_manager import ResourceManager
from mehbar.tools import bool_option, number_option
from mehbar.widget import BarWidget, HorizontalScroller, WidgetBase, WidgetContent


def format_time(seconds: int) -> str:
    t_min, t_sec = divmod(max(seconds, 0), 60)
    return f"{t_min}:{t_sec:02d}"


def meta_text(value: Any) -> str | None:
    """A text of the metadata, or the first one of a list. Players may send
    values of any type."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return value if isinstance(value, str) and value else None


def meta_seconds(value: Any) -> int:
    """A time of the metadata, in microseconds, some players send a string.
    0 if it is not known."""
    try:
        return int(float(value) / 10**6)
    except (TypeError, ValueError, OverflowError):
        return 0


class PlayerDBus:
    """Asynchronous D-Bus calls to a player, GTK main thread only.

    Those of libplayerctl block until the player replies, up to 25 seconds if
    it hangs. It also aborts the process when the `metadata` property is read
    from a player that has none, or is gone."""

    OBJ_PATH = "/org/mpris/MediaPlayer2"
    PLAYER_IFACE = "org.mpris.MediaPlayer2.Player"
    PROPS_IFACE = "org.freedesktop.DBus.Properties"

    def __init__(self, instance: str, source: Playerctl.Source):
        self.svc = f"org.mpris.MediaPlayer2.{instance}"
        self.bus_type = (
            Gio.BusType.SYSTEM
            if source == Playerctl.Source.DBUS_SYSTEM
            else Gio.BusType.SESSION
        )

    def _call(
        self,
        iface: str,
        method: str,
        args: GLib.Variant | None,
        on_done: Callable[[Any, GLib.Error | None], None],
    ):
        """`on_done(reply, error)` is called later, one of them is `None`."""

        def _done(bus, result):
            try:
                reply = bus.call_finish(result)
            except GLib.Error as ex:
                on_done(None, ex)
            else:
                on_done(reply.unpack(), None)

        Gio.bus_get_sync(self.bus_type, None).call(
            self.svc,
            self.OBJ_PATH,
            iface,
            method,
            args,
            None,
            Gio.DBusCallFlags.NO_AUTO_START,
            -1,
            None,
            _done,
        )

    def get_props(self, on_done: Callable[[dict[str, Any], GLib.Error | None], None]):
        """`on_done(props, error)` is called with the player properties."""

        def _done(reply, error):
            on_done(reply[0] if error is None else {}, error)

        args = GLib.Variant("(s)", (self.PLAYER_IFACE,))
        self._call(self.PROPS_IFACE, "GetAll", args, _done)

    def _action_done(self, action: str, _reply, error: GLib.Error | None):
        if error is not None:
            logging.error("cannot perform action %s: %s", action, error.message)

    def action(self, method: str, args: GLib.Variant | None = None):
        self._call(self.PLAYER_IFACE, method, args, partial(self._action_done, method))

    def set_shuffle(self, state: bool):
        self._call(
            self.PROPS_IFACE,
            "Set",
            GLib.Variant(
                "(ssv)", (self.PLAYER_IFACE, "Shuffle", GLib.Variant("b", state))
            ),
            partial(self._action_done, "Shuffle"),
        )


class PlayerctlButton(WidgetBase):
    """Must be used from GTK main thread only. `alt_texts` are other texts
    the button may show, e.g. the pause label of the play button."""

    def __init__(
        self,
        name: str,
        res_mgr: ResourceManager,
        label_format: str | None = None,
        empty_text: str | None = None,
        alt_texts: tuple[str, ...] = (),
    ):
        super().__init__(
            name,
            res_mgr,
            {"label": label_format or ""},
            layout_specs=(empty_text or "", *alt_texts),
        )

        self.empty_text = empty_text or ""
        self.add_css_class("playerctl-button")
        self.reset()

    def show_text(self, text: str):
        self.apply_content(WidgetContent.parse(text))

    def show_fields(self, **fields: Any):
        self.apply_content(self.get_content(**fields))

    def reset(self):
        self.show_text(self.empty_text)


class WidgetPlayerCtl(BarWidget):
    """Media player controls. Unlike other widgets, it runs entirely on GTK
    main thread: Playerctl signals are delivered there."""

    DEFAULT_SEEK_OFFSET = 10
    MAX_SEEK_OFFSET = 86400
    TICKER_STEP = 10

    # for players that are not ready yet when they appear
    PLAYER_ATTEMPTS = 5
    PLAYER_RETRY_DELAY = 1

    TYPE = "playerctl"
    STATIC = True

    DEFAULT_MODULES = [
        {"type": "previous", "label": "[icon=skip-back;]"},
        {"type": "seek_back", "label": "[icon=rewind;]"},
        {
            "type": "shuffle",
            "label_on": "[icon=shuffle;]",
            "label_off": "[icon=queue;]",
        },
        {
            "type": "play_pause",
            "label_play": "[icon=play;]",
            "label_pause": "[icon=pause;]",
        },
        {"type": "seek_forward", "label": "[icon=fast-forward;]"},
        {"type": "next", "label": "[icon=skip-forward;]"},
        {
            "type": "title",
            "label_empty": "[icon=music-note;]-----",
            "ticker": True,
            "scroll_speed": 10,
            "scroll_width": 128,
            "label_format": "[icon=music-note;]{artist} - {album} - {title}",
        },
        {
            "type": "time",
            "label_empty": "[icon=timer;]--:--",
            "label_format": "[icon=timer;]{current}/{total}",
        },
    ]

    MODULE_TYPES = frozenset(
        {
            "previous",
            "next",
            "seek_back",
            "seek_forward",
            "shuffle",
            "play_pause",
            "title",
            "time",
            "volume",
        }
    )

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        player_names = self.cfg.get("player_names") or []

        if not isinstance(player_names, list):
            raise BarConfigError("'player_names' must be a list")

        # any player if empty
        self.player_names = set(player_names)

        self.always_show = bool_option(self.cfg, "always_show", True)
        self.tick_ms = int(
            number_option(self.cfg, "tick_ms", 500, 10, 2000, clamp=True)
        )
        # seconds
        self.seek_offset = number_option(
            self.cfg, "seek_offset", self.DEFAULT_SEEK_OFFSET, 0, self.MAX_SEEK_OFFSET
        )

        modules = self.cfg.get("modules") or self.DEFAULT_MODULES

        if not isinstance(modules, list) or not all(
            isinstance(module, dict) for module in modules
        ):
            raise BarConfigError("'modules' must be a list of tables")

        self.player: Playerctl.Player | None = None
        # whether the player is stopped, nothing of it is shown then
        self._stopped = True
        # GLib source of ticks, only while playing
        self._tick_source: int | None = None
        self.t_total = 0
        self._t_last = -1
        self.ticker = False
        self.ticker_direction = 0
        self.h_adj: Gtk.Adjustment | None = None

        self.btn_play_pause = None
        self.btn_shuffle = None
        self.btn_time = None
        self.btn_title = None
        self.btn_volume = None

        for module in modules:
            if (mod_type := module.get("type")) not in self.MODULE_TYPES:
                logging.warning("playerctl: unknown module type '%s'", mod_type)
                continue

            self._add_module(mod_type, module)

        self.add_css_class("playerctl")

        self.manager = Playerctl.PlayerManager()
        # errors in GLib callbacks disable the widget
        self.manager.connect("name-appeared", self.guard(self._on_name_appeared))
        self.manager.connect("player-vanished", self.guard(self._on_player_vanished))

        self._select(None)

        for player_name in self.manager.props.player_names:
            self._on_name_appeared(self.manager, player_name)

    def teardown(self):
        self._set_ticking(False)

    def _button(
        self,
        name: str,
        label: str,
        action=None,
        *args,
        alt_texts: tuple[str, ...] = (),
    ) -> PlayerctlButton:
        button = PlayerctlButton(
            name, self.res_mgr, empty_text=label, alt_texts=alt_texts
        )
        if action is not None:
            button.onclick_call(1, self._player_call, action, *args)
        self.append(button)
        return button

    @staticmethod
    def _seek_args(seconds: float) -> GLib.Variant:
        return GLib.Variant("(x)", (int(seconds * 10**6),))

    def _add_module(self, mod_type: str, module: dict[str, Any]):
        match mod_type:
            case "play_pause":
                self.label_play = module.get("label_play", "play")
                self.label_pause = module.get("label_pause", "pause")
                self.btn_play_pause = self._button(
                    "playerctl-play-pause",
                    self.label_play,
                    "PlayPause",
                    alt_texts=(self.label_pause,),
                )
            case "next":
                self._button("playerctl-next", module.get("label", "next"), "Next")
            case "previous":
                self._button(
                    "playerctl-previous", module.get("label", "prev"), "Previous"
                )
            case "seek_back":
                self._button(
                    "playerctl-seek-back",
                    module.get("label", "rw"),
                    "Seek",
                    self._seek_args(-self.seek_offset),
                )
            case "seek_forward":
                self._button(
                    "playerctl-seek-forward",
                    module.get("label", "ff"),
                    "Seek",
                    self._seek_args(self.seek_offset),
                )
            case "shuffle":
                self.label_shuffle_on = module.get("label_on", "shuffle")
                self.label_shuffle_off = module.get("label_off", "no shuffle")
                self.btn_shuffle = self._button(
                    "playerctl-shuffle",
                    self.label_shuffle_off,
                    alt_texts=(self.label_shuffle_on,),
                )
                self.btn_shuffle.onclick_call(1, self._toggle_shuffle)
            case "time":
                self.btn_time = PlayerctlButton(
                    "playerctl-time",
                    self.res_mgr,
                    module.get("label_format", "{current}/{total}"),
                    module.get("label_empty", "--:--"),
                )
                self.append(self.btn_time)
            case "volume":
                self.btn_volume = PlayerctlButton(
                    "playerctl-volume",
                    self.res_mgr,
                    module.get("label_format", "{percent}%"),
                    module.get("label_empty"),
                )
                self.append(self.btn_volume)
            case "title":
                self._add_title(module)

    def _add_title(self, module: dict[str, Any]):
        self.ticker = bool_option(module, "ticker", False)
        self.btn_title = PlayerctlButton(
            "playerctl-title",
            self.res_mgr,
            module.get("label_format", "{artist} - {album} - {title}"),
            module.get("label_empty", ""),
        )

        scroller = HorizontalScroller.from_options(
            self.btn_title, module, self.guard, wheel=not self.has_scroll_command
        )

        # the ticker scrolls only if the width is limited
        if scroller.viewport is not None:
            self.h_adj = scroller.get_hadjustment()

        self.append(scroller)

    # Players

    def _on_name_appeared(self, _manager, player_name: Playerctl.PlayerName):
        if self.player_names and player_name.name not in self.player_names:
            return

        self._ask_player(player_name.instance, player_name.source)

    def _ask_player(self, instance: str, source: Playerctl.Source, attempt: int = 1):
        """Adds the player once it answers: creating a player blocks until it
        does."""

        def _answered(_props, error: GLib.Error | None):
            if error is None:
                self._add_player(instance)
            elif attempt < self.PLAYER_ATTEMPTS:
                # e.g. it has claimed its name, but is not ready yet
                GLib.timeout_add_seconds(self.PLAYER_RETRY_DELAY, _retry)
            else:
                logging.warning("player %s: %s", instance, error.message)

        def _retry() -> bool:
            if self._find_name(instance) is not None:
                self._ask_player(instance, source, attempt + 1)
            return GLib.SOURCE_REMOVE

        _retry = self.guard(_retry)
        PlayerDBus(instance, source).get_props(self.guard(_answered))

    def _find_name(self, instance: str) -> Playerctl.PlayerName | None:
        """The name is only valid until the player vanishes."""
        for player_name in self.manager.props.player_names:
            if player_name.instance == instance:
                return player_name
        return None

    def _add_player(self, instance: str):
        # it may have exited, or appeared twice, meanwhile
        if (player_name := self._find_name(instance)) is None or any(
            p.props.player_instance == instance for p in self.manager.props.players
        ):
            return

        try:
            player = Playerctl.Player.new_from_name(player_name)
        except GLib.Error as ex:
            logging.warning("player %s: %s", instance, ex.message)
            return

        player.connect("playback-status", self.guard(self._on_status))
        player.connect("metadata", self.guard(self._on_metadata))
        player.connect("volume", self.guard(self._on_volume))
        player.connect("seeked", self.guard(self._on_seek))
        player.connect("shuffle", self.guard(self._on_shuffle))
        self.manager.manage_player(player)

        if not player.props.can_control:
            logging.warning("player %s cannot be controlled", instance)

        # do not let e.g. a stopped browser tab hide the playing player
        if self.player is None or self._takes_over(player.props.playback_status):
            self._select(player)

    def _best_player(
        self, exclude: Playerctl.Player | None = None
    ) -> Playerctl.Player | None:
        """A playing player, otherwise a paused one, otherwise any."""
        players = [p for p in self.manager.props.players if p is not exclude]
        order = (Playerctl.PlaybackStatus.PLAYING, Playerctl.PlaybackStatus.PAUSED)

        for status in order:
            for player in players:
                if player.props.playback_status == status:
                    return player

        return players[0] if players else None

    def _takes_over(self, status: Playerctl.PlaybackStatus) -> bool:
        """Whether another player that has this status is to be shown."""
        return status == Playerctl.PlaybackStatus.PLAYING or (
            self._stopped and status == Playerctl.PlaybackStatus.PAUSED
        )

    @staticmethod
    def _dbus(player: Playerctl.Player) -> PlayerDBus:
        return PlayerDBus(player.props.player_instance, player.props.source)

    def _select(self, player: Playerctl.Player | None):
        """Shows the player, all of its state."""
        self.player = player
        self._stopped = False

        # of the previous player, until the metadata arrives
        self._reset()

        if player is None:
            self._on_status(None, Playerctl.PlaybackStatus.STOPPED)
            return

        self._on_volume(player, player.props.volume)
        self._on_shuffle(player, player.props.shuffle)
        self._on_status(player, player.props.playback_status)

        # not if it is stopped, or another one is shown instead
        if self.player is player and not self._stopped:

            def _show(props: dict[str, Any], error: GLib.Error | None):
                if error is not None:
                    logging.debug("no metadata of the player: %s", error.message)
                self._on_metadata(player, props.get("Metadata"))

            self._dbus(player).get_props(self.guard(_show))

    def _on_player_vanished(self, _manager, player: Playerctl.Player):
        if player is self.player:
            self._select(self._best_player(exclude=player))

    def _player_call(self, method: str, args: GLib.Variant | None = None):
        if self.player is not None:
            self._dbus(self.player).action(method, args)

    def _toggle_shuffle(self):
        if self.player is not None:
            self._dbus(self.player).set_shuffle(not self.player.props.shuffle)

    # Player signals

    def _on_metadata(
        self, player: Playerctl.Player, metadata: GLib.Variant | dict | None
    ):
        # some players clear their metadata when they stop
        if player is not self.player or self._stopped:
            return

        if isinstance(metadata, GLib.Variant):
            metadata = metadata.unpack()

        meta = metadata if isinstance(metadata, dict) else {}

        artist = meta_text(meta.get("xesam:artist")) or "Unknown Artist"
        album = meta_text(meta.get("xesam:album")) or "Unknown Album"
        title = meta_text(meta.get("xesam:title")) or "Unknown Title"

        self.t_total = meta_seconds(meta.get("mpris:length"))
        self._t_last = -1

        if self.btn_title is not None:
            self.btn_title.show_fields(artist=artist, album=album, title=title)

        if self.h_adj is not None:
            self.h_adj.set_value(0)

        self._show_time()

    def _on_volume(self, player: Playerctl.Player, volume: float):
        if (
            player is self.player
            and self.btn_volume is not None
            and math.isfinite(volume)
        ):
            self.btn_volume.show_fields(percent=round(volume * 100))

    def _on_shuffle(self, player: Playerctl.Player, shuffle_status: bool):
        if player is self.player and self.btn_shuffle is not None:
            if shuffle_status:
                self.btn_shuffle.show_text(self.label_shuffle_on)
            else:
                self.btn_shuffle.show_text(self.label_shuffle_off)

    def _on_seek(self, player: Playerctl.Player, *_):
        if player is self.player:
            self._t_last = -1
            self._show_time()

    def _on_status(
        self, player: Playerctl.Player | None, status: Playerctl.PlaybackStatus
    ):
        if player is not None and player is not self.player:
            if self._takes_over(status):
                # follow the player that started playing
                self._select(player)
            return

        if self._stopped and status != Playerctl.PlaybackStatus.STOPPED:
            # show again what was reset
            self._select(player)
            return

        self._t_last = -1
        self._set_ticking(status == Playerctl.PlaybackStatus.PLAYING)

        if status == Playerctl.PlaybackStatus.PLAYING:
            self.set_visible(True)
            self._show_play_button(False)
            self._show_time()
        elif status == Playerctl.PlaybackStatus.PAUSED:
            self.set_visible(True)
            self._show_play_button(True)
            self._show_time()
        else:
            self._stopped = True
            other = self._best_player(exclude=player)

            if other is not None and self._takes_over(other.props.playback_status):
                self._select(other)
                return

            self.set_visible(self.always_show)
            self._show_play_button(True)
            self._reset()

    def _reset(self):
        self.t_total = 0

        for button in (self.btn_title, self.btn_time, self.btn_volume):
            if button is not None:
                button.reset()

    def _show_play_button(self, is_play: bool):
        if self.btn_play_pause is not None:
            self.btn_play_pause.show_text(
                self.label_play if is_play else self.label_pause
            )

    def _show_time(self):
        if self.btn_time is None or self.player is None:
            return

        try:
            position = self.player.props.position // 10**6
        except GLib.Error:
            return

        if position != self._t_last:
            self._t_last = position
            self.btn_time.show_fields(
                current=format_time(position), total=format_time(self.t_total)
            )

    def _scroll_ticker(self):
        if not self.ticker or self.h_adj is None:
            return

        value = self.h_adj.get_value()

        if value + self.h_adj.get_page_size() >= self.h_adj.get_upper():
            self.ticker_direction = -1
        elif value <= 1:
            self.ticker_direction = 1

        self.h_adj.set_value(value + self.ticker_direction * self.TICKER_STEP)

    def _set_ticking(self, state: bool):
        if state and self._tick_source is None:
            self._tick_source = GLib.timeout_add(self.tick_ms, self.guard(self._tick))
        elif not state and self._tick_source is not None:
            GLib.source_remove(self._tick_source)
            self._tick_source = None

    def _tick(self) -> bool:
        self._show_time()
        self._scroll_ticker()
        return GLib.SOURCE_CONTINUE
