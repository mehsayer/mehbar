import os

import anyio
import pytest

from mehbar._widgets import _backlight
from mehbar._widgets._backlight import BacklightACPI


@pytest.fixture
def panel(tmp_path, monkeypatch):
    """A fake backlight device with 15 levels."""
    sys_bl = tmp_path / "backlight"
    device = sys_bl / "panel0"
    device.mkdir(parents=True)
    (device / "max_brightness").write_text("15\n")
    (device / "brightness").write_text("3\n")
    (tmp_path / "drm").mkdir()

    monkeypatch.setattr(BacklightACPI, "PATH_BL", str(sys_bl))
    monkeypatch.setattr(BacklightACPI, "PATH_DRM", str(tmp_path / "drm"))

    return device


def _raw(device) -> int:
    return int((device / "brightness").read_text())


async def _change(delta):
    async with BacklightACPI() as driver:
        return await driver.change_level(delta)


@pytest.mark.parametrize(("delta", "raw"), [(1, 4), (-1, 2), (20, 6), (-50, 0)])
def test_steps_by_at_least_one_level(panel, delta, raw):
    # 1% of 15 levels would round to no change
    level = anyio.run(_change, delta)

    assert _raw(panel) == raw
    assert level == pytest.approx(raw / 0.15)


def test_level_is_clamped(panel):
    (panel / "brightness").write_text("15\n")
    anyio.run(_change, 5)
    assert _raw(panel) == 15


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anyway")
def test_without_write_access_logind_is_used(panel, monkeypatch):
    calls = []
    monkeypatch.setattr(
        _backlight.LogindSession,
        "set_brightness",
        lambda self, device, level: calls.append((device, level)),
    )
    (panel / "brightness").chmod(0o444)

    anyio.run(_change, 1)

    assert calls == [("panel0", 4)]
    assert _raw(panel) == 3


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anyway")
def test_failing_logind_keeps_the_level(panel, monkeypatch, caplog):
    from mehbar._widgets._dbus_facade import DBusUnavailable

    def _fail(self, device, level):
        raise DBusUnavailable("org.freedesktop.login1: not running")

    monkeypatch.setattr(_backlight.LogindSession, "set_brightness", _fail)
    (panel / "brightness").chmod(0o444)

    level = anyio.run(_change, 1)

    # the level of the device, unchanged
    assert level == pytest.approx(3 / 0.15)
    assert "cannot set the brightness" in caplog.text


def test_acpi_level_of_a_device(panel):
    async def _get_level(disp):
        async with BacklightACPI(disp) as driver:
            return await driver.get_level()

    assert anyio.run(_get_level, "panel0") == pytest.approx(3 / 0.15)

    for disp in ("other", 5):
        with pytest.raises(OSError, match="no compatible backlight device"):
            anyio.run(_get_level, disp)

    # not a number, e.g. a broken driver
    (panel / "max_brightness").write_text("strange")
    with pytest.raises(OSError, match="no compatible backlight device"):
        anyio.run(_get_level, None)


def test_device_that_is_not_open():
    with pytest.raises(OSError, match="not open"):
        anyio.run(BacklightACPI().get_level)


def _edid(name=None, serial=None):
    """The base block of an EDID with a monitor name and a serial number."""
    blocks = b""
    for tag, text in ((0xFC, name), (0xFF, serial)):
        if text is not None:
            blocks += b"\0\0\0" + bytes([tag]) + b"\0" + f"{text}\n".encode().ljust(13)
    return bytes(54) + blocks.ljust(72, b"\0") + bytes(2)


def _connector(root, name, status="connected", edid=b"", i2c_num=None):
    card = root / "drm" / name
    card.mkdir(parents=True)
    (card / "status").write_text(status + "\n")
    (card / "edid").write_bytes(edid)
    if i2c_num is not None:
        (card / "ddc/i2c-dev" / f"i2c-{i2c_num}").mkdir(parents=True)
    return card


@pytest.fixture
def drm(tmp_path, monkeypatch):
    """Connectors of a graphics card: an internal and two external displays,
    with their backlights and I2C buses. `status` files record writes."""
    monkeypatch.setattr(BacklightACPI, "PATH_BL", str(tmp_path / "backlight"))
    monkeypatch.setattr(
        _backlight.BacklightInterface, "PATH_DRM", str(tmp_path / "drm")
    )
    monkeypatch.setattr(
        _backlight.BacklightInterface, "PATH_DEV", str(tmp_path / "dev")
    )
    monkeypatch.setattr(_backlight.BacklightInterface, "API_PAUSE", 0)
    monkeypatch.setattr(
        _backlight.BacklightDDCCI, "PATH_I2C_ADAPTERS", str(tmp_path / "adapters")
    )
    # status files are read back after a write, which would replace the status
    real_open = anyio.open_file

    async def _open_file(path, mode="r"):
        if "w" in mode:
            raise PermissionError(13, "Permission denied")
        return await real_open(path, mode)

    monkeypatch.setattr(anyio, "open_file", _open_file)

    (tmp_path / "dev").mkdir()
    (tmp_path / "backlight").mkdir()
    for num in (3, 4, 5, 9):
        (tmp_path / "dev" / f"i2c-{num}").touch()
    for num, name in ((5, "NVIDIA i2c adapter"), (9, "SMBus PIIX4 adapter")):
        (tmp_path / "adapters" / f"i2c-{num}").mkdir(parents=True)
        (tmp_path / "adapters" / f"i2c-{num}" / "name").write_text(name)
    return tmp_path


def _drm_backlight(card, level, maximum=100):
    path = card / "ddc/i2c-3/backlight/dev"
    path.mkdir(parents=True)
    (path / "actual_brightness").write_text(f"{level}\n")
    (path / "brightness").write_text(f"{level}\n")
    (path / "max_brightness").write_text(f"{maximum}\n")


def test_acpi_display_of_a_connector(drm):
    _drm_backlight(
        _connector(drm, "card0-DP-1", edid=_edid("Left", "123"), i2c_num=3), 20
    )
    _drm_backlight(_connector(drm, "card0-DP-2", edid=_edid("Right"), i2c_num=4), 40)
    _drm_backlight(_connector(drm, "card0-DP-3", "disconnected", _edid("Off")), 60)
    _connector(drm, "card0-DP-4")

    async def _get_level(disp):
        async with BacklightACPI(disp) as driver:
            return await driver.get_level()

    # by monitor name, serial number, connector or I2C bus
    levels = [anyio.run(_get_level, d) for d in ("left", "123", "card0-dp-2", 4, "off")]
    assert levels == [20, 20, 40, 40, 60]


def test_forced_detection_that_fails(drm, monkeypatch):
    _connector(drm, "card0-DP-1")

    async def _open_file(_path, _mode="r"):
        raise OSError(5, "I/O error")

    monkeypatch.setattr(anyio, "open_file", _open_file)
    with pytest.raises(OSError, match="I/O error"):
        anyio.run(BacklightACPI.detect_connected_drm)


def test_display_names():
    driver = BacklightACPI()
    assert driver.get_dev_id(_edid("Name", "SN1")) == ("Name", "SN1")
    assert driver.get_dev_id(_edid("Name").hex()) == ("Name", None)
    assert driver.get_dev_id(b"short") == (None, None)


def test_matching_displays():
    device = _backlight.BacklightDevice(
        "Name", None, "/dev/i2c-1", 1, "card0", True, 1, 100
    )
    matching = [device, "NAME", "card0", 1]
    assert all(device.matches(other) for other in matching)
    assert not any(device.matches(other) for other in (None, "Other", 2))
    assert BacklightACPI.drm_to_i2c(None) == -1
    assert BacklightACPI.i2c_to_drm(-1) is None


# DDC/CI


class _Monitor:
    """The other end of an I2C bus: replies to EDID and brightness requests."""

    def __init__(self, name="Monitor", level=50, maximum=100, ddcci=True):
        self.edid = _edid(name)
        self.level = level
        self.maximum = maximum
        self.ddcci = ddcci
        # raised by, or replies to, the next requests
        self.failures = []
        self.requests = []
        self.reply = b""

    def write(self, addr, data):
        if addr == BacklightDDCCI.I2C_ADDR_EDID:
            self.reply = self.edid
            return len(data)

        if not self.ddcci:
            raise OSError(121, "Remote I/O error")

        assert data[0] == 0x51 and data[1] == 0x80 | (len(data) - 3)
        checksum = 0x6E
        for byte in data:
            checksum ^= byte
        assert checksum == 0

        self.requests.append(bytes(data[2:-1]))

        if data[2] == BacklightDDCCI.I2C_CHG:
            assert data[3] == BacklightDDCCI.I2C_IDX_BL
            self.level = int.from_bytes(data[4:6], "big")
            return len(data)

        value = self.maximum.to_bytes(2, "big") + self.level.to_bytes(2, "big")
        self.reply = self._packet(bytes([2, 0, data[3], 0]) + value)
        return len(data)

    @staticmethod
    def _packet(payload):
        packet = bytes([0x6E, 0x80 | len(payload)]) + payload
        checksum = 0x50
        for byte in packet:
            checksum ^= byte
        return packet + bytes([checksum])

    def read(self, size):
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return self.reply[:size]


BacklightDDCCI = _backlight.BacklightDDCCI


@pytest.fixture
def monitors(drm, monkeypatch):
    """Monitors by I2C bus number."""
    monitors = {}

    class _File:
        def __init__(self, driver):
            self.monitor = monitors[driver.i2c_num]
            self.addr = driver.i2c_addr

        async def write(self, data):
            return self.monitor.write(self.addr, data)

        async def read(self, size):
            return self.monitor.read(size)

        async def aclose(self):
            pass

    def _open_sync(self, path, addr):
        self.i2c_num, self.i2c_addr = int(path.name.partition("-")[2]), addr
        if self.i2c_num not in monitors:
            raise OSError(16, "Device or resource busy")
        self.fd = os.open("/dev/null", os.O_RDWR)
        self.rd_handle = self.wr_handle = _File(self)
        return self.fd

    monkeypatch.setattr(BacklightDDCCI, "_open_sync", _open_sync)
    return monitors


async def _ddcci(func, disp=None):
    async with BacklightDDCCI(disp) as driver:
        return await func(driver)


def test_ddcci_level(drm, monitors):
    monitors[3] = _Monitor(level=40, maximum=80)
    _connector(drm, "card0-DP-1", i2c_num=3)

    async def _run(driver):
        assert driver.device.card_name == "card0-DP-1" and driver.device.connected
        return (
            await driver.get_level(),
            await driver.change_level(25),
            driver.device.name,
        )

    assert anyio.run(_ddcci, _run) == (50, 75, "Monitor")
    assert monitors[3].level == 60


@pytest.mark.parametrize("maximum", [50, 80, 100, 255])
@pytest.mark.parametrize("delta", [1, -1])
def test_ddcci_steps_always_change_the_level(monitors, maximum, delta):
    monitors[5] = _Monitor(level=20, maximum=maximum)

    async def _run(driver):
        for _ in range(5):
            before = monitors[5].level
            level = await driver.change_level(delta)
            assert (monitors[5].level - before) * delta > 0
            assert level == pytest.approx(monitors[5].level * 100 / maximum)

    anyio.run(_ddcci, _run)


def test_ddcci_monitor_selection(drm, monitors):
    _connector(drm, "card0-DP-1", i2c_num=3)
    _connector(drm, "card0-DP-2", "disconnected", i2c_num=4)
    monitors[3] = _Monitor("First", ddcci=False)
    monitors[4] = _Monitor("Second")
    # of a card that does not link its buses to connectors
    monitors[5] = _Monitor("Third")
    # not a display: never probed
    monitors[9] = None

    async def _name(driver):
        return driver.device.name

    assert anyio.run(_ddcci, _name) == "Second"
    assert anyio.run(_ddcci, _name, "third") == "Third"
    assert anyio.run(_ddcci, _name, 5) == "Third"

    with pytest.raises(OSError, match="no compatible I2C device"):
        anyio.run(_ddcci, _name, "First")


@pytest.mark.parametrize(
    "failure",
    [
        OSError(121, "Remote I/O error"),
        # of a non-blocking read
        None,
        b"",
        # a wrong sender, a wrong checksum
        b"\x00" * 11,
        b"\x6e" + b"\x00" * 10,
        # incomplete
        _Monitor._packet(b"\x02\x00\x10"),
        _Monitor._packet(b"\x02\x00\x10\x00\x00\x64\x00\x32")[:-1],
        # another type, not supported, of another feature
        _Monitor._packet(b"\x03\x00\x10\x00\x00\x64\x00\x32"),
        _Monitor._packet(b"\x02\x01\x10\x00\x00\x64\x00\x32"),
        _Monitor._packet(b"\x02\x00\x12\x00\x00\x64\x00\x32"),
    ],
)
def test_ddcci_requests_are_repeated(monitors, failure):
    monitors[5] = _Monitor(level=50)

    async def _run(driver):
        monitors[5].failures = [failure] * (driver.ATTEMPTS - 1)
        assert await driver.get_level() == 50

        monitors[5].failures = [failure] * driver.ATTEMPTS
        with pytest.raises((OSError, ValueError)):
            await driver.get_level()

        # still open
        await driver.reopen()
        assert await driver.get_level() == 50

    anyio.run(_ddcci, _run)


def test_ddcci_write_that_is_not_complete(monitors, monkeypatch):
    monitors[5] = _Monitor()

    async def _run(driver):
        # the bus is busy
        monkeypatch.setattr(_Monitor, "write", lambda *_: None)
        with pytest.raises(OSError, match="not all data is written"):
            await driver.write(driver.I2C_IDX_BL, 5)

    anyio.run(_ddcci, _run)


def test_opening_i2c_devices(tmp_path, monkeypatch, caplog):
    """An address that a kernel driver uses is never taken over."""
    caplog.set_level("INFO")
    errors, calls = [OSError(16, "Device or resource busy"), None], []

    def _ioctl(fd, request, addr):
        calls.append((request, addr))
        if (error := errors.pop(0)) is not None:
            raise error

    monkeypatch.setattr(_backlight.fcntl, "ioctl", _ioctl)
    (tmp_path / "i2c-1").write_bytes(b"data")
    driver = BacklightDDCCI()

    with pytest.raises(OSError):
        driver._open_sync(tmp_path / "i2c-1", driver.I2C_ADDR_TX)
    assert driver.fd == -1
    assert "use the 'acpi' driver" in caplog.text

    async def _run():
        driver._open_sync(tmp_path / "i2c-1", driver.I2C_ADDR_TX)
        assert await driver.fd_read_async(2) == b"da"
        assert await driver.fd_write_async(b"xy") == 2
        await driver.close()
        await driver.close()

    anyio.run(_run)
    assert calls == [(driver.I2C_SLAVE, driver.I2C_ADDR_TX)] * 2
    assert driver.fd == -1


def test_logind_call(monkeypatch):
    calls = []
    monkeypatch.setattr(
        _backlight.LogindSession, "call", lambda self, *args: calls.append(args)
    )
    _backlight.LogindSession().set_brightness("panel0", 4)
    ((obj, _, method, args),) = calls
    assert (obj, method) == ("/org/freedesktop/login1/session/auto", "SetBrightness")
    assert args.unpack() == ("backlight", "panel0", 4)


# The widget


class _Driver:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.calls.append("close")

    async def _reply(self, call):
        self.calls.append(call)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def get_level(self):
        return await self._reply("get")

    async def change_level(self, delta):
        return await self._reply(delta)

    async def reopen(self):
        self.calls.append("reopen")


@pytest.fixture
def run_backlight(new_widget):
    """Runs the widget with `requests`, returns the brightness shown after
    each, `None` while it is hidden."""

    def _run(driver, requests, options="interval = 3"):
        widget = new_widget("backlight", f'driver = "acpi"\nstep = 5\n{options}')
        widget.driver = driver
        widget.RETRY_DELAY = 0
        shown = []

        async def _main():
            widget.res_mgr.loop.attach()
            async with anyio.create_task_group() as grp:
                grp.start_soon(widget.run)
                await anyio.wait_all_tasks_blocked()

                for request in (None, *requests):
                    if request is not None:
                        widget.requests.put(request)
                        await anyio.wait_all_tasks_blocked()
                    percent = widget._fields.get("percent")
                    shown.append(percent if widget._available else None)
                grp.cancel_scope.cancel()

        anyio.run(_main)
        return shown

    return _run


@pytest.mark.display
def test_backlight_widget(run_backlight):
    driver = _Driver(50.4, 55, 120)
    assert run_backlight(driver, [5, 0]) == [50, 55, 100]
    assert driver.calls == ["get", 5, "get", "close"]


@pytest.mark.display
def test_display_that_does_not_respond_for_a_while(run_backlight, caplog):
    error = OSError(121, "Remote I/O error")
    driver = _Driver(50, error, ValueError("no response"), 60, 60)

    assert run_backlight(driver, [0, 0, 0, 0]) == [50, None, None, 60, 60]
    assert driver.calls == [
        "get",
        "get",
        "reopen",
        "get",
        "reopen",
        "get",
        "get",
        "close",
    ]
    assert caplog.text.count("no response from the display") == 1


@pytest.mark.display
def test_display_is_tried_again_without_an_interval(run_backlight):
    driver = _Driver(50, OSError("off"), OSError("off"), 60)
    # by itself
    assert run_backlight(driver, [5], "")[0] == 50
    assert driver.calls == ["get", 5, "reopen", "get", "reopen", "get", "close"]


@pytest.mark.display
def test_display_that_never_responds(run_backlight):
    with pytest.raises(BaseExceptionGroup) as info:
        run_backlight(_Driver(OSError("no such device")), [])
    assert info.group_contains(OSError, match="no such device")


@pytest.mark.display
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("", "no driver specified"),
        ('driver = "magic"', "magic: unknown driver, not one of: 'acpi', 'ddcci'"),
        ('driver = "acpi"\nstep = "x"', "'step' must be a number"),
    ],
)
def test_invalid_backlights(new_widget, options, message):
    from mehbar.exceptions import BarConfigError

    with pytest.raises(BarConfigError, match=message):
        new_widget("backlight", options)


@pytest.mark.parametrize(
    ("writes", "status", "connected"),
    [
        (None, "connected", True),
        (None, "disconnected", False),
        # only root may ask for a detection
        (PermissionError(13, "Permission denied"), "connected", True),
    ],
)
def test_status_detection(tmp_path, monkeypatch, writes, status, connected):
    """The status is read after it was asked for."""
    interface = _backlight.BacklightInterface
    monkeypatch.setattr(interface, "PATH_DRM", str(tmp_path))
    monkeypatch.setattr(interface, "API_PAUSE", 0)
    card = tmp_path / "card0-DP-1"
    card.mkdir()
    (card / "status").write_text("unknown")
    real_open = anyio.open_file

    async def _open_file(path, mode="r"):
        if "w" not in mode:
            assert (card / "status").read_text() == ("unknown" if writes else "detect")
            (card / "status").write_text(status)
        elif writes is not None:
            raise writes
        return await real_open(path, mode)

    monkeypatch.setattr(anyio, "open_file", _open_file)
    assert anyio.run(interface.detect_connected_drm) == [("card0-DP-1", -1, connected)]


def test_i2c_bus_without_a_number(drm):
    card = _connector(drm, "card0-DP-1")
    (card / "ddc/i2c-dev/i2c-x").mkdir(parents=True)
    (drm / "dev/i2c-x").touch()
    assert BacklightACPI.drm_to_i2c("card0-DP-1") == -1


def test_ddcci_response_that_is_cut_off(monitors):
    monitors[5] = _Monitor()
    # its checksum happens to be right
    cut = bytes([0x6E, 0x88, 0x02, 0x50 ^ 0x6E ^ 0x88 ^ 0x02])

    async def _run(driver):
        monitors[5].failures = [cut] * driver.ATTEMPTS
        with pytest.raises(ValueError, match="unexpected response length"):
            await driver.get_level()

    anyio.run(_ddcci, _run)
