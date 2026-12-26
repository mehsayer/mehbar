import logging
import os
import signal
import subprocess
from collections.abc import AsyncIterator

import anyio
from anyio.abc import ByteReceiveStream, Process

from mehbar.exceptions import BarConfigError
from mehbar.resource_manager import ResourceManager
from mehbar.tools import bool_option, number_option
from mehbar.widget import JSONInputMixin, WidgetBase


async def iter_lines(stream: ByteReceiveStream, max_len: int) -> AsyncIterator[str]:
    """Yields lines of text, lines longer than `max_len` bytes are dropped."""
    buff = b""
    # the rest of a line that is too long
    discarding = False

    async for chunk in stream:
        buff += chunk
        *lines, buff = buff.split(b"\n")

        for line in lines:
            if discarding:
                discarding = False
            else:
                yield line.decode(errors="replace")

        if len(buff) > max_len:
            buff = b""
            discarding = True

    if buff and not discarding:
        yield buff.decode(errors="replace")


async def open_command(cmdline: str | list[str]) -> Process:
    """Starts the command in its own process group, see `stop_command()`. A
    string is run by the shell."""
    return await anyio.open_process(
        cmdline,
        stdin=subprocess.DEVNULL,
        stderr=None,
        start_new_session=True,
    )


def _signal_group(proc: Process, signum: int) -> bool:
    """Returns whether there is any process left in the group."""
    try:
        os.killpg(proc.pid, signum)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


async def stop_command(proc: Process, timeout: float = 1):
    """Terminates the command and processes it started, e.g. the rest of a
    shell pipeline, AnyIO would kill only the command. Those may be left after
    the command has exited, too. Waits for the command to exit: killing an
    exited, but not yet waited for, process races with the asyncio child
    watcher."""
    _signal_group(proc, signal.SIGTERM)

    with anyio.CancelScope(shield=True):
        with anyio.move_on_after(timeout):
            await proc.wait()

            # signal 0 only checks
            while _signal_group(proc, 0):
                await anyio.sleep(0.02)

        if proc.returncode is None or _signal_group(proc, 0):
            _signal_group(proc, signal.SIGKILL)
            await proc.wait()


class ExecWidgetBase(JSONInputMixin, WidgetBase):
    """Runs a command, shows lines of its output. See `JSONInputMixin` for
    the format of the lines."""

    # bytes
    MAX_LINE_LEN = 64 * 1024

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        cmdline = self.cfg.get("cmdline")

        if not cmdline or not isinstance(cmdline, (str, list)):
            raise BarConfigError("'cmdline' must be specified")

        # a string is run by the shell
        self.cmdline = (
            cmdline if isinstance(cmdline, str) else [str(a) for a in cmdline]
        )


class WidgetExecTail(ExecWidgetBase):
    """Shows the most recent line of output of a long running command, at most
    `max_lps` lines per second. Once the command has exited, its last line
    stays, or the widget is hidden if `hide_on_exit` is set."""

    TYPE = "exec_tail"
    MAX_LPS = 10

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        self.max_lps = number_option(
            self.cfg, "max_lps", self.MAX_LPS, 1, self.MAX_LPS, clamp=True
        )
        self.hide_on_exit = bool_option(self.cfg, "hide_on_exit", False)

    async def _show_latest(self):
        while True:
            await self._line_ready.wait()
            self._line_ready = anyio.Event()

            line, self._latest_line = self._latest_line, None
            if line is not None:
                self.set_content_from_line_i(line)

            await anyio.sleep(1 / self.max_lps)

    async def run(self):
        self._latest_line: str | None = None
        self._line_ready = anyio.Event()

        async with await open_command(self.cmdline) as proc:
            ended = False

            try:
                async with anyio.create_task_group() as grp:
                    grp.start_soon(self._show_latest)

                    if proc.stdout is not None:
                        async for line in iter_lines(proc.stdout, self.MAX_LINE_LEN):
                            if line.strip():
                                self._latest_line = line
                                self._line_ready.set()

                    grp.cancel_scope.cancel()

                # its output ended, e.g. it is cleaning up
                await proc.wait()
                ended = True
            finally:
                # stopping the widget stops the command
                if not ended:
                    await stop_command(proc)

        if self._latest_line is not None:
            self.set_content_from_line_i(self._latest_line)

        logging.log(
            logging.WARNING if proc.returncode else logging.INFO,
            "widget '%s': command exited with status %d",
            self.widget_name,
            proc.returncode,
        )

        if self.hide_on_exit:
            self.set_available_i(False)


class WidgetExecRepeat(ExecWidgetBase):
    """Runs the command every interval, shows the first line of its output.
    The widget is hidden while the command cannot be started."""

    TYPE = "exec_repeat"
    POLLING = True
    # seconds
    DEFAULT_TIMEOUT = 30
    MIN_TIMEOUT = 0.1
    # for the rest of the output of a command that has exited
    DRAIN_TIMEOUT = 0.5

    def __init__(self, name: str, res_mgr: ResourceManager):
        super().__init__(name, res_mgr)

        self.timeout = number_option(
            self.cfg, "timeout", self.DEFAULT_TIMEOUT, self.MIN_TIMEOUT
        )

    async def _run_command(self) -> str | None:
        """Returns the first non-empty line of output. The rest is read, but
        not kept, so that the command does not block on a full pipe.

        Processes that the command leaves in the background are stopped if
        they keep its output open, as a daemon does not."""
        first_line = None
        output_ended = anyio.Event()

        async def _read_output(stream: ByteReceiveStream):
            nonlocal first_line

            async for line in iter_lines(stream, self.MAX_LINE_LEN):
                if first_line is None and line.strip():
                    first_line = line

            output_ended.set()

        async with await open_command(self.cmdline) as proc:
            try:
                async with anyio.create_task_group() as grp:
                    grp.start_soon(_read_output, proc.stdout)

                    await proc.wait()

                    with anyio.move_on_after(self.DRAIN_TIMEOUT):
                        await output_ended.wait()

                    grp.cancel_scope.cancel()
            finally:
                if proc.returncode is None or not output_ended.is_set():
                    await stop_command(proc)

        if proc.returncode:
            logging.debug(
                "widget '%s': command exited with status %d",
                self.widget_name,
                proc.returncode,
            )

        return first_line

    async def run(self):
        seen = False

        while await self.sleep_interval():
            try:
                with anyio.move_on_after(self.timeout) as scope:
                    line = await self._run_command()
            except OSError as ex:
                # a wrong command disables the widget
                if not seen:
                    raise
                # e.g. it is being replaced
                if self.set_available_i(False):
                    logging.warning("widget '%s': %s", self.widget_name, ex)
                continue

            seen = True
            self.set_available_i(True)

            if scope.cancelled_caught:
                logging.warning(
                    "widget '%s': command timed out after %s seconds",
                    self.widget_name,
                    self.timeout,
                )
                continue

            if line is not None:
                self.set_content_from_line_i(line)
