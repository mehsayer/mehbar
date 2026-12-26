import asyncio
import json
import socket
import struct

import pytest

pytest.importorskip("i3ipc")

from i3ipc._private import MessageType  # noqa: E402

from mehbar._widgets._i3 import I3Connection, _EventSocket, not_running  # noqa: E402

MAGIC = b"i3-ipc"


def _header(length: int, msg_type: int) -> bytes:
    return MAGIC + struct.pack("=II", length, msg_type)


async def _client_and_server():
    client, server = socket.socketpair()
    client.setblocking(False)
    server.setblocking(False)

    conn = I3Connection()
    conn._loop = asyncio.get_running_loop()
    conn._cmd_socket = client
    conn._cmd_lock = asyncio.Lock()
    conn._broken = None

    return conn, server


async def _read_request(loop, server) -> int:
    header = await loop.sock_recv(server, len(MAGIC) + 8)
    length, msg_type = struct.unpack("=II", header[len(MAGIC) :])
    if length:
        await loop.sock_recv(server, length)
    return msg_type


def test_fragmented_reply_is_read_completely():
    async def _test():
        conn, server = await _client_and_server()
        loop = asyncio.get_running_loop()
        body = json.dumps({"nodes": ["x" * 1000] * 100}).encode()

        async def _serve():
            msg_type = await _read_request(loop, server)
            reply = _header(len(body), msg_type) + body
            # the reply arrives in pieces, as large ones do
            for start in range(0, len(reply), 4096):
                await loop.sock_sendall(server, reply[start : start + 4096])
                await asyncio.sleep(0.01)

        serving = asyncio.ensure_future(_serve())
        reply = await conn._message(MessageType.GET_TREE)
        await serving

        assert reply == body

    asyncio.run(_test())


def test_concurrent_requests_do_not_interleave():
    async def _test():
        conn, server = await _client_and_server()
        loop = asyncio.get_running_loop()

        async def _serve():
            for _ in range(2):
                msg_type = await _read_request(loop, server)
                body = str(msg_type).encode()
                await loop.sock_sendall(server, _header(len(body), msg_type) + body)

        serving = asyncio.ensure_future(_serve())
        replies = await asyncio.gather(
            conn._message(MessageType.GET_TREE),
            conn._message(MessageType.GET_WORKSPACES),
        )
        await serving

        assert replies == [
            str(MessageType.GET_TREE.value).encode(),
            str(MessageType.GET_WORKSPACES.value).encode(),
        ]

    asyncio.run(_test())


def test_timeout_breaks_the_connection(monkeypatch):
    monkeypatch.setattr(I3Connection, "REQUEST_TIMEOUT", 0.1)

    async def _test():
        conn, _server = await _client_and_server()

        # no reply
        with pytest.raises(ConnectionError):
            await conn._message(MessageType.GET_TREE)

        # a late reply would be taken for the reply to the next request
        with pytest.raises(ConnectionError, match="broken"):
            await conn._message(MessageType.GET_TREE)

    asyncio.run(_test())


# "München" in Latin-1, as X11 windows may have it
INVALID = b'{"change": "title", "container": {"name": "M\xfcnchen"}}'


def test_reply_with_invalid_utf8_is_read():
    async def _test():
        conn, server = await _client_and_server()
        loop = asyncio.get_running_loop()

        async def _serve():
            msg_type = await _read_request(loop, server)
            await loop.sock_sendall(server, _header(len(INVALID), msg_type) + INVALID)

        serving = asyncio.ensure_future(_serve())
        reply = json.loads(await conn._message(MessageType.GET_TREE))
        await serving

        assert reply["container"]["name"] == "M\ufffdnchen"

    asyncio.run(_test())


def _event_connection(client) -> I3Connection:
    conn = I3Connection()
    conn._loop = asyncio.get_running_loop()
    conn._sub_socket = _EventSocket(client)
    conn._sub_fd = client.fileno()
    return conn


def test_event_with_invalid_utf8_is_read():
    client, server = socket.socketpair()

    async def _test():
        conn = _event_connection(client)
        names = []

        async def _handler(_conn, event):
            names.append(event.change)

        conn._pubsub.subscribe("mode", _handler)

        # the length in the header is of the original text
        event = b'{"change": "M\xfcnchen"}'
        server.sendall(_header(len(event), 0x80000002) + event)
        conn._message_reader()
        await asyncio.sleep(0.01)
        return names

    with client, server:
        assert asyncio.run(_test()) == ["M\ufffdnchen"]


def _mode_event(name: str) -> bytes:
    event = json.dumps({"change": name}).encode()
    return _header(len(event), 0x80000002) + event


def test_incomplete_event_does_not_block():
    client, server = socket.socketpair()

    async def _test():
        conn = _event_connection(client)
        names = []

        async def _handler(_conn, event):
            names.append(event.change)

        conn._pubsub.subscribe("mode", _handler)
        first, second = _mode_event("x" * 100_000), _mode_event("second")
        data = first + second

        # cut in the header, in the body, and in the header of the next one
        starts = [0, 5, 20, 70_000, len(first) + 3, len(data)]

        for start, end in zip(starts, starts[1:], strict=False):
            await asyncio.get_running_loop().sock_sendall(server, data[start:end])
            # it would wait for the rest forever
            conn._message_reader()
            conn._message_reader()

        await asyncio.sleep(0.01)
        return names

    # a blocked reader fails the test instead of blocking it
    client.settimeout(1)
    server.setblocking(False)

    with client, server:
        assert asyncio.run(_test()) == ["x" * 100_000, "second"]


@pytest.mark.parametrize(
    ("data", "error"), [(b"", EOFError), (b"HTTP/1.1 400 Bad", ConnectionError)]
)
def test_broken_event_socket_ends_the_connection(data, error):
    client, server = socket.socketpair()

    async def _test():
        conn = _event_connection(client)
        main = asyncio.ensure_future(conn.main())
        await asyncio.sleep(0)

        server.sendall(data)
        server.close()
        conn._message_reader()

        with pytest.raises(error):
            await main

    with client:
        asyncio.run(_test())


def test_closing_during_a_request_frees_the_descriptor():
    """The event loop must not take the next socket for the closed one."""

    async def _test():
        conn, server = await _client_and_server()
        loop = asyncio.get_running_loop()
        fileno = conn._cmd_socket.fileno()

        request = asyncio.ensure_future(conn._message(MessageType.GET_TREE))
        await _read_request(loop, server)
        conn.close()

        # e.g. the next connection
        client, server2 = socket.socketpair()
        assert fileno in (client.fileno(), server2.fileno())

        if client.fileno() != fileno:
            client, server2 = server2, client

        client.setblocking(False)

        async with asyncio.timeout(1):
            # does not wait for a reply any more
            with pytest.raises(ConnectionError):
                await request

            received = asyncio.ensure_future(loop.sock_recv(client, 10))
            await asyncio.sleep(0.01)
            server2.send(b"event")
            assert await received == b"event"

        # nothing is left to do
        conn.close()

        for sock in (client, server, server2):
            sock.close()

    asyncio.run(_test())


# Connecting


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (FileNotFoundError(), True),
        (ConnectionRefusedError(), True),
        # of i3ipc
        (Exception("Failed to retrieve the i3 or sway IPC socket path"), True),
        (Exception("something else"), False),
        (PermissionError(), False),
    ],
)
def test_not_running(error, expected):
    assert not_running(error) is expected


def test_connection_to_a_server(tmp_path, monkeypatch):
    """Requests, events, and the end of the connection."""
    path = str(tmp_path / "ipc")
    monkeypatch.setenv("I3SOCK", path)
    monkeypatch.setenv("SWAYSOCK", path)
    writers = []

    async def _serve(reader, writer):
        writers.append(writer)
        while header := await reader.read(len(MAGIC) + 8):
            length, msg_type = struct.unpack("=II", header[len(MAGIC) :])
            payload = await reader.readexactly(length)

            if msg_type == MessageType.SUBSCRIBE.value:
                writer.subscribed = json.loads(payload)
                body = b'{"success": true}'
            else:
                body = b'["one", "two"]'
            writer.write(_header(len(body), msg_type) + body)

    async def _test():
        server = await asyncio.start_unix_server(_serve, path)
        conn = await I3Connection().connect()
        modes = []

        async def _handler(_conn, event):
            modes.append(event.change)

        conn.on("mode", _handler)
        main = asyncio.ensure_future(conn.main())
        assert await conn.get_marks() == ["one", "two"]

        async with asyncio.timeout(5):
            while not (subs := [w for w in writers if hasattr(w, "subscribed")]):
                await asyncio.sleep(0.005)
            assert subs[0].subscribed == ["mode"]
            subs[0].write(_mode_event("resize"))
            while not modes:
                await asyncio.sleep(0.005)
            assert modes == ["resize"]

            # i3 exits
            for writer in writers:
                writer.close()
            with pytest.raises(EOFError):
                await main

        conn.close()
        server.close()

    asyncio.run(_test())


def test_subscribing_as_a_request_is_an_error():
    with pytest.raises(ValueError, match="cannot subscribe"):
        asyncio.run(I3Connection()._message(MessageType.SUBSCRIBE))


@pytest.mark.parametrize(
    "reply",
    [
        # of another request, not of i3, and cut off
        _header(2, MessageType.GET_MARKS.value) + b"[]",
        b"HTTP/1.1 400 Bad request",
        _header(10, MessageType.GET_TREE.value) + b"[]",
    ],
)
def test_wrong_reply_breaks_the_connection(reply):
    async def _test():
        conn, server = await _client_and_server()
        loop = asyncio.get_running_loop()
        request = asyncio.ensure_future(conn._message(MessageType.GET_TREE))
        await _read_request(loop, server)
        await loop.sock_sendall(server, reply)
        server.close()

        with pytest.raises((ConnectionError, EOFError)):
            await request
        with pytest.raises(ConnectionError, match="broken"):
            await conn._message(MessageType.GET_TREE)
        conn.close()

    asyncio.run(_test())


def test_closing_a_connection_that_was_never_made():
    I3Connection().close()
