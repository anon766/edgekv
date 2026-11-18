"""Wire protocol and blocking client of the EdgeKV blob service (edgekv.kvserver).

Standard library only, so the engine-core process (vLLM env), the server process and the pure
test env all speak it. One TCP connection per client; requests are answered in order.

Frame (little-endian):
    request   b"EK" | op:u8 | n:u32 | n x ( klen:u16 | key | [dlen:u32 | data] )   (data for PUT only)
    response  b"ek" | status:u8 | n:u32 | n x payload
        PUT   -> ok:u8 per key
        GET   -> dlen:u32 (0 = miss) | data           per key
        HAS   -> present:u8 per key
        STAT  -> one entry, dlen:u32 | json
`status` 1 means the server refused the frame (bad magic/op); the per-key payloads then are absent.
"""
from __future__ import annotations

import json
import os
import socket
import struct
from collections.abc import Sequence

MAGIC_REQ, MAGIC_RESP = b"EK", b"ek"
PUT, GET, HAS, STAT = 1, 2, 3, 4
_HDR = struct.Struct("<2sBI")        # magic, op/status, n
_KLEN = struct.Struct("<H")
_DLEN = struct.Struct("<I")
MAX_KEY = 65535
try:
    IOV_MAX = int(os.sysconf("SC_IOV_MAX"))
except (AttributeError, ValueError, OSError):
    IOV_MAX = 1024


def send_parts(sock: socket.socket, parts: Sequence[bytes | memoryview]) -> None:
    """sendall for a list of buffers, without joining them (zero-copy for the staging views).

    socket.sendmsg makes ONE sendmsg(2) call: it takes at most IOV_MAX buffers and returns after
    the kernel has accepted whatever fits in the socket buffer, which for a 1.5 GB PUT frame or a
    2 GB GET reply is a few MB -- the rest of the frame was never sent and the peer sat mid-frame
    until its timeout (GPU cells 15764231/15764356: every job but one "timed out"; the in-process
    tests, whose frames fit one send, never saw it). So: loop, dropping the buffers that are fully
    out and slicing the one that is partly out, IOV_MAX buffers per call.
    """
    views = [memoryview(p).cast("B") for p in parts if len(p)]
    i = 0
    while i < len(views):
        try:
            sent = sock.sendmsg(views[i:i + IOV_MAX])
        except AttributeError:                       # no sendmsg on this platform
            for v in views[i:]:
                sock.sendall(v)
            return
        while sent > 0:
            n = len(views[i])
            if sent >= n:
                sent -= n
                i += 1
            else:
                views[i] = views[i][sent:]
                sent = 0


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("peer closed")
        got += r
    return bytes(buf)


def recv_into_exact(sock: socket.socket, view: memoryview) -> None:
    n = len(view)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("peer closed")
        got += r


class ProtocolError(ConnectionError):
    """The server answered, and the answer says the request was refused or malformed — not a dead connection."""


class KVClient:
    """Blocking client over one connection. Not thread-safe: one per worker thread."""

    def __init__(self, host: str, port: int, *, connect_timeout_s: float = 5.0, io_timeout_s: float = 60.0):
        self.host, self.port = host, port
        self.connect_timeout_s, self.io_timeout_s = connect_timeout_s, io_timeout_s
        self.sock: socket.socket | None = None

    # --- connection ---------------------------------------------------------------------------
    def connect(self) -> None:
        if self.sock is not None:
            return
        s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.io_timeout_s)
        self.sock = s

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    def _send(self, op: int, keys: Sequence[bytes], datas: Sequence[memoryview | bytes] | None = None) -> None:
        self.connect()
        assert self.sock is not None
        parts: list[bytes | memoryview] = [_HDR.pack(MAGIC_REQ, op, len(keys))]
        for i, k in enumerate(keys):
            if len(k) > MAX_KEY:
                raise ValueError("key too long")
            parts.append(_KLEN.pack(len(k)))
            parts.append(k)
            if datas is not None:
                d = datas[i]
                parts.append(_DLEN.pack(len(d)))
                parts.append(d)
        send_parts(self.sock, parts)                 # the whole frame, however many sends it takes

    def _recv_header(self, expect_n: int | None = None) -> int:
        assert self.sock is not None
        magic, status, n = _HDR.unpack(recv_exact(self.sock, _HDR.size))
        if magic != MAGIC_RESP:
            raise ProtocolError("bad response magic")
        if status != 0:
            raise ProtocolError(f"server refused the request (status {status})")
        if expect_n is not None and n != expect_n:
            raise ProtocolError(f"server answered {n} entries for {expect_n}")
        return n

    def _call(self, fn, *args):
        """Run a round trip; drop the connection on any failure so the next call reconnects.

        A connection that sat idle in a worker thread may have been closed by the peer meanwhile (server idle
        timeout, server restart, middlebox); that shows up only when the next request is written to it
        (EPIPE / ECONNRESET / EOF before the response). Every operation on this protocol is idempotent (PUT
        replaces, GET/HAS/STAT read), so such a failure on a *reused* connection is retried once on a fresh one.
        Not retried: a timeout (it would double the wait), a server *answer* that refuses the request
        (ProtocolError — the connection is alive, the request is wrong), and any failure on a brand-new connection.
        ekv9i 15807964/15807966 (2026-11-18) lost 12–26 store jobs this way with the server's 120 s idle timeout.
        """
        reused = self.sock is not None
        try:
            return fn(*args)
        except (TimeoutError, ProtocolError, struct.error):
            self.close()
            raise
        except OSError:                                  # EPIPE / ECONNRESET / EOF before a response
            self.close()
            if not reused:
                raise
        try:
            return fn(*args)
        except (OSError, struct.error):
            self.close()
            raise

    # --- operations -----------------------------------------------------------------------------
    def put(self, keys: Sequence[bytes], datas: Sequence[memoryview | bytes]) -> list[bool]:
        def go():
            self._send(PUT, keys, datas)
            n = self._recv_header(len(keys))
            return [b == 1 for b in recv_exact(self.sock, n)]
        return self._call(go)

    def get_into(self, keys: Sequence[bytes], views: Sequence[memoryview]) -> list[bool]:
        """Fetch each key into its view; False where the key is missing or its size differs
        (the bytes are consumed and discarded so the stream stays aligned)."""
        def go():
            self._send(GET, keys)
            n = self._recv_header(len(keys))
            out = []
            for i in range(n):
                (dlen,) = _DLEN.unpack(recv_exact(self.sock, _DLEN.size))
                if dlen == 0:
                    out.append(False)
                elif dlen == len(views[i]):
                    recv_into_exact(self.sock, views[i])
                    out.append(True)
                else:
                    recv_exact(self.sock, dlen)
                    out.append(False)
            return out
        return self._call(go)

    def get(self, keys: Sequence[bytes]) -> list[bytes | None]:
        def go():
            self._send(GET, keys)
            n = self._recv_header(len(keys))
            out: list[bytes | None] = []
            for _ in range(n):
                (dlen,) = _DLEN.unpack(recv_exact(self.sock, _DLEN.size))
                out.append(recv_exact(self.sock, dlen) if dlen else None)
            return out
        return self._call(go)

    def has(self, keys: Sequence[bytes]) -> list[bool]:
        def go():
            self._send(HAS, keys)
            n = self._recv_header(len(keys))
            return [b == 1 for b in recv_exact(self.sock, n)]
        return self._call(go)

    def stat(self) -> dict:
        def go():
            self._send(STAT, [b""])
            self._recv_header(1)
            (dlen,) = _DLEN.unpack(recv_exact(self.sock, _DLEN.size))
            return json.loads(recv_exact(self.sock, dlen))
        return self._call(go)
