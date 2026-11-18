"""edgekv.kvserver / edgekv.kvproto: the blob service and its client, in-process (no vLLM)."""
import os
import socket
import threading
import time

import pytest

from edgekv import kvproto
from edgekv.kvserver import KVServer, KVStore


@pytest.fixture
def server(tmp_path):
    try:
        srv = KVServer("127.0.0.1", 0, capacity_bytes=10 * 4096, stats_path=str(tmp_path / "stats.json"), stats_every_s=1000)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost server")
    srv.serve_in_thread()
    yield srv
    srv.stop()


def test_put_get_has_round_trip_and_zero_copy_get_into(server):
    with kvproto.KVClient("127.0.0.1", server.port) as c:
        k = [b"k%d" % i for i in range(3)]
        d = [os.urandom(4096) for _ in k]
        assert c.put(k, d) == [True, True, True]
        assert c.has(k + [b"nope"]) == [True, True, True, False]
        assert c.get([k[1], b"nope"]) == [d[1], None]
        buf = bytearray(2 * 4096)
        views = [memoryview(buf)[0:4096], memoryview(buf)[4096:8192]]
        assert c.get_into([k[2], b"nope"], views) == [True, False]
        assert bytes(views[0]) == d[2] and bytes(views[1]) == bytes(4096)
        st = c.stat()
        assert st["n_keys"] == 3 and st["bytes_used"] == 3 * 4096 and st["hits"] == 2 and st["misses"] == 2
        assert st["clients"] == 1


class _ChokedSock:
    """A socket whose sendmsg accepts at most `cap` bytes per call, like a full kernel buffer."""

    def __init__(self, cap):
        self.cap, self.out, self.calls = cap, bytearray(), []

    def sendmsg(self, bufs):
        self.calls.append(len(bufs))
        assert len(bufs) <= kvproto.IOV_MAX
        left = self.cap
        for b in bufs:
            take = min(len(b), left)
            self.out += bytes(b[:take])
            left -= take
            if left == 0:
                break
        return self.cap - left


def test_send_parts_finishes_a_frame_the_kernel_takes_piecemeal():
    """GPU cells 15764231/15764356: one sendmsg per frame left all but a few MB of each 1.5 GB PUT unsent."""
    parts = [b"EK\x01", bytes(range(256)) * 40, memoryview(bytearray(b"x" * 3000)), b"", b"tail"]
    for cap in (1, 7, 1000, 10**6):
        s = _ChokedSock(cap)
        kvproto.send_parts(s, parts)
        assert bytes(s.out) == b"".join(bytes(p) for p in parts), cap
    # more buffers than one sendmsg(2) accepts
    many = [b"%04d" % i for i in range(3 * kvproto.IOV_MAX + 5)]
    s = _ChokedSock(10**9)
    kvproto.send_parts(s, many)
    assert bytes(s.out) == b"".join(many) and len(s.calls) == 4


def test_frames_larger_than_the_socket_buffer_cross_whole(tmp_path):
    """A real loopback socket takes a few MB per send; a 24-chunk PUT (84 MB) and its GET reply must still arrive."""
    chunk = 3_500_000
    try:
        srv = KVServer("127.0.0.1", 0, capacity_bytes=40 * chunk, stats_path=None)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost server")
    srv.serve_in_thread()
    try:
        with kvproto.KVClient("127.0.0.1", srv.port, io_timeout_s=30) as c:
            keys = [b"big%02d" % i for i in range(24)]
            src = bytearray(os.urandom(chunk)) * 24
            views_in = [memoryview(src)[i * chunk:(i + 1) * chunk] for i in range(24)]
            assert c.put(keys, views_in) == [True] * 24
            dst = bytearray(len(src))
            views_out = [memoryview(dst)[i * chunk:(i + 1) * chunk] for i in range(24)]
            assert c.get_into(keys, views_out) == [True] * 24
            assert dst == src
            st = srv.store.snapshot()
            assert st["bytes_in"] == len(src) and st["bytes_out"] == len(src) and st["bad_frames"] == 0
    finally:
        srv.stop()


def test_capacity_evicts_least_recently_used(server):
    with kvproto.KVClient("127.0.0.1", server.port) as c:
        keys = [b"c%02d" % i for i in range(10)]
        assert all(c.put(keys, [b"x" * 4096] * 10))                 # exactly full
        assert c.get([keys[0]]) == [b"x" * 4096]                     # touch key 0: now most recent
        assert c.put([b"new"], [b"y" * 4096]) == [True]              # evicts key 1, not key 0
        assert c.has([keys[0], keys[1], b"new"]) == [True, False, True]
        assert c.put([b"huge"], [b"z" * (11 * 4096)]) == [False]     # larger than the whole store: refused
        st = c.stat()
        assert st["evictions"] == 1 and st["put_refused"] == 1 and st["bytes_used"] == 10 * 4096


def test_size_mismatch_on_get_into_is_a_miss_and_keeps_the_stream_aligned(server):
    with kvproto.KVClient("127.0.0.1", server.port) as c:
        c.put([b"small"], [b"ab"])
        view = memoryview(bytearray(4096))
        assert c.get_into([b"small"], [view]) == [False]
        assert c.has([b"small"]) == [True]                           # the next call still parses


def test_many_concurrent_clients(server):
    errors = []

    def worker(i):
        try:
            with kvproto.KVClient("127.0.0.1", server.port) as c:
                k = b"t%d" % i
                for _ in range(20):
                    assert c.put([k], [bytes([i]) * 1024]) == [True]
                    assert c.get([k]) == [bytes([i]) * 1024]
        except Exception as e:                                       # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in ts: t.start()
    for t in ts: t.join(10)
    assert not errors and all(not t.is_alive() for t in ts)


def test_bad_magic_is_refused_and_client_reconnects_cleanly(server):
    c = kvproto.KVClient("127.0.0.1", server.port)
    c.connect()
    c.sock.sendall(b"XX" + bytes(5))
    with pytest.raises(ConnectionError):
        c.stat()
    assert c.sock is None                                            # dropped; the next call reconnects
    assert c.has([b"q"]) == [False]
    c.close()
    assert server.store.stats["bad_frames"] == 1


def test_server_unreachable_raises_quickly():
    c = kvproto.KVClient("127.0.0.1", 1, connect_timeout_s=0.5)
    with pytest.raises(OSError):
        c.has([b"k"])


def test_idle_connection_outlives_the_server_io_timeout(tmp_path):
    """A worker thread's pooled connection sits idle for minutes between jobs; the server's io timeout must
    apply inside a frame, not between frames (ekv9i 15807964/15807966: idle sockets dropped after 120 s,
    then EPIPE on the next store)."""
    try:
        srv = KVServer("127.0.0.1", 0, capacity_bytes=10 * 4096, stats_path=None, io_timeout_s=0.2)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost server")
    srv.serve_in_thread()
    try:
        with kvproto.KVClient("127.0.0.1", srv.port) as c:
            assert c.put([b"k1"], [b"a" * 100]) == [True]
            time.sleep(0.6)                                   # 3x the server io timeout, idle
            assert c.put([b"k2"], [b"b" * 100]) == [True]     # same connection, still served
            assert c.has([b"k1", b"k2"]) == [True, True]
    finally:
        srv.stop()


def test_reused_connection_killed_by_the_peer_is_retried_once(server):
    """The client cannot see a dead pooled connection until it writes to it; since every op is idempotent it
    retries once on a fresh connection instead of failing the job. A fresh connection that fails still raises."""
    c = kvproto.KVClient("127.0.0.1", server.port)
    assert c.put([b"k"], [b"x" * 64]) == [True]
    c.sock.shutdown(socket.SHUT_RDWR)                        # peer-side death, as seen by this client
    assert c.get([b"k"]) == [b"x" * 64]                      # retried on a new connection
    assert c.sock is not None
    c.close()
    dead = kvproto.KVClient("127.0.0.1", 1, connect_timeout_s=0.5)
    with pytest.raises(OSError):
        dead.has([b"k"])                                     # fresh connection failure: no retry loop, raises


def test_store_alone():
    s = KVStore(100)
    assert s.put(b"a", b"x" * 60) and s.put(b"b", b"y" * 60)        # a evicted
    assert s.get(b"a") is None and s.get(b"b") == b"y" * 60
    assert s.snapshot()["evictions"] == 1 and s.used == 60
