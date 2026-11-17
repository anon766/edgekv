"""edgekv.kvserver / edgekv.kvproto: the blob service and its client, in-process (no vLLM)."""
import os
import threading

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


def test_store_alone():
    s = KVStore(100)
    assert s.put(b"a", b"x" * 60) and s.put(b"b", b"y" * 60)        # a evicted
    assert s.get(b"a") is None and s.get(b"b") == b"y" * 60
    assert s.snapshot()["evictions"] == 1 and s.used == 60
