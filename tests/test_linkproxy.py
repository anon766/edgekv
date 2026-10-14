"""The link proxy must be the link the cost model prices: rate within 10 %, per-direction
asymmetry, one shared bucket across connections, RTT ≈ 2 × one-way delay."""
import asyncio
import os
import time

import pytest

from edgekv.runner.linkproxy import LinkProxy, Shaper, selftest


def test_shaper_serialises_a_shared_queue_and_adds_one_way_delay():
    s = Shaper(8e6, 0.010, "down")        # 8 Mb/s = 1 MB/s
    t0 = time.monotonic()
    a = s.reserve(100_000)                # 0.1 s of serialisation
    b = s.reserve(100_000)                # queued behind a
    assert a - t0 == pytest.approx(0.1 + 0.010, abs=0.01)
    assert b - a == pytest.approx(0.1, abs=0.005)
    assert s.bytes == 200_000 and s.max_backlog_s >= 0.19


def test_selftest_hits_the_rates_and_rtt_within_tolerance():
    down, up = Shaper(40e6, 0.005, "down"), Shaper(10e6, 0.005, "up")      # asymmetric 40/10 Mb/s, 10 ms RTT
    res = asyncio.run(selftest(down, up, mb=4.0, chunk=4096))
    assert abs(res["down_err_pct"]) <= 10, res
    assert abs(res["up_err_pct"]) <= 10, res
    assert res["down_achieved_bps"] > 2.5 * res["up_achieved_bps"]
    assert abs(res["rtt_err_ms"]) <= 1.5, res
    assert 0 < res["base_rtt_s"] < 0.02


def test_two_connections_share_one_bucket():
    """Two flows through one direction take twice as long as one flow of the same size."""
    async def run() -> tuple[float, float]:
        n = 4_000_000
        async def sink(r, w):
            got = 0
            while got < n:
                d = await r.read(1 << 16)
                if not d:
                    break
                got += len(d)
            w.write(b"K"); await w.drain(); w.close()
        srv = await asyncio.start_server(sink, "127.0.0.1", 0)
        sport = srv.sockets[0].getsockname()[1]
        proxy = LinkProxy(("127.0.0.1", 0), ("127.0.0.1", sport), Shaper(80e6, 0.0, "down"), Shaper(80e6, 0.0, "up"), chunk=16384)
        await proxy.start()
        pport = proxy._server.sockets[0].getsockname()[1]
        payload = os.urandom(n)

        async def one():
            r, w = await asyncio.open_connection("127.0.0.1", pport)
            w.write(payload); await w.drain()
            await r.readexactly(1); w.close()
        t0 = time.monotonic(); await one(); single = time.monotonic() - t0
        t1 = time.monotonic(); await asyncio.gather(one(), one()); double = time.monotonic() - t1
        proxy._server.close(); srv.close()
        return single, double
    single, double = asyncio.run(run())
    assert single == pytest.approx(0.4, rel=0.3)          # 4 MB at 10 MB/s
    assert double == pytest.approx(2 * single, rel=0.3)
