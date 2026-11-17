"""A store-and-forward TCP proxy that is one shared, shaped edge<->server link (docs/17 M4).

    python -m edgekv.runner.linkproxy --listen 127.0.0.1:P --target 127.0.0.1:Q --profile campus_wan_phoenix
    python -m edgekv.runner.linkproxy --listen ... --target ... --down-bps 74.7e6 --up-bps 121.2e6 --rtt-ms 14.4
    python -m edgekv.runner.linkproxy --selftest --profile campus_wan_phoenix [--mb 64]

Model (the same one `sim.tiers.LinkQueue` prices): per direction ONE queue drained at the
profile's rate, shared by every connection ("down" = bytes flowing from the target to the
clients, i.e. server -> edge; "up" = clients to target), plus a one-way delay of RTT/2 on
each byte's departure. Rates are bits per second, as calibration/link_profiles.yaml and
iperf3 report them. Counters (bytes, busy time, max backlog) are written to --counters on
exit and on SIGTERM.

Limits, stated: no loss, jitter or TCP-window dynamics; asyncio ceiling ~1-3 Gb/s on one
core (profiles >= x16 the campus link are out of range); the delay is applied per chunk, so
RTT is quantised by the chunk size (2 KiB at 10 Mb/s = 1.6 ms). The self-test measures the
achieved rates and the handshake RTT and refuses the profile if they are off by > 5 %
(rate) or > 1 ms (RTT); only self-tested profiles enter the runs' manifests.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import time


class Shaper:
    """One direction of the link: a fluid token bucket drained at `bps` bits/s, shared by all
    flows, plus a one-way delay. `send(n)` returns the wall time at which the n-th byte of this
    chunk has left the far end; callers sleep until then before forwarding."""

    def __init__(self, bps: float, owd_s: float, name: str, clock=time.monotonic):
        self.bps = float(bps)
        self.owd = float(owd_s)
        self.name = name
        self.clock = clock                    # injectable for the vllm_ext link tier's tests
        self._free_at = clock()               # when the pipe is next free
        self.bytes = 0
        self.busy_s = 0.0
        self.max_backlog_s = 0.0
        self.chunks = 0

    def reserve(self, nbytes: int) -> float:
        now = self.clock()
        start = max(now, self._free_at)
        ser = nbytes * 8.0 / self.bps if self.bps > 0 else 0.0
        self._free_at = start + ser
        self.bytes += nbytes
        self.busy_s += ser
        self.chunks += 1
        self.max_backlog_s = max(self.max_backlog_s, self._free_at - now)
        return self._free_at + self.owd

    def backlog_s(self) -> float:
        return max(0.0, self._free_at - self.clock())

    def snapshot(self) -> dict:
        return {"bps": self.bps, "owd_s": self.owd, "bytes": self.bytes, "busy_s": self.busy_s,
                "max_backlog_s": self.max_backlog_s, "chunks": self.chunks}


class LinkProxy:
    def __init__(self, listen: tuple[str, int], target: tuple[str, int], down: Shaper, up: Shaper,
                 chunk: int = 16384, counters_path: str | None = None, buffer_bytes: int = 8 << 20):
        self.listen, self.target, self.down, self.up, self.chunk = listen, target, down, up, chunk
        self.buffer_bytes = buffer_bytes
        self.counters_path = counters_path
        self.conns = 0
        self.started = time.time()
        self._server: asyncio.AbstractServer | None = None

    async def _pump(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, shaper: Shaper) -> None:
        """Store-and-forward one direction of one connection. The reader side reserves link time
        for each chunk (shared bucket) and queues it with its departure time; a writer coroutine
        sleeps until that time and forwards, so the one-way delay is pipelined instead of
        serialising every chunk behind it (the first version did that and reached chunk/owd,
        5 Mb/s at 4 KiB and 5 ms). The queue is the finite link buffer (`buffer_bytes`)."""
        q: asyncio.Queue = asyncio.Queue()
        buffered = 0
        space = asyncio.Condition()

        async def drain() -> None:
            nonlocal buffered
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    due, data = item
                    dt = due - time.monotonic()
                    if dt > 0:
                        await asyncio.sleep(dt)
                    writer.write(data)
                    await writer.drain()
                    async with space:
                        buffered -= len(data)
                        space.notify_all()
            except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                pass
            finally:
                try:
                    writer.close()
                except Exception:  # noqa: BLE001
                    pass

        wtask = asyncio.create_task(drain())
        try:
            while True:
                data = await reader.read(self.chunk)
                if not data:
                    break
                async with space:
                    while buffered + len(data) > self.buffer_bytes:
                        await space.wait()
                    buffered += len(data)
                q.put_nowait((shaper.reserve(len(data)), data))
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            q.put_nowait(None)
            await wtask

    async def _handle(self, creader: asyncio.StreamReader, cwriter: asyncio.StreamWriter) -> None:
        self.conns += 1
        try:
            treader, twriter = await asyncio.open_connection(*self.target)
        except OSError:
            cwriter.close()
            return
        await asyncio.gather(self._pump(creader, twriter, self.up), self._pump(treader, cwriter, self.down))

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, *self.listen)

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    def counters(self) -> dict:
        return {"listen": list(self.listen), "target": list(self.target), "chunk": self.chunk,
                "connections": self.conns, "uptime_s": time.time() - self.started,
                "down": self.down.snapshot(), "up": self.up.snapshot()}

    def write_counters(self) -> None:
        if self.counters_path:
            with open(self.counters_path, "w") as f:
                json.dump(self.counters(), f, indent=1)


def shapers_from_profile(profile: str) -> tuple[Shaper, Shaper, dict]:
    from edgekv.sim.cost import load_link
    link = load_link(profile)
    down_bps = link.bandwidth_bps
    up_bps = link.bandwidth_up_bps or link.bandwidth_bps
    owd = link.rtt_s / 2.0
    return (Shaper(down_bps, owd, "down"), Shaper(up_bps, owd, "up"),
            {"profile": profile, "down_bps": down_bps, "up_bps": up_bps, "rtt_s": link.rtt_s, "measured": link.measured})


async def _probe_rtt(pport: int) -> float:
    t0 = time.monotonic()
    r, w = await asyncio.open_connection("127.0.0.1", pport)
    w.write(b"P"); await w.drain()          # "P": echo one byte and close -- no bulk transfer behind the probe
    await r.readexactly(1)
    dt = time.monotonic() - t0
    w.close()
    return dt


async def selftest(down: Shaper, up: Shaper, mb: float, chunk: int, compensate: bool = True) -> dict:
    """Push `mb` MB through the proxy in each direction against a local sink/source and measure
    the achieved rate and the handshake RTT (time from connect to the first echoed byte).
    The proxy's own base latency (two TCP hops + asyncio scheduling, ~3-4 ms on a PACE node) is
    measured first with zero delay and subtracted from the one-way delay (`compensate`), as the
    sbatch does for the real run via --base-rtt-ms."""
    n = int(mb * 1e6)
    payload = os.urandom(min(n, 1 << 20))

    async def sink_handler(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        # echo one byte first (RTT probe), then either sink bytes or source bytes on request
        head = await r.readexactly(1)
        w.write(head)
        await w.drain()
        if head == b"P":                       # RTT probe only
            w.close()
            return
        if head == b"U":                       # client uploads n bytes
            got = 0
            while got < n:
                d = await r.read(1 << 16)
                if not d:
                    break
                got += len(d)
            w.write(b"K"); await w.drain()
        else:                                   # client downloads n bytes
            sent = 0
            while sent < n:
                w.write(payload[: min(len(payload), n - sent)])
                await w.drain()
                sent += min(len(payload), n - sent)
        w.close()

    sink = await asyncio.start_server(sink_handler, "127.0.0.1", 0)
    sport = sink.sockets[0].getsockname()[1]
    res: dict = {}
    nominal_owd = down.owd
    if compensate:
        zero = LinkProxy(("127.0.0.1", 0), ("127.0.0.1", sport), Shaper(down.bps, 0.0, "d0"), Shaper(up.bps, 0.0, "u0"), chunk=chunk)
        await zero.start()
        zport = zero._server.sockets[0].getsockname()[1]
        base = sorted([await _probe_rtt(zport) for _ in range(5)])[2]
        zero._server.close()
        res["base_rtt_s"] = base
        for sh in (down, up):
            sh.owd = max(0.0, nominal_owd - base / 2.0)
        res["owd_effective_s"] = down.owd
    proxy = LinkProxy(("127.0.0.1", 0), ("127.0.0.1", sport), down, up, chunk=chunk)
    await proxy.start()
    pport = proxy._server.sockets[0].getsockname()[1]
    # RTT: connect, send 1 byte, wait for the echo (median of 5)
    res["handshake_rtt_s"] = sorted([await _probe_rtt(pport) for _ in range(5)])[2]
    r, w = await asyncio.open_connection("127.0.0.1", pport)
    w.write(b"D"); await w.drain()
    await r.readexactly(1)
    # download n bytes
    t1 = time.monotonic()
    got = 0
    while got < n:
        d = await r.read(1 << 16)
        if not d:
            break
        got += len(d)
    res["down_achieved_bps"] = got * 8 / (time.monotonic() - t1)
    w.close()
    # upload n bytes
    r, w = await asyncio.open_connection("127.0.0.1", pport)
    w.write(b"U"); await w.drain(); await r.readexactly(1)
    t2 = time.monotonic()
    sent = 0
    while sent < n:
        w.write(payload[: min(len(payload), n - sent)])
        await w.drain()
        sent += min(len(payload), n - sent)
    await r.readexactly(1)
    res["up_achieved_bps"] = sent * 8 / (time.monotonic() - t2)
    w.close()
    proxy._server.close(); sink.close()
    res["down_nominal_bps"], res["up_nominal_bps"], res["rtt_nominal_s"] = down.bps, up.bps, 2 * nominal_owd
    res["down_err_pct"] = 100 * (res["down_achieved_bps"] / down.bps - 1)
    res["up_err_pct"] = 100 * (res["up_achieved_bps"] / up.bps - 1)
    res["rtt_err_ms"] = 1000 * (res["handshake_rtt_s"] - 2 * nominal_owd)
    res["pass"] = abs(res["down_err_pct"]) <= 5 and abs(res["up_err_pct"]) <= 5 and abs(res["rtt_err_ms"]) <= 1.0
    res["mb"] = mb
    res["chunk"] = chunk
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--listen", default="127.0.0.1:0")
    ap.add_argument("--target", default="127.0.0.1:8000")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--down-bps", type=float, default=None)
    ap.add_argument("--up-bps", type=float, default=None)
    ap.add_argument("--rtt-ms", type=float, default=None)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply rates and divide delay (link_scaled_by_K)")
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--base-rtt-ms", type=float, default=0.0,
                    help="the proxy's own loopback RTT from a --selftest (base_rtt_s), subtracted from the delay")
    ap.add_argument("--counters", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mb", type=float, default=32.0)
    a = ap.parse_args()
    meta: dict = {}
    if a.profile:
        down, up, meta = shapers_from_profile(a.profile)
    else:
        if a.down_bps is None or a.rtt_ms is None:
            raise SystemExit("give --profile or --down-bps/--up-bps/--rtt-ms")
        down = Shaper(a.down_bps, a.rtt_ms / 2000.0, "down")
        up = Shaper(a.up_bps or a.down_bps, a.rtt_ms / 2000.0, "up")
    if a.scale != 1.0:
        for s in (down, up):
            s.bps *= a.scale
            s.owd /= a.scale
        meta["scale"] = a.scale
    if a.base_rtt_ms and not a.selftest:
        for s in (down, up):
            s.owd = max(0.0, s.owd - a.base_rtt_ms / 2000.0)
        meta["base_rtt_ms_compensated"] = a.base_rtt_ms
    if a.selftest:
        res = asyncio.run(selftest(down, up, a.mb, a.chunk))
        res.update(meta)
        print(json.dumps(res, indent=1))
        raise SystemExit(0 if res["pass"] else 3)
    host, port = a.listen.rsplit(":", 1)
    thost, tport = a.target.rsplit(":", 1)
    proxy = LinkProxy((host, int(port)), (thost, int(tport)), down, up, chunk=a.chunk, counters_path=a.counters)

    async def run() -> None:
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await proxy.start()
        print(json.dumps({"listening": proxy._server.sockets[0].getsockname()[1], **meta, "down_bps": down.bps, "up_bps": up.bps, "owd_s": down.owd}), flush=True)
        serve = asyncio.create_task(proxy._server.serve_forever())
        try:
            while not stop.is_set():
                await asyncio.wait({asyncio.create_task(stop.wait())}, timeout=5.0)
                proxy.write_counters()
        finally:
            serve.cancel()
            proxy.write_counters()
    asyncio.run(run())


if __name__ == "__main__":
    main()
