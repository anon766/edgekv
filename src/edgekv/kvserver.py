"""The EdgeKV blob service: the "server" KV tier as a real remote process.

A key -> bytes store behind TCP (edgekv.kvproto), meant to run on the big-GPU host (or any other
node) while vLLM + the EdgeKV plugin run on the edge node; the plugin's RemoteKVTier
(edgekv.vllm_ext.remote_tier) is its client. Replaces the file-tier-on-local-disk "server" of the
E6 grid with something that has the properties the write-up listed as missing: a second machine,
a real network path and serialisation, a remote-side capacity limit with its own eviction (LRU),
and remote failure modes (connection refused, timeouts, partial frames).

Storage is in memory (one bytes object per key; the chunk payloads are 3-4 MB on the grid's
model) with a byte capacity and LRU eviction; a 2 TB PACE node holds hundreds of GB of KV.
Statistics go to --stats-path every --stats-every seconds and on exit, and answer STAT.

    python -m edgekv.kvserver --port 7733 --capacity-gib 64 --stats-path run/kvserver_stats.json

Standard library only (the same module is imported by the pure tests in .venv).
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import signal
import socket
import socketserver
import struct
import threading
import time
from collections import OrderedDict

from . import kvproto as P

log = logging.getLogger("edgekv.kvserver")


class KVStore:
    """Byte-capacity LRU of key -> bytes. Thread-safe."""

    def __init__(self, capacity_bytes: int):
        self.capacity = int(capacity_bytes)
        self._d: OrderedDict[bytes, bytes] = OrderedDict()
        self.used = 0
        self.lock = threading.Lock()
        self.stats = {"puts": 0, "put_refused": 0, "gets": 0, "hits": 0, "misses": 0, "has": 0,
                      "bytes_in": 0, "bytes_out": 0, "evictions": 0, "evicted_bytes": 0, "frames": 0, "bad_frames": 0}

    def put(self, key: bytes, data: bytes) -> bool:
        n = len(data)
        with self.lock:
            self.stats["puts"] += 1
            if n > self.capacity:
                self.stats["put_refused"] += 1
                return False
            old = self._d.pop(key, None)
            if old is not None:
                self.used -= len(old)
            while self.used + n > self.capacity and self._d:
                _, ev = self._d.popitem(last=False)          # LRU out
                self.used -= len(ev)
                self.stats["evictions"] += 1
                self.stats["evicted_bytes"] += len(ev)
            self._d[key] = data
            self.used += n
            self.stats["bytes_in"] += n
            return True

    def get(self, key: bytes) -> bytes | None:
        with self.lock:
            self.stats["gets"] += 1
            v = self._d.get(key)
            if v is None:
                self.stats["misses"] += 1
                return None
            self._d.move_to_end(key)
            self.stats["hits"] += 1
            self.stats["bytes_out"] += len(v)
            return v

    def has(self, key: bytes) -> bool:
        with self.lock:
            self.stats["has"] += 1
            return key in self._d

    def snapshot(self) -> dict:
        with self.lock:
            return {**self.stats, "n_keys": len(self._d), "bytes_used": self.used, "capacity_bytes": self.capacity}


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        store: KVStore = self.server.store                     # type: ignore[attr-defined]
        srv = self.server
        sock: socket.socket = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(srv.io_timeout_s)                      # type: ignore[attr-defined]
        with srv.clients_lock:                                 # type: ignore[attr-defined]
            srv.clients += 1                                   # type: ignore[attr-defined]
        try:
            while not srv.stopping:                            # type: ignore[attr-defined]
                # Between frames a client may stay idle for as long as it likes (a tier worker thread with
                # nothing to move for minutes keeps its connection); the io timeout applies once a frame has
                # started. Idle connections used to hit the 120 s timeout and be dropped, and the client only
                # found out on its next store (EPIPE) — the failed jobs of ekv9i 15807964/15807966.
                sock.settimeout(None)
                try:
                    hdr = P.recv_exact(sock, P._HDR.size)
                except (ConnectionError, OSError):
                    return
                sock.settimeout(srv.io_timeout_s)              # type: ignore[attr-defined]
                magic, op, n = P._HDR.unpack(hdr)
                store.stats["frames"] += 1
                if magic != P.MAGIC_REQ or op not in (P.PUT, P.GET, P.HAS, P.STAT) or n > 1_000_000:
                    store.stats["bad_frames"] += 1
                    sock.sendall(P._HDR.pack(P.MAGIC_RESP, 1, 0))
                    return                                     # stream alignment is lost: drop the client
                keys: list[bytes] = []
                stored = bytearray()
                for _ in range(n):
                    (klen,) = P._KLEN.unpack(P.recv_exact(sock, P._KLEN.size))
                    key = P.recv_exact(sock, klen)
                    if op == P.PUT:
                        (dlen,) = P._DLEN.unpack(P.recv_exact(sock, P._DLEN.size))
                        # Each key is an independent, idempotent cache entry. Evict
                        # as chunks arrive instead of buffering a second copy of
                        # the whole upload outside the LRU capacity.
                        stored.append(store.put(key, P.recv_exact(sock, dlen)))
                    else:
                        keys.append(key)
                parts: list[bytes] = [P._HDR.pack(P.MAGIC_RESP, 0, n)]
                if op == P.PUT:
                    parts.append(bytes(stored))
                elif op == P.GET:
                    sock.sendall(parts[0])
                    for k in keys:
                        v = store.get(k)
                        # A slow reader should hold at most one evicted chunk.
                        P.send_parts(sock, [P._DLEN.pack(len(v) if v else 0), v or b""])
                        del v
                    continue
                elif op == P.HAS:
                    parts.append(bytes(1 if store.has(k) else 0 for k in keys))
                else:
                    body = json.dumps(srv.snapshot()).encode()     # type: ignore[attr-defined]
                    parts.append(P._DLEN.pack(len(body)))
                    parts.append(body)
                P.send_parts(sock, parts)              # a GET reply can be GBs: loop until it is all out
        except (ConnectionError, OSError, struct.error):
            return
        finally:
            with srv.clients_lock:                             # type: ignore[attr-defined]
                srv.clients -= 1                               # type: ignore[attr-defined]


class KVServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, host: str, port: int, capacity_bytes: int, *, io_timeout_s: float = 120.0,
                 stats_path: str | None = None, stats_every_s: float = 10.0):
        super().__init__((host, port), _Handler)
        self.store = KVStore(capacity_bytes)
        self.io_timeout_s = io_timeout_s
        self.stats_path = pathlib.Path(stats_path) if stats_path else None
        self.stats_every_s = stats_every_s
        self.clients = 0
        self.clients_lock = threading.Lock()
        self.stopping = False
        self.t0 = time.time()
        self._stats_thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self.server_address[1]

    def snapshot(self) -> dict:
        d = self.store.snapshot()
        with self.clients_lock:
            d["clients"] = self.clients
        d["uptime_s"] = round(time.time() - self.t0, 1)
        d["host"] = socket.gethostname()
        d["port"] = self.port
        return d

    def write_stats(self) -> None:
        if self.stats_path is None:
            return
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            self.stats_path.write_text(json.dumps(self.snapshot(), indent=1))
        except OSError:
            log.exception("stats not written")

    def _stats_loop(self) -> None:
        while not self.stopping:
            time.sleep(self.stats_every_s)
            self.write_stats()

    def serve_in_thread(self) -> threading.Thread:
        t = threading.Thread(target=self.serve_forever, name="edgekv-kvserver", daemon=True)
        t.start()
        if self.stats_path is not None:
            self._stats_thread = threading.Thread(target=self._stats_loop, daemon=True)
            self._stats_thread.start()
        return t

    def stop(self) -> None:
        self.stopping = True
        self.shutdown()
        self.server_close()
        self.write_stats()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7733)
    ap.add_argument("--capacity-gib", type=float, default=64.0)
    ap.add_argument("--stats-path", default=None)
    ap.add_argument("--stats-every", type=float, default=10.0)
    ap.add_argument("--io-timeout", type=float, default=120.0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    srv = KVServer(a.host, a.port, int(a.capacity_gib * 2**30), io_timeout_s=a.io_timeout,
                   stats_path=a.stats_path, stats_every_s=a.stats_every)
    log.info("edgekv kvserver on %s:%d capacity %.1f GiB stats=%s", socket.gethostname(), srv.port, a.capacity_gib, a.stats_path)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    srv.serve_in_thread()
    try:
        while not stop.wait(1.0):
            pass
    finally:
        srv.stop()
        log.info("stopped: %s", json.dumps(srv.snapshot()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
