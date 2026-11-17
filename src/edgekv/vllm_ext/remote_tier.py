"""The "server" tier as a real remote service: vLLM secondary tier over TCP to edgekv.kvserver.

Drop-in for LinkShapedFsTier in the EdgeKV plugin (same manager-facing surface: `backlog_s`,
`broken`, `last_results`, `job_keys`, `forget_job`, `counters`, `write_counters`, `drain_jobs`),
but the bytes leave the machine: a store reads the chunk out of the CPU staging buffer and PUTs
it to the blob service, a load GETs it straight into the destination staging slot
(socket.recv_into on the memoryview, no intermediate copy), a lookup is a batched HAS on the
tier's async-lookup thread. One TCP connection per I/O thread (thread-local), reconnecting on
failure; a job whose transfer failed is reported with success=False (loads: with the keys that
did land, like the fs tier), and `break_after` consecutive failures open the breaker the
manager's gates read.

The emulated link still applies on top of the real network: completion is reported no earlier
than the calibrated link would deliver it (vllm_ext.linkshape), so a 100 GbE PACE fabric can
stand in for a 10-40 GbE edge uplink; `link_profile=None` disables the shaping and the real
network is the link. Backlog per direction is what the gates price as the loaded part of U/F.

Config (one entry of kv_connector_extra_config.secondary_tiers):
  {"type": "RemoteKVTier", "module_path": "edgekv.vllm_ext.remote_tier",
   "host": "atl1-1-03-020-18-0", "port": 7733, "link_profile": "lan_40g", "K": 1.0,
   "n_read_threads": 4, "n_write_threads": 4, "counters_path": "<run dir>/link_counters.json",
   "break_after": 3, "counters_every_s": 10, "connect_timeout_s": 5, "io_timeout_s": 60}
"""
from __future__ import annotations

import json
import pathlib
import threading
import time
from collections.abc import Iterable
from typing import ClassVar

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import Locality, LookupResult, Medium, OffloadKey, ReqContext
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.base import JobResult, RequestOffloadingContext, SecondaryTierManager, TransferJob
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

from edgekv.kvproto import KVClient

from .linkshape import IORateMeter, LinkSchedule

logger = init_logger(__name__)


class _Clients:
    """One blocking client per thread; dropped and remade after a failure."""

    def __init__(self, host: str, port: int, connect_timeout_s: float, io_timeout_s: float):
        self.args = (host, port)
        self.kw = {"connect_timeout_s": connect_timeout_s, "io_timeout_s": io_timeout_s}
        self._local = threading.local()

    def get(self) -> KVClient:
        c = getattr(self._local, "client", None)
        if c is None:
            c = self._local.client = KVClient(*self.args, **self.kw)
        return c


class _RemoteLookup(AsyncLookupManager):
    def __init__(self, tier: "RemoteKVTier"):
        super().__init__(tier_type=tier.tier_type)
        self._tier = tier

    def batch_lookup(self, keys: list[OffloadKey], req_context: ReqContext) -> Iterable[bool]:
        try:
            return self._tier.clients.get().has([bytes(k) for k in keys])
        except (OSError, ConnectionError):
            self._tier.lookup_failures += 1
            return [False] * len(keys)        # unreachable server = nothing to fetch (recompute)


class RemoteKVTier(SecondaryTierManager):
    medium: ClassVar[Medium] = Medium.STORAGE
    tolerates_off_thread_polling = True

    def __init__(self, offloading_spec, primary_kv_view, tier_type: str, host: str, port: int = 7733,
                 link_profile: str | None = "lan_40g", K: float = 1.0,
                 down_bps: float | None = None, up_bps: float | None = None, rtt_s: float | None = None,
                 n_read_threads: int = 4, n_write_threads: int = 4, counters_path: str | None = None,
                 break_after: int = 3, counters_every_s: float = 10.0,
                 connect_timeout_s: float = 5.0, io_timeout_s: float = 60.0,
                 locality: str | None = "REMOTE", backpressure_detector=None):
        super().__init__(offloading_spec, primary_kv_view, tier_type, backpressure_detector)
        self.locality = Locality(locality) if locality is not None else None
        self.host, self.port = host, int(port)
        self.clients = _Clients(host, int(port), connect_timeout_s, io_timeout_s)
        self.shaped = link_profile is not None or down_bps is not None
        self.sched = LinkSchedule(link_profile or "lan_100g", K, down_bps=down_bps, up_bps=up_bps, rtt_s=rtt_s) if self.shaped else None
        self.counters_path = pathlib.Path(counters_path) if counters_path else None
        self.counters_every_s = float(counters_every_s)
        self.break_after = int(break_after)
        self._pool = DualQueueThreadPool(n_read_threads, n_write_threads, thread_name_prefix="edgekv_remote")
        self._lookup = _RemoteLookup(self)
        self._held: dict[int, JobResult] = {}            # transfer done, link not yet
        self._job_keys: dict[int, list[OffloadKey]] = {}
        self._job_dir: dict[int, str] = {}
        self._job_submit: dict[int, float] = {}
        self._load_progress: dict[int, int] = {}         # job_id -> chunks landed before a load failed
        self._inflight_store: dict[OffloadKey, int] = {}
        self.last_results: dict[int, JobResult] = {}
        self.released = {"up": 0, "down": 0}
        self.completed_bytes = {"up": 0, "down": 0}
        self.failed_jobs = {"up": 0, "down": 0}
        self.transfer_s = {"up": 0.0, "down": 0.0}       # wall time of the real transfers (sum)
        self.consecutive_failures = 0
        self.lookup_failures = 0
        self.io = IORateMeter()                          # real TCP transfer + queue rate per direction (fix (n))
        self._last_counters_write = 0.0
        logger.info("RemoteKVTier -> %s:%d shaped=%s chunk=%d B", host, port, self.shaped, self.block_size_bytes)

    @property
    def broken(self) -> bool:
        return self.break_after > 0 and self.consecutive_failures >= self.break_after

    # --- per-chunk views into the staging buffer ---------------------------------------------
    def _slot(self, chunk_id) -> memoryview:
        off = int(chunk_id) * self.block_size_bytes
        return self._primary_kv_view.cast("B")[off:off + self.block_size_bytes]

    # --- submit ---------------------------------------------------------------------------
    def _book(self, job: TransferJob, direction: str) -> list[OffloadKey]:
        keys = list(job.keys)
        self._job_keys[job.job_id] = keys
        self._job_dir[job.job_id] = direction
        self._job_submit[job.job_id] = time.monotonic()
        if self.sched is not None:
            self.sched.reserve(job.job_id, direction, len(keys) * self.block_size_bytes)
        return keys

    def submit_store(self, job: TransferJob) -> None:
        keys = self._book(job, "up")
        for k in keys:
            self._inflight_store[k] = job.job_id
        wire = [bytes(k) for k in keys]
        views = [self._slot(cid) for cid in job.chunk_ids]

        def store_task() -> None:
            t0 = time.monotonic()
            ok = self.clients.get().put(wire, views)         # raises on transport failure -> job fails
            self.transfer_s["up"] += time.monotonic() - t0
            if not all(ok):
                raise OSError(f"server refused {ok.count(False)} of {len(ok)} chunks")
        self._pool.enqueue_store(job.job_id, 1, [store_task])

    def submit_load(self, job: TransferJob) -> None:
        keys = self._book(job, "down")
        wire = [bytes(k) for k in keys]
        views = [self._slot(cid) for cid in job.chunk_ids]
        job_id = job.job_id

        def load_task() -> None:
            t0 = time.monotonic()
            try:
                got = self.clients.get().get_into(wire, views)
            except (OSError, ConnectionError):
                self._load_progress[job_id] = 0
                raise
            self.transfer_s["down"] += time.monotonic() - t0
            if not all(got):
                # the fs tier keeps the chunks that landed before the first bad one; same here
                self._load_progress[job_id] = got.index(False)
                raise OSError(f"{got.count(False)} of {len(got)} chunks missing on the server")
        self._pool.enqueue_load(job_id, 1, [load_task])

    # --- completion: transfer done AND link delivered --------------------------------------------
    def get_finished_jobs(self) -> Iterable[JobResult]:
        for job_id, success, _t in self._pool.get_finished():
            keys = self._job_keys.get(job_id, [])
            r = JobResult(job_id=job_id, success=success, transfer_bytes=len(keys) * self.block_size_bytes)
            if not success and self._job_dir.get(job_id) == "down":
                n_ok = self._load_progress.pop(job_id, 0)
                r.successful_keys = tuple(keys[:n_ok]) if n_ok else None
                self._lookup.mark_miss(keys[n_ok:])
            submit = self._job_submit.get(job_id)
            if success and submit is not None:
                self.io.observe(self._job_dir.get(job_id, "up"), r.transfer_bytes, time.monotonic() - submit)
            self._held[job_id] = r
        due = self.sched.release_due(set(self._held)) if self.sched is not None else list(self._held)
        out: list[JobResult] = []
        for job_id in due:
            r = self._held.pop(job_id)
            submit = self._job_submit.pop(job_id, None)
            if submit is not None:
                r.transfer_time = time.monotonic() - submit
            direction = self._job_dir.pop(job_id, "up")
            self.released[direction] += 1
            keys = self._job_keys.get(job_id, ())
            if r.success:
                self.completed_bytes[direction] += len(keys) * self.block_size_bytes
                self.consecutive_failures = 0
            else:
                self.failed_jobs[direction] += 1
                self.consecutive_failures += 1
            for k in keys:
                if self._inflight_store.get(k) == job_id:
                    del self._inflight_store[k]
            self.last_results[job_id] = r
            out.append(r)
        now = time.monotonic()
        if self.counters_path is not None and now - self._last_counters_write >= self.counters_every_s:
            self._last_counters_write = now
            self.write_counters()
        return out

    def job_keys(self, job_id: int) -> list[OffloadKey]:
        return self._job_keys.get(job_id, [])

    def forget_job(self, job_id: int) -> None:
        self._job_keys.pop(job_id, None)
        self.last_results.pop(job_id, None)

    # --- the rest of the ABC ---------------------------------------------------------------
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if key in self._inflight_store:
            return LookupResult.RETRY
        r = self._lookup.lookup(key, req_context)
        if r is None:
            return LookupResult.RETRY
        return LookupResult.HIT if r else LookupResult.MISS

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup.cleanup(req_context.req_id)

    def on_schedule_end(self, context) -> None:
        self._lookup.flush()

    def has_pending_work(self) -> bool:
        return bool(self._held) or (self.sched is not None and self.sched.pending() > 0)

    def drain_jobs(self) -> None:
        self._pool.wait_idle()

    # --- what the gates and the run record read ------------------------------------------------
    def backlog_s(self, direction: str) -> float:
        return self.sched.backlog_s(direction) if self.sched is not None else 0.0

    def io_rate_bps(self, direction: str) -> float | None:
        return self.io.bps(direction)

    def counters(self) -> dict:
        d = self.sched.snapshot() if self.sched is not None else {"shaped": False}
        d["io_rate"] = self.io.snapshot()
        d["released"] = dict(self.released)
        d["completed_bytes"] = dict(self.completed_bytes)
        d["failed_jobs"] = dict(self.failed_jobs)
        d["transfer_s"] = {k: round(v, 6) for k, v in self.transfer_s.items()}
        d["lookup_failures"] = self.lookup_failures
        d["consecutive_failures"] = self.consecutive_failures
        d["broken"] = self.broken
        d["block_size_bytes"] = self.block_size_bytes
        d["remote"] = {"host": self.host, "port": self.port}
        try:
            d["server"] = self.clients.get().stat()
        except (OSError, ConnectionError):
            d["server"] = None
        return d

    def write_counters(self) -> None:
        if self.counters_path is not None:
            try:
                self.counters_path.parent.mkdir(parents=True, exist_ok=True)
                self.counters_path.write_text(json.dumps(self.counters(), indent=1))
            except OSError:
                pass

    def shutdown(self) -> None:
        self.write_counters()
        self._lookup.shutdown()
        self._pool.shutdown(wait=True)
