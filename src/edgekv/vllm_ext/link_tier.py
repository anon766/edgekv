"""The "server" tier: vLLM's filesystem tier whose transfers finish no earlier than the
calibrated edge<->server link would deliver them.

Bytes really move (CPU staging buffer <-> files on node-local disk, through the fs tier's
thread pool); the link model (vllm_ext.linkshape, one shared queue per direction + RTT) only
decides WHEN a job is reported finished. A store is "on the link" until then: lookups of its
keys answer RETRY, so nothing can be promoted that the server has not received, and a load
(promotion) holds the destination chunk until the download would have landed. Backlog per
direction is what the manager's gates price as the loaded part of U(n)/F(n).

Failures: a job whose file I/O failed is still released at its link time, with success=False.
`break_after` consecutive failures open a breaker (`broken`): the manager's gates then drop
instead of writing back or fetching, until a job succeeds again. Grid cells 15446671-77
(2026-11-14) lost their server root mid-run and re-submitted the same failing write-back at
10 Hz for an hour; the counters reported TiB of "bytes up" that were only reservations, hence
`completed_bytes` / `failed_jobs` next to the shaper's reserved `bytes`.

Config (one entry of kv_connector_extra_config.secondary_tiers):
  {"type": "LinkShapedFsTier", "module_path": "edgekv.vllm_ext.link_tier",
   "root_dir": "/tmp/edgekv_server_<job>", "link_profile": "campus_wan_phoenix", "K": 1.0,
   "n_read_threads": 4, "n_write_threads": 4, "counters_path": "<run dir>/link_counters.json",
   "break_after": 3, "counters_every_s": 10}
`down_bps`/`up_bps`/`rtt_s` override the profile (synthetic points, as link_profiles.yaml allows).
The counters file is rewritten every `counters_every_s` of wall time from inside
get_finished_jobs (so the stock tiering manager, which never calls write_counters, gets one too)
and at shutdown.
"""
from __future__ import annotations

import json
import pathlib
import time
from collections.abc import Iterable

from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext
from vllm.v1.kv_offload.tiering.base import JobResult, TransferJob
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager

from .linkshape import IORateMeter, LinkSchedule


class LinkShapedFsTier(FileSystemTierManager):
    tolerates_off_thread_polling = True       # the manager's poll thread sweeps us while the engine idles

    def __init__(self, offloading_spec, primary_kv_view, tier_type: str, root_dir: str,
                 link_profile: str | None = "campus_wan_phoenix", K: float = 1.0,
                 down_bps: float | None = None, up_bps: float | None = None, rtt_s: float | None = None,
                 n_read_threads: int = 4, n_write_threads: int = 4, counters_path: str | None = None,
                 break_after: int = 3, counters_every_s: float = 10.0,
                 locality: str | None = "REMOTE", backpressure_detector=None, **fs_kwargs):
        super().__init__(offloading_spec, primary_kv_view, tier_type, root_dir,
                         n_read_threads=n_read_threads, n_write_threads=n_write_threads,
                         locality=locality, backpressure_detector=backpressure_detector, **fs_kwargs)
        self.sched = LinkSchedule(link_profile, K, down_bps=down_bps, up_bps=up_bps, rtt_s=rtt_s)
        self.counters_path = pathlib.Path(counters_path) if counters_path else None
        self.counters_every_s = float(counters_every_s)
        self.break_after = int(break_after)
        self._held: dict[int, JobResult] = {}          # fs finished, link not yet
        self._job_keys: dict[int, list[OffloadKey]] = {}
        self._job_dir: dict[int, str] = {}
        self._job_submit: dict[int, float] = {}
        self._inflight_store: dict[OffloadKey, int] = {}
        self.last_results: dict[int, JobResult] = {}    # job_id -> result, consumed by the manager
        self.released = {"up": 0, "down": 0}
        self.completed_bytes = {"up": 0, "down": 0}     # bytes of jobs that really landed
        self.failed_jobs = {"up": 0, "down": 0}
        self.consecutive_failures = 0
        self.io = IORateMeter()                         # real disk+queue rate per direction (fix (n))
        self._last_counters_write = 0.0

    @property
    def broken(self) -> bool:
        """True after `break_after` consecutive failed jobs; cleared by the next success."""
        return self.break_after > 0 and self.consecutive_failures >= self.break_after

    # --- submit: book the link, then do the real I/O ---------------------------------------
    def submit_store(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        nbytes = len(keys) * self.block_size_bytes
        self._job_keys[job_metadata.job_id] = keys
        self._job_dir[job_metadata.job_id] = "up"
        self._job_submit[job_metadata.job_id] = time.monotonic()
        for k in keys:
            self._inflight_store[k] = job_metadata.job_id
        self.sched.reserve(job_metadata.job_id, "up", nbytes)
        super().submit_store(job_metadata)

    def submit_load(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        nbytes = len(keys) * self.block_size_bytes
        self._job_keys[job_metadata.job_id] = keys
        self._job_dir[job_metadata.job_id] = "down"
        self._job_submit[job_metadata.job_id] = time.monotonic()
        self.sched.reserve(job_metadata.job_id, "down", nbytes)
        super().submit_load(job_metadata)

    # --- completion: only when both the disk and the link are done --------------------------
    def get_finished_jobs(self) -> Iterable[JobResult]:
        for r in super().get_finished_jobs():
            self._held[r.job_id] = r
            submit = self._job_submit.get(r.job_id)
            if r.success and submit is not None:            # the real I/O is done; the link decides release
                self.io.observe(self._job_dir.get(r.job_id, "up"),
                                len(self._job_keys.get(r.job_id, ())) * self.block_size_bytes, time.monotonic() - submit)
        due = self.sched.release_due(set(self._held))
        out: list[JobResult] = []
        for job_id in due:
            r = self._held.pop(job_id)
            submit = self._job_submit.pop(job_id, None)
            if submit is not None:
                r.transfer_time = time.monotonic() - submit      # as the link experienced it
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

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if key in self._inflight_store:
            return LookupResult.RETRY            # written, but the link has not delivered it yet
        return super().lookup(key, req_context)

    def has_pending_work(self) -> bool:
        return bool(self._held) or self.sched.pending() > 0 or super().has_pending_work()

    # --- what the gates read ----------------------------------------------------------------
    def backlog_s(self, direction: str) -> float:
        return self.sched.backlog_s(direction)

    def io_rate_bps(self, direction: str) -> float | None:
        """Observed real transfer rate (None until a job of >= 8 MiB has completed)."""
        return self.io.bps(direction)

    def counters(self) -> dict:
        d = self.sched.snapshot()                 # "bytes"/"jobs" there = reserved on the shaper
        d["io_rate"] = self.io.snapshot()
        d["released"] = dict(self.released)
        d["completed_bytes"] = dict(self.completed_bytes)
        d["failed_jobs"] = dict(self.failed_jobs)
        d["consecutive_failures"] = self.consecutive_failures
        d["broken"] = self.broken
        d["block_size_bytes"] = self.block_size_bytes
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
        super().shutdown()
