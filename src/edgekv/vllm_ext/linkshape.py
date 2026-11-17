"""The emulated edge<->server link the server tier sits behind.

Same model as runner/linkproxy.py (and sim/tiers.LinkQueue): per direction ONE fluid queue
drained at the profile's rate, shared by every transfer, plus one RTT per job. Here it does
not carry bytes -- the fs tier moves them on local disk -- it only says WHEN a job may be
reported finished: no earlier than the link would have delivered it. Backlog = how long a
transfer issued now would wait behind the queued ones, the quantity the gates price.

Time compression K: rates x K and RTT / K, exactly linkproxy --scale (docs/17 §8.2,
`link_scaled_by_K`).
"""
from __future__ import annotations

import time

from ..runner.linkproxy import Shaper


class LinkSchedule:
    def __init__(self, profile: str | None = None, K: float = 1.0, *, down_bps: float | None = None,
                 up_bps: float | None = None, rtt_s: float | None = None, clock=time.monotonic):
        if profile is not None:
            from ..sim.cost import load_link
            link = load_link(profile)
            down_bps = link.bandwidth_bps if down_bps is None else down_bps
            up_bps = (link.bandwidth_up_bps or link.bandwidth_bps) if up_bps is None else up_bps
            rtt_s = link.rtt_s if rtt_s is None else rtt_s
        if down_bps is None or up_bps is None or rtt_s is None:
            raise ValueError("LinkSchedule needs a profile or down_bps/up_bps/rtt_s")
        self.profile, self.K, self.clock = profile, float(K), clock
        self.rtt_s = float(rtt_s) / self.K
        self.down = Shaper(down_bps * self.K, 0.0, "down", clock=clock)
        self.up = Shaper(up_bps * self.K, 0.0, "up", clock=clock)
        self._release_at: dict[int, float] = {}
        self._direction: dict[int, str] = {}
        self.jobs = {"up": 0, "down": 0}
        self.bytes = {"up": 0, "down": 0}
        self.wait_s = {"up": 0.0, "down": 0.0}      # time jobs spent queued behind others

    def _shaper(self, direction: str) -> Shaper:
        return self.up if direction == "up" else self.down

    def set_clock(self, clock) -> None:
        """Swap the time source (tests); the shapers' 'pipe free at' marks move to the new clock."""
        self.clock = clock
        for sh in (self.up, self.down):
            sh.clock = clock
            sh._free_at = clock()

    def reserve(self, job_id: int, direction: str, nbytes: int) -> float:
        """Book nbytes on the link now; returns the wall time the job may complete."""
        sh = self._shaper(direction)
        queued = sh.backlog_s()
        release = sh.reserve(nbytes) + self.rtt_s
        self._release_at[job_id] = release
        self._direction[job_id] = direction
        self.jobs[direction] += 1
        self.bytes[direction] += nbytes
        self.wait_s[direction] += queued
        return release

    def due(self, job_id: int) -> bool:
        return self.clock() >= self._release_at.get(job_id, -1.0)

    def release_due(self, done: set[int]) -> list[int]:
        """Of the jobs whose real I/O has finished, those the link has delivered too."""
        now = self.clock()
        out = [j for j in done if now >= self._release_at.get(j, -1.0)]
        for j in out:
            self._release_at.pop(j, None)
            self._direction.pop(j, None)
        return out

    def forget(self, job_id: int) -> None:
        self._release_at.pop(job_id, None)
        self._direction.pop(job_id, None)

    def backlog_s(self, direction: str) -> float:
        return self._shaper(direction).backlog_s()

    def pending(self) -> int:
        return len(self._release_at)

    def snapshot(self) -> dict:
        return {"profile": self.profile, "K": self.K, "rtt_s_scaled": self.rtt_s,
                "down_bps_scaled": self.down.bps, "up_bps_scaled": self.up.bps,
                "jobs": dict(self.jobs), "bytes": dict(self.bytes), "queue_wait_s": dict(self.wait_s),
                "busy_s": {"up": self.up.busy_s, "down": self.down.busy_s},
                "max_backlog_s": {"up": self.up.max_backlog_s, "down": self.down.max_backlog_s},
                "pending": self.pending()}


class IORateMeter:
    """What the server tier's transfers really achieve, in bytes/s per direction, learned from the
    tier's own completed jobs (submit -> real I/O done, queueing in the tier's thread pool included).

    The link profile prices F(n) at the link's rate, but on this testbed the file tier is bound by the
    node-local disk: 15764211 s6/4 fetched 1.99 GB in 0.8 s (2.5 GB/s) where lan_40g says 0.4 s, so
    the JIT fetch, started at t_return - F(n), landed at the return instant. The meter gives the JIT
    timer an in-situ floor (`gates.jit_time(io_floor_bps=...)`); the eligibility gates keep pricing on
    the link, which is what the design's server is (KV in memory, not on a disk). Not a calibration
    constant (CLAUDE.md rule 7): it is measured here, every run, and written to link_counters.json.
    Jobs below `min_bytes` are latency-dominated and ignored; the EWMA follows the recent regime."""

    def __init__(self, alpha: float = 0.3, min_bytes: int = 8 << 20):
        self.alpha = float(alpha)
        self.min_bytes = int(min_bytes)
        self.rate: dict[str, float | None] = {"up": None, "down": None}
        self.min_rate: dict[str, float | None] = {"up": None, "down": None}
        self.jobs = {"up": 0, "down": 0}

    def observe(self, direction: str, nbytes: int, seconds: float) -> None:
        if nbytes < self.min_bytes or seconds <= 0:
            return
        r = nbytes / seconds
        prev = self.rate[direction]
        self.rate[direction] = r if prev is None else prev + self.alpha * (r - prev)
        m = self.min_rate[direction]
        self.min_rate[direction] = r if m is None else min(m, r)
        self.jobs[direction] += 1

    def bps(self, direction: str) -> float | None:
        return self.rate[direction]

    def snapshot(self) -> dict:
        return {"bps": {d: (round(v) if v is not None else None) for d, v in self.rate.items()},
                "min_bps": {d: (round(v) if v is not None else None) for d, v in self.min_rate.items()},
                "jobs": dict(self.jobs), "min_bytes": self.min_bytes, "alpha": self.alpha}
