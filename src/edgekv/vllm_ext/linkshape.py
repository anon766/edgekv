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
