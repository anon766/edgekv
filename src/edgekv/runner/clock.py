"""One global time-compression factor.

A 100-cycle battery round is about four days of physical time. The runner compresses the
*instrument waits* by K while every LLM call, grammar compile and HTTP round trip runs at real
speed. Both clocks are recorded on every event:

    physical seconds  = K * (wall seconds since t0)

Why ONE global K and not per-session clocks that keep LLM latency unscaled: the cache sees the
interleaving of sessions, and a uniform K preserves that interleaving exactly. The price, stated
on every result: in physical units an LLM call of L wall seconds appears as K*L, so a stall gap
reconstructed as t_next - (t + api) with api = L (real) is overestimated by (K-1)*L. The guard
below keeps that small: K * (p95 LLM latency) must stay under 5 % of the median instrument gap.

Anything time-thresholded that is handed to a serving engine (a TTL, an estimated stall) must be
passed in COMPRESSED units (seconds / K); the manifest records K so nothing is silently mixed.
"""
from __future__ import annotations

import asyncio
import time


class CampaignClock:
    def __init__(self, K: float = 1.0, t0_wall: float | None = None):
        if K <= 0:
            raise ValueError("K must be positive")
        self.K = float(K)
        self.t0 = time.time() if t0_wall is None else float(t0_wall)

    def wall(self) -> float:
        return time.time()

    def phys(self) -> float:
        """Physical seconds elapsed since t0."""
        return self.K * (time.time() - self.t0)

    def phys_of(self, wall_ts: float) -> float:
        return self.K * (wall_ts - self.t0)

    def compressed(self, d_phys: float) -> float:
        """Wall seconds that `d_phys` physical seconds take under this K."""
        return d_phys / self.K

    async def sleep_physical(self, d_phys: float) -> float:
        """Sleep `d_phys` physical seconds (= d_phys / K wall). Returns wall seconds slept."""
        if d_phys <= 0:
            return 0.0
        t = time.time()
        await asyncio.sleep(d_phys / self.K)
        return time.time() - t

    def check_guard(self, llm_latency_p95_s: float, median_gap_phys_s: float, frac: float = 0.05) -> None:
        """Raise if LLM latency under compression would distort the gaps by more than `frac`."""
        if median_gap_phys_s <= 0:
            return
        distortion = self.K * llm_latency_p95_s / median_gap_phys_s
        if distortion > frac:
            raise ValueError(
                f"K={self.K:g} with p95 LLM latency {llm_latency_p95_s:.2f} s distorts the median "
                f"gap ({median_gap_phys_s:.0f} s physical) by {100*distortion:.1f} % > {100*frac:.0f} %; "
                f"lower K to <= {frac * median_gap_phys_s / max(llm_latency_p95_s, 1e-9):.0f}")
