"""Online-updating return-time policy.

The policy builds its empirical gap distribution from calls that have completed in the
current replay. It never reads the current call's expected duration.

The profile is intentionally global: the simulator's policy callbacks do not include
tool names, so this small implementation does not pretend to distinguish tool classes.
For each stalled session, it estimates the conditional median remaining time from
historical and previously observed gaps longer than the current elapsed wait. On
eviction it considers the LRU leaf pool and evicts the leaf whose earliest holder is
predicted to return furthest in the future.
"""
from __future__ import annotations

import bisect
import math
import statistics

from .base import Decision
from .lru_leaf import LRULeafDrop


class TraceProfileReturnDrop(LRULeafDrop):
    """Evict contexts predicted to be needed furthest in the future.

    Completed stalls are added to the global and per-session empirical profiles for
    later calls in this replay. A session-specific profile is used after
    `min_session_samples`; before that, the combined history is used. With no usable
    observations yet, eviction ties fall back to the LRU ordering of the candidate leaves.
    """

    name = "trace-profile-return-drop"

    def __init__(self, pool: int = 64, min_session_samples: int = 3, sim=None):
        super().__init__(sim)
        self.pool = pool
        self.min_session_samples = min_session_samples
        self.gaps_all: list[float] = []
        self.gaps_by_session: dict = {}
        self.stall_start: dict = {}
        self.predicted_duration: dict = {}
        self.n_predictions = 0
        self.abs_log_error_sum = 0.0
        self.evicted_stalled = 0
        self.evicted_active = 0
        self.n_victims = 0

    def _source(self, session_id) -> list[float]:
        own = self.gaps_by_session.get(session_id, ())
        if len(own) >= self.min_session_samples:
            return own
        return self.gaps_all

    def _remaining(self, session_id, elapsed: float) -> float | None:
        """Median observed remaining gap, conditional on not returning yet."""
        source = self._source(session_id)
        if not source:
            return None
        i = bisect.bisect_right(source, max(0.0, elapsed))
        tail_count = len(source) - i
        if tail_count:
            # `source` is sorted, so its tail median is an indexed lookup rather than
            # a copy-and-sort on every candidate block.
            median = source[i + tail_count // 2]
            return max(0.0, float(median) - elapsed)
        # The call has already lasted longer than every observed example. Treat the
        # tail as uncertain and allow one longest observed interval from now.
        return float(source[-1])

    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        # Deliberately ignore expected_duration: only prior/completed observations train us.
        self.stall_start[session_id] = t
        self.predicted_duration[session_id] = self._remaining(session_id, 0.0)

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        started = self.stall_start.pop(session_id, None)
        predicted = self.predicted_duration.pop(session_id, None)
        if started is None:
            return
        actual = max(0.0, t - started)
        if predicted is not None and predicted > 0.0 and actual > 0.0:
            self.n_predictions += 1
            self.abs_log_error_sum += abs(math.log(predicted / actual))
        bisect.insort(self.gaps_all, actual)
        bisect.insort(self.gaps_by_session.setdefault(session_id, []), actual)

    def _return_time(self, session_id, t: float) -> float:
        started = self.stall_start.get(session_id)
        if started is None:
            return t  # active session: its context may be needed now
        elapsed = max(0.0, t - started)
        remaining = self._remaining(session_id, elapsed)
        return t if remaining is None else t + remaining

    def _key(self, cache, block, t: float) -> float:
        owners = cache.node[block].sess
        if not owners:
            return t  # no active owner: keep it in the LRU tie-break group
        # Shared context is useful as soon as its earliest holder returns.
        return min(self._return_time(sid, t) for sid in owners)

    def select_victim(self, cache, tier: str, t: float):
        candidates = self.sample_leaves(cache, self.pool, tier=tier)
        if not candidates:
            return super().select_victim(cache, tier, t)
        victim = max(candidates, key=lambda block: self._key(cache, block, t))
        self.n_victims += 1
        if any(sid in self.stall_start for sid in cache.node[victim].sess):
            self.evicted_stalled += 1
        else:
            self.evicted_active += 1
        return victim

    def place(self, cache, block, t: float, stack) -> Decision:
        return Decision("drop")

    def summary(self) -> dict:
        n = self.n_predictions
        return {
            "observed_gaps": len(self.gaps_all),
            "median_gap_s": statistics.median(self.gaps_all) if self.gaps_all else None,
            "predictions": n,
            "mean_abs_log_error": self.abs_log_error_sum / n if n else None,
            "victims": self.n_victims,
            "evicted_stalled": self.evicted_stalled,
            "evicted_active": self.evicted_active,
        }
