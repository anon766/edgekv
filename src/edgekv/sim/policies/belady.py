"""Belady-leaf: the offline reference bound.

Evicts the leaf whose next use is furthest in the future. Unimplementable in practice
-- it reads the future -- so it is not a competitor. It answers a different and
necessary question: **how much is there to win at all?**

That matters twice over for this project. Prediction P4 is about the gap-to-Belady
being larger in the edge regime than in `server_only`; and falsification criterion F3
says that if the gap is under ~1 point of hit rate then no policy can help much and
Phase II should be redirected away from eviction entirely. Without this bound we could
spend Phase II optimising something already saturated.

NOT TRUE OPTIMAL, and the distinction is worth keeping straight in the write-up.
Optimal eviction under *variable* costs -- which is our case, since a block's cost
depends on its tier -- is NP-hard. Furthest-next-use over leaves is the standard
practical reference bound. Ported from upstream's Belady (MIT), which says the same.
"""
from __future__ import annotations

import collections

from .base import Decision
from .lru_leaf import LRULeafDrop

INF = float("inf")


class BeladyLeaf(LRULeafDrop):
    name = "Belady-leaf (offline)"

    def __init__(self, next_uses: dict[int, list[int]], sim=None):
        """`next_uses` maps block id -> sorted list of the step indices it is used at.

        Build it with `next_use_index()` below, from the same event list the engine
        will replay. Using a different one would quietly give the oracle a different
        future from the one it is predicting.
        """
        super().__init__()
        self.nxt = next_uses
        self.ptr: dict[int, int] = collections.defaultdict(int)

    def _next_use(self, b, step: int) -> float:
        lst = self.nxt.get(b)
        if not lst:
            return INF
        i = self.ptr[b]
        while i < len(lst) and lst[i] <= step:
            i += 1
        self.ptr[b] = i
        return lst[i] if i < len(lst) else INF

    def select_victim(self, cache, tier: str, t: float, k: int = 256):
        """Furthest next use among the k LRU leaves in this tier.

        Sampling rather than scanning every leaf: upstream does the same, and an exact
        scan is O(resident) per eviction, which dominates the run at these chain
        lengths.

        Reads `cache.step`, NOT `t`. `t` is wall-clock seconds; "furthest next use" is
        a statement about position in the event list. Using seconds here would compare
        a timestamp against an index and silently rank by nothing meaningful.
        """
        pool = self.sample_leaves(cache, k, tier=tier)
        if not pool:
            return super().select_victim(cache, tier, t)
        best, best_v = None, -1.0
        for b in pool:
            v = self._next_use(b, cache.step)
            if v > best_v:
                best, best_v = b, v
            if v == INF:
                break      # nothing is further away than never
        return best

    def place(self, cache, block, t: float, stack) -> Decision:
        return Decision("drop")


def next_use_index(events) -> dict[int, list[int]]:
    """block id -> sorted step indices at which it is referenced.

    `events` is the engine's event list; step index is position in it, so the oracle's
    notion of "the future" is exactly the replay order.
    """
    idx: dict[int, list[int]] = collections.defaultdict(list)
    for step, ev in enumerate(events):
        for b in ev[2]:
            idx[b].append(step)
    return idx


class BeladyLeafTraceOrder(BeladyLeaf):
    """Belady over a NOMINAL event order, for the closed-loop engine (E5, 2026-10-28).

    In a closed loop the realised order of requests depends on the policy's own decisions, so no
    static `next_uses` is the true future, and `BeladyLeaf._next_use`'s advancing pointer would
    skip real uses when `cache.step` goes backwards. This variant looks the next use up with a
    stateless bisect against the schedule's nominal order (every TTFT zero). It is an
    APPROXIMATE furthest-next-use reference, labelled as such everywhere -- not a bound on either
    completion objective (it minimises misses in a different order, and it never offloads).
    """

    name = "Belady-leaf (trace order, approx)"

    def _next_use(self, b, step: int) -> float:
        import bisect
        lst = self.nxt.get(b)
        if not lst:
            return INF
        i = bisect.bisect_right(lst, step)
        return lst[i] if i < len(lst) else INF
