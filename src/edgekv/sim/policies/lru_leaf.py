"""LRU-leaf: the production baseline, and the number every policy must beat.

This is what vLLM's automatic prefix caching, SGLang's RadixAttention, LMCache and
Mooncake Store all actually ship. A policy that does not beat it has no deployment
argument regardless of what it beats in a paper.

Ported from third_party/agentic-kv-cache/src/replay.py's LRULeaf (MIT), including its
lazy-heap trick: entries are pushed on insert/touch/becomes-leaf and validated on pop
(stale if the block is gone, its timestamp moved, or it is no longer a leaf). That
keeps eviction O(log n) amortised, which matters at the 1,387-block median chains this
trace has.

TWO VARIANTS, and the difference is the point of the project:

  * `LRULeafDrop` -- evict outright, exactly as upstream and as production does.
    This is the faithful baseline; `server_only` results must match E0.
  * `LRULeafDemote` -- spill to the next tier down instead, dropping only from the
    bottom. This is the "obvious" tiering baseline, and on the measured link it is the
    one that should lose badly (prediction P5): a demotion across a 74.7 Mb/s link
    costs far more than re-prefilling. Having both makes that comparison direct rather
    than argued.
"""
from __future__ import annotations

import heapq

from .base import Decision, Policy


class LRULeafDrop(Policy):
    name = "LRU-leaf"

    def __init__(self, sim=None):
        self.h: list = []

    # --- lazy heap ---
    def _push(self, cache, b) -> None:
        heapq.heappush(self.h, (cache.node[b].last, b))

    def on_insert(self, cache, b, t) -> None:
        self._push(cache, b)

    def on_touch(self, cache, b, t) -> None:
        if cache.is_leaf(b):
            self._push(cache, b)

    def on_becomes_leaf(self, cache, b) -> None:
        self._push(cache, b)

    def _valid(self, cache, last, b) -> bool:
        nd = cache.node.get(b)
        return nd is not None and nd.last == last and cache.is_leaf(b)

    def sample_leaves(self, cache, k: int) -> list:
        """The k least-recently-used valid leaves, left on the heap.

        Used by Belady as a candidate pool; exposed here so a subclass can reuse the
        heap without duplicating the staleness rules.
        """
        got, stash = [], []
        while self.h and len(got) < k:
            last, b = heapq.heappop(self.h)
            if not self._valid(cache, last, b):
                continue
            got.append(b)
            stash.append((last, b))
        for item in stash:
            heapq.heappush(self.h, item)
        return got

    # --- the two decisions ---
    def select_victim(self, cache, tier: str, t: float):
        """Least-recently-used valid leaf *in this tier*.

        Blocks popped while scanning for the right tier are re-pushed, so a tier under
        pressure does not consume another tier's heap entries.
        """
        stash, victim = [], None
        while self.h:
            last, b = heapq.heappop(self.h)
            if not self._valid(cache, last, b):
                continue
            if cache.node[b].tier == tier:
                victim = b
                stash.append((last, b))   # stays a candidate until actually moved
                break
            stash.append((last, b))
        for item in stash:
            heapq.heappush(self.h, item)
        if victim is not None:
            return victim
        # Heap exhausted or all entries stale: fall back to a linear scan, as upstream
        # does, so a pathological heap state cannot wedge the cache.
        for b, nd in cache.node.items():
            if nd.tier == tier and cache.is_leaf(b):
                return b
        return None

    def place(self, cache, block, t: float, stack) -> Decision:
        return Decision("drop")


class LRULeafDemote(LRULeafDrop):
    """Same victim choice; spill instead of dropping. Drops only from the bottom tier."""

    name = "LRU-leaf+demote"

    def place(self, cache, block, t: float, stack) -> Decision:
        cur = cache.node[block].tier
        names = cache.tier_names
        i = names.index(cur)
        if i + 1 < len(names):
            return Decision("demote", names[i + 1])
        return Decision("drop")
