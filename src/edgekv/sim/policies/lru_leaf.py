"""LRU-leaf: the production baseline, and the number every policy must beat.

This is what vLLM's automatic prefix caching, SGLang's RadixAttention, LMCache and
Mooncake Store all actually ship. A policy that does not beat it has no deployment
argument regardless of what it beats in a paper.

Ported from third_party/agentic-kv-cache/src/replay.py's LRULeaf (MIT), including its
lazy-heap trick: entries are pushed on insert/touch/becomes-leaf and validated on pop
(stale if the block is gone, its timestamp moved, or it is no longer a leaf). That
keeps eviction O(log n) amortised, which matters at the 1,387-block median chains this
trace has.

ONE HEAP PER TIER, not one heap. Upstream needs only one because it has one pool. With
tiers, a single shared heap makes `select_victim(tier)` pop past every entry belonging
to another tier and re-push them all -- quadratic once a big slow tier fills up.
Measured before the fix: `lru_demote` on 1,228 requests took 106.5 s against
`lru_drop`'s 2.0 s, a 53x gap, with 1,042,928 demotions piling into a 512 GB DRAM tier
whose heap entries had to be scanned past on every HBM eviction. Per-tier heaps make
the two policies comparable in cost, which matters because E2 compares them.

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
        # tier name -> lazy LRU heap of (last_used, block_id)
        self.h: dict[str, list] = {}

    # --- lazy heaps, one per tier ---
    def _heap(self, tier: str) -> list:
        return self.h.setdefault(tier, [])

    def _push(self, cache, b) -> None:
        nd = cache.node.get(b)
        if nd is None:
            return
        heapq.heappush(self._heap(nd.tier), (nd.last, b))

    def on_insert(self, cache, b, t) -> None:
        self._push(cache, b)

    def on_touch(self, cache, b, t) -> None:
        if cache.is_leaf(b):
            self._push(cache, b)

    def on_becomes_leaf(self, cache, b) -> None:
        self._push(cache, b)

    def _valid(self, cache, last, b, tier: str) -> bool:
        """Stale if the block is gone, its timestamp moved, it left this tier, or it is
        no longer a leaf. The tier check is what lets entries be left behind harmlessly
        when a block moves: the new tier's heap gets a fresh entry via on_becomes_leaf.
        """
        nd = cache.node.get(b)
        return (nd is not None and nd.last == last
                and nd.tier == tier and cache.is_leaf(b))

    def sample_leaves(self, cache, k: int, tier: str | None = None) -> list:
        """The k least-recently-used valid leaves, left on the heap.

        Used by Belady as a candidate pool; exposed here so a subclass reuses the heaps
        without duplicating the staleness rules. With no `tier`, samples every tier.
        """
        tiers = [tier] if tier is not None else list(self.h)
        got = []
        for tn in tiers:
            heap, stash = self._heap(tn), []
            while heap and len(got) < k:
                last, b = heapq.heappop(heap)
                if not self._valid(cache, last, b, tn):
                    continue
                got.append(b)
                stash.append((last, b))
            for item in stash:
                heapq.heappush(heap, item)
        return got

    # --- the two decisions ---
    def select_victim(self, cache, tier: str, t: float):
        """Least-recently-used valid leaf in `tier`, from that tier's own heap."""
        heap = self._heap(tier)
        while heap:
            last, b = heapq.heappop(heap)
            if not self._valid(cache, last, b, tier):
                continue          # stale: dropped, touched, moved tier, or not a leaf
            heapq.heappush(heap, (last, b))   # stays a candidate until actually moved
            return b
        # Heap exhausted or wholly stale: linear scan, as upstream does, so a
        # pathological heap state cannot wedge the cache. O(resident), so it must stay
        # a last resort -- if this shows up hot, the push sites are missing a case.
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
