"""Mechanism proxies for the edge regime. NONE of these is a named SOTA system.

The control gate in docs/02-sota-matrix.md says a reimplemented policy may not be
called TokenCake / CacheScout / CacheTTL until it reproduces that paper's headline
number in `server_only`. These classes do not claim that. Each isolates ONE mechanism
the hypothesis is about, so that a failure can be attributed to the mechanism rather
than to a reimplementation:

  LRULeafDemoteLocal   demote within the host, never across the link. Candidate
                       improvement #1: the cheapest possible "edge-aware" rule.
  LRULeafCostAware     demote across the link only when fetching this prefix back is
                       estimated cheaper than re-prefilling it, given the link's
                       current backlog. Candidate improvement #2: the rule M1 implies.
  StallOffload(T)      when a session stalls on a tool call expected to last >= T,
                       push its fast-tier blocks across the link to free the device,
                       and pay to fetch them back when it returns. This is the
                       mechanism class TokenCake's temporal scheduler and CacheTTL's
                       TTL eviction belong to (offload during stalls, assumption
                       A1 + A2). Runs with ORACLE stall durations -- the most
                       favourable case for the mechanism, so a loss is not an artefact
                       of bad prediction.
"""
from __future__ import annotations

from ..cost import recompute_time
from .base import Decision
from .lru_leaf import LRULeafDemote, LRULeafDrop


class LRULeafDemoteLocal(LRULeafDemote):
    """Spill down the LOCAL hierarchy only; drop at the host boundary."""

    name = "LRU-leaf+demote-local"

    def place(self, cache, block, t: float, stack) -> Decision:
        cur = cache.node[block].tier
        names = cache.tier_names
        i = names.index(cur)
        if i + 1 < len(names) and not stack.crosses_link(cur, names[i + 1]):
            return Decision("demote", names[i + 1])
        return Decision("drop")


class LRULeafCostAware(LRULeafDemote):
    """Demote across the link only if the round trip is expected to beat recompute.

    For a victim at depth d (so its prefix is d+1 blocks), compare

        offload + fetch  =  backlog_up + move(block, cur->dst)          [write-back]
                          + backlog_down + move(prefix, dst->fast)       [fetch back]
        recompute        =  prefill((d+1) * tokens_per_block)

    and demote only when the first is smaller. The prefix is what a hit would need
    back; the single block is what this eviction has to push out. Backlogs come from
    the live link queue, so the rule is link-state-aware, not just link-speed-aware.
    Local demotions (no link) are always taken, as LRULeafDemote does.
    """

    name = "LRU-leaf+cost-aware"

    def __init__(self, sim=None):
        super().__init__(sim)
        self.stack = None
        self.calib = None
        self.device = "server_gpu"
        self.tpb = 64
        self.block_bytes = 0.0
        self.recompute_scale = 1.0
        self.declined = 0

    def bind(self, stack, calib, device, tpb, block_bytes, recompute_scale=1.0) -> None:
        self.stack, self.calib, self.device = stack, calib, device
        self.tpb, self.block_bytes, self.recompute_scale = tpb, block_bytes, recompute_scale

    def place(self, cache, block, t: float, stack) -> Decision:
        cur = cache.node[block].tier
        names = cache.tier_names
        i = names.index(cur)
        if i + 1 >= len(names):
            return Decision("drop")
        dst = names[i + 1]
        if not stack.crosses_link(cur, dst):
            return Decision("demote", dst)
        nd = cache.node[block]
        prefix_bytes = (nd.depth + 1) * self.block_bytes
        fast = names[0]
        offload = stack.link_backlog("up", t) + stack.move_time(self.block_bytes, cur, dst)
        fetch = stack.link_backlog("down", t) + stack.move_time(prefix_bytes, dst, fast)
        recompute = self.recompute_scale * recompute_time(
            (nd.depth + 1) * self.tpb, self.device, self.calib)
        if offload + fetch < recompute:
            return Decision("demote", dst)
        self.declined += 1
        return Decision("drop")


class StallOffload(LRULeafDrop):
    """Offload a stalled session's device-resident KV across the link when the stall
    is expected to last at least `threshold_s`. Under capacity pressure behaves as
    LRU-leaf (drop). Fetch-back is on demand, paid by the returning request.

    Needs `expected_duration`; with None (no oracle) it never fires and is exactly
    LRU-leaf, which is the right null behaviour for a mechanism that cannot see the
    stall.
    """

    def __init__(self, threshold_s: float = 300.0, sim=None):
        super().__init__(sim)
        self.threshold_s = threshold_s
        self.name = f"stall-offload({int(threshold_s)}s)"
        self.offloaded_blocks = 0
        self.fired = 0

    @staticmethod
    def _target(cache, stack) -> str | None:
        """First tier on the other host; failing that, the next tier down."""
        names = cache.tier_names
        fast_side = stack.tiers[0].side
        for tname in names[1:]:
            if stack.tiers[stack.index(tname)].side != fast_side:
                return tname
        return names[1] if len(names) > 1 else None

    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        if expected_duration is None or expected_duration < self.threshold_s:
            return
        chain = cache.last_chain.get(session_id)
        if not chain:
            return
        dst = self._target(cache, cache.stack)
        if dst is None:
            return
        fast = cache.tier_names[0]
        self.fired += 1
        # Leaf-first: walk the chain from its end so each block is a leaf in the fast
        # tier when it is moved (per-tier leaf rule, radix.py docstring).
        for b in reversed(chain):
            nd = cache.node.get(b)
            if nd is None or nd.tier != fast or not cache.is_leaf(b):
                continue
            cache.demote(b, dst, t)
            self.offloaded_blocks += 1
        cache._make_room(dst, t)


class StallOffloadAmortized(StallOffload):
    """The most favourable form of the offload-during-stalls mechanism we can give it:

      * offload a stalled session's device-resident KV only if the (oracle) stall is at
        least `k` times the UNLOADED round trip for those bytes (write-back + fetch), i.e.
        only when A2 -- "the stall amortises the round trip" -- holds for that session;
      * prefetch the KV back just in time: the fetch is issued at (return time −
        unloaded fetch time), with oracle knowledge of the return time, so on an idle
        link the returning request waits for nothing.

    What it still cannot see is the AGGREGATE link: each decision is per session and
    unloaded, exactly as a per-request amortisation argument is. If this loses, the
    mechanism loses because of link capacity, not because of a crude trigger.
    """

    def __init__(self, k: float = 2.0, prefetch: bool = True, sim=None):
        super().__init__(threshold_s=0.0, sim=sim)
        self.k = k
        self.prefetch = prefetch
        self.name = f"stall-offload(amortised×{k:g}{',JIT-prefetch' if prefetch else ''})"
        self.issue_at: dict = {}
        self.skipped_short = 0

    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        if expected_duration is None:
            return
        chain = cache.last_chain.get(session_id)
        if not chain:
            return
        stack = cache.stack
        dst = self._target(cache, stack)
        if dst is None:
            return
        fast = cache.tier_names[0]
        nbytes = cache.chain_blocks_in(chain, fast) * cache.block_bytes
        if nbytes <= 0:
            return
        round_trip = stack.move_time(nbytes, fast, dst) + stack.move_time(nbytes, dst, fast)
        if expected_duration < self.k * round_trip:
            self.skipped_short += 1
            return
        self.fired += 1
        for b in reversed(chain):
            nd = cache.node.get(b)
            if nd is None or nd.tier != fast or not cache.is_leaf(b):
                continue
            cache.demote(b, dst, t)
            self.offloaded_blocks += 1
        cache._make_room(dst, t)
        if self.prefetch:
            fetch = stack.move_time(nbytes, dst, fast)
            self.issue_at[session_id] = max(t, t + expected_duration - fetch)

    def prefetch_issue_time(self, cache, session_id, t: float) -> float:
        return self.issue_at.pop(session_id, t)
