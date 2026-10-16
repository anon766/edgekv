"""Mechanism proxy for Continuum / "CacheTTL" (arXiv 2511.02230; vllm-continuum preview).
NOT Continuum: a proxy of its retention rule on this engine, labelled as such everywhere.

What the paper does (docs/02-sota-matrix.md row, verified 2026-10-13): when a request
finishes and the agent goes off to run a tool, its KV is PINNED in GPU memory so the
follow-up request finds it resident; the pin carries a TTL chosen from the per-tool
duration distribution (benefit of a hit against the memory-time the pin costs); TTL
expiry evicts, which bounds the waiting. Premise stated by the paper: most tool calls
finish faster than a human reply in a chatbot. The public fork pins only when the
expected tool time is <= `FIXED_THRESHOLD_CONTINUUM = 2.0 s` (docs/04-experiment-log.md,
2026-10-14 reading).

How it maps onto this engine:

  pin             -> on `on_tool_call_start` the session is given a deadline t + TTL. While
                     a session is pinned, `select_victim` never returns a block it holds.
                     The engine's own `cache.pinned` protects the chain being served; this
                     policy keeps its own table so the two never collide.
  TTL             -> `ttl_s` fixed (2 s = the fork's threshold, read as "hold through calls
                     up to 2 s"; 300 s = the five-minute TTL assumption A2 names), or
                     "learned": the p90 of the gaps observed so far in this run once 50 have
                     been seen (2 s before that). The learned arm is what "re-fit the TTL
                     to the lab's own tool CDF" gives.
  unpin           -> when the session returns (`on_tool_call_end`) or lazily when its
                     deadline has passed. Expired pins are counted: they held memory and
                     bought nothing.
  memory full     -> when every leaf in the tier is pinned, `select_victim` returns None;
                     the engine then records the insert as `blocked` (the admitted prefix
                     stays, the rest is not retained). That is the cost of pinned memory
                     nobody can use, which Continuum's TTL exists to bound.
  eviction order  -> among unpinned leaves, LRU (vLLM's default), as the fork does.

Not expressed: Continuum's program-level FCFS scheduling (the engine has no scheduler in
the run; T4's GPU queue is a post-pass), and per-tool TTLs (AgentX carries no tool names,
so the learned TTL is one distribution for all calls).
"""
from __future__ import annotations

import bisect

from .base import Decision
from .lru_leaf import LRULeafDrop

FORK_THRESHOLD_S = 2.0          # vllm-continuum FIXED_THRESHOLD_CONTINUUM
LEARN_MIN_SAMPLES = 50
LEARN_QUANTILE = 0.90


class PinTTL(LRULeafDrop):
    """Pin a stalled session's KV for a TTL; LRU among what is not pinned."""

    def __init__(self, ttl_s: float | str = FORK_THRESHOLD_S, pool: int = 64, sim=None):
        super().__init__(sim)
        self.ttl_fixed = None if ttl_s == "learned" else float(ttl_s)
        self.name = "pin-ttl-learned" if self.ttl_fixed is None else f"pin-ttl-{ttl_s:g}s"
        self.pool = pool
        self.pin_until: dict = {}        # sid -> deadline
        self.stall_start: dict = {}      # sid -> t
        self.pin_blocks: dict = {}       # sid -> blocks held when pinned (for byte-seconds)
        self.gaps: list[float] = []      # sorted observed gaps (learned TTL)
        # stats
        self.pins = 0
        self.pins_honoured = 0           # session returned before the deadline
        self.pins_expired = 0            # deadline passed first: memory held for nothing
        self.pinned_block_seconds = 0.0
        self.pinned_block_seconds_wasted = 0.0
        self.victim_calls = 0
        self.all_pinned_returns = 0      # select_victim found nothing evictable
        self._none_until = -1.0          # cached "everything is pinned" verdict valid until this t

    # --- TTL ---------------------------------------------------------------
    def ttl(self) -> float:
        if self.ttl_fixed is not None:
            return self.ttl_fixed
        if len(self.gaps) < LEARN_MIN_SAMPLES:
            return FORK_THRESHOLD_S
        return self.gaps[min(len(self.gaps) - 1, int(LEARN_QUANTILE * len(self.gaps)))]

    # --- stalls -------------------------------------------------------------
    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        # `expected_duration` is deliberately ignored: the TTL comes from the rule, not the oracle.
        self.stall_start[session_id] = t
        ttl = self.ttl()
        if ttl > 0:
            self.pin_until[session_id] = t + ttl
            chain = cache.last_chain.get(session_id)
            self.pin_blocks[session_id] = len(chain) if chain else 0
            self.pins += 1
            self._none_until = -1.0      # a new pin cannot make more evictable, but keep the verdict honest

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        t0 = self.stall_start.pop(session_id, None)
        if t0 is not None:
            bisect.insort(self.gaps, max(0.0, t - t0))
        deadline = self.pin_until.pop(session_id, None)
        if deadline is not None and t0 is not None:
            nb = self.pin_blocks.pop(session_id, 0)
            held = min(t, deadline) - t0
            self.pinned_block_seconds += nb * max(0.0, held)
            if t <= deadline:
                self.pins_honoured += 1
            else:
                self.pins_expired += 1
                self.pinned_block_seconds_wasted += nb * max(0.0, held)
        self._none_until = -1.0          # this session's blocks are evictable again

    # --- victim selection ---------------------------------------------------
    def _pinned(self, cache, b, t: float) -> bool:
        nd = cache.node.get(b)
        if nd is None or not nd.sess:
            return False
        for s in nd.sess:
            d = self.pin_until.get(s)
            if d is None:
                continue
            if d > t:
                return True
            # lazy expiry: the deadline passed without a return
            self.pin_until.pop(s, None)
            self.pins_expired += 1
            nb = self.pin_blocks.pop(s, 0)
            t0 = self.stall_start.get(s, d)
            self.pinned_block_seconds += nb * max(0.0, d - t0)
            self.pinned_block_seconds_wasted += nb * max(0.0, d - t0)
        return False

    def select_victim(self, cache, tier: str, t: float):
        self.victim_calls += 1
        if t < self._none_until:
            self.all_pinned_returns += 1
            return None
        pool = self.sample_leaves(cache, self.pool, tier=tier)
        for b in pool:
            if not self._pinned(cache, b, t):
                return b
        # the LRU pool is all pinned: scan every leaf in the tier once
        for b, nd in cache.node.items():
            if nd.tier == tier and cache.is_leaf(b) and not self._pinned(cache, b, t):
                return b
        # nothing evictable until the earliest pin expires or a session returns
        live = [d for d in self.pin_until.values() if d > t]
        self._none_until = min(live) if live else t
        self.all_pinned_returns += 1
        return None

    def place(self, cache, block, t: float, stack) -> Decision:
        return Decision("drop")

    def summary(self) -> dict:
        return {"pins": self.pins, "pins_honoured": self.pins_honoured, "pins_expired": self.pins_expired,
                "pinned_block_seconds": self.pinned_block_seconds,
                "pinned_block_seconds_wasted": self.pinned_block_seconds_wasted,
                "victim_calls": self.victim_calls, "all_pinned_returns": self.all_pinned_returns,
                "ttl_s_final": self.ttl(), "learned_gaps": len(self.gaps)}
