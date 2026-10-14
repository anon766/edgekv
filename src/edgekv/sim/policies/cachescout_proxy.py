"""Mechanism proxy for CacheScout (arXiv 2608.14624; code not released). NOT CacheScout.

What the paper does (abstract re-read 2026-10-14; mechanism details as recorded in
docs/16-evidence-inventory.md §1.1 from the 2026-10-13 reading): learn agent execution
transitions ONLINE (no workflow graph, no offline training); score resident KV by
survival probability x recency x size and evict the lowest; prefetch the NEXT agent's
anchor (its system prompt / shared prefix) from the CPU tier (LMCache) with a 1-token
request so it is resident before the handoff; everything off the serving critical path.
Evaluated on multi-agent workflows (AutoGen inter-turn gaps ~0.3 s); headline +10-18 pt hit
rate, -18-45 % mean TTFT.

How it maps onto this trace (one agent per session, tool calls between its own turns):

  transition      -> the session's own return after its tool call. There is no second agent
                     to hand off to, so the learned "next agent" is always "this session,
                     after a gap"; what is learned online is the GAP distribution, per
                     session (when it has >= `min_samples` observed gaps) and globally.
  survival        -> P(the session returns within the next `horizon` | it has been away for
                     `elapsed`), from the learned empirical gap CDF (conditional tail).
                     `horizon` = the current global median gap unless fixed.
  recency         -> 1 / (1 + elapsed / horizon): the longer away, the lower.
  size            -> 1 / (1 + session_blocks / mean_session_blocks): bigger contexts are
                     cheaper to evict per freed byte, as a size-aware score prefers.
  score(block)    -> max over the sessions holding the block of survival x recency x size;
                     a block held by no stalled session (already returned, or orphan)
                     scores 1.0 x recency-of-last-touch (plain LRU behaviour).
  eviction        -> among the `pool` least-recently-used valid leaves of the tier, evict
                     the lowest score (leaf-first keeps the radix invariant).
  prefetch        -> when a session stalls, predict its return at t + median learned gap
                     (per-session if available, else global) and issue the fetch of its
                     demoted blocks at (predicted return - unloaded fetch time). The engine
                     consults `prefetch_issue_time` when the returning request needs blocks
                     from a lower tier, so an early prediction costs residency/bandwidth and
                     a late one gives nothing. LEARNED, never oracle: `expected_duration`
                     is ignored even when the engine passes it.
  CPU tier        -> `SurvivalLocalPrefetch` demotes within the host only (LMCache's CPU
                     tier is local); `SurvivalDemotePrefetch` also crosses the link (what
                     the same mechanism does if the lower tier is remote); `SurvivalDrop`
                     is the eviction score alone, no lower tier, no prefetch.

What cannot be expressed on this trace, and is therefore NOT evaluated: multi-agent
handoff (the transition graph collapses to one self-edge per session); anchor sharing
across agents (sessions here share no prefix under E2's per-session namespace); the
1-token-request implementation detail (prefetch is a tier move in the engine).
"""
from __future__ import annotations

import bisect
import statistics

from .base import Decision
from .lru_leaf import LRULeafDrop


class _GapModel:
    """Online empirical gap distribution, per session and global."""

    def __init__(self, min_samples: int = 3):
        self.min_samples = min_samples
        self.global_gaps: list[float] = []      # sorted
        self.session_gaps: dict = {}            # sid -> sorted list

    def observe(self, sid, gap: float) -> None:
        bisect.insort(self.global_gaps, gap)
        bisect.insort(self.session_gaps.setdefault(sid, []), gap)

    def _source(self, sid) -> list[float]:
        s = self.session_gaps.get(sid)
        if s is not None and len(s) >= self.min_samples:
            return s
        return self.global_gaps

    def median(self, sid=None) -> float | None:
        src = self._source(sid) if sid is not None else self.global_gaps
        return statistics.median(src) if src else None

    def survival(self, sid, elapsed: float, horizon: float) -> float:
        """P(gap <= elapsed + horizon | gap > elapsed) from the empirical CDF."""
        src = self._source(sid)
        n = len(src)
        if n == 0:
            return 0.5                          # nothing learned yet: indifferent
        i_e = bisect.bisect_right(src, elapsed)
        i_h = bisect.bisect_right(src, elapsed + horizon)
        tail = n - i_e
        if tail <= 0:
            return 1.0 / (n + 1)                # already longer than anything seen: unlikely soon
        return (i_h - i_e) / tail


class SurvivalDrop(LRULeafDrop):
    """Survival x recency x size eviction among the LRU candidate pool; drop (no lower tier)."""

    name = "survival-score"

    def __init__(self, pool: int = 64, horizon_s: float | None = None, min_samples: int = 3, sim=None):
        super().__init__(sim)
        self.pool = pool
        self.horizon_fixed = horizon_s
        self.model = _GapModel(min_samples)
        self.stalled: dict = {}        # sid -> stall start t
        self.n_blocks: dict = {}       # sid -> blocks in its last chain
        self.evicted_stalled = 0
        self.evicted_idle = 0
        self.n_victims = 0

    # --- learning -------------------------------------------------------
    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        # `expected_duration` is deliberately ignored: the model is learned, never oracle.
        self.stalled[session_id] = t
        chain = cache.last_chain.get(session_id)
        if chain:
            self.n_blocks[session_id] = len(chain)

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        t0 = self.stalled.pop(session_id, None)
        if t0 is not None:
            self.model.observe(session_id, max(0.0, t - t0))

    # --- scoring ----------------------------------------------------------
    def _horizon(self) -> float:
        if self.horizon_fixed:
            return self.horizon_fixed
        m = self.model.median()
        return m if m else 60.0

    def _session_score(self, sid, t: float, h: float, mean_blocks: float) -> float:
        t0 = self.stalled.get(sid)
        if t0 is None:
            return 1.0                          # active or just returned: keep
        elapsed = max(0.0, t - t0)
        surv = self.model.survival(sid, elapsed, h)
        rec = 1.0 / (1.0 + elapsed / h)
        size = 1.0 / (1.0 + self.n_blocks.get(sid, 0) / max(1.0, mean_blocks))
        return surv * rec * size

    def _score(self, cache, b, t: float, h: float, mean_blocks: float) -> float:
        nd = cache.node[b]
        if not nd.sess:
            return 1.0 / (1.0 + max(0.0, t - nd.last) / h) * 0.5
        return max(self._session_score(s, t, h, mean_blocks) for s in nd.sess)

    def select_victim(self, cache, tier: str, t: float):
        cands = self.sample_leaves(cache, self.pool, tier)
        if not cands:
            return super().select_victim(cache, tier, t)
        h = self._horizon()
        mean_blocks = (sum(self.n_blocks.values()) / len(self.n_blocks)) if self.n_blocks else 1.0
        best, best_s = None, None
        for b in cands:
            s = self._score(cache, b, t, h, mean_blocks)
            if best_s is None or s < best_s:
                best, best_s = b, s
        self.n_victims += 1
        if any(s in self.stalled for s in cache.node[best].sess):
            self.evicted_stalled += 1
        else:
            self.evicted_idle += 1
        return best

    def place(self, cache, block, t: float, stack) -> Decision:
        return Decision("drop")

    def summary(self) -> dict:
        return {"victims": self.n_victims, "evicted_stalled": self.evicted_stalled, "evicted_idle": self.evicted_idle,
                "learned_gaps": len(self.model.global_gaps), "median_gap_s": self.model.median()}


class SurvivalLocalPrefetch(SurvivalDrop):
    """Survival-scored eviction, demote within the host (LMCache CPU tier analogue), and
    LEARNED just-in-time prefetch of a stalled session's demoted blocks."""

    name = "survival-score+local+learned-prefetch"

    def __init__(self, pool: int = 64, horizon_s: float | None = None, min_samples: int = 3,
                 prefetch: bool = True, cross_link: bool = False, sim=None):
        super().__init__(pool, horizon_s, min_samples, sim)
        self.prefetch = prefetch
        self.cross_link = cross_link
        self.name = (f"survival-score+{'demote' if cross_link else 'local'}"
                     f"{'+learned-prefetch' if prefetch else ''}")
        self.predicted: dict = {}      # sid -> (predicted return t, issue t)
        self.pf_early = self.pf_late = self.pf_none = 0
        self.pf_err_s: list[float] = []

    def place(self, cache, block, t: float, stack) -> Decision:
        cur = cache.node[block].tier
        names = cache.tier_names
        i = names.index(cur)
        if i + 1 >= len(names):
            return Decision("drop")
        dst = names[i + 1]
        if not self.cross_link and stack.crosses_link(cur, dst):
            return Decision("drop")
        return Decision("demote", dst)

    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        super().on_tool_call_start(cache, session_id, t, expected_duration)
        if not self.prefetch:
            return
        pred = self.model.median(session_id)
        if pred is None:
            self.pf_none += 1
            return
        chain = cache.last_chain.get(session_id)
        if not chain:
            return
        stack = cache.stack
        fast = cache.tier_names[0]
        # unloaded fetch time of whatever is NOT in the fast tier now (what the prefetch moves)
        low = [b for b in chain if cache.node.get(b) is not None and cache.node[b].tier != fast]
        nbytes = len(low) * cache.block_bytes
        fetch = 0.0
        if low:
            src = cache.node[low[0]].tier
            fetch = stack.move_time(nbytes, src, fast)
        self.predicted[session_id] = (t + pred, max(t, t + pred - fetch))

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        p = self.predicted.pop(session_id, None)
        if p is not None:
            err = p[0] - t
            self.pf_err_s.append(err)
            if err > 0:
                self.pf_late += 1       # predicted a later return than happened
            else:
                self.pf_early += 1
        super().on_tool_call_end(cache, session_id, t)

    def prefetch_issue_time(self, cache, session_id, t: float) -> float:
        # consulted by the engine when the returning request needs lower-tier blocks; the
        # prediction stays until on_tool_call_end scores it
        p = self.predicted.get(session_id)
        return p[1] if p is not None else t

    def summary(self) -> dict:
        d = super().summary()
        n = len(self.pf_err_s)
        d.update({"predictions": n, "pf_early": self.pf_early, "pf_late": self.pf_late, "pf_none": self.pf_none,
                  "pf_abs_err_median_s": statistics.median(abs(e) for e in self.pf_err_s) if n else None})
        return d


class SurvivalDemotePrefetch(SurvivalLocalPrefetch):
    """Same, but the lower tier may be across the link (remote CPU/DRAM tier)."""

    name = "survival-score+demote+learned-prefetch"

    def __init__(self, pool: int = 64, horizon_s: float | None = None, min_samples: int = 3, prefetch: bool = True, sim=None):
        super().__init__(pool, horizon_s, min_samples, prefetch, cross_link=True, sim=sim)
