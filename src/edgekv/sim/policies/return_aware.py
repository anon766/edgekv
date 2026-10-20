"""Return-time-aware leaf eviction policies (Masih Ahmed, branch mahmed/simulation-code,
commit d8f14dd, 2026-10-18), ported onto main on 2026-10-19 for the five-policy comparison.

The port is verbatim except: (1) the per-burst eviction cap reads the cache's burst counters
through getattr, because main's TieredCache has no burst bookkeeping (the cap defaults to 0 and
is off); (2) `summary()` aliases `stats()` so tier_sweep records the counters as policy_stats.
main's radix calls the `on_session_attached` hook this policy relies on.

Scoring rule, as written by its author: a leaf whose owning sessions all have a predicted
return is scored `predicted_return - last_touch` (largest evicted first); a leaf with any
owner lacking a prediction (finished, or mid-request) is scored by LRU age `t - last_touch`.
See E2 §5b.14 for what that choice does.
"""
from __future__ import annotations

import heapq
import itertools

from .base import Decision
from .edge_aware import LRULeafDemoteLocal


class ReturnAwareLeaf(LRULeafDemoteLocal):
    """Evict leaves belonging to sessions predicted to return latest first."""

    NEG_INF = float("-inf")

    def __init__(self, demote_local: bool = True, prefetch: bool = False,
                 margin_s: float = 0.0, debug_limit: int = 0,
                 max_evictions_per_session_per_burst: int = 0):
        super().__init__()
        self.demote_local = demote_local
        self.prefetch = prefetch
        self.margin_s = margin_s
        suffix = "" if demote_local else "(drop)"
        if demote_local and prefetch:
            suffix = "+pf"
        self.name = f"return-aware-leaf{suffix}"
        self.ret, self.busy_until, self.last_pred, self.stall_start = {}, {}, {}, {}
        self._known_h, self._unknown_h = {}, {}
        self._heap_seq = itertools.count()
        self.prefetch_issued = self.prefetch_late = self.victims_overdue = 0
        self.debug_limit = debug_limit
        self.debug_events = []
        self.max_evictions_per_session_per_burst = max(0, int(max_evictions_per_session_per_burst))
        self.cap_bypasses = 0

    def begin_eviction_burst(self, cache):
        if getattr(cache, "_eviction_burst_counts", None) is not None:
            cache._eviction_burst_counts.clear()

    def end_eviction_burst(self, cache):
        pass

    def _cap_reached(self, cache, b):
        cap = self.max_evictions_per_session_per_burst
        counts = getattr(cache, "_eviction_burst_counts", None)
        return cap > 0 and counts is not None and any(counts.get(s, 0) >= cap for s in cache.node[b].sess)

    def _record_eviction(self, cache, b):
        if getattr(cache, "_eviction_burst_counts", None) is None:
            return
        for s in cache.node[b].sess:
            cache._eviction_burst_counts[s] = cache._eviction_burst_counts.get(s, 0) + 1

    def _prio(self, cache, b):
        sess = cache.node[b].sess
        return min((self.ret.get(s, self.NEG_INF) for s in sess), default=self.NEG_INF)

    def _known_return(self, cache, b):
        owners = cache.node[b].sess
        if owners and all(s in self.ret for s in owners):
            return min(self.ret[s] for s in owners)
        return None

    def _score(self, cache, b, t):
        nd = cache.node[b]
        predicted_return = self._known_return(cache, b)
        if predicted_return is not None:
            return predicted_return - nd.last
        return t - nd.last

    def _push(self, cache, b):
        nd = cache.node.get(b)
        if nd is not None:
            seq = next(self._heap_seq)
            predicted_return = self._known_return(cache, b)
            if predicted_return is None:
                heapq.heappush(self._unknown_h.setdefault(nd.tier, []), (nd.last, seq, b))
            else:
                score = predicted_return - nd.last
                heapq.heappush(self._known_h.setdefault(nd.tier, []), (-score, nd.last, seq, b))

    def on_insert(self, cache, b, t): 
        self._push(cache, b)

    def on_session_attached(self, cache, b, session_id):
        if cache.is_leaf(b):
            self._push(cache, b)

    def on_touch(self, cache, b, t):
        if cache.is_leaf(b): 
            self._push(cache, b)

    def on_becomes_leaf(self, cache, b): 
        self._push(cache, b)

    def on_tool_call_start(self, cache, session_id, t, expected_duration):
        self.stall_start[session_id] = t
        self.busy_until[session_id] = t
        if expected_duration is None:
            self.ret.pop(session_id, None)
        else:
            self.ret[session_id] = t + expected_duration
            self.last_pred[session_id] = self.ret[session_id]
        if self.debug_limit and len(self.debug_events) < self.debug_limit:
            self.debug_events.append({"kind": "stall_start", "step": cache.step,
                                      "session": session_id, "t": t,
                                      "hint": expected_duration,
                                      "predicted_return": self.ret.get(session_id)})
        for b in cache.last_chain.get(session_id, ()):
            if b in cache.node and cache.is_leaf(b): self._push(cache, b)

    def on_tool_call_end(self, cache, session_id, t):
        self.ret.pop(session_id, None)
        self.busy_until.pop(session_id, None)
        for b in cache.last_chain.get(session_id, ()):
            if b in cache.node and cache.is_leaf(b): self._push(cache, b)

    def _valid_known(self, cache, key, last, b, tier):
        nd = cache.node.get(b)
        predicted_return = self._known_return(cache, b) if nd is not None else None
        return (nd is not None and nd.last == last and nd.tier == tier
                and cache.is_leaf(b) and predicted_return is not None
                and key == -(predicted_return - nd.last))

    def _valid_unknown(self, cache, last, b, tier):
        nd = cache.node.get(b)
        return (nd is not None and nd.last == last and nd.tier == tier
                and cache.is_leaf(b) and self._known_return(cache, b) is None)

    def _busy(self, nd, t):
        return any(t < self.busy_until.get(s, float("-inf")) for s in nd.sess)

    def _best_in_heap(self, cache, heap, tier, t, known):
        """Find this heap's best usable entry, lazily dropping stale entries."""
        held = []
        valid_count = 0
        best_capped = None
        best_eligible = None
        while heap:
            item = heapq.heappop(heap)
            if known:
                key, last, _, b = item
                valid = self._valid_known(cache, key, last, b, tier)
            else:
                last, _, b = item
                valid = self._valid_unknown(cache, last, b, tier)
            if not valid:
                continue
            held.append(item)
            valid_count += 1
            nd = cache.node[b]
            score = self._score(cache, b, t)
            if self._busy(nd, t):
                continue
            if self._cap_reached(cache, b):
                if best_capped is None or score > best_capped[0]:
                    best_capped = (score, b)
                continue
            best_eligible = (score, b)
            break
        for item in held:
            heapq.heappush(heap, item)
        return best_eligible, best_capped, valid_count

    def select_victim(self, cache, tier, t):
        known_heap = self._known_h.setdefault(tier, [])
        unknown_heap = self._unknown_h.setdefault(tier, [])
        known, known_capped, known_count = self._best_in_heap(
            cache, known_heap, tier, t, known=True)
        unknown, unknown_capped, unknown_count = self._best_in_heap(
            cache, unknown_heap, tier, t, known=False)

        usable = [candidate for candidate in (known, unknown) if candidate is not None]
        if usable:
            score, b = max(usable, key=lambda candidate: candidate[0])
        else:
            capped = [candidate for candidate in (known_capped, unknown_capped)
                      if candidate is not None]
            if capped:
                score, b = max(capped, key=lambda candidate: candidate[0])
                self.cap_bypasses += 1
            elif known_count + unknown_count:
                # Every live candidate is busy; never bypass a busy-session guard.
                return None
            else:
                # Integrity fallback only: rebuild indexes if a policy event was missed.
                for candidate, nd in cache.node.items():
                    if nd.tier == tier and cache.is_leaf(candidate):
                        self._push(cache, candidate)
                if not known_heap and not unknown_heap:
                    return None
                return self.select_victim(cache, tier, t)

        nd = cache.node[b]
        prio = self._prio(cache, b)
        if prio != self.NEG_INF and prio < t:
            self.victims_overdue += 1
        if self.debug_limit and len(self.debug_events) < self.debug_limit:
            predicted_return = self._known_return(cache, b)
            score_kind = "return_minus_last" if predicted_return is not None else "lru_age"
            effective_score = self._score(cache, b, t)
            self.debug_events.append({
                "kind": "victim", "step": cache.step, "t": t,
                "block": b, "tier": tier, "last": nd.last,
                "sessions": sorted(nd.sess, key=str),
                "priority": None if prio == self.NEG_INF else prio,
                "predicted_return": predicted_return,
                "effective_score": effective_score,
                "score_kind": score_kind,
                "returns": {str(s): self.ret.get(s) for s in sorted(nd.sess, key=str)},
                "busy_until": {str(s): self.busy_until.get(s) for s in sorted(nd.sess, key=str)},
            })
        self._record_eviction(cache, b)
        return b

    def diagnostic_victim_info(self, cache, block, t):
        predicted_return = self._known_return(cache, block)
        return {"predicted_return": predicted_return,
                "effective_score": self._score(cache, block, t),
                "score_kind": "return_minus_last" if predicted_return is not None else "lru_age"}

    def place(self, cache, block, t, stack):
        if not self.demote_local: return Decision("drop")
        return super().place(cache, block, t, stack)

    def prefetch_issue_time(self, cache, session_id, t):
        if not self.prefetch:
            return t
        pred = self.last_pred.get(session_id)
        if pred is None: return t
        fast = cache.tier_names[0]
        by_src = {}
        for b in cache.last_chain.get(session_id, ()):
            nd = cache.node.get(b)
            if nd is not None and nd.tier != fast:
                by_src[nd.tier] = by_src.get(nd.tier, 0) + 1
        unloaded = sum(cache.stack.move_time(n * cache.block_bytes, src, fast)
                       for src, n in by_src.items())
        issue = max(pred - unloaded - self.margin_s,
                    self.stall_start.get(session_id, pred - unloaded))
        if issue >= t:
            self.prefetch_late += 1
            return t
        self.prefetch_issued += 1
        return issue

    def stats(self):
        return {"prefetch_issued": self.prefetch_issued,
                "prefetch_late": self.prefetch_late,
                "victims_overdue": self.victims_overdue,
                "cap_bypasses": self.cap_bypasses,
                "debug_events": self.debug_events}

    def summary(self):
        return {k: v for k, v in self.stats().items() if k != "debug_events"}
