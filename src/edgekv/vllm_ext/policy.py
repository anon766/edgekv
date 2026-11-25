"""CPU staging-tier eviction by latest declared next need (vLLM 0.33 CachePolicy).

The simulator's PredictedReuseDrop/Demote("known"): sample the LRU-oldest evictable chunks,
key each by the EARLIEST next need among the sessions holding it (active -> now; stalled ->
declared return; overdue -> now + max(declared, elapsed); finished -> never), and evict the
ones needed LATEST, least-recent first on ties. Chunks no session claims keep plain LRU
order and sit before any session's need (the simulator's orphan rule), i.e. they are evicted
last among equals.

Who holds a chunk is learnt from the request-scoped hooks vLLM 0.33 added: every ReqContext
carries the request's kv_transfer_params, so `session_id` arrives for free. Loaded by
    kv_connector_extra_config: {"eviction_policy": "DeclaredNeedCachePolicy",
                                "cache_policy_module_path": "edgekv.vllm_ext.policy"}
"""
from __future__ import annotations

import heapq
import math
import time
from collections.abc import Callable, Iterable, Sequence

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus, order_request_keys
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

from .sessions import get_registry, parse_params


class TrackingLRUCachePolicy(LRUCachePolicy):
    """vLLM LRU replacement with session ownership tracking for EdgeKV fetch control."""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.holders: dict[OffloadKey, set[str]] = {}
        self.registry = get_registry()

    @staticmethod
    def _sid(req_context: ReqContext) -> str | None:
        p = parse_params(req_context.kv_transfer_params)
        return None if p is None else p["session_id"]

    def _claim(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        sid = self._sid(req_context)
        if sid is not None:
            for key in keys:
                if key in self.chunks:
                    self.holders.setdefault(key, set()).add(sid)

    def insert(self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext) -> None:
        super().insert(key, chunk, req_context)
        self._claim([key], req_context)

    def on_request_access(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        keys = list(keys)
        super().on_request_access(keys, req_context)
        self._claim(keys, req_context)

    def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context) -> None:
        super().on_request_finished(key_groups, insertion_only_keys, reused_keys, req_context)
        from vllm.v1.kv_offload.cpu.policies.base import order_request_keys
        p = parse_params(req_context.kv_transfer_params)
        if p is not None and not p["declare"]:
            keys = order_request_keys(key_groups, req_context)
            self._claim(keys, req_context)
            if not p["jit"]:
                self.registry.set_keys(p["session_id"], keys)

    def remove(self, key: OffloadKey) -> None:
        super().remove(key)
        self.holders.pop(key, None)

    def clear(self) -> None:
        super().clear()
        self.holders.clear()


class DeclaredNeedCachePolicy(LRUCachePolicy):
    pool: int = 256                 # how many LRU-oldest chunks to sample per eviction (sim: 256)
    clock = staticmethod(time.monotonic)

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.holders: dict[OffloadKey, set[str]] = {}
        self.registry = get_registry()
        self.n_evicted_by_need = 0
        self.n_evicted_orphans = 0
        # The manager's say in eviction (edgekv manager._verdict): called with the chunks about to be
        # evicted, in eviction order; returns the ones it wants written back first. Those join `hold`
        # and are skipped like protected chunks until the manager drops them again (copy landed, or
        # the write-back failed). If holding leaves fewer than n evictable chunks, evict() returns
        # None and the store is refused (vLLM keeps the block on the GPU) -- counted in n_refused.
        # Without this hook (smoke 15408195/15416255) a 600-chunk store burst evicted far past the
        # 64-chunk headroom pass and took a session's head while its tail was being written back.
        self.verdict: Callable[[list[OffloadKey]], set[OffloadKey]] | None = None
        self.hold: set[OffloadKey] = set()
        self.n_refused = 0
        self.n_held = 0
        self.n_verdict_rounds_max = 0   # most verdict rounds one evict() needed (fix (g) diagnostics)

    # --- learning who holds what ---------------------------------------------------------
    @staticmethod
    def _sid(req_context: ReqContext) -> str | None:
        p = parse_params(req_context.kv_transfer_params)
        return None if p is None else p["session_id"]

    def _claim(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        sid = self._sid(req_context)
        if sid is None:
            return
        for k in keys:
            if k in self.chunks:
                self.holders.setdefault(k, set()).add(sid)

    def insert(self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext) -> None:
        super().insert(key, chunk, req_context)
        self._claim([key], req_context)

    def on_request_access(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        keys = list(keys)
        super().on_request_access(keys, req_context)
        self._claim(keys, req_context)

    def on_request_finished(self, key_groups: Sequence[Sequence[OffloadKey]], insertion_only_keys: set[OffloadKey],
                            reused_keys: set[OffloadKey], req_context: ReqContext) -> None:
        super().on_request_finished(key_groups, insertion_only_keys, reused_keys, req_context)
        ordered = order_request_keys(key_groups, req_context)
        p = parse_params(req_context.kv_transfer_params)
        if p is not None and p["declare"]:
            return                                        # a control request: not the session's chain
        self._claim(ordered, req_context)
        sid = self._sid(req_context)
        if sid is not None and p is not None and not p["jit"]:
            # the session's chain as the staging tier holds it, head to tail
            self.registry.set_keys(sid, [k for k in ordered if k in self.chunks])

    def remove(self, key: OffloadKey) -> None:
        super().remove(key)
        self.holders.pop(key, None)

    def clear(self) -> None:
        super().clear()
        self.holders.clear()

    # --- the order ------------------------------------------------------------------------
    def need_key(self, key: OffloadKey, now: float) -> float:
        """Latest-first sort key: the earliest need among holders; orphans sort before any need."""
        sids = self.holders.get(key)
        if not sids:
            return -math.inf
        return min(self.registry.need_at(s, now) for s in sids)

    def _sample(self, n: int, protected: set[OffloadKey]) -> tuple[list[tuple], list[tuple], bool]:
        """Pop up to `pool` current, unprotected entries (LRU-oldest first).
        -> (sampled entries in LRU order, deferred protected entries, enough_evictable)"""
        sampled: list[tuple] = []
        seen: set[OffloadKey] = set()
        deferred: list[tuple] = []
        want = max(n, self.pool)
        while self._heap and len(sampled) < want:
            entry = heapq.heappop(self._heap)
            if not self._is_current(entry):
                continue
            key = entry[1]
            if key in seen:
                continue
            seen.add(key)
            if key in protected or key in self.hold:
                deferred.append(entry)
                continue
            sampled.append(entry)
        return sampled, deferred, len(sampled) >= n

    def _rank(self, sampled: list[tuple], now: float) -> list[tuple]:
        # latest need first; ties (equal need) in LRU order = the heap's own order
        return sorted(enumerate(sampled), key=lambda ie: (-self.need_key(ie[1][1], now), ie[0]))

    def evict(self, n: int, protected: set[OffloadKey]) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []
        now = self.clock()
        sampled, deferred, enough = self._sample(n, protected)
        if enough and self.verdict is not None:
            # Nothing leaves staging unjudged. Each round the manager holds back, among the n
            # latest-need candidates, the chunks it must write back first; those are replaced from the
            # heap and the new candidates are judged in turn, until a round holds nothing (the
            # candidates are final) or fewer than n remain (the store is refused). The loop ends
            # because every round moves >= 1 chunk into `hold`, which _sample() never picks again.
            # Fix (g), 2026-11-16: until then the loop was capped at 8 rounds and afterwards evicted
            # whatever was ranked, judged or not. Under a 600-chunk store burst with 6-8 stalled,
            # preserve-eligible sessions the cap was hit routinely, and chunks that had never been
            # priced left staging without a write-back: the mid-prefix holes that bounded 7 of 9
            # under-placed returns in the lazy 40 GbE grid cell (15446657) and 5 of 6 in 15709394
            # (`first_gone_last` = "stored": in staging, never judged, gone).
            rounds = 0
            while True:
                rounds += 1
                ranked = self._rank(sampled, now)
                held = self.verdict([sampled[i][1] for i, _ in ranked[:n]])
                if not held:
                    break
                self.n_held += len(held)
                self.hold.update(held)
                keep = [e for e in sampled if e[1] not in held]
                deferred += [e for e in sampled if e[1] in held]
                more, more_deferred, _ = self._sample(n - len(keep), protected)
                sampled, deferred = keep + more, deferred + more_deferred
                if len(sampled) < n:
                    break
            self.n_verdict_rounds_max = max(self.n_verdict_rounds_max, rounds)
            enough = len(sampled) >= n and not held
        if not enough:
            for entry in sampled + deferred:
                heapq.heappush(self._heap, entry)
            if self.verdict is not None:
                self.n_refused += 1
            return None
        ranked = self._rank(sampled, now)
        chosen = [sampled[i] for i, _ in ranked[:n]]
        rest = [sampled[i] for i, _ in ranked[n:]]
        for entry in rest + deferred:
            heapq.heappush(self._heap, entry)
        out: list[tuple[OffloadKey, ChunkStatus]] = []
        for entry in chosen:
            key = entry[1]
            chunk = self.chunks[key]
            assert chunk.ref_cnt == 0
            self._evictable.remove(key)
            del self.chunks[key]
            del self._ranks[key]
            if self.holders.pop(key, None):
                self.n_evicted_by_need += 1
            else:
                self.n_evicted_orphans += 1
            out.append((key, chunk))
        self._maybe_compact_heap()
        return out

    def peek_victims(self, n: int, protected: set[OffloadKey] | None = None) -> list[OffloadKey]:
        """The keys `evict(n)` would take now, without taking them (the manager's headroom pass)."""
        if n <= 0 or not self._heap:
            return []
        now = self.clock()
        protected = protected or set()
        sampled, deferred, _ = self._sample(n, protected)
        for entry in sampled + deferred:
            heapq.heappush(self._heap, entry)
        ranked = self._rank(sampled, now)
        return [sampled[i][1] for i, _ in ranked[:n]]

    def evictable_count(self) -> int:
        return len(self._evictable)
