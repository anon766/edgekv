"""Closed-loop discrete-event replay: sessions interact through the shared link, the device
memory and (optionally) one GPU, and a request's delay moves the same session's later requests.

WHY A SECOND ENGINE (2026-10-28, E5 "when should offload happen"). `engine.Engine` replays every
request at its trace timestamp: TTFT (fetch wait + prefill + write-back wait) is recorded but
never delays the session's next request, and a stall opens at the trace's `t + api`, not at the
realised response end. That is the right tool for hit rates and per-request TTFT under a fixed
arrival process. It cannot answer "when should KV offload happen when 3-8 sessions share a
congestible link", because there the question *is* how one session's transfer delays the
others' completion times. `gpu_queue.closed_loop` shifts arrivals for GPU service only and leaves
the cache state open-loop. This module is the closed loop proper; `Engine` is untouched, so every
committed row stays reproducible.

MODEL.
  * Request k+1 of a session arrives at `response_end_k + gap_k`; `gap_k` is the trace's tool
    gap (`t_{k+1} - (t_k + api_k)`, clamped at 0, retimed per regime upstream of this module).
  * `response_end`: with `response_model="add"` (E5's default) it is `prefill_start + service +
    api`: the fetch wait and the prefill both precede the first token, and the recorded LLM
    latency `api` is taken as the decode-plus-overhead that follows (AgentX calls mostly hit the
    upstream prompt cache, so `api` contains little prefill of its own; the over-count, if any, is
    the same constant for every arm). With `"max"` it is gpu_queue's `prefill_start + max(service,
    api)`, which hides a recompute behind a long recorded call while a fetch wait of the same length
    stays visible; E5 runs it as a sensitivity. Decode is not modelled as GPU work either way.
  * `service = recompute_s + ctx_floor + b_tok * cached_tokens` (gpu_queue.service_seconds; the
    calibrated TTFT context term). GPU "fifo" = one non-preemptive GPU; "none" = never busy.
  * `prefill_start = max(fetch_done, write-back wait, in-flight prefetch landed, GPU free)`.
  * The link is `LinkServer`: one queue per direction, two classes. *demand* = fetches a request
    waits on and write-backs forced by eviction (`TieredCache._make_room` -> `stack.move` ->
    `queue.reserve`); *background* = proactive offloads during stalls and prefetches issued by a
    timing rule. Discipline "fifo" = issue order (byte-for-byte `LinkQueue` for demand-only
    traffic); "priority" = demand ahead of not-yet-started background transfers, non-preemptive.
    Full duplex with the measured asymmetric rates; one RTT per transfer; local read/write time
    added on top as `TierStack.move` does.
  * Session completion = last response_end - first arrival; makespan = max finish - min arrival;
    `added_delay = completion - sum_k (api_k + gap_k)` is the part a policy can change.

WHAT IS LEFT OUT (stated wherever the numbers appear): decode as GPU work, batching and chunked
prefill, the server's own compute (it is storage only), link loss, the agent's overhead. Space is
freed at the edge when an offload is *issued*, not when its bytes have left -- the open-loop
engine's approximation; under "priority" with a saturated demand queue that double-books the fast
tier for as long as the background upload waits, reported as `bg_start_delay_max_s`.

WHAT THE TIMING RULE SEES. `policies/timing.py` rules get the engine (`eng`) and may call
`offload_session`, `prefetch_session`, `drop_session`, `schedule_timer`, `link_idle`,
`round_trip_s`, `free_fast_bytes`, `known_returns`. Oracle rules use the true gap; every row
records `oracle_stalls`.
"""
from __future__ import annotations

import bisect
import collections
import heapq
import itertools
import math
import statistics
from dataclasses import dataclass, field

from .cost import recompute_time
from .gpu_queue import context_fit, service_seconds
from .policies.timing import Retain
from .radix import TieredCache
from .tiers import LinkQueue, _BusyLedger

INF = float("inf")

# event kinds, in tie-break order at equal time: completions before arrivals, so an
# arriving request sees resources that free at the same instant
LINK_FREE, FETCH_DONE, RESPONSE_END, TIMER, ARRIVE = range(5)


@dataclass
class Req:
    """One request of one session. `gap_s` is the tool gap AFTER this request (None = last)."""
    sid: int
    k: int
    chain: tuple
    in_tokens: int
    api_s: float
    gap_s: float | None


@dataclass
class Transfer:
    tid: int
    direction: str          # "up" (edge -> server) | "down"
    cls: str                # "demand" | "bg"
    owner: object           # session id, or a frozenset for shared blocks
    nbytes: float
    submit_t: float
    not_before: float = 0.0
    start_t: float | None = None
    link_end_t: float | None = None     # serialisation done + RTT
    avail_t: float | None = None        # usable at destination (link_end + local time)
    wait_self_s: float = 0.0
    wait_other_s: float = 0.0
    wait_avail_s: float = 0.0
    behind_bg_s: float = 0.0            # part of the wait spent behind background transfers
    promoted_t: float | None = None     # a background transfer a request came to wait on
    blocks: tuple = ()                  # block ids moved by a proactive transfer (bg only)
    src: str = ""
    dst: str = ""
    purpose: str = ""                   # "fetch" | "writeback" | "offload" | "prefetch"

    @property
    def wait_s(self) -> float:
        return 0.0 if self.start_t is None else self.start_t - self.submit_t

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["owner"] = sorted(self.owner) if isinstance(self.owner, (set, frozenset)) else self.owner
        d["blocks"] = len(self.blocks)
        d["wait_s"] = self.wait_s
        return d


class LinkServer(LinkQueue):
    """`LinkQueue` plus transfer classes, lazy background commitment and per-transfer records.

    Demand transfers are reserved synchronously through `reserve()` (the `TierStack.move`
    contract), so `_make_room`'s forced write-backs and `promote_many`'s fetches work unchanged.
    Under "fifo" a background transfer is also reserved at submit (eager; identical to
    `LinkQueue`). Under "priority" it waits in `bg_queue` and is committed by `pump()` only when
    the direction is idle at an event time, so a demand transfer never has an uncommitted
    background transfer ahead of it and a running one is non-preemptive (covered by `free_at`).
    `on_commit(transfer)` is the engine's hook (sets block availability, schedules LINK_FREE).
    """

    def __init__(self, link, discipline: str = "fifo"):
        super().__init__(link)
        if discipline not in ("fifo", "priority"):
            raise ValueError(f"discipline must be fifo|priority, got {discipline!r}")
        self.discipline = discipline
        self.transfers: list[Transfer] = []
        self.bg_queue = {"up": collections.deque(), "down": collections.deque()}
        self._cls_ledger = {"up": {"demand": _BusyLedger(), "bg": _BusyLedger()},
                            "down": {"demand": _BusyLedger(), "bg": _BusyLedger()}}
        self._tid = itertools.count()
        self.on_commit = None
        # context for the next reserve() that arrives through TierStack.move (the cache's own
        # forced write-backs and demand fetches carry no class/purpose of their own)
        self.next_purpose = "fetch"

    # --- demand path (TierStack.move contract) -----------------------------
    def reserve(self, nbytes: float, direction: str, t: float, not_before: float = 0.0,
                owner=None, cls: str = "demand", purpose: str | None = None, blocks=()) -> tuple[float, float]:
        if not_before == INF:
            raise ValueError("reserve with not_before=inf: a block with an uncommitted upload must be "
                             "promoted to demand before anything waits on it")
        tr = Transfer(next(self._tid), direction, cls, owner, nbytes, t, not_before,
                      blocks=tuple(blocks), purpose=purpose or self.next_purpose)
        self.next_purpose = "fetch"
        self._commit(tr, t)
        return tr.start_t, tr.link_end_t

    def _commit(self, tr: Transfer, t: float) -> None:
        start, end = super().reserve(tr.nbytes, tr.direction, t, tr.not_before, owner=tr.owner)
        tr.start_t, tr.link_end_t = start, end
        tr.wait_self_s, tr.wait_other_s, tr.wait_avail_s = self.last_wait_self, self.last_wait_other, self.last_wait_avail
        queue_wait = max(0.0, start - max(t, tr.not_before))
        tr.behind_bg_s = min(queue_wait, self._cls_ledger[tr.direction]["bg"].busy_after(t))
        self._cls_ledger[tr.direction][tr.cls].add(start, end - self.link.rtt_s)
        self.transfers.append(tr)
        if self.on_commit is not None:
            self.on_commit(tr)

    # --- background path ---------------------------------------------------
    def submit_background(self, nbytes: float, direction: str, t: float, not_before: float,
                          owner, blocks=(), purpose: str = "offload", src: str = "", dst: str = "") -> Transfer:
        tr = Transfer(next(self._tid), direction, "bg", owner, nbytes, t, not_before,
                      blocks=tuple(blocks), purpose=purpose, src=src, dst=dst)
        if self.discipline == "fifo":
            self._commit(tr, t)
        else:
            self.bg_queue[direction].append(tr)
            self.pump(direction, t)
        return tr

    def pump(self, direction: str, t: float) -> float | None:
        """Commit queued background transfers while the direction is idle at `t`. Returns the
        next time the caller should pump again (data not yet available, or link busy), or None."""
        q = self.bg_queue[direction]
        while q and self.free_at[direction] <= t:
            ready = [tr for tr in q if tr.not_before <= t]
            if not ready:
                break
            tr = ready[0]
            q.remove(tr)
            self._commit(tr, t)
        if not q:
            return None
        wake = self.free_at[direction] if self.free_at[direction] > t else INF
        for tr in q:
            if tr.not_before > t:
                wake = min(wake, tr.not_before)
        return None if wake == INF else wake

    def promote_to_demand(self, tr: Transfer, t: float) -> Transfer:
        """A request now waits on this background transfer: commit it as demand, now."""
        if tr.start_t is None:
            self.bg_queue[tr.direction].remove(tr)
            tr.cls = "demand"
            tr.promoted_t = t
            self._commit(tr, t)
        return tr

    def is_idle(self, direction: str, t: float) -> bool:
        return self.free_at[direction] <= t and not self.bg_queue[direction]

    # --- reporting -----------------------------------------------------------
    def congestion(self, span_s: float) -> dict:
        out = {}
        for d in ("up", "down"):
            trs = [tr for tr in self.transfers if tr.direction == d and tr.start_t is not None]
            ev = []
            for tr in trs:
                ev.append((tr.submit_t, 1, tr.nbytes))
                ev.append((tr.start_t, 0, -tr.nbytes))
            ev.sort()
            cur = peak = 0.0
            for _t, _o, b in ev:
                cur += b
                peak = max(peak, cur)
            for cls in ("demand", "bg"):
                sub = [tr for tr in trs if tr.cls == cls]
                waits = [tr.wait_s for tr in sub]
                pre = f"{d}_{cls}"
                out[f"{pre}_n"] = len(sub)
                out[f"{pre}_bytes"] = sum(tr.nbytes for tr in sub)
                out[f"{pre}_wait_sum_s"] = sum(waits)
                out[f"{pre}_wait_mean_s"] = statistics.fmean(waits) if waits else 0.0
                out[f"{pre}_wait_max_s"] = max(waits) if waits else 0.0
            dem = [tr for tr in trs if tr.cls == "demand"]
            out[f"{d}_demand_behind_bg_n"] = sum(1 for tr in dem if tr.behind_bg_s > 1e-9)
            out[f"{d}_demand_behind_bg_s"] = sum(tr.behind_bg_s for tr in dem)
            out[f"{d}_demand_wait_other_s"] = sum(tr.wait_other_s for tr in dem)
            out[f"{d}_demand_wait_self_s"] = sum(tr.wait_self_s for tr in dem)
            out[f"{d}_demand_wait_avail_s"] = sum(tr.wait_avail_s for tr in dem)
            out[f"{d}_bytes"] = self.bytes[d]
            out[f"{d}_busy_s"] = self.busy_s[d]
            out[f"{d}_util"] = self.busy_s[d] / span_s if span_s > 0 else 0.0
            out[f"{d}_peak_queued_bytes"] = peak
            out[f"{d}_backlog_max_s"] = self.max_backlog_s[d]
            bg = [tr for tr in trs if tr.cls == "bg" or tr.promoted_t is not None]
            out[f"{d}_bg_start_delay_max_s"] = max((tr.wait_s for tr in bg), default=0.0)
            out[f"{d}_bg_promoted_n"] = sum(1 for tr in trs if tr.promoted_t is not None)
            out[f"{d}_bg_uncommitted_n"] = len(self.bg_queue[d])
        return out


class _Sess:
    __slots__ = ("sid", "reqs", "k", "t0", "t_end", "state", "next_arrival", "chain", "stall_ord",
                 "records", "nominal_s", "recomputed_tokens", "hit_blocks", "ref_blocks",
                 "offload_blocks", "prefetch_blocks", "drop_blocks", "fetch_wait_s", "evict_wait_s",
                 "gpu_wait_s", "prefill_s")

    def __init__(self, sid, reqs, t0):
        self.sid, self.reqs, self.k, self.t0 = sid, reqs, 0, t0
        self.t_end = None
        self.state = "pending"      # pending | active | stalled | done
        self.next_arrival = t0
        self.chain = ()
        self.stall_ord = 0
        self.records = []
        self.nominal_s = sum(r.api_s + (r.gap_s or 0.0) for r in reqs)
        self.recomputed_tokens = 0
        self.hit_blocks = self.ref_blocks = 0
        self.offload_blocks = self.prefetch_blocks = self.drop_blocks = 0
        self.fetch_wait_s = self.evict_wait_s = self.gpu_wait_s = self.prefill_s = 0.0


@dataclass
class ClosedLoopResult:
    policy: str
    rule: str
    discipline: str
    topology: str
    provenance: str
    per_request: list = field(default_factory=list)
    per_session: list = field(default_factory=list)
    transfers: list = field(default_factory=list)
    hit_blocks: int = 0
    ref_blocks: int = 0
    recomputed_tokens: int = 0
    evictions: int = 0
    demotions: int = 0
    promotions: int = 0
    blocked: int = 0
    infeasible: int = 0
    offload_blocks: int = 0
    prefetch_blocks: int = 0
    prefetch_late: int = 0
    proactive_drop_blocks: int = 0
    makespan_s: float = 0.0
    t_first_arrival: float = 0.0
    t_last_finish: float = 0.0
    congestion: dict = field(default_factory=dict)
    rule_stats: dict | None = None
    policy_stats: dict | None = None
    fast_capacity_bytes: float = 0.0
    offload_events: list = field(default_factory=list)

    def summary(self) -> dict:
        comp = [s["completion_s"] for s in self.per_session]
        added = [s["added_delay_s"] for s in self.per_session]
        fw = [r["fetch_wait_s"] for r in self.per_request]
        gw = [r["gpu_wait_s"] for r in self.per_request]
        ew = [r["evict_wait_s"] for r in self.per_request]
        out = {
            "policy_name": self.policy, "rule_name": self.rule, "link_discipline": self.discipline,
            "topology": self.topology, "provenance": self.provenance,
            "n_sessions": len(self.per_session), "n_requests": len(self.per_request),
            "mean_completion_s": statistics.fmean(comp) if comp else 0.0,
            "median_completion_s": statistics.median(comp) if comp else 0.0,
            "max_completion_s": max(comp) if comp else 0.0,
            "makespan_s": self.makespan_s,
            "mean_added_delay_s": statistics.fmean(added) if added else 0.0,
            "max_added_delay_s": max(added) if added else 0.0,
            "sum_added_delay_s": sum(added),
            "hit_rate": self.hit_blocks / max(1, self.ref_blocks),
            "recomputed_tokens": self.recomputed_tokens,
            "fetch_wait_sum_s": sum(fw), "gpu_wait_sum_s": sum(gw), "evict_wait_sum_s": sum(ew),
            "evictions": self.evictions, "demotions": self.demotions, "promotions": self.promotions,
            "blocked": self.blocked, "infeasible": self.infeasible,
            "offload_blocks": self.offload_blocks, "prefetch_blocks": self.prefetch_blocks,
            "prefetch_late": self.prefetch_late, "proactive_drop_blocks": self.proactive_drop_blocks,
            "fast_capacity_bytes": self.fast_capacity_bytes,
            "rule_stats": self.rule_stats, "policy_stats": self.policy_stats,
        }
        out.update(self.congestion)
        out["link_bytes"] = self.congestion.get("up_bytes", 0.0) + self.congestion.get("down_bytes", 0.0)
        return out


class ClosedLoopEngine:
    def __init__(self, sessions: dict, arrivals: dict, stack, policy, tok_per_block: int,
                 kv_bytes_per_token: int, calib: dict, device: str = "server_gpu",
                 gpu: str = "fifo", link_discipline: str = "fifo", timing=None,
                 oracle_stalls: bool = True, recompute_scale: float = 1.0,
                 ctx_device: str = "server_gpu", nominal_index: dict | None = None,
                 response_model: str = "add"):
        """`sessions`: sid -> [Req]; `arrivals`: sid -> arrival time of the first request.
        `nominal_index`: (sid, k) -> position in the schedule's nominal order, for the approximate
        trace-order Belady (see policies/timing.ApproxBelady)."""
        if gpu not in ("fifo", "none"):
            raise ValueError(gpu)
        if response_model not in ("add", "max"):
            raise ValueError(response_model)
        self.response_model = response_model
        self.sessions = {sid: _Sess(sid, reqs, arrivals[sid]) for sid, reqs in sessions.items()}
        self.stack, self.policy = stack, policy
        self.tpb, self.kvbpt, self.calib, self.device = tok_per_block, kv_bytes_per_token, calib, device
        self.gpu_mode, self.oracle_stalls, self.recompute_scale = gpu, oracle_stalls, recompute_scale
        self.nominal_index = nominal_index or {}
        self.cache = TieredCache(stack, policy, tok_per_block, kv_bytes_per_token)
        self.bb = self.cache.block_bytes
        self.fast = stack.tiers[0].name
        self.link: LinkServer | None = None
        if stack.link is not None:
            self.link = LinkServer(stack.link, link_discipline)
            self.link.on_commit = self._on_transfer_commit
            stack.queue = self.link          # TierStack.move routes through it (link_model stays "fifo")
        self.discipline = link_discipline if self.link is not None else "none"
        self.floor_s, self.b_tok = context_fit(calib, ctx_device)
        if hasattr(policy, "bind"):
            policy.bind(stack=stack, calib=calib, device=device, tpb=tok_per_block,
                        block_bytes=self.bb, recompute_scale=recompute_scale)
        self.timing = timing if timing is not None else Retain()
        self.timing.bind(self)
        self.heap: list = []
        self.seq = itertools.count()
        self.now = 0.0
        self.gpu_free = 0.0
        self.pending_upload: dict = {}      # block -> Transfer (background, not yet committed)
        self.inflight_prefetch: dict = {}   # block -> Transfer (background prefetch not yet landed)
        self._link_free_scheduled: set = set()
        self.res = ClosedLoopResult(policy=getattr(policy, "name", type(policy).__name__),
                                    rule=self.timing.name, discipline=self.discipline,
                                    topology=stack.name, provenance=stack.describe())
        self._dst = self._other_side_tier()
        self.offload_events: list = []       # (t, sid, n_blocks, purpose) for the timeline

    # --- helpers available to timing rules ----------------------------------
    def schedule(self, t: float, kind: int, payload=None) -> None:
        heapq.heappush(self.heap, (t, kind, next(self.seq), payload))

    def schedule_timer(self, t: float, fn, *args) -> None:
        self.schedule(max(t, self.now), TIMER, (fn, args))

    def _other_side_tier(self) -> str | None:
        names = self.cache.tier_names
        side = self.stack.tiers[0].side
        for n in names[1:]:
            if self.stack.tiers[self.stack.index(n)].side != side:
                return n
        return names[1] if len(names) > 1 else None

    def free_fast_bytes(self, t: float) -> float:
        return self.cache.cap_at(self.fast, t) - self.cache.bytes_in[self.fast]

    def session_fast_bytes(self, sid) -> float:
        chain = self.cache.last_chain.get(sid)
        return self.cache.chain_blocks_in(chain, self.fast) * self.bb if chain else 0.0

    def round_trip_s(self, nbytes: float) -> tuple[float, float]:
        """Unloaded (up, down) times for nbytes between the fast tier and the server tier."""
        if self._dst is None or nbytes <= 0:
            return 0.0, 0.0
        return (self.stack.move_time(nbytes, self.fast, self._dst),
                self.stack.move_time(nbytes, self._dst, self.fast))

    def reload_estimate_s(self, nbytes: float, t: float) -> float:
        """Link-loaded estimate of fetching nbytes back now: committed backlog + unloaded move."""
        _up, down = self.round_trip_s(nbytes)
        return self.stack.link_backlog("down", t) + down

    def recompute_estimate_s(self, n_tokens: int) -> float:
        return self.recompute_scale * recompute_time(n_tokens, self.device, self.calib) if n_tokens else 0.0

    def link_idle(self, direction: str, t: float) -> bool:
        return self.link is None or self.link.is_idle(direction, t)

    def known_returns(self, t: float) -> dict:
        """sid -> next arrival time for stalled sessions (exact: response_end + gap), 'active' for
        sessions in flight, None for finished/not started."""
        out = {}
        for sid, s in self.sessions.items():
            if s.state == "stalled":
                out[sid] = s.next_arrival
            elif s.state == "active":
                out[sid] = "active"
            elif s.state == "pending":
                out[sid] = s.next_arrival
            else:
                out[sid] = None
        return out

    def next_chain_bytes(self, sid) -> float:
        """Bytes of the session's NEXT request's chain (oracle), 0 if finished."""
        s = self.sessions[sid]
        if s.k >= len(s.reqs):
            return 0.0
        return len(s.reqs[s.k].chain) * self.bb

    def next_chain_missing_fast_bytes(self, sid) -> float:
        s = self.sessions[sid]
        if s.k >= len(s.reqs):
            return 0.0
        chain = s.reqs[s.k].chain
        return (len(chain) - self.cache.chain_blocks_in(chain, self.fast)) * self.bb

    def _pins(self) -> set:
        pins: set = set()
        for s in self.sessions.values():
            if s.state == "active":
                pins |= set(s.chain)
        return pins

    # --- proactive moves (two-phase bookkeeping on TieredCache nodes) ---------
    def offload_session(self, t: float, sid, purpose: str = "offload") -> int:
        """Push the session's fast-tier KV across the link as ONE background transfer.
        Returns blocks moved. Leaf-first walk (per-tier leaf rule, radix.py docstring)."""
        c = self.cache
        chain = c.last_chain.get(sid)
        if not chain or self._dst is None or self.link is None:
            return 0
        pins = self._pins()
        moved = []
        avail = 0.0
        for b in reversed(chain):
            nd = c.node.get(b)
            if nd is None or nd.tier != self.fast or b in pins or not c.is_leaf(b):
                continue
            avail = max(avail, nd.avail)
            c.bytes_in[self.fast] -= self.bb
            c.bytes_in[self._dst] += self.bb
            src = nd.tier
            nd.tier = self._dst
            nd.avail = INF
            c.demotions += 1
            c.bytes_moved[(src, self._dst)] += self.bb
            c.link_bytes += self.bb
            c._notify_tier_change(nd, src, self._dst)
            moved.append(b)
        if not moved:
            return 0
        nbytes = len(moved) * self.bb
        tr = self.link.submit_background(nbytes, "up", t, max(avail, 0.0), sid, blocks=moved,
                                         purpose=purpose, src=self.fast, dst=self._dst)
        if tr.start_t is None:
            for b in moved:
                self.pending_upload[b] = tr
        s = self.sessions[sid]
        s.offload_blocks += len(moved)
        self.res.offload_blocks += len(moved)
        self.offload_events.append((t, sid, len(moved), purpose))
        c._make_room(self._dst, t)
        return len(moved)

    def prefetch_session(self, t: float, sid) -> int:
        """Bring the session's server-side KV back into the fast tier as ONE background
        transfer (the fast bytes are reserved at issue, as promote_many does)."""
        c = self.cache
        chain = c.last_chain.get(sid)
        if not chain or self.link is None:
            return 0
        self._resolve_pending(t, chain)
        by_src: dict = {}
        for b in chain:
            nd = c.node.get(b)
            if nd is not None and nd.tier != self.fast:
                by_src.setdefault(nd.tier, []).append(b)
        if not by_src:
            return 0
        n_total = 0
        prev = c.pinned
        c.pinned = self._pins() | set(chain)
        try:
            for src, blocks in by_src.items():
                if not self.stack.crosses_link(src, self.fast):
                    continue        # local tiers are not the question here; demand path handles them
                not_before = max(c.node[b].avail for b in blocks)
                nbytes = len(blocks) * self.bb
                for b in blocks:
                    nd = c.node[b]
                    c.bytes_in[src] -= self.bb
                    c.bytes_in[self.fast] += self.bb
                    nd.tier = self.fast
                    nd.avail = INF
                    nd.last = t          # just brought in: recency policies treat it as fresh
                    c.promotions += 1
                    c.bytes_moved[(src, self.fast)] += self.bb
                    c.link_bytes += self.bb
                    c._notify_tier_change(nd, src, self.fast)
                tr = self.link.submit_background(nbytes, "down", t, not_before, sid, blocks=blocks,
                                                 purpose="prefetch", src=src, dst=self.fast)
                for b in blocks:
                    self.inflight_prefetch[b] = tr
                n_total += len(blocks)
            if n_total:
                c._make_room(self.fast, t)
        finally:
            c.pinned = prev
        s = self.sessions[sid]
        s.prefetch_blocks += n_total
        self.res.prefetch_blocks += n_total
        self.offload_events.append((t, sid, n_total, "prefetch"))
        return n_total

    def drop_session(self, t: float, sid) -> int:
        """Evict the session's fast-tier KV outright (recompute on return)."""
        c = self.cache
        chain = c.last_chain.get(sid)
        if not chain:
            return 0
        pins = self._pins()
        n = 0
        for b in reversed(chain):
            nd = c.node.get(b)
            if nd is None or nd.tier != self.fast or b in pins or not c.is_leaf(b):
                continue
            if c.drop(b):
                n += 1
        self.sessions[sid].drop_blocks += n
        self.res.proactive_drop_blocks += n
        if n:
            self.offload_events.append((t, sid, n, "drop"))
        return n

    def _resolve_pending(self, t: float, chain) -> None:
        """Commit (as demand) any background upload or prefetch of these blocks that has not
        started: a request is about to wait on it."""
        seen = set()
        for b in chain:
            for table in (self.pending_upload, self.inflight_prefetch):
                tr = table.get(b)
                if tr is not None and tr.start_t is None and id(tr) not in seen:
                    seen.add(id(tr))
                    self.link.promote_to_demand(tr, t)

    def _on_transfer_commit(self, tr: Transfer) -> None:
        # local read/write time on top of the link, as TierStack.move charges it
        local = self.stack.local_move_time(tr.nbytes, tr.src, tr.dst) if tr.src and tr.dst else 0.0
        tr.avail_t = tr.link_end_t + local
        if tr.blocks:
            c = self.cache
            for b in tr.blocks:
                nd = c.node.get(b)
                if nd is not None and nd.avail == INF:
                    nd.avail = tr.avail_t
                self.pending_upload.pop(b, None)
                self.inflight_prefetch.pop(b, None)
        key = (tr.direction, round(tr.link_end_t, 9))
        if key not in self._link_free_scheduled:
            self._link_free_scheduled.add(key)
            self.schedule(tr.link_end_t - self.link.link.rtt_s, LINK_FREE, tr.direction)

    # --- the loop ------------------------------------------------------------------
    def run(self) -> ClosedLoopResult:
        c, r = self.cache, self.res
        r.fast_capacity_bytes = c.cap[self.fast]
        for s in self.sessions.values():
            if s.reqs:
                self.schedule(s.t0, ARRIVE, s.sid)
        while self.heap:
            t, kind, _seq, payload = heapq.heappop(self.heap)
            self.now = t
            if kind == ARRIVE:
                self._on_arrive(t, payload)
            elif kind == FETCH_DONE:
                self._on_fetch_done(t, *payload)
            elif kind == RESPONSE_END:
                self._on_response_end(t, *payload)
            elif kind == TIMER:
                fn, args = payload
                fn(t, *args)
            elif kind == LINK_FREE:
                self._on_link_free(t, payload)
        # finish
        for s in self.sessions.values():
            r.per_request.extend(s.records)
            t_end = s.t_end if s.t_end is not None else s.t0
            r.per_session.append({
                "sid": s.sid, "t0": s.t0, "t_end": t_end, "n_req": len(s.reqs),
                "completion_s": t_end - s.t0, "nominal_s": s.nominal_s,
                "added_delay_s": (t_end - s.t0) - s.nominal_s,
                "hit_blocks": s.hit_blocks, "ref_blocks": s.ref_blocks,
                "recomputed_tokens": s.recomputed_tokens,
                "fetch_wait_s": s.fetch_wait_s, "evict_wait_s": s.evict_wait_s,
                "gpu_wait_s": s.gpu_wait_s, "prefill_s": s.prefill_s,
                "offload_blocks": s.offload_blocks, "prefetch_blocks": s.prefetch_blocks,
                "drop_blocks": s.drop_blocks})
        r.per_request.sort(key=lambda d: (d["t_arrive"], d["sid"]))
        if r.per_session:
            r.t_first_arrival = min(s["t0"] for s in r.per_session)
            r.t_last_finish = max(s["t_end"] for s in r.per_session)
            r.makespan_s = r.t_last_finish - r.t_first_arrival
        r.evictions, r.demotions, r.promotions, r.blocked = c.evictions, c.demotions, c.promotions, c.blocked
        if self.link is not None:
            r.transfers = [tr.as_dict() for tr in self.link.transfers]
            r.congestion = self.link.congestion(r.makespan_s)
        r.rule_stats = self.timing.summary() if hasattr(self.timing, "summary") else None
        r.policy_stats = self.policy.summary() if hasattr(self.policy, "summary") else None
        r.offload_events = self.offload_events
        return r

    def _on_arrive(self, t: float, sid) -> None:
        c, r = self.cache, self.res
        s = self.sessions[sid]
        req = s.reqs[s.k]
        if s.state == "stalled":
            self.policy.on_tool_call_end(c, sid, t)
            self.timing.on_return(t, sid)
        s.state = "active"
        s.chain = req.chain
        chain, n = req.chain, len(req.chain)
        c.step = self.nominal_index.get((sid, s.k), c.step)
        rec = {"sid": sid, "k": s.k, "t_arrive": t, "n_blocks": n, "api_s": req.api_s,
               "gap_s": req.gap_s, "hit_blocks": 0, "infeasible": False, "blocked": False,
               "fetch_wait_s": 0.0, "evict_wait_s": 0.0, "wait_self_s": 0.0, "wait_other_s": 0.0,
               "wait_avail_s": 0.0, "recompute_s": 0.0, "service_s": 0.0}
        s.ref_blocks += n
        r.ref_blocks += n
        if n * self.bb > c.cap_at(self.fast, t):
            # infeasible: the chain does not fit the device even when empty (engine.py rule)
            miss_tokens = n * self.tpb
            rec["infeasible"] = True
            rec["recompute_s"] = self.recompute_estimate_s(miss_tokens)
            rec["service_s"] = rec["recompute_s"] + self.floor_s
            s.recomputed_tokens += miss_tokens
            r.recomputed_tokens += miss_tokens
            r.infeasible += 1
            c.blocked += 1
            c.last_chain[sid] = chain
            s.records.append(rec)
            self.schedule(t, FETCH_DONE, (sid, rec))
            return
        k = c.lp(chain)
        s.hit_blocks += k
        r.hit_blocks += k
        rec["hit_blocks"] = k
        need = []
        inflight_avail = t
        if k:
            self._resolve_pending(t, chain[:k])
            for b in chain[:k]:
                nd = c.node[b]
                if nd.tier != self.fast:
                    need.append(b)
                elif nd.avail > t:
                    inflight_avail = max(inflight_avail, nd.avail)   # a prefetch still landing
        prev_pins = c.pinned
        c.pinned = self._pins() | set(chain)
        fetch_lat = 0.0
        try:
            c.evict_complete_t = 0.0
            if need:
                self.link.next_purpose = "fetch"
                fetch_lat, wait = c.promote_many(need, self.fast, t, issue_t=t, owner=sid)
                rec["fetch_wait_s"] = fetch_lat
                rec["wait_self_s"], rec["wait_other_s"], rec["wait_avail_s"] = c.req_wait_self, c.req_wait_other, c.req_wait_avail
                for b in need:
                    self.inflight_prefetch.pop(b, None)
            c.touch(chain, k, t)
            if self.link is not None:
                self.link.next_purpose = "writeback"
            blocked_before = c.blocked
            c.insert(chain, k, t, sid)
            rec["blocked"] = c.blocked > blocked_before
            evict_wait = max(0.0, c.evict_complete_t - t)
            rec["evict_wait_s"] = evict_wait
        finally:
            c.pinned = prev_pins
        if self.link is not None:
            self.link.next_purpose = "fetch"
        miss_tokens = (n - k) * self.tpb
        s.recomputed_tokens += miss_tokens
        r.recomputed_tokens += miss_tokens
        rec["recompute_s"] = self.recompute_estimate_s(miss_tokens)
        rec["service_s"] = service_seconds({"recompute_s": rec["recompute_s"], "hit_blocks": k},
                                           self.tpb, self.floor_s, self.b_tok)
        s.fetch_wait_s += fetch_lat
        s.evict_wait_s += evict_wait
        ready = max(t + fetch_lat, inflight_avail, t + evict_wait)
        rec["ready_t"] = ready
        if inflight_avail > t + fetch_lat:
            r.prefetch_late += 1
        s.records.append(rec)
        self.schedule(ready, FETCH_DONE, (sid, rec))

    def _on_fetch_done(self, t: float, sid, rec: dict) -> None:
        s = self.sessions[sid]
        rec.setdefault("ready_t", t)
        start = max(t, self.gpu_free) if self.gpu_mode == "fifo" else t
        rec["prefill_start_t"] = start
        rec["gpu_wait_s"] = start - t
        s.gpu_wait_s += start - t
        service = rec["service_s"]
        if self.gpu_mode == "fifo":
            self.gpu_free = start + service
        rec["prefill_end_t"] = start + service
        s.prefill_s += service
        end = start + (service + rec["api_s"] if self.response_model == "add" else max(service, rec["api_s"]))
        rec["response_end_t"] = end
        rec["ttft_s"] = start + service - rec["t_arrive"]
        self.schedule(end, RESPONSE_END, (sid, rec))

    def _on_response_end(self, t: float, sid, rec: dict) -> None:
        c = self.cache
        s = self.sessions[sid]
        req = s.reqs[s.k]
        s.k += 1
        s.state = "stalled"
        # the chain is no longer pinned by this session: re-announce its leaves to policies
        # whose heaps dropped them while pinned
        for b in reversed(s.chain):
            if c.is_leaf(b):
                self.policy.on_becomes_leaf(c, b)
        if s.k < len(s.reqs):
            gap = max(0.0, req.gap_s or 0.0)
            s.next_arrival = t + gap
            s.stall_ord += 1
            self.policy.on_tool_call_start(c, sid, t, gap if self.oracle_stalls else None)
            self.timing.on_stall_start(t, sid, gap, s.stall_ord - 1)
            self.schedule(t + gap, ARRIVE, sid)
        else:
            s.state = "done"
            s.t_end = t
            self.policy.on_tool_call_start(c, sid, t, None)
            self.timing.on_session_end(t, sid)

    def _on_link_free(self, t: float, direction: str) -> None:
        if self.link is None:
            return
        wake = self.link.pump(direction, t)
        if wake is not None and wake > t:
            key = (direction, round(wake, 9))
            if key not in self._link_free_scheduled:
                self._link_free_scheduled.add(key)
                self.schedule(wake, LINK_FREE, direction)
        if self.link.free_at[direction] <= t:
            self.timing.on_link_free(t, direction)


def nominal_order(sessions: dict, arrivals: dict) -> tuple[list, dict]:
    """Open-loop event list implied by the schedule (every TTFT zero, prefill inside `api`):
    the arrival process the trace-order Belady and the hit-parity test refer to.
    Returns (events, (sid,k) -> index)."""
    ev = []
    for sid, reqs in sessions.items():
        t = arrivals[sid]
        for r in reqs:
            ev.append((t, sid, r.chain, r.in_tokens, r.api_s, r.k))
            t = t + r.api_s + (r.gap_s or 0.0)
    ev.sort(key=lambda e: (e[0], e[1]))
    idx = {(e[1], e[5]): i for i, e in enumerate(ev)}
    return [e[:5] for e in ev], idx


def sessions_from_events(events) -> dict:
    """Group engine events (t, sid, chain, in_tokens, api) into per-session Req lists with the
    gaps the trace implies. Arrival of the first request is returned separately."""
    by: dict = collections.defaultdict(list)
    for t, sid, chain, intok, api in events:
        by[sid].append((t, chain, intok, api))
    sessions, arrivals = {}, {}
    for sid, lst in by.items():
        lst.sort(key=lambda x: x[0])
        reqs = []
        for k, (t, chain, intok, api) in enumerate(lst):
            gap = None
            if k + 1 < len(lst):
                gap = max(0.0, lst[k + 1][0] - (t + api))
            reqs.append(Req(sid, k, tuple(chain), int(intok), float(api), gap))
        sessions[sid] = reqs
        arrivals[sid] = lst[0][0]
    return sessions, arrivals
