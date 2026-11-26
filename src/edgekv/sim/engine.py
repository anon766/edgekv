"""Discrete-event replay driver over a tiered cache.

Ported from third_party/agentic-kv-cache/src/sim.py (MIT), which pushes events
`(t, session_id, chain, in_tokens, api)` through a flat cache and accounts recompute
tokens. What we add, and why (docs/00-hypothesis.md):

  1. TIME. Upstream accounts token counts; we need wall-clock TTFT, because the claim
     is about latency. Recompute cost comes from E1's measured prefill curve and
     transfer cost from the measured tier and link rates.

  2. TOOL-CALL STALLS AS EVENTS. Upstream's `api` field is the LLM call duration and the
     tool call is the GAP between one response finishing and the next request arriving
     (see edgekv.traces.retime). Nothing happens during that gap upstream. TokenCake's
     entire temporal scheduler operates inside it, so without surfacing it that policy
     cannot be reimplemented at all, let alone falsified.

  3. LINK ACCOUNTING. Bytes crossing the edge/server boundary, which the server-only
     literature never has to report and which we expect to be the headline.

WHAT A HIT COSTS HERE. A block counts as resident wherever it lives, but it cannot be
attended over from a slow tier -- real engines need KV in device memory. So a hit on a
demoted block is charged a promotion to tier 0. That is the mechanism by which A1
failing shows up as latency: on the measured link, promoting a large prefix costs more
than re-prefilling it, and a policy that demoted it has made things worse.

WHAT CHANGED ON 2026-10-11 (cost model v2; `legacy=True` reproduces the 2026-09-30 grid):

  * Link transfers are priced in bytes against a bits/s bandwidth (they were 8x too
    cheap), per direction, through a shared FIFO queue (tiers.LinkQueue).
  * A request that forces link-crossing demotions waits for the write-back to leave
    (`evict_wait`): freed space is not usable before its bytes have gone.
  * A request's promotions are one pipelined fetch per source tier (RTT once), and
    cannot start before the data has finished arriving at that tier.
  * Idle-KV accounting uses the session's ACTUAL stall (next arrival - response end),
    per session, bucketed by stall length, and counts only KV that was still on the
    device when the session returned ("retained"; "demand" = what it held when it
    left). The old figure multiplied the whole fast tier by the LLM call time, which
    measured neither thing it was named for.
  * `oracle_stalls=True` hands policies the true stall duration (an oracle ablation,
    kept separate from prediction as base.Policy requires).
  * `recompute_scale` multiplies prefill time, so an edge GPU without its own
    calibration can be swept as "k x slower than the L40S fit" and marked as such.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from .cost import recompute_time
from .policies.base import ToolCallContext
from .radix import TieredCache

# Stall-length buckets for idle-KV accounting. Edges chosen to line up with F-3's
# recompute-by-gap table and CacheTTL's 5-minute TTL.
STALL_BUCKETS = (("lt10s", 10.0), ("10s_5m", 300.0), ("5m_1h", 3600.0), ("gt1h", float("inf")))


def _bucket(gap: float) -> str:
    for name, hi in STALL_BUCKETS:
        if gap < hi:
            return name
    return STALL_BUCKETS[-1][0]


@dataclass
class RunResult:
    policy: str
    topology: str
    provenance: str
    n_requests: int = 0
    hit_blocks: int = 0
    ref_blocks: int = 0
    recomputed_tokens: int = 0
    promoted_bytes: float = 0.0
    link_bytes: float = 0.0
    link_up_bytes: float = 0.0
    link_down_bytes: float = 0.0
    evictions: int = 0
    demotions: int = 0
    promotions: int = 0
    blocked: int = 0
    ttfts: list[float] = field(default_factory=list)
    transfer_seconds: float = 0.0
    recompute_seconds: float = 0.0
    evict_wait_seconds: float = 0.0
    link_queue_wait_seconds: float = 0.0
    # split of link_queue_wait_seconds: behind the same session's earlier transfers, behind
    # other sessions' transfers, waiting for its own data to finish landing (2026-10-15)
    link_queue_wait_self_s: float = 0.0
    link_queue_wait_other_s: float = 0.0
    link_queue_wait_avail_s: float = 0.0
    demote_seconds: float = 0.0
    link_demote_seconds: float = 0.0
    link_backlog_max_s: float = 0.0
    link_busy_up_s: float = 0.0
    link_busy_down_s: float = 0.0
    idle_hbm_byte_seconds: float = 0.0
    stall_held_byte_seconds: dict = field(default_factory=dict)      # retained through the stall
    stall_demand_byte_seconds: dict = field(default_factory=dict)    # held at stall start x stall
    fast_capacity_bytes: float = 0.0
    # v3: nominal fast-tier bytes reserved for non-KV data at the start and end of the run
    fast_reserved_bytes_start: float = 0.0
    fast_reserved_bytes_end: float = 0.0
    # per-request records when Engine(record_requests=True); not in summary()
    per_request: list = field(default_factory=list)
    sim_span_s: float = 0.0
    occupancy_samples: list[dict] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.hit_blocks / max(1, self.ref_blocks)

    def summary(self) -> dict:
        t = sorted(self.ttfts)

        def pct(q):
            return t[min(len(t) - 1, int(q * len(t)))] if t else 0.0

        out = {
            "policy": self.policy,
            "topology": self.topology,
            "provenance": self.provenance,
            "n_requests": self.n_requests,
            "hit_rate": self.hit_rate,
            "ttft_p50": pct(0.50),
            "ttft_p95": pct(0.95),
            "ttft_p99": pct(0.99),
            "ttft_mean": statistics.fmean(t) if t else 0.0,
            "recomputed_tokens": self.recomputed_tokens,
            "recompute_seconds": self.recompute_seconds,
            "transfer_seconds": self.transfer_seconds,
            "evict_wait_seconds": self.evict_wait_seconds,
            "link_queue_wait_seconds": self.link_queue_wait_seconds,
            "link_queue_wait_self_s": self.link_queue_wait_self_s,
            "link_queue_wait_other_s": self.link_queue_wait_other_s,
            "link_queue_wait_avail_s": self.link_queue_wait_avail_s,
            "demote_seconds": self.demote_seconds,
            "link_demote_seconds": self.link_demote_seconds,
            "link_backlog_max_s": self.link_backlog_max_s,
            "link_busy_up_s": self.link_busy_up_s,
            "link_busy_down_s": self.link_busy_down_s,
            "link_bytes": self.link_bytes,
            "link_up_bytes": self.link_up_bytes,
            "link_down_bytes": self.link_down_bytes,
            "promoted_bytes": self.promoted_bytes,
            "evictions": self.evictions,
            "demotions": self.demotions,
            "promotions": self.promotions,
            "blocked": self.blocked,
            "idle_hbm_byte_seconds": self.idle_hbm_byte_seconds,
            "fast_capacity_bytes": self.fast_capacity_bytes,
            "fast_reserved_bytes_start": self.fast_reserved_bytes_start,
            "fast_reserved_bytes_end": self.fast_reserved_bytes_end,
            "sim_span_s": self.sim_span_s,
        }
        for name, _hi in STALL_BUCKETS:
            out[f"stall_held_bs_{name}"] = self.stall_held_byte_seconds.get(name, 0.0)
            out[f"stall_demand_bs_{name}"] = self.stall_demand_byte_seconds.get(name, 0.0)
        return out


def next_arrival_per_event(events) -> list:
    """For each event index, the arrival time of the SAME session's next request, or
    None. Lets the engine know a stall's true length when it opens -- for metrics
    always, and for policies only under `oracle_stalls`."""
    nxt = [None] * len(events)
    last_idx: dict = {}
    for i, event in enumerate(events):
        t, si = event[0], event[1]
        j = last_idx.get(si)
        if j is not None:
            nxt[j] = t
        last_idx[si] = i
    return nxt


class Engine:
    """Replay `events` through a TieredCache under `policy`.

    `events` use upstream's `(t, session_id, chain, in_tokens, api)` format. An
    optional sixth item may carry `ToolCallContext` for trace sources with tool labels.
    """

    def __init__(self, events, stack, policy, tok_per_block: int,
                 kv_bytes_per_token: int, calib: dict, device: str = "server_gpu",
                 occupancy_every: int = 500, legacy: bool = False,
                 oracle_stalls: bool = False, recompute_scale: float = 1.0,
                 record_requests: bool = False):
        self.ev = events
        self.record_requests = record_requests
        self.stack = stack
        self.policy = policy
        self.tpb = tok_per_block
        self.kvbpt = kv_bytes_per_token
        self.calib = calib
        self.device = device
        self.occupancy_every = occupancy_every
        self.legacy = legacy
        self.oracle_stalls = oracle_stalls
        self.recompute_scale = recompute_scale
        self.cache = TieredCache(stack, policy, tok_per_block, kv_bytes_per_token,
                                 legacy_moves=legacy)
        self.fast = stack.tiers[0].name
        # Let a policy that wants the cost model (cost-aware placement) find it.
        if hasattr(policy, "bind"):
            policy.bind(stack=stack, calib=calib, device=device, tpb=tok_per_block,
                        block_bytes=self.cache.block_bytes,
                        recompute_scale=recompute_scale)

    def _recompute(self, miss_tokens: int) -> float:
        if not miss_tokens:
            return 0.0
        return self.recompute_scale * recompute_time(miss_tokens, self.device, self.calib)

    def _policy_duration_hint(self, actual_gap: float | None,
                              context: ToolCallContext | None) -> float | None:
        """Use the plan for normal policies and expose truth only in oracle runs."""
        if self.oracle_stalls:
            return actual_gap
        if context is None or context.planned_duration_s is None:
            return None
        planned = float(context.planned_duration_s)
        return max(0.0, planned) if math.isfinite(planned) else None

    def run(self) -> RunResult:
        r = RunResult(policy=getattr(self.policy, "name", type(self.policy).__name__),
                      topology=self.stack.name, provenance=self.stack.describe())
        c = self.cache
        r.fast_capacity_bytes = c.cap[self.fast]
        if self.ev:
            r.sim_span_s = self.ev[-1][0] - self.ev[0][0]
            r.fast_reserved_bytes_start = c.cap[self.fast] - c.cap_at(self.fast, self.ev[0][0])
            r.fast_reserved_bytes_end = c.cap[self.fast] - c.cap_at(self.fast, self.ev[-1][0])
        nxt = next_arrival_per_event(self.ev)

        # A session's tool call is the gap from its last response ending to its next
        # request arriving. Stalls are emitted on_tool_call_start when a response
        # ends, on_tool_call_end when the session returns.
        stall_open: set = set()
        # session -> (chain it held when it stalled, stall length, fast-tier bytes then)
        open_stall: dict = {}

        for step, event in enumerate(self.ev):
            t, si, chain, _intok, api = event[:5]
            context = event[5] if len(event) > 5 else None
            if context is not None and not isinstance(context, ToolCallContext):
                raise TypeError("event context must be a ToolCallContext or None")
            if si in stall_open:
                self.policy.on_tool_call_end(c, si, t)
                stall_open.discard(si)
            # Idle-KV accounting for the stall that just ended. "Retained" counts only
            # the blocks still on the device when the session returns -- what a policy
            # that reclaimed KV during stalls could have had. "Demand" is what the
            # session held when it left; LRU may have evicted much of it meanwhile.
            prev = open_stall.pop(si, None)
            if prev is not None:
                prev_chain, gap, held_start = prev
                held_end = c.chain_blocks_in(prev_chain, self.fast) * c.block_bytes
                bname = _bucket(gap)
                r.stall_held_byte_seconds[bname] = r.stall_held_byte_seconds.get(bname, 0.0) + held_end * gap
                r.stall_demand_byte_seconds[bname] = r.stall_demand_byte_seconds.get(bname, 0.0) + held_start * gap
                r.idle_hbm_byte_seconds += held_end * gap

            c.step = step
            n = len(chain)

            # INFEASIBLE REQUEST (v2 only): the chain's KV exceeds the device's fast
            # tier even when empty (finding-01). Nothing an eviction policy does can
            # serve it from cache: charge full prefill, cache nothing, count it. The
            # legacy path credited such a request with whatever prefix a slower tier
            # happened to hold, which is not attendable without the HBM to hold it.
            if not self.legacy and n * c.block_bytes > c.cap_at(self.fast, t):
                r.ref_blocks += n
                miss_tokens = n * self.tpb
                r.recomputed_tokens += miss_tokens
                recompute_s = self._recompute(miss_tokens)
                r.ttfts.append(recompute_s)
                r.recompute_seconds += recompute_s
                r.n_requests += 1
                c.blocked += 1
                if self.record_requests:
                    r.per_request.append({"i": step, "t": t, "session": si, "n_blocks": n,
                                          "hit_blocks": 0, "transfer_s": 0.0,
                                          "recompute_s": recompute_s, "evict_wait_s": 0.0,
                                          "ttft_s": recompute_s, "infeasible": True, "api": api})
                end = t + api
                gap = None if nxt[step] is None else max(0.0, nxt[step] - end)
                self.policy.on_tool_call_start_with_context(
                    c, si, end, self._policy_duration_hint(gap, context), context)
                stall_open.add(si)
                continue

            k = c.lp(chain)
            r.hit_blocks += k
            r.ref_blocks += n

            # (a) pay to bring the resident prefix into the fast tier
            transfer_s = 0.0
            if k:
                if self.legacy:
                    for name in c.prefix_tiers(chain, k):
                        if name != self.fast:
                            for i in range(k):
                                b = chain[i]
                                nd = c.node.get(b)
                                if nd is not None and nd.tier == name:
                                    dt = c.promote(b, self.fast, t)
                                    transfer_s += dt
                                    r.promoted_bytes += c.block_bytes
                else:
                    need = [b for b in chain[:k] if c.node[b].tier != self.fast]
                    if need:
                        # The chain being served is pinned while it is being fetched,
                        # or make_room on the fast tier can evict the very prefix the
                        # request is about to attend over.
                        # A prefetching policy may have issued this fetch before the
                        # request arrived (oracle just-in-time prefetch); it then waits
                        # only for whatever has not landed by `t`.
                        issue_t = t
                        if hasattr(self.policy, "prefetch_issue_time"):
                            issue_t = min(t, self.policy.prefetch_issue_time(c, si, t))
                        c.pinned = set(chain)
                        try:
                            dt, wait = c.promote_many(need, self.fast, t, issue_t=issue_t, owner=si)
                        finally:
                            c.pinned = set()
                        transfer_s += dt
                        r.link_queue_wait_seconds += wait
                        r.link_queue_wait_self_s += c.req_wait_self
                        r.link_queue_wait_other_s += c.req_wait_other
                        r.link_queue_wait_avail_s += c.req_wait_avail
                        r.promoted_bytes += len(need) * c.block_bytes

            # (b) pay to recompute the missing suffix
            miss_tokens = (n - k) * self.tpb
            r.recomputed_tokens += miss_tokens
            recompute_s = self._recompute(miss_tokens)

            c.touch(chain, k, t)
            # (c) admit the new suffix; if that forces write-backs across the link, the
            # request waits for them to leave
            c.evict_complete_t = 0.0
            c.insert(chain, k, t, si)
            evict_wait = 0.0 if self.legacy else max(0.0, c.evict_complete_t - t)

            r.ttfts.append(transfer_s + recompute_s + evict_wait)
            if self.record_requests:
                r.per_request.append({"i": step, "t": t, "session": si, "n_blocks": n,
                                      "hit_blocks": k, "transfer_s": transfer_s,
                                      "recompute_s": recompute_s, "evict_wait_s": evict_wait,
                                      "ttft_s": transfer_s + recompute_s + evict_wait,
                                      "infeasible": False, "api": api})
            r.transfer_seconds += transfer_s
            r.recompute_seconds += recompute_s
            r.evict_wait_seconds += evict_wait
            r.n_requests += 1

            # open the next stall for this session
            end = t + api
            gap = None if nxt[step] is None else max(0.0, nxt[step] - end)
            self.policy.on_tool_call_start_with_context(
                c, si, end, self._policy_duration_hint(gap, context), context)
            stall_open.add(si)

            # Fast-tier bytes THIS SESSION holds across ITS stall: the quantity
            # TokenCake's temporal scheduler exists to reclaim, and which the
            # server-only literature never reports. Bucketed by stall length so the
            # autolab regime's share is visible.
            if gap is not None and gap > 0:
                open_stall[si] = (chain, gap, c.chain_blocks_in(chain, self.fast) * c.block_bytes)

            if self.occupancy_every and step % self.occupancy_every == 0:
                r.occupancy_samples.append({"t": t, **c.occupancy()})

        r.evictions = c.evictions
        r.demotions = c.demotions
        r.promotions = c.promotions
        r.blocked = c.blocked
        r.link_bytes = c.link_bytes
        r.demote_seconds = c.demote_seconds
        r.link_demote_seconds = c.link_demote_seconds
        q = self.stack.queue
        if q is not None:
            r.link_up_bytes = q.bytes["up"]
            r.link_down_bytes = q.bytes["down"]
            r.link_busy_up_s = q.busy_s["up"]
            r.link_busy_down_s = q.busy_s["down"]
            r.link_backlog_max_s = max(q.max_backlog_s.values())
        return r


def step_indexed(events):
    """Belady needs step indices, not wall-clock. Yields (step, event)."""
    return list(enumerate(events))
