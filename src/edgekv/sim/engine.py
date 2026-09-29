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
"""
from __future__ import annotations

import collections
import statistics
from dataclasses import dataclass, field

from .cost import recompute_time
from .radix import TieredCache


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
    evictions: int = 0
    demotions: int = 0
    promotions: int = 0
    blocked: int = 0
    ttfts: list[float] = field(default_factory=list)
    transfer_seconds: float = 0.0
    recompute_seconds: float = 0.0
    idle_hbm_byte_seconds: float = 0.0
    occupancy_samples: list[dict] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.hit_blocks / max(1, self.ref_blocks)

    def summary(self) -> dict:
        t = sorted(self.ttfts)

        def pct(q):
            return t[min(len(t) - 1, int(q * len(t)))] if t else 0.0

        return {
            "policy": self.policy,
            "topology": self.topology,
            "provenance": self.provenance,
            "n_requests": self.n_requests,
            "hit_rate": self.hit_rate,
            "ttft_p50": pct(0.50),
            "ttft_p95": pct(0.95),
            "ttft_mean": statistics.fmean(t) if t else 0.0,
            "recomputed_tokens": self.recomputed_tokens,
            "recompute_seconds": self.recompute_seconds,
            "transfer_seconds": self.transfer_seconds,
            "link_bytes": self.link_bytes,
            "promoted_bytes": self.promoted_bytes,
            "evictions": self.evictions,
            "demotions": self.demotions,
            "promotions": self.promotions,
            "blocked": self.blocked,
            "idle_hbm_byte_seconds": self.idle_hbm_byte_seconds,
        }


class Engine:
    """Replay `events` through a TieredCache under `policy`.

    `events` are `(t, session_id, chain, in_tokens, api)`, sorted by t -- upstream's
    format, so the same traces and loaders work unchanged.
    """

    def __init__(self, events, stack, policy, tok_per_block: int,
                 kv_bytes_per_token: int, calib: dict, device: str = "server_gpu",
                 occupancy_every: int = 500):
        self.ev = events
        self.stack = stack
        self.policy = policy
        self.tpb = tok_per_block
        self.kvbpt = kv_bytes_per_token
        self.calib = calib
        self.device = device
        self.occupancy_every = occupancy_every
        self.cache = TieredCache(stack, policy, tok_per_block, kv_bytes_per_token)
        self.fast = stack.tiers[0].name

    def run(self) -> RunResult:
        r = RunResult(policy=getattr(self.policy, "name", type(self.policy).__name__),
                      topology=self.stack.name, provenance=self.stack.describe())
        c = self.cache

        # A session's tool call is the gap from its last response ending to its next
        # request arriving. We know a stall's duration only once the next request
        # shows up, so stalls are emitted lazily: on_tool_call_start when a response
        # ends, on_tool_call_end when the session returns.
        last_end: dict = {}
        stall_open: set = set()

        for step, (t, si, chain, intok, api) in enumerate(self.ev):
            # close this session's stall, if it had one
            if si in stall_open:
                self.policy.on_tool_call_end(c, si, t)
                stall_open.discard(si)

            c.step = step
            n = len(chain)
            k = c.lp(chain)
            r.hit_blocks += k
            r.ref_blocks += n

            # (a) pay to bring the resident prefix into the fast tier
            transfer_s = 0.0
            if k:
                for name, cnt in c.prefix_tiers(chain, k).items():
                    if name != self.fast:
                        for i in range(k):
                            b = chain[i]
                            nd = c.node.get(b)
                            if nd is not None and nd.tier == name:
                                dt = c.promote(b, self.fast, t)
                                transfer_s += dt
                                r.promoted_bytes += c.block_bytes

            # (b) pay to recompute the missing suffix
            miss_tokens = (n - k) * self.tpb
            r.recomputed_tokens += miss_tokens
            recompute_s = recompute_time(miss_tokens, self.device, self.calib) if miss_tokens else 0.0

            r.ttfts.append(transfer_s + recompute_s)
            r.transfer_seconds += transfer_s
            r.recompute_seconds += recompute_s
            r.n_requests += 1

            c.touch(chain, k, t)
            c.insert(chain, k, t, si)

            # open the next stall for this session
            end = t + api
            last_end[si] = end
            self.policy.on_tool_call_start(c, si, end, None)
            stall_open.add(si)

            # idle fast-tier bytes held across the stall: the quantity TokenCake's
            # temporal scheduler exists to reclaim, and which the server-only
            # literature never reports
            held = sum(cnt for name, cnt in c.blocks_per_tier().items() if name == self.fast)
            r.idle_hbm_byte_seconds += held * c.block_bytes * api

            if self.occupancy_every and step % self.occupancy_every == 0:
                r.occupancy_samples.append({"t": t, **c.occupancy()})

        r.evictions = c.evictions
        r.demotions = c.demotions
        r.promotions = c.promotions
        r.blocked = c.blocked
        r.link_bytes = c.link_bytes
        return r


def step_indexed(events):
    """Belady needs step indices, not wall-clock. Yields (step, event)."""
    return list(enumerate(events))
