"""The Policy contract. Everything -- LRU, Belady, every reimplemented SOTA system,
and our Phase II design -- implements exactly this interface.

WHY THIS MATTERS: the comparison is apples-to-apples by construction. When a reviewer
asks "did you tune yours and not theirs?", the structural answer is that all of them
see the same events through the same interface on the same harness.

RELATION TO UPSTREAM: third_party/agentic-kv-cache's `replay.Base` has four hooks
(on_insert / on_touch / on_drop / on_becomes_leaf) plus `evict(cache, t)`. That is a
single-tier, recency-shaped interface. We extend it in three ways, one per assumption
in docs/00-hypothesis.md:

  A1  evict() -> place()      : the decision is not "drop or keep" but "which tier",
                                and "across the link" is one of the options, priced.
  A2  on_tool_call_start/end  : upstream never surfaces the stall. TokenCake's entire
                                temporal scheduler lives inside it, so a policy that
                                cannot see the stall cannot be reimplemented at all.
  A3  tier-aware promote      : residency alone is no longer the state; location is.

If a SOTA mechanism cannot be expressed through these hooks, DO NOT quietly bend the
policy to fit. Record the mismatch in docs/02-sota-matrix.md -- an interface a
published mechanism cannot fit is itself a finding about that mechanism's assumptions.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Decision:
    """What a policy wants done with a block.

    action:
      "keep"   - leave it where it is
      "demote" - move to `tier` (may cross the link; cost comes from TierStack)
      "drop"   - evict entirely, accept recompute on next use

    "drop" is a first-class choice, not a failure. Every system in the SOTA matrix
    treats eviction as loss to be minimized; the edge-regime claim is that under a
    slow link and hour-long stalls, dropping is sometimes correct.
    """
    action: str
    tier: str | None = None


@dataclass(frozen=True)
class ToolCallContext:
    """Optional planned duration and trace labels for the tool starting a stall."""

    tool_name: str | None = None
    protocol: str | None = None
    # The duration the lab orchestrator announces when the tool call starts (LabGen
    # --declared-sigma). Not the true duration: a policy that reads this is not an oracle.
    # None when the trace has no declaration (AgentX, older LabGen traces).
    declared_duration_s: float | None = None
    # Masih's name for the same idea (2026-11-23); the engine passes it to non-oracle
    # policies as expected_duration. The bridge fills it from either trace field.
    planned_duration_s: float | None = None


class Policy(ABC):
    """Base class for every cache management policy.

    Implementations must be deterministic given (trace, config, seed) -- results are
    compared across machines and a nondeterministic policy is not reproducible.
    """

    name: str = "unnamed"

    # --- residency events (upstream-compatible) ---------------------------
    def on_insert(self, cache, block, t: float) -> None: ...
    def on_touch(self, cache, block, t: float) -> None: ...
    def on_drop(self, cache, block, node) -> None: ...
    def on_becomes_leaf(self, cache, block) -> None: ...

    # --- tool-call stalls: the A2 axis ------------------------------------
    def on_tool_call_start(self, cache, session_id, t: float, expected_duration: float | None) -> None:
        """A session has stalled on a tool call.

        In normal runs, `expected_duration` is the trace's planned estimate when
        available, otherwise None. `oracle_stalls=True` replaces it with the true
        observed gap for an explicit oracle ablation. Actual duration is measured at
        `on_tool_call_end`; the plan and outcome must stay separate.
        """

    def on_tool_call_start_with_context(self, cache, session_id, t: float,
                                        expected_duration: float | None,
                                        context: ToolCallContext | None = None) -> None:
        """Context-aware extension; legacy policies continue to receive the old hook."""
        self.on_tool_call_start(cache, session_id, t, expected_duration)

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        """The stall ended; this session's KV is about to be needed again."""

    def on_session_attached(self, cache, block, session_id) -> None:
        """A session was recorded as an owner of a resident block (after its insert). Lets a
        policy that keys on session ownership reclassify the block. (From Masih's branch.)"""

    # --- placement: the A1/A3 axis ----------------------------------------
    @abstractmethod
    def select_victim(self, cache, tier: str, t: float):
        """Which resident block in `tier` should be reconsidered? None if none can be.

        Split from place() deliberately. Upstream's single evict() conflates two
        decisions -- *which* block and *what to do with it* -- and that conflation is
        what makes an offload-aware policy awkward to express: TokenCake's spatial
        scheduler picks the victim while its temporal scheduler decides the action.
        Keeping them separate lets a policy override one and inherit the other, which
        is how the SOTA reimplementations are meant to be built.

        Must return a block that `cache.is_leaf()` accepts, or None. Returning a
        non-leaf would break the radix invariant.
        """

    @abstractmethod
    def place(self, cache, block, t: float, stack) -> Decision:
        """Where should `block` go when its current tier is over capacity?

        Replaces upstream's boolean evict(). Returning Decision("drop") reproduces
        upstream behavior exactly, which is how LRULeaf stays a faithful baseline.
        """

    def on_prefetch_tick(self, cache, t: float, stack) -> list:
        """Optional: blocks to promote toward faster tiers, off the critical path.

        Prefetch is where CacheScout and TokenCake's predictive upload live. Over a
        slow link a wrong prefetch is not merely wasted -- it consumes the bandwidth
        a correct one needed. `bytes over link` in the metrics is what exposes that,
        and it is a number the server-only literature never has to report.
        """
        return []
