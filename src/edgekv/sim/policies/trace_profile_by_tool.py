"""Return-gap profiling keyed by named tool and workflow protocol.

This variant learns only from completed stalls in the current replay. It uses the
same conditional-remaining-gap estimate and eviction behavior as
``TraceProfileReturnDrop``; only the history pools differ.
"""
from __future__ import annotations

import bisect
import math

from .base import ToolCallContext
from .trace_profile import TraceProfileReturnDrop


class TraceProfileByToolDrop(TraceProfileReturnDrop):
    """Evict contexts using completed return gaps for the current tool/protocol."""

    name = "trace-profile-by-tool-drop"

    def __init__(self, pool: int = 64, min_profile_samples: int = 3, sim=None):
        super().__init__(pool=pool, min_session_samples=min_profile_samples, sim=sim)
        self.min_profile_samples = min_profile_samples
        self.gaps_by_tool: dict[str, list[float]] = {}
        self.gaps_by_protocol_tool: dict[tuple[str, str], list[float]] = {}
        self.stall_context: dict[object, tuple[str | None, str | None] | None] = {}

    def _source(self, session_id) -> list[float]:
        context = self.stall_context.get(session_id)
        if context is None:
            return self.gaps_all

        protocol, tool_name = context
        if not tool_name:
            return self.gaps_all

        if protocol:
            exact = self.gaps_by_protocol_tool.get((protocol, tool_name), ())
            if len(exact) >= self.min_profile_samples:
                return exact

        by_tool = self.gaps_by_tool.get(tool_name, ())
        if len(by_tool) >= self.min_profile_samples:
            return by_tool
        return self.gaps_all

    def on_tool_call_start(self, cache, session_id, t: float, expected_duration) -> None:
        self.on_tool_call_start_with_context(cache, session_id, t, expected_duration, None)

    def on_tool_call_start_with_context(self, cache, session_id, t: float,
                                        expected_duration,
                                        context: ToolCallContext | None = None) -> None:
        labels = None
        if context is not None:
            labels = (context.protocol, context.tool_name)
        self.stall_context[session_id] = labels
        # Keep the inherited start-time bookkeeping and conditional-gap estimate.
        super().on_tool_call_start(cache, session_id, t, expected_duration)

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        started = self.stall_start.pop(session_id, None)
        predicted = self.predicted_duration.pop(session_id, None)
        labels = self.stall_context.pop(session_id, None)
        if started is None:
            return

        actual = max(0.0, t - started)
        if predicted is not None and predicted > 0.0 and actual > 0.0:
            self.n_predictions += 1
            # Keep the same prediction-error accounting as TraceProfileReturnDrop.
            self.abs_log_error_sum += abs(math.log(predicted / actual))

        bisect.insort(self.gaps_all, actual)
        if labels is None:
            return
        protocol, tool_name = labels
        if not tool_name:
            return
        bisect.insort(self.gaps_by_tool.setdefault(tool_name, []), actual)
        if protocol:
            bisect.insort(
                self.gaps_by_protocol_tool.setdefault((protocol, tool_name), []), actual)

    def summary(self) -> dict:
        return {
            **super().summary(),
            "tool_profiles": len(self.gaps_by_tool),
            "protocol_tool_profiles": len(self.gaps_by_protocol_tool),
            "tool_observations": sum(map(len, self.gaps_by_tool.values())),
            "protocol_tool_observations": sum(map(len, self.gaps_by_protocol_tool.values())),
        }
