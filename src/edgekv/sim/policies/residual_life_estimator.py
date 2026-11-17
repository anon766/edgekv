"""Warm-started online residual-life prediction for tool-call stalls.

Initial durations are priors, not trace observations. They are kept separate from a
rolling window of completed calls, so reports can distinguish the warm start from what
the policy actually learned during replay. A running call's expected duration is never
read.

For a labeled trace, histories are selected by (protocol, tool), then by tool, then by
the global history. AgentX has no tool labels, so it uses the global prior and the
completed gaps observed so far in that replay.
"""
from __future__ import annotations

import bisect
import math
import statistics
from collections import deque
from collections.abc import Iterable, Mapping

from .base import ToolCallContext
from .trace_profile_by_tool import TraceProfileByToolDrop


# A broad initial prior for long-running autonomous workflows. These are synthetic
# estimates (20, 40, and 60 minutes), not durations read from the evaluated trace.
DEFAULT_INITIAL_GLOBAL_DURATIONS_S = (20 * 60.0, 40 * 60.0, 60 * 60.0)


def _durations(values: Iterable[float], label: str) -> tuple[float, ...]:
    result = tuple(sorted(float(value) for value in values))
    if any(not math.isfinite(value) or value < 0.0 for value in result):
        raise ValueError(f"{label} must contain finite, non-negative durations")
    return result


class ResidualLifeEstimatorDrop(TraceProfileByToolDrop):
    """Drop the LRU-sampled leaf predicted to be needed furthest in the future.

    At elapsed time ``e``, estimate remaining time as the median of ``T - e`` for
    historical durations ``T >= e``. If fewer than ``min_residual_samples`` durations
    qualify, fall back to ``max(0, median(history) - e)``. Completed durations are
    retained in a per-category rolling window; the initial estimates remain separate.
    """

    name = "residual-life-estimator-drop"

    def __init__(self, pool: int = 64, min_profile_samples: int = 3,
                 min_residual_samples: int = 3, history_window: int = 100,
                 initial_global_durations_s: Iterable[float] = DEFAULT_INITIAL_GLOBAL_DURATIONS_S,
                 initial_by_tool: Mapping[str, Iterable[float]] | None = None,
                 initial_by_protocol_tool: Mapping[tuple[str, str], Iterable[float]] | None = None,
                 sim=None):
        if history_window < 1:
            raise ValueError("history_window must be positive")
        if min_residual_samples < 1:
            raise ValueError("min_residual_samples must be positive")
        super().__init__(pool=pool, min_profile_samples=min_profile_samples, sim=sim)

        self.history_window = history_window
        self.min_residual_samples = min_residual_samples
        self.initial_global_durations_s = _durations(
            initial_global_durations_s, "initial_global_durations_s")
        self.initial_by_tool = {
            str(tool): _durations(values, f"initial_by_tool[{tool!r}]")
            for tool, values in (initial_by_tool or {}).items()
        }
        self.initial_by_protocol_tool = {
            (str(protocol), str(tool)): _durations(
                values, f"initial_by_protocol_tool[{(protocol, tool)!r}]")
            for (protocol, tool), values in (initial_by_protocol_tool or {}).items()
        }

        self._observed_all: deque[float] = deque(maxlen=history_window)
        self._observed_by_tool: dict[str, deque[float]] = {}
        self._observed_by_protocol_tool: dict[tuple[str, str], deque[float]] = {}
        self.observed_gaps_total = 0
        self.remaining_prediction_samples: dict[object, dict[float, float]] = {}
        self.remaining_error_sum_s = 0.0
        self.remaining_error_count = 0

    @staticmethod
    def _combined(initial: Iterable[float], observed: Iterable[float]) -> list[float]:
        return sorted((*initial, *observed))

    def _source(self, session_id) -> list[float]:
        """Choose the narrowest adequately seeded or observed history."""
        context = self.stall_context.get(session_id)
        if context is not None:
            protocol, tool_name = context
            if tool_name:
                key = (protocol, tool_name) if protocol else None
                if key is not None:
                    exact = self._combined(
                        self.initial_by_protocol_tool.get(key, ()),
                        self._observed_by_protocol_tool.get(key, ()))
                    if len(exact) >= self.min_profile_samples:
                        return exact

                by_tool = self._combined(
                    self.initial_by_tool.get(tool_name, ()),
                    self._observed_by_tool.get(tool_name, ()))
                if len(by_tool) >= self.min_profile_samples:
                    return by_tool

        return self._combined(self.initial_global_durations_s, self._observed_all)

    def _remaining(self, session_id, elapsed: float) -> float | None:
        """Median residual life, with the design note's median-minus-elapsed fallback."""
        source = self._source(session_id)
        if not source:
            return None

        elapsed = max(0.0, elapsed)
        first = bisect.bisect_left(source, elapsed)
        qualifying = len(source) - first
        if qualifying >= self.min_residual_samples:
            # Subtracting a constant preserves the median; use statistics.median so
            # even-sized tails average their two center values.
            median_total = statistics.median(source[first:])
            return max(0.0, float(median_total) - elapsed)

        return max(0.0, float(statistics.median(source)) - elapsed)

    def on_tool_call_start_with_context(self, cache, session_id, t: float,
                                        expected_duration,
                                        context: ToolCallContext | None = None) -> None:
        # The inherited start hook records the start and predicts from prior history;
        # expected_duration is passed through only to preserve the callback contract.
        super().on_tool_call_start_with_context(
            cache, session_id, t, expected_duration, context)
        predicted = self.predicted_duration.get(session_id)
        self.remaining_prediction_samples[session_id] = (
            {float(t): float(predicted)} if predicted is not None else {})

    def _return_time(self, session_id, t: float) -> float:
        started = self.stall_start.get(session_id)
        if started is None:
            return t
        elapsed = max(0.0, t - started)
        remaining = self._remaining(session_id, elapsed)
        if remaining is None:
            return t
        self.remaining_prediction_samples.setdefault(session_id, {}).setdefault(
            float(t), remaining)
        return t + remaining

    def on_tool_call_end(self, cache, session_id, t: float) -> None:
        started = self.stall_start.pop(session_id, None)
        predicted = self.predicted_duration.pop(session_id, None)
        labels = self.stall_context.pop(session_id, None)
        samples = self.remaining_prediction_samples.pop(session_id, {})
        if started is None:
            return

        actual = max(0.0, t - started)
        if predicted is not None and predicted > 0.0 and actual > 0.0:
            self.n_predictions += 1
            self.abs_log_error_sum += abs(math.log(predicted / actual))
        for prediction_time, remaining in samples.items():
            actual_remaining = max(0.0, t - prediction_time)
            self.remaining_error_sum_s += abs(remaining - actual_remaining)
            self.remaining_error_count += 1

        self.observed_gaps_total += 1
        self._observed_all.append(actual)
        self.gaps_all = sorted(self._observed_all)

        if labels is None:
            return
        protocol, tool_name = labels
        if not tool_name:
            return

        by_tool = self._observed_by_tool.setdefault(
            tool_name, deque(maxlen=self.history_window))
        by_tool.append(actual)
        self.gaps_by_tool[tool_name] = sorted(by_tool)
        if protocol:
            key = (protocol, tool_name)
            by_pair = self._observed_by_protocol_tool.setdefault(
                key, deque(maxlen=self.history_window))
            by_pair.append(actual)
            self.gaps_by_protocol_tool[key] = sorted(by_pair)

    def summary(self) -> dict:
        n = self.n_predictions
        return {
            "observed_gaps": self.observed_gaps_total,
            "observations_retained_global": len(self._observed_all),
            "median_observed_gap_s": statistics.median(self._observed_all)
            if self._observed_all else None,
            "initial_global_samples": len(self.initial_global_durations_s),
            "initial_tool_profiles": len(self.initial_by_tool),
            "initial_protocol_tool_profiles": len(self.initial_by_protocol_tool),
            "history_window": self.history_window,
            "predictions": n,
            "mean_abs_log_error": self.abs_log_error_sum / n if n else None,
            "remaining_prediction_samples": self.remaining_error_count,
            "mean_abs_remaining_error_s": self.remaining_error_sum_s / self.remaining_error_count
            if self.remaining_error_count else None,
            "tool_profiles": len(self.gaps_by_tool),
            "protocol_tool_profiles": len(self.gaps_by_protocol_tool),
            "tool_observations_retained": sum(map(len, self._observed_by_tool.values())),
            "protocol_tool_observations_retained": sum(
                map(len, self._observed_by_protocol_tool.values())),
            "victims": self.n_victims,
            "evicted_stalled": self.evicted_stalled,
            "evicted_active": self.evicted_active,
        }
