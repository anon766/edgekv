"""Rescale tool-call durations from the coding-agent regime onto autolab timescales.

WHAT "TOOL-CALL DURATION" IS IN THIS TRACE -- read before editing:

AgentX events are `(t, session_id, chain, in_tokens, api)` where `t` is the request
arrival and `api` is the LLM call duration (upstream's prep.py reads it from the
trace field `api_time`). The TOOL CALL is therefore NOT `api` -- it is the gap
between one response finishing and the next request arriving:

    gap_i = t_i - (t_{i-1} + api_{i-1})

which is exactly what upstream's 03_recompute_by_gap.py measures. That gap is tool
execution plus any human pause. `api` is a property of the model and the serving
stack, not of the laboratory, so retiming MUST leave it alone and rescale the gap.

Getting this backwards would rescale inference time while leaving tool time at
coding-agent speed -- the exact opposite of the intended experiment, and it would
still produce plausible-looking output.

This is Phase I's autolab workload test and the axis prediction P2 rests on
(docs/00-hypothesis.md).

WHY THIS AND NOT A HAND-WRITTEN SYNTHETIC TRACE: the agent structure -- branching,
context growth per round, output/input ratio, tool-call arity, prefix-reuse depth --
stays exactly as measured in a real trace. Only the timing moves. We change one
variable, which is the difference between an instrument and a story.

LIMITATION, to be stated in the writeup: real autolab agents likely also differ
STRUCTURALLY (more branching per instrument, human-in-the-loop gates, different
context growth). Phase I does not model that. labgen (Phase II) does, and the week-1
outreach in docs/05-outreach.md is the attempt to get real traces to check it against.

Duration ranges below are sourced from the autolab literature, not invented. Update
the citation next to any number you change.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Regime:
    """A log-normal tool-duration distribution, specified by its 10th/90th percentile
    so the numbers in the table are the ones you can check against a paper."""
    name: str
    p10_s: float
    p90_s: float
    source: str

    def sample(self, rng: random.Random) -> float:
        lo, hi = math.log(self.p10_s), math.log(self.p90_s)
        mu = (lo + hi) / 2.0
        sigma = (hi - lo) / 2.563103  # z(0.9) - z(0.1) = 2.563103
        return math.exp(rng.gauss(mu, sigma))


REGIMES: dict[str, Regime] = {
    "lab_fast": Regime(
        "lab_fast", 30.0, 120.0,
        "Liquid handling / plate transfer. UniLabOS (2512.21766) liquid-handling "
        "workstation deployment; LIRA (s42004-025-01770-1) per-step loop."),
    "lab_mid": Regime(
        "lab_mid", 120.0, 1_200.0,
        "Characterization, imaging, chromatography. UniLabOS electrolyte foundry."),
    "lab_slow": Regime(
        "lab_slow", 1_200.0, 14_400.0,
        "Synthesis step / reaction / overnight run. UniLabOS modular organic "
        "synthesis platform."),
}

# A realistic multi-instrument workflow mixes timescales; a single-regime trace would
# be an easier target than reality and could manufacture our own result.
MIXED_WEIGHTS = {"lab_fast": 0.55, "lab_mid": 0.35, "lab_slow": 0.10}


def retime(duration_s: float, regime: str, rng: random.Random) -> float:
    """Map one as-collected tool-call duration onto `regime`.

    `coding` returns the input unchanged -- the as-collected baseline, and the
    control for every retimed run.
    """
    if regime == "coding":
        return duration_s
    if regime == "lab_mixed":
        r = rng.random()
        acc = 0.0
        for name, w in MIXED_WEIGHTS.items():
            acc += w
            if r <= acc:
                return REGIMES[name].sample(rng)
        return REGIMES["lab_fast"].sample(rng)
    return REGIMES[regime].sample(rng)


def retime_events(events, regime: str, seed: int = 0, keep_session_starts: bool = True):
    """Retime upstream-format events `(t, session_id, chain, in_tokens, api)`.

    Rebuilds each session's timeline:

        gap_i     = t_i - (t_{i-1} + api_{i-1})      # the tool call, as collected
        gap'_i    = retime(gap_i, regime)            # the same call, at lab timescale
        t'_i      = t'_{i-1} + api_{i-1} + gap'_i

    `api` is never modified. The first request of a session keeps its arrival time.

    MODEL: the agent blocks on the instrument, so a longer tool call pushes every
    later request in that session back by the same amount. For an autolab this is
    clearly right -- a synthesis step does not let the agent run ahead. It is
    recorded in docs/03-workloads.md as an assumption, not buried here.

    `keep_session_starts=True` holds each session's arrival fixed, so the session
    arrival RATE is unchanged and only session LIFETIME grows. By Little's law
    (L = lambda*W) that raises the number of concurrently-live sessions, which
    pushes cache pressure UP at the same time as longer gaps push hit rate DOWN.
    Both effects are real and they are not separable by assertion -- F-3 measures
    them. Do not claim a direction in the writeup that this function's output does
    not show.

    Returns a new sorted event list; the input is not modified.
    """
    if regime == "coding":
        return list(events)

    by_session: dict = {}
    for ev in events:
        by_session.setdefault(ev[1], []).append(ev)

    out = []
    for si, evs in by_session.items():
        evs.sort(key=lambda e: e[0])
        # Per-session RNG stream keyed by session id: adding or dropping a session
        # must not change any other session's draws, or runs stop being comparable.
        rng = random.Random((seed, si).__hash__())
        t_prev = api_prev = None
        t_new_prev = None
        for (t, sid, chain, intok, api) in evs:
            if t_prev is None:
                t_new = t
            else:
                gap = t - (t_prev + api_prev)
                # Clamp: overlapping/concurrent sub-requests can make this negative.
                # Those are not tool calls, so pass them through untouched.
                gap_new = retime(gap, regime, rng) if gap > 0 else gap
                t_new = t_new_prev + api_prev + gap_new
            out.append((t_new, sid, chain, intok, api))
            t_prev, api_prev, t_new_prev = t, api, t_new

    out.sort(key=lambda e: e[0])
    return out


def session_stats(events) -> dict:
    """Concurrency and span diagnostics, so retiming's effect is measured not assumed.

    KNOWN DEFECT (found 2026-09-14, fix before F-5 uses these numbers):
    `mean_live_sessions` is averaged over WALL-CLOCK, which a single straggler session
    dominates. Under lab_slow it reports 6.0 while `peak_live_sessions` is 120 and the
    wallclock is 3819 h -- almost all of that span has one session alive alone, and the
    mean says nothing about pressure during the part of the trace where the work is.

    Use `req_weighted_live` instead: concurrency sampled at each request, which is
    what the cache actually experiences. `mean_live_sessions` is kept only so the
    defect is visible rather than silently corrected away.
    """
    by_session: dict = {}
    for (t, si, _c, _i, api) in events:
        lo, hi = by_session.get(si, (t, t))
        by_session[si] = (min(lo, t), max(hi, t + api))

    spans = sorted(hi - lo for lo, hi in by_session.values())
    # Sweep the arrival/departure points to get concurrently-live sessions.
    points = []
    for lo, hi in by_session.values():
        points.append((lo, 1))
        points.append((hi, -1))
    points.sort()
    live = peak = 0
    area = 0.0
    prev_t = points[0][0] if points else 0.0
    for t, d in points:
        area += live * (t - prev_t)
        prev_t = t
        live += d
        peak = max(peak, live)
    total_t = (points[-1][0] - points[0][0]) if points else 1.0

    def pct(xs, q):
        return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0

    # Request-weighted concurrency: how many sessions were live at each request.
    # This is what the cache experiences; the wall-clock mean above is not.
    bounds = sorted(by_session.values())
    starts = sorted(lo for lo, _ in by_session.values())
    ends = sorted(hi for _, hi in by_session.values())
    import bisect
    live_at_req = []
    for (t, _si, _c, _i, _a) in events:
        live_at_req.append(bisect.bisect_right(starts, t) - bisect.bisect_right(ends, t))
    live_at_req.sort()

    def _pct(xs, q):
        return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0

    return {
        "n_sessions": len(by_session),
        "req_weighted_live_p50": _pct(live_at_req, 0.5),
        "req_weighted_live_p90": _pct(live_at_req, 0.9),
        "req_weighted_live_mean": sum(live_at_req) / max(1, len(live_at_req)),
        "span_p50_h": pct(spans, 0.5) / 3600.0,
        "span_p90_h": pct(spans, 0.9) / 3600.0,
        "span_max_h": (spans[-1] if spans else 0) / 3600.0,
        "wallclock_h": total_t / 3600.0,
        "peak_live_sessions": peak,
        "mean_live_sessions": area / max(total_t, 1e-9),
    }
