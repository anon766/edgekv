"""Tests for the two F-3 fixes: human-pause splitting and concurrency matching.

Both fixes exist to remove a confound, so the tests check that the confound is
actually gone -- not merely that the code runs.
"""
import random

import pytest

from edgekv.traces.retime import (HUMAN_PAUSE_THRESHOLD_S, match_concurrency,
                                  rescale_arrivals, retime_events, session_stats)


def _events(n_sessions=6, n_req=12, gap=2.0, api=1.0, long_gap_at=None):
    """Synthetic events: (t, session, chain, in_tokens, api)."""
    ev = []
    for s in range(n_sessions):
        t = float(s * 10)
        for i in range(n_req):
            ev.append((t, s, tuple(range(s * 1000, s * 1000 + 5)), 100, api))
            g = long_gap_at if (long_gap_at and i == n_req // 2) else gap
            t += api + g
    return sorted(ev)


# --- fix 2: human pauses must survive retiming -------------------------------

def test_human_pause_is_not_retimed():
    """A 2-hour gap is a person, not an instrument. Compressing it to 60s would
    erase exactly the idle structure assumption A2 is about."""
    ev = _events(n_sessions=2, n_req=5, gap=2.0, long_gap_at=7200.0)
    out = retime_events(ev, "lab_fast", seed=0, human_pause_threshold_s=50.0)

    gaps = []
    by = {}
    for e in out:
        by.setdefault(e[1], []).append(e)
    for s, es in by.items():
        es.sort(key=lambda x: x[0])
        for a, b in zip(es, es[1:]):
            gaps.append(b[0] - (a[0] + a[4]))

    assert any(g > 7000 for g in gaps), "the human pause was compressed away"


def test_short_gaps_are_retimed():
    ev = _events(n_sessions=2, n_req=6, gap=2.0)
    out = retime_events(ev, "lab_slow", seed=0, human_pause_threshold_s=50.0)
    by = {}
    for e in out:
        by.setdefault(e[1], []).append(e)
    gaps = []
    for s, es in by.items():
        es.sort(key=lambda x: x[0])
        gaps += [b[0] - (a[0] + a[4]) for a, b in zip(es, es[1:])]
    assert min(gaps) > 60, "2s tool gaps should have become lab_slow-scale"


def test_threshold_none_reproduces_prefix_behaviour():
    """Passing None must retime everything -- the pre-fix path, kept so the two
    can be compared rather than silently replaced."""
    ev = _events(n_sessions=2, n_req=5, gap=2.0, long_gap_at=7200.0)
    out = retime_events(ev, "lab_fast", seed=0, human_pause_threshold_s=None)
    by = {}
    for e in out:
        by.setdefault(e[1], []).append(e)
    gaps = []
    for s, es in by.items():
        es.sort(key=lambda x: x[0])
        gaps += [b[0] - (a[0] + a[4]) for a, b in zip(es, es[1:])]
    assert max(gaps) < 600, "with the split disabled, nothing should stay at 2h"


def test_api_is_never_modified():
    """`api` is LLM inference time, a property of the serving stack, not the lab.
    Retiming it would be the opposite of the intended experiment."""
    ev = _events()
    out = retime_events(ev, "lab_slow", seed=0)
    assert sorted(e[4] for e in ev) == sorted(e[4] for e in out)


# --- fix 1: concurrency must be controllable ---------------------------------

def test_rescale_arrivals_preserves_intra_session_timing():
    ev = _events(n_sessions=4, n_req=8)
    out = rescale_arrivals(ev, 500.0, seed=1)

    def deltas(evs):
        by = {}
        for e in evs:
            by.setdefault(e[1], []).append(e)
        return {s: [round(b[0] - a[0], 6) for a, b in zip(sorted(v), sorted(v)[1:])]
                for s, v in by.items()}

    assert deltas(ev) == deltas(out)


def test_tighter_window_raises_concurrency():
    ev = _events(n_sessions=20, n_req=10)
    spread = session_stats(rescale_arrivals(ev, 1e5, seed=0))["req_weighted_live_p50"]
    packed = session_stats(rescale_arrivals(ev, 1.0, seed=0))["req_weighted_live_p50"]
    assert packed > spread


def test_match_concurrency_hits_its_target():
    ev = _events(n_sessions=30, n_req=10)
    out, window, live = match_concurrency(ev, 10, seed=0)
    assert abs(session_stats(out)["req_weighted_live_p50"] - 10) <= 2


def test_matching_removes_the_request_rate_confound():
    """The point of fix 1: two regimes with very different gap scales must end up at
    the same concurrency, so a hit-rate difference cannot be blamed on crowding."""
    base = _events(n_sessions=30, n_req=10)
    fast = retime_events(base, "lab_fast", seed=0)
    slow = retime_events(base, "lab_slow", seed=0)

    raw = abs(session_stats(fast)["req_weighted_live_p50"]
              - session_stats(slow)["req_weighted_live_p50"])

    f, _, _ = match_concurrency(fast, 12, seed=0)
    s, _, _ = match_concurrency(slow, 12, seed=0)
    matched = abs(session_stats(f)["req_weighted_live_p50"]
                  - session_stats(s)["req_weighted_live_p50"])

    assert matched <= max(2, raw), "matching should not make concurrency diverge"
    assert matched <= 2


def test_session_stats_reports_both_concurrency_measures():
    """The wall-clock mean is kept but known-broken; the request-weighted one is the
    real measure. Both must be present so the defect stays visible."""
    st = session_stats(_events())
    assert "req_weighted_live_p50" in st
    assert "mean_live_sessions" in st
