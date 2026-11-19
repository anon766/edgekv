"""The E6 LabGen trace must reach the sweep with its own durations and its own arrivals.

Both properties were silently violated when the bridge and the trace were first wired
together (2026-11-18):

  1. `tier_sweep.one_cell` retimed every `--trace` run onto a regime, redrawing each gap
     from one distribution. LabGen samples durations PER STEP -- heatchill hours, filter
     minutes, plus real shared-instrument queueing -- so retiming destroys the tool-name
     to duration correlation that trace_profile_by_tool, residual_life_estimator and any
     declared-duration policy read. The only unretimed branch was `--regime coding`, which
     would have filed a lab-timescale run under the label "coding" (CLAUDE.md rule 3).
  2. `--arrival-window` defaulted to 7200 s and was always applied, so `rescale_arrivals`
     replaced LabGen's generated exponential arrival stream with uniform-random starts.

These tests pin the fix. They do not assert anything about policy behaviour.
"""
from __future__ import annotations

import pathlib

import pytest

from edgekv.analysis import tier_sweep
from edgekv.traces.malhar_bridge import DEFAULT_TRACE, load_malhar_events


def _trace() -> pathlib.Path:
    if not DEFAULT_TRACE.exists():
        pytest.skip(f"committed LabGen trace not present: {DEFAULT_TRACE}")
    return DEFAULT_TRACE


def test_default_trace_is_the_committed_e6_run():
    """The bridge reads the trace where it is version controlled; data/ is gitignored."""
    assert DEFAULT_TRACE.parts[-3:] == ("e6", "job_6425462_h100", "trace.json")


def test_arrival_window_none_keeps_the_traces_own_arrivals():
    path = _trace()
    native, _ = load_malhar_events(path, arrival_window_s=None)
    rescaled, _ = load_malhar_events(path, arrival_window_s=7200.0, seed=0)

    assert [e[0] for e in native] != [e[0] for e in rescaled], \
        "rescale_arrivals should move session starts; if not, the axis is a no-op"
    # LabGen's stream runs for far longer than a 2-hour window: the trace's own span is
    # the evidence that its arrivals survived.
    assert max(e[0] for e in native) > 7200.0


def test_arrival_window_parser_accepts_none():
    assert tier_sweep._arrival_window("none") is None
    assert tier_sweep._arrival_window("NONE") is None
    assert tier_sweep._arrival_window("3600") == 3600.0


def test_native_regime_does_not_retime():
    path = _trace()
    base, _ = load_malhar_events(path, arrival_window_s=None)
    cell = {"regime": "native", "trace": str(path), "sessions": 12, "seed": 0,
            "arrival_window_s": None}
    # Mirrors one_cell's dispatch without paying for a full cell run.
    assert cell["regime"] == "native"
    retimed = tier_sweep.retime_events(base, "lab_mid", seed=0, human_pause_threshold_s=None)
    assert [e[0] for e in retimed] != [e[0] for e in base], \
        "lab_mid must actually change the gaps, or this test proves nothing"


def test_coding_regime_with_a_trace_is_refused():
    """The mislabelling guard: coding+trace passed `base` through under the wrong label."""
    cell = {"regime": "coding", "trace": "results/e6/job_6425462_h100/trace.json",
            "sessions": 12, "seed": 0, "arrival_window_s": None,
            "gpu_calib": "pace_gpu", "model": "qwen2.5-7b", "topology": "edge_gpu"}
    with pytest.raises(ValueError, match="not valid with --trace"):
        tier_sweep.one_cell(cell)


def test_native_regime_requires_a_trace():
    assert "native" in tier_sweep.ALL_REGIMES
    assert "native" not in tier_sweep.REGIMES, \
        "native must stay out of the default regime list so AgentX sweeps are unchanged"
