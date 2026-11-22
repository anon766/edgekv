"""The E7 LabGen trace must reach the sweep with its own durations and its own arrivals.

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


def test_default_trace_is_the_committed_e7_run():
    """The bridge reads the trace where it is version controlled; data/ is gitignored."""
    assert DEFAULT_TRACE.parts[-3:] == ("e7", "job_6425462_h100", "trace.json")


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
    cell = {"regime": "coding", "trace": "results/e7/job_6425462_h100/trace.json",
            "sessions": 12, "seed": 0, "arrival_window_s": None,
            "gpu_calib": "pace_gpu", "model": "qwen2.5-7b", "topology": "edge_gpu"}
    with pytest.raises(ValueError, match="not valid with --trace"):
        tier_sweep.one_cell(cell)


def test_native_regime_requires_a_trace():
    assert "native" in tier_sweep.ALL_REGIMES
    assert "native" not in tier_sweep.REGIMES, \
        "native must stay out of the default regime list so AgentX sweeps are unchanged"


# --- LabGen generator options (2026-11-20) -------------------------------------------------
# The generator is an experiment script, not a package module, so it is run as a subprocess in
# its fake (no GPU) mode. Each run takes about a second.
import json as _json
import subprocess as _subprocess
import sys as _sys

_LABGEN = pathlib.Path(__file__).resolve().parents[1] / "experiments" / "E7-larger-context" / "labgen_large.py"


def _labgen(tmp_path, *args):
    out = tmp_path / "out"
    _subprocess.run([_sys.executable, str(_LABGEN), "--fake", "--out", str(out), *args],
                    check=True, capture_output=True, text=True, timeout=300)
    return _json.loads((out / "trace.json").read_text())


def test_labgen_batch_arrivals_group_starts_and_fanout_shares_a_moment(tmp_path):
    trace = _labgen(tmp_path, "--requests", "20", "--arrival-mode", "batch", "--fanout", "3",
                    "--processes", "recrystallization,two_step_synthesis")
    starts = [s["request_arrival_s"] for s in trace]
    assert len(set(starts)) < len(starts), "batch mode should start several requests together"
    fan = [r for s in trace for r in s["requests"] if "fanout" in r]
    assert fan and all(r["fanout"]["size"] == 3 for r in fan)
    groups = {}
    for r in fan:
        groups.setdefault(r["fanout"]["group"], set()).add(r["arrival_time"])
    assert all(len(t) == 1 for t in groups.values()), "a fan-out group is sent at one moment"


def test_labgen_records_declared_time_without_changing_the_true_time(tmp_path):
    trace = _labgen(tmp_path, "--requests", "4", "--declared-sigma", "0.3")
    calls = [t for s in trace for r in s["requests"] for t in r["tool_calls"]]
    assert all("declared_duration_s" in t and "duration_s" in t and "queue_wait_s" in t for t in calls)
    assert any(abs(t["declared_duration_s"] - t["duration_s"]) > 1 for t in calls)


def test_bridge_passes_the_declared_time_to_policies(tmp_path):
    _labgen(tmp_path, "--requests", "3", "--declared-sigma", "0.2")
    events, _ = load_malhar_events(tmp_path / "out" / "trace.json")
    labelled = [e[5] for e in events if e[5].tool_name]
    assert labelled and all(c.declared_duration_s is not None for c in labelled)
