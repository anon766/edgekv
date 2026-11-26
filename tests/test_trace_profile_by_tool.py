"""Tool-aware return-gap profiling and the optional event context path."""
from __future__ import annotations

import json

from edgekv.analysis.malhar_tool_profile import DEFAULT_TRACE, load_malhar_events
from edgekv.sim.cost import load_calibration, load_stack
from edgekv.sim.engine import Engine
from edgekv.sim.policies.base import ToolCallContext
from edgekv.sim.policies.lru_leaf import LRULeafDrop
from edgekv.sim.policies.trace_profile import TraceProfileReturnDrop
from edgekv.sim.policies.trace_profile_by_tool import TraceProfileByToolDrop
from edgekv.traces.retime import retime_events, session_stats

TPB, KVB = 64, 57_344


def _observe(policy, session, gap, protocol, tool):
    policy.on_tool_call_start_with_context(
        None, session, 0.0, 1e9,
        ToolCallContext(tool_name=tool, protocol=protocol))
    policy.on_tool_call_end(None, session, float(gap))


def test_profiles_fall_back_from_protocol_tool_to_tool_then_global():
    policy = TraceProfileByToolDrop(min_profile_samples=3)
    _observe(policy, "a0", 10, "protocol-a", "mix")
    _observe(policy, "a1", 30, "protocol-a", "mix")
    _observe(policy, "b0", 50, "protocol-b", "mix")
    _observe(policy, "other", 100, "protocol-a", "heat")

    # Protocol A has only two examples, so the same tool's cross-protocol pool wins.
    policy.on_tool_call_start_with_context(
        None, "probe-tool", 0.0, None,
        ToolCallContext(tool_name="mix", protocol="protocol-a"))
    assert policy._source("probe-tool") is policy.gaps_by_tool["mix"]
    assert policy.predicted_duration["probe-tool"] == 30.0

    # With three exact examples, that narrower pool takes precedence.
    exact_policy = TraceProfileByToolDrop(min_profile_samples=3)
    for session, gap in enumerate((1, 2, 3)):
        _observe(exact_policy, f"exact-{session}", gap, "protocol-a", "mix")
    for session, gap in enumerate((100, 200, 300)):
        _observe(exact_policy, f"shared-{session}", gap, "protocol-b", "mix")
    exact_policy.on_tool_call_start_with_context(
        None, "probe-exact", 0.0, None,
        ToolCallContext(tool_name="mix", protocol="protocol-a"))
    assert exact_policy._source("probe-exact") is exact_policy.gaps_by_protocol_tool[("protocol-a", "mix")]
    assert exact_policy.predicted_duration["probe-exact"] == 2.0

    # An unseen tool uses only the replay-wide profile.
    policy.on_tool_call_start_with_context(
        None, "probe-global", 0.0, None,
        ToolCallContext(tool_name="unknown", protocol="protocol-a"))
    assert policy._source("probe-global") is policy.gaps_all


def test_only_completed_stalls_train_named_histories():
    policy = TraceProfileByToolDrop()
    policy.on_tool_call_start_with_context(
        None, "unfinished", 0.0, 9999.0,
        ToolCallContext(tool_name="assay", protocol="chemistry"))
    assert policy.gaps_all == []
    assert policy.gaps_by_tool == {}

    policy.on_tool_call_end(None, "unfinished", 42.0)
    assert policy.gaps_all == [42.0]
    assert policy.gaps_by_tool == {"assay": [42.0]}
    assert policy.gaps_by_protocol_tool == {("chemistry", "assay"): [42.0]}

    # A gap spanning multiple calls has no unique tool label and updates only global history.
    policy.on_tool_call_start_with_context(
        None, "ambiguous", 10.0, None, ToolCallContext(protocol="chemistry"))
    policy.on_tool_call_end(None, "ambiguous", 52.0)
    assert policy.gaps_all == [42.0, 42.0]
    assert policy.gaps_by_tool == {"assay": [42.0]}


def test_malhar_loader_preserves_named_tool_context():
    events, block_size = load_malhar_events(DEFAULT_TRACE)
    assert len(events) == 355
    assert block_size == 64
    assert all(len(event) == 6 and isinstance(event[5], ToolCallContext) for event in events)
    assert all(event[5].tool_name and event[5].protocol for event in events)

    tiled, _ = load_malhar_events(DEFAULT_TRACE, n_sessions=13,
                                  arrival_window_s=3600.0, seed=0)
    assert {event[1] for event in tiled} == set(range(13))
    assert any(event[1] == 12 and max(event[2]) > 0xFFFFFFFF
               for event in tiled if event[2])
    retimed = retime_events(tiled, "lab_fast", seed=0, human_pause_threshold_s=None)
    assert len(retimed) == len(tiled)
    assert all(isinstance(event[5], ToolCallContext) for event in retimed)
    assert session_stats(retimed)["n_sessions"] == 13


def test_engine_accepts_optional_context_and_legacy_five_field_events():
    events = [
        (0.0, "s", (1, 2), 128, 1.0, ToolCallContext("mix", "protocol-a")),
        (11.0, "s", (1, 2, 3), 192, 1.0, ToolCallContext("heat", "protocol-a")),
        (22.0, "s", (1, 2, 3, 4), 256, 1.0, ToolCallContext(protocol="protocol-a")),
        (33.0, "s", (1, 2, 3, 4, 5), 320, 1.0, ToolCallContext("mix", "protocol-a")),
    ]
    calib, _sha = load_calibration("pace_gpu")
    stack_args = {
        "topology": "server_only",
        "calibration": ["thinkpad_cpu_edge", "pace_gpu"],
        "link_profile": None,
        "capacity_overrides": {"server_hbm": 1e9, "server_dram": 512e9,
                               "server_nvme": 4e12},
        "allow_uncalibrated": ["server_hbm", "server_nvme"],
    }
    policy = TraceProfileByToolDrop()
    named_result = Engine(events, load_stack(**stack_args), policy, TPB, KVB,
                          calib, occupancy_every=0).run()
    assert named_result.n_requests == 4
    assert policy.gaps_all == [10.0, 10.0, 10.0]
    assert policy.gaps_by_tool == {"mix": [10.0], "heat": [10.0]}

    legacy_events = [event[:5] for event in events]
    legacy_result = Engine(legacy_events, load_stack(**stack_args), LRULeafDrop(),
                           TPB, KVB, calib, occupancy_every=0).run()
    assert legacy_result.n_requests == 4

    # The context-aware engine hook delegates to the original callback for old policies.
    old_profile = TraceProfileReturnDrop()
    Engine(legacy_events, load_stack(**stack_args), old_profile, TPB, KVB,
           calib, occupancy_every=0).run()
    assert old_profile.gaps_all == [10.0, 10.0, 10.0]


def test_engine_passes_planned_duration_and_keeps_oracle_gap_explicit():
    class CaptureDuration(LRULeafDrop):
        def __init__(self):
            super().__init__()
            self.hints = []

        def on_tool_call_start(self, cache, session_id, t, expected_duration):
            self.hints.append(expected_duration)

    events = [
        (0.0, "s", (1,), 64, 1.0,
         ToolCallContext(tool_name="mix", planned_duration_s=7.0)),
        (21.0, "s", (1, 2), 128, 1.0, ToolCallContext(tool_name="mix")),
    ]
    calib, _sha = load_calibration("pace_gpu")
    stack = load_stack(
        "server_only", ["thinkpad_cpu_edge", "pace_gpu"],
        capacity_overrides={"server_hbm": 1e9, "server_dram": 512e9,
                            "server_nvme": 4e12},
        allow_uncalibrated=["server_hbm", "server_nvme"],
    )

    planned = CaptureDuration()
    Engine(events, stack, planned, TPB, KVB, calib, occupancy_every=0).run()
    assert planned.hints[0] == 7.0

    oracle = CaptureDuration()
    Engine(events, stack, oracle, TPB, KVB, calib,
           occupancy_every=0, oracle_stalls=True).run()
    # The actual gap is the next arrival (21) minus this request's 1s API time.
    assert oracle.hints[0] == 20.0


def test_malhar_loader_reads_planned_duration_into_context(tmp_path):
    trace = {
        "sessions": [{
            "session_id": "s",
            "requests": [{
                "arrival_time": 0.0,
                "llm_latency_s": 1.0,
                "block_hashes": [1],
                "tool_calls": [{
                    "name": "mix",
                    "start_time": 1.0,
                    "duration_s": 10.0,
                    "planned_duration_s": 8.0,
                }],
            }],
        }],
        "meta": {"tok_per_block": 64},
    }
    path = tmp_path / "planned-trace.json"
    path.write_text(json.dumps(trace))

    events, _block_size = load_malhar_events(path)

    assert events[0][5].planned_duration_s == 8.0
