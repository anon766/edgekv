"""Hashing, trace I/O compatibility, clock and manifest -- the pieces everything else leans on."""
import asyncio
import json
import pathlib
import time

import pytest

from edgekv.runner.clock import CampaignClock
from edgekv.runner.manifest import RunManifest
from edgekv.traces.hashing import block_hashes, common_prefix_blocks, common_prefix_tokens
from edgekv.traces.io import dump_trace, load_trace
from edgekv.traces.schema import Request, Session, ToolCall, TraceMeta

REPO = pathlib.Path(__file__).resolve().parents[1]


def test_block_hashes_prefix_property_and_partial_tail():
    a = list(range(1000, 1200))            # 200 tokens -> 3 full 64-blocks, tail of 8
    b = a + [5] * 70                       # 270 tokens -> 4 full blocks
    ha, hb = block_hashes(a, 64), block_hashes(b, 64)
    assert len(ha) == 3 and len(hb) == 4
    assert hb[:3] == ha                    # B starts with A  =>  hashes(B) starts with hashes(A)
    c = [9] + a[1:]                        # differ in token 0 -> every chained hash differs
    assert all(x != y for x, y in zip(block_hashes(c, 64), ha))
    assert common_prefix_blocks(ha, hb) == 3
    assert common_prefix_tokens(a, b, 16) == 192           # 200 shared tokens -> 12 full 16-blocks


def test_16_and_64_token_blocks_are_consistent():
    ids = list(range(5000, 5000 + 64 * 5 + 7))
    assert len(block_hashes(ids, 16)) == 5 * 4 and len(block_hashes(ids, 64)) == 5
    other = ids[:64 * 3 + 20] + [1, 2, 3]
    assert common_prefix_tokens(ids, other, 16) >= common_prefix_tokens(ids, other, 64)


def test_trace_io_loads_the_pre_extension_grignard_trace_and_round_trips(tmp_path):
    sessions, meta = load_trace(REPO / "experiments/E3-lab-workload/grignard_2session_trace.json")
    assert len(sessions) == 2 and meta is None
    r = sessions[0].requests[0]
    assert r.llm_latency_s is None and r.role is None            # new fields default
    s = Session("s0", 0.0, [Request("s0", 0, 1.0, [1, 2], 128, 7, 64,
                                    [ToolCall("read_cycle", 1.0, 3000.0, "ok", wall_duration_s=60.0,
                                              device_id="cycler/ch3")],
                                    llm_latency_s=1.5, ttft_s=0.4, role="channel", prompt_sha="ab")])
    m = TraceMeta("t", "u", "sha", "CC-BY-4.0", 16, "global", time_compression=48.0)
    p = tmp_path / "t.json"
    dump_trace(p, [s], m)
    s2, m2 = load_trace(p)
    assert s2[0].requests[0].tool_calls[0].wall_duration_s == 60.0
    assert s2[0].requests[0].llm_latency_s == 1.5 and m2.time_compression == 48.0


def test_trace_io_drops_unknown_fields_with_a_warning(tmp_path):
    doc = {"sessions": [{"session_id": "x", "start_time": 0.0, "future_field": 1,
                         "requests": [{"session_id": "x", "round_idx": 0, "arrival_time": 0.0,
                                       "block_hashes": [], "input_tokens": 1, "output_tokens": 1,
                                       "mystery": 2}]}]}
    p = tmp_path / "f.json"
    p.write_text(json.dumps(doc))
    with pytest.warns(UserWarning):
        sessions, _ = load_trace(p)
    assert sessions[0].requests[0].input_tokens == 1


def test_clock_compresses_waits_and_guards_distortion():
    clk = CampaignClock(K=10.0)
    t = time.time()
    slept = asyncio.run(clk.sleep_physical(1.0))
    assert 0.08 <= slept <= 0.5 and time.time() - t < 0.6
    assert clk.phys() > 0.9
    clk.check_guard(llm_latency_p95_s=2.0, median_gap_phys_s=3000.0)
    with pytest.raises(ValueError):
        clk.check_guard(llm_latency_p95_s=20.0, median_gap_phys_s=3000.0)
    with pytest.raises(ValueError):
        CampaignClock(K=0)


def test_manifest_round_trip_and_calibration_freeze(tmp_path):
    m = RunManifest(run="smoke", model="qwen", kv_cache_memory_bytes=8 << 30,
                    campaign={"n_channels": 2, "K": 600})
    m.write(tmp_path)
    m2 = RunManifest.load(tmp_path)
    assert m2.kv_cache_memory_bytes == 8 << 30 and m2.campaign["K"] == 600
    assert "pace_gpu" in m2.calibration and len(m2.calibration["pace_gpu"]) == 12
    assert m2.status == "running"
    m.finish(tmp_path)
    assert RunManifest.load(tmp_path).status == "completed"


def test_lenient_json_parse_repairs_whitespace_truncation():
    from edgekv.runner.agents.llm import parse_json_lenient
    assert parse_json_lenient('{"action":"flag","reason":"t","confidence":0.9}') == {"action": "flag", "reason": "t", "confidence": 0.9}
    # smoke 14032055: body complete, closing brace never emitted, tabs until max_tokens
    assert parse_json_lenient('{"action":"flag","reason":"temperature_excursion:36.7C"' + "\t" * 40)["action"] == "flag"
    assert parse_json_lenient('{"action":"stop","reason":"x","confidence":0.4}\n\n junk')["action"] == "stop"
    assert parse_json_lenient('{"action":"stop","reason":"cut off mid str') == {"action": "stop", "reason": "cut off mid str"}
    assert parse_json_lenient("not json at all") is None
    assert parse_json_lenient("[1,2]") is None
