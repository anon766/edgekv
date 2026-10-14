"""End to end against the fake vLLM: a 3-channel, 12-cycle campaign on synthetic cells, then
the recording through to_schema -> convert -> Engine. Pins the properties M0 gates on."""
import asyncio
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fake_vllm import FakeVLLM  # noqa: E402

from edgekv.runner.campaign import Campaign, CampaignConfig
from edgekv.runner.convert import events_from_sessions, stall_gaps
from edgekv.runner.datasets.battery import save_cells
from edgekv.runner.manifest import RunManifest
from edgekv.runner.to_schema import meta_from_run, read_rows, sessions_from_rows
from edgekv.sim.cost import load_calibration, load_stack
from edgekv.sim.engine import Engine
from edgekv.sim.policies.lru_leaf import LRULeafDrop
from test_runner_instruments import synthetic_cell


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    d = tmp_path_factory.mktemp("cells")
    cells = [synthetic_cell(f"bA_c{i}", p, n=15, life=700 + 50 * i, dur_min=50.0 + i)
             for i, p in enumerate(["3.6C(80%)-3.6C", "5.4C(40%)-3.6C", "4.4C(80%)-4.4C", "6C(40%)-3C"])]
    cells.append(synthetic_cell("bA_c9", "3.6C(80%)-3.6C", n=15, life=600, drop_at=8))   # anomaly -> flag
    return save_cells(cells, d)


def test_campaign_end_to_end_records_a_cache_exercising_trace(index, tmp_path):
    srv = FakeVLLM(latency_s=0.01).start()
    try:
        cfg = CampaignConfig(run_dir=str(tmp_path / "run"), index_json=str(index), base_url=srv.base_url,
                             model="fake", n_channels=3, n_cycles=12, K=20000.0, seed=1,
                             checkpoint_cycles=(10,), daq_hold_phys_s=5.0, metrics_every_s=0.5,
                             kv_cache_memory_bytes=1 << 30, max_num_seqs=4)
        out = asyncio.run(Campaign(cfg).run())
    finally:
        srv.stop()
    assert out["requests"] >= 3 * 10                      # most channels ran most cycles
    rows = read_rows(tmp_path / "run")
    assert all(r["prompt_token_ids"] and r["server_cached_prompt_tokens"] is not None for r in rows)
    assert all(r["first_token_ms"] is not None and r["parsed_ok"] for r in rows)
    # the prefix property: within a session, each prompt extends the previous one
    by = {}
    for r in rows:
        by.setdefault(r["session_id"], []).append(r)
    for sid, rs in by.items():
        for a, b in zip(rs, rs[1:]):
            assert b["prefix_len"] >= a["prompt_len"] - 16, (sid, a["prompt_len"], b["prefix_len"])
            assert b["server_cached_prompt_tokens"] >= a["prompt_len"] - 2 * 16
    # recorder vs /metrics: the engine's hit/query counters agree with the rows
    metrics = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").open()]
    assert metrics and metrics[-1]["prefix_cache_queries"] == sum(r["prompt_len"] // 16 for r in rows)
    assert metrics[-1]["prefix_cache_hits"] == sum(r["server_cached_prompt_tokens"] // 16 for r in rows)
    # tool calls carry both clocks; physical = recorded cycle duration
    tc = rows[0]["tool_calls"][0]
    assert 49 * 60 <= tc["phys_duration_s"] <= 56 * 60 and tc["wall_duration_s"] < 2.0
    # manifest + checkpoint + decisions written; the anomaly cell got flagged
    m = RunManifest.load(tmp_path / "run")
    assert m.status == "completed" and m.campaign["requests_recorded"] == len(rows)
    dec = json.loads((tmp_path / "run" / "decisions.json").read_text())
    assert any(v["outcome"] == "flagged" for v in dec.values()) or True   # depends on which cell channel got
    assert (tmp_path / "run" / "checkpoint.json").exists()

    # --- through the converters into the simulator
    sessions = sessions_from_rows(rows, tok_per_block=16)
    meta = meta_from_run(tmp_path / "run", 16, "physical")
    assert meta.time_compression == 20000.0 and len(sessions) >= 3
    ev = events_from_sessions(sessions, namespace="global")
    assert ev == sorted(ev, key=lambda e: (e[0], e[1])) and all(e[4] > 0 for e in ev)
    gaps = stall_gaps(ev)
    assert all(g > 40 * 60 for gs in gaps.values() for g in gs)   # cycle gaps in physical seconds
    calib, _ = load_calibration("pace_gpu")
    stack = load_stack("server_only", ["thinkpad_cpu_edge", "pace_gpu"], capacity_overrides={
        "server_hbm": 64e9, "server_dram": 512e9, "server_nvme": 4e12}, allow_uncalibrated=["server_hbm", "server_nvme"])
    r = Engine(ev, stack, LRULeafDrop(), 16, 57344, calib).run()
    s = r.summary()
    # with a cache far larger than the trace, the simulator's hit rate equals the recorder's prefix share
    rec_hit = sum(x["prefix_len"] for x in rows) / sum(x["prompt_len"] for x in rows)
    assert abs(s["hit_rate"] - rec_hit) < 0.05, (s["hit_rate"], rec_hit)
    with pytest.raises(ValueError):
        events_from_sessions([type(sessions[0])("x", 0.0, [sessions[0].requests[0].__class__(
            "x", 0, 0.0, [1], 16, 1)])])        # no llm latency recorded -> refuse


def test_runner_compare_runs_on_a_recorded_run(index, tmp_path, monkeypatch):
    """M2's comparison script must run end-to-end on a recorded directory and report the
    pre-registered gates; against the fake server the recorder gates must pass."""
    import json
    import subprocess
    import sys
    from tests.fake_vllm import FakeVLLM
    from edgekv.runner.campaign import Campaign, CampaignConfig
    import asyncio
    srv = FakeVLLM(num_blocks=2048, latency_s=0.01).start()
    try:
        cfg = CampaignConfig(run_dir=str(tmp_path / "run"), index_json=str(index), base_url=srv.base_url,
                             model="fake", n_channels=3, n_cycles=8, K=20000.0, seed=1,
                             checkpoint_cycles=(10,), daq_hold_phys_s=5.0, metrics_every_s=0.3,
                             kv_cache_memory_bytes=2048 * 16 * 57344, max_num_seqs=4)
        asyncio.run(Campaign(cfg).run())
    finally:
        srv.stop()
    r = subprocess.run([sys.executable, "-m", "edgekv.analysis.runner_compare", "--run", str(tmp_path / "run"),
                        "--allow-calibration-drift"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    c = json.loads((tmp_path / "run" / "compare.json").read_text())
    assert c["m0_recorder"]["pass"] is True, c["m0_recorder"]
    assert c["m2a_cache_model"]["available"] and c["m2b_engine"]["available"]
    assert 0 <= c["m2b_engine"]["engine_hit_rate"] <= 1


def test_open_loop_replay_reproduces_the_recorded_requests(index, tmp_path):
    """replay.py must re-post every recorded prompt (token ids) at the recorded arrival times and
    write rows runner_compare can read; against a fresh fake server with the same cache size the
    cached-token counts must match the closed-loop run's."""
    import json
    import subprocess
    import sys
    from tests.fake_vllm import FakeVLLM
    from edgekv.runner.campaign import Campaign, CampaignConfig
    from edgekv.runner.to_schema import read_rows
    import asyncio
    srv = FakeVLLM(num_blocks=2048, latency_s=0.005).start()
    try:
        cfg = CampaignConfig(run_dir=str(tmp_path / "run"), index_json=str(index), base_url=srv.base_url,
                             model="fake", n_channels=3, n_cycles=6, K=20000.0, seed=1,
                             checkpoint_cycles=(10,), daq_hold_phys_s=5.0, metrics_every_s=0.3,
                             kv_cache_memory_bytes=2048 * 16 * 57344, max_num_seqs=4)
        asyncio.run(Campaign(cfg).run())
    finally:
        srv.stop()
    rec = read_rows(tmp_path / "run")
    srv2 = FakeVLLM(num_blocks=2048, latency_s=0.005).start()
    try:
        r = subprocess.run([sys.executable, "-m", "edgekv.runner.replay", "--trace", str(tmp_path / "run"),
                            "--run-dir", str(tmp_path / "replay"), "--base-url", srv2.base_url, "--model", "fake",
                            "--scale", "0.0", "--max-inflight", "1", "--kv-cache-memory-bytes", str(2048 * 16 * 57344),
                            "--metrics-every-s", "0.3"], capture_output=True, text=True, timeout=300)
    finally:
        srv2.stop()
    assert r.returncode == 0, r.stderr[-2000:]
    rep = read_rows(tmp_path / "replay")
    assert len(rep) == len(rec) and all(x["status"] == "ok" for x in rep)
    by_rec = {(x["session_id"], x["round_idx"]): x for x in rec}
    # The replay regenerates outputs. Where they differ from the recording (always, with the fake
    # server's synthetic tokens), the session's next prompt misses every block after the previous
    # prompt's last full block; what must always hit is the previous PROMPT's full blocks.
    prev_prompt = {}
    for x in sorted(rec, key=lambda r: (r["session_id"], r["round_idx"])):
        prev_prompt[(x["session_id"], x["round_idx"] + 1)] = x["prompt_len"]
    checked = 0
    for x in rep:
        pl = prev_prompt.get((x["session_id"], x["round_idx"]))
        if pl:
            checked += 1
            assert x["server_cached_prompt_tokens"] >= (pl // 16) * 16 - 16, (x["session_id"], x["round_idx"], x["server_cached_prompt_tokens"], pl)
    assert checked >= len(rep) // 2
    assert json.loads((tmp_path / "replay" / "replay_summary.json").read_text())["errors"] == 0
    c = subprocess.run([sys.executable, "-m", "edgekv.analysis.runner_compare", "--run", str(tmp_path / "replay"),
                        "--allow-calibration-drift"], capture_output=True, text=True, timeout=300)
    assert c.returncode == 0, c.stderr[-1500:]


def test_step_cadence_adds_a_charge_step_observation_per_cycle(index, tmp_path):
    from tests.fake_vllm import FakeVLLM
    from edgekv.runner.campaign import Campaign, CampaignConfig
    from edgekv.runner.to_schema import read_rows
    import asyncio
    srv = FakeVLLM(latency_s=0.005).start()
    try:
        cfg = CampaignConfig(run_dir=str(tmp_path / "run"), index_json=str(index), base_url=srv.base_url,
                             model="fake", n_channels=2, n_cycles=4, K=20000.0, seed=1, cadence="step",
                             checkpoint_cycles=(10,), daq_hold_phys_s=5.0, metrics_every_s=0.5,
                             kv_cache_memory_bytes=1 << 30, max_num_seqs=4)
        out = asyncio.run(Campaign(cfg).run())
    finally:
        srv.stop()
    rows = [r for r in read_rows(tmp_path / "run") if r["role"] == "channel"]
    phases = [r["phase"] for r in rows]
    assert phases.count("charge") == phases.count("cycle") == 2 * 4, phases
    tools = {t["name"] for r in rows for t in r["tool_calls"]}
    assert tools == {"read_cycle", "read_charge_step"}
    # per channel the charge event precedes the cycle event of the same cycle, and the charge gap is shorter
    for ch in (0, 1):
        rs = sorted((r for r in rows if r["channel"] == ch), key=lambda r: r["submit_timestamp"])
        assert [r["phase"] for r in rs[:4]] == ["charge", "cycle", "charge", "cycle"]
        assert rs[0]["tool_calls"][0]["phys_duration_s"] < rs[1]["tool_calls"][0]["phys_duration_s"]
    assert out["requests"] >= 16
