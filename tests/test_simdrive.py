"""simdrive against the GPU-free fake vLLM: closed loop per session, declared durations = gap/K,
synthetic prompts that share prefixes, rows + summary joined with a plugin decision log."""
from __future__ import annotations

import argparse
import asyncio
import gzip
import itertools
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from edgekv.runner import simdrive
from edgekv.vllm_ext.prompts import TPB
from fake_vllm import FakeVLLM

pytest.importorskip("numpy")


def _args(run_dir, base_url, **kw):
    a = argparse.Namespace(workload="agentx", pool="similar", sessions=3, regime="lab_mid", seed=0, max_req=3,
                           schedule="sim", battery_run=None, K=100000.0, arm="edgekv_lazy", mode="lazy", link="lan_1g",
                           run_dir=str(run_dir), base_url=base_url, model="fake", vocab=151_936, max_tokens="fixed:1",
                           kv_cache_memory_bytes=1 << 30, max_num_seqs=8, metrics_every_s=0.2, wall_budget_s=120,
                           keep_ids=True, jit_warm_request=False, jit_slack=1.0, fetch_bps=0.0, kv_bytes_per_token=57344)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _rows(run_dir):
    with gzip.open(pathlib.Path(run_dir) / "requests.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def test_agentx_sessions_build_prefix_sharing_prompts():
    sessions, arrivals, meta = simdrive.agentx_sessions("similar", 2, "lab_mid", 0, 4, "stagger600", 151_936)
    assert set(sessions) == {"s0", "s1"} and arrivals == {"s0": 0.0, "s1": 600.0}
    shared = 0
    for reqs in sessions.values():
        assert [r["ordinal"] for r in reqs] == [0, 1, 2, 3] and reqs[-1]["gap_s"] is None
        assert all(r["gap_s"] is not None for r in reqs[:-1])
        for prev, cur in itertools.pairwise(reqs):
            # where the next request extends the chain (not every AgentX request does: sub-agents
            # start fresh chains), its ids start with the previous prompt's ids
            n = 0
            while n < min(len(prev["chain"]), len(cur["chain"])) and prev["chain"][n] == cur["chain"][n]:
                n += 1
            if n:
                shared += 1
                assert cur["ids"][: n * TPB] == prev["ids"][: n * TPB]
            else:
                assert cur["ids"][:TPB] != prev["ids"][:TPB]
    assert shared >= 3
    assert "chain_len_mismatch_tokens" in meta
    assert simdrive.launch_waves({"a": 0.0, "b": 0.0, "c": 600.0}) == {"a": 0, "b": 0, "c": None}


def test_max_tokens_spec():
    assert simdrive.max_tokens_for("fixed:1", 500) == 1
    assert simdrive.max_tokens_for("recorded_capped:64", 500) == 64
    assert simdrive.max_tokens_for("recorded_capped:64", 10) == 10
    with pytest.raises(ValueError):
        simdrive.max_tokens_for("bogus", 1)


def test_closed_loop_against_fake_vllm(tmp_path):
    srv = FakeVLLM(num_blocks=200_000, latency_s=0.01).start()
    try:
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        # a plugin decision log the summary should join
        (run_dir / "decisions.jsonl").write_text(json.dumps({"t": 0, "sid": "s0", "ordinal": 0, "event": "writeback",
                                                              "chunks": 10, "bytes": 1000, "reason": "x"}) + "\n")
        (run_dir / "link_counters.json").write_text(json.dumps({"bytes": {"up": 1000, "down": 0}}))
        summary = asyncio.run(simdrive.run(_args(run_dir, srv.base_url)))
    finally:
        srv.stop()
    rows = _rows(run_dir)
    assert summary["requests"] == 9 and summary["errors"] == 0 and len(rows) == 9
    # per session: ordinals in order, declared = gap / K, final on the last, then nothing more
    by = {}
    for r in rows:
        by.setdefault(r["session_id"], []).append(r)
    for sid, rs in by.items():
        rs.sort(key=lambda r: r["submit_timestamp"])
        assert [r["round_idx"] for r in rs] == [0, 1, 2]
        for r in rs[:-1]:
            assert r["declared_duration_s"] == pytest.approx(r["gap_phys_s"] / 100000.0) and not r["final"]
        assert rs[-1]["final"] and rs[-1]["declared_duration_s"] is None
        # the server saw the same declarations, launched together (wave 0)
        seen = [p for p in srv.kv_transfer_params if p.get("session_id") == sid]
        assert [p["ordinal"] for p in seen] == [0, 1, 2] and all(p["launch_wave"] == 0 for p in seen)
        assert seen[1]["declared_duration_s"] == pytest.approx(rs[1]["declared_duration_s"])
    # prefix reuse on the fake server: where a request extends its session's chain, it hits
    ext = [r for r in rows if r["expected_prefix_tokens"] > 0]
    assert ext and all(r["server_cached_prompt_tokens"] > 0 for r in ext)
    assert summary["decisions"] == {"writeback": 1} and summary["decision_bytes"] == {"writeback": 1000}
    assert summary["link_counters"]["bytes"]["up"] == 1000
    assert (run_dir / "manifest.json").exists() and (run_dir / "simdrive_summary.json").exists()
    man = json.loads((run_dir / "manifest.json").read_text())
    assert man["engine"] == "edgekv_lazy" and man["campaign"]["K"] == 100000.0 and man["status"] == "completed"


def test_warm_requests_are_sent_before_the_return(tmp_path):
    srv = FakeVLLM(num_blocks=200_000).start()
    try:
        run_dir = tmp_path / "run"
        # K such that gaps are ~seconds of wall; fetch estimate ~0.3 s at 2 Gb/s... use a huge rate
        summary = asyncio.run(simdrive.run(_args(run_dir, srv.base_url, sessions=1, max_req=2, K=1000.0,
                                                 jit_warm_request=True, fetch_bps=1e12)))
    finally:
        srv.stop()
    warm = [p for p in srv.kv_transfer_params if p.get("jit")]
    real = [p for p in srv.kv_transfer_params if not p.get("jit")]
    assert summary["warm_requests"] == 1 and len(warm) == 1 and len(real) == 2
    assert real[0]["t"] < warm[0]["t"] < real[1]["t"] and warm[0]["prompt_len"] == real[1]["prompt_len"]
    rows = _rows(run_dir)
    assert sum(1 for r in rows if r.get("warmup")) == 1
