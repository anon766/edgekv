"""v3 of the analytical model: non-KV data reserves part of a tier.

reserved = 0 must reproduce v2 byte-for-byte; a growing reserve must lower the session count
at which the first eviction happens, monotonically; the infeasibility check must use the
capacity that is left, not the nominal one."""
import pathlib
import textwrap

import pytest

from edgekv.analysis.footprint import Component, Footprint, load_footprint
from edgekv.sim.cost import load_calibration, load_stack
from edgekv.sim.engine import Engine
from edgekv.sim.policies.lru_leaf import LRULeafDrop

TPB, KVB = 64, 57_344
BLOCK = TPB * KVB


def _stack(nblocks, reserved=None):
    st = load_stack("edge_gpu", ["thinkpad_cpu_edge", "pace_gpu"], link_profile="constrained_10m",
                    capacity_overrides={"edge_hbm": nblocks * BLOCK, "edge_dram": 16e9,
                                        "edge_nvme": 1e12, "server_hbm": 64e9,
                                        "server_dram": 512e9, "server_nvme": 4e12},
                    allow_uncalibrated=["server_hbm", "server_nvme", "edge_hbm"])
    if reserved:
        st.reserved = reserved
    return st


def _calib():
    return load_calibration("pace_gpu")[0]


def _events(sessions, rounds=6, chain_len=3, gap=100.0):
    """`sessions` sessions, each growing a private chain by one block per round."""
    ev = []
    for r in range(rounds):
        for s in range(sessions):
            t = r * gap * sessions + s * gap
            chain = tuple((s << 32) | i for i in range(chain_len + r))
            ev.append((t, s, chain, len(chain) * TPB, 1.0))
    return sorted(ev)


def _run(nblocks, sessions, reserved=None, **kw):
    ev = _events(sessions)
    return Engine(ev, _stack(nblocks, reserved), LRULeafDrop(), TPB, KVB, _calib(), **kw).run()


def test_zero_reserve_reproduces_v2_exactly():
    a = _run(40, 4)
    b = _run(40, 4, reserved={"edge_hbm": lambda t: 0.0})
    assert a.summary() == b.summary()
    assert a.fast_reserved_bytes_start == 0.0 and b.fast_reserved_bytes_end == 0.0


def test_reserve_lowers_first_eviction_session_count_monotonically():
    def first_evicting_sessions(reserve_bytes):
        for s in range(1, 13):
            r = _run(40, s, reserved={"edge_hbm": lambda t, rb=reserve_bytes: rb})
            if r.evictions > 0:
                return s
        return 99
    thresholds = [first_evicting_sessions(rb) for rb in (0, 10 * BLOCK, 20 * BLOCK, 30 * BLOCK)]
    assert thresholds == sorted(thresholds, reverse=True)
    assert thresholds[0] > thresholds[-1]


def test_growing_reserve_is_evaluated_at_request_time():
    # the reserve starts at 0 and grows past the whole tier after t=250 (one session's
    # requests arrive at t = 0, 100, ..., 500): later requests must be infeasible
    r = _run(40, 1, reserved={"edge_hbm": lambda t: 0.0 if t < 250 else 100 * BLOCK},
             record_requests=True)
    flags = [p["infeasible"] for p in r.per_request]
    assert flags[0] is False and flags[-1] is True
    assert r.fast_reserved_bytes_start == 0.0 and r.fast_reserved_bytes_end == 40 * BLOCK   # clamped at nominal


def test_infeasibility_uses_remaining_capacity():
    # 40 blocks nominal, 38 reserved: a 3-block chain no longer fits even when the cache is empty
    r = _run(40, 1, reserved={"edge_hbm": lambda t: 38 * BLOCK})
    assert r.blocked == r.n_requests and r.hit_blocks == 0


def test_per_request_records_sum_to_the_aggregates():
    r = _run(8, 4, record_requests=True)
    assert len(r.per_request) == r.n_requests
    assert sum(p["hit_blocks"] for p in r.per_request) == r.hit_blocks
    assert sum(p["n_blocks"] for p in r.per_request) == r.ref_blocks
    assert sum(p["ttft_s"] for p in r.per_request) == pytest.approx(sum(r.ttfts))
    assert all(p["ttft_s"] == pytest.approx(x) for p, x in zip(r.per_request, r.ttfts))


def test_per_request_off_by_default_and_summary_unchanged():
    r = _run(8, 4)
    assert r.per_request == []
    assert "per_request" not in r.summary()


def test_footprint_arithmetic_and_yaml_round_trip(tmp_path):
    fp = Footprint(name="t", cycle_s=100.0, components=[
        Component("fixed", "edge_dram", fixed_bytes=1e9),
        Component("per_sess", "edge_dram", per_session_bytes=1e6),
        Component("grow", "edge_dram", per_session_per_cycle_bytes=10.0, retention_cycles=2),
        Component("grow_forever", "edge_nvme", per_session_per_cycle_bytes=10.0),
    ])
    f = fp.reserved_fn("edge_dram", sessions=5, t0=0.0)
    assert f(0.0) == pytest.approx(1e9 + 5e6)
    assert f(100.0) == pytest.approx(1e9 + 5e6 + 10 * 5 * 1)
    assert f(1000.0) == pytest.approx(1e9 + 5e6 + 10 * 5 * 2)      # retention caps it
    g = fp.reserved_fn("edge_nvme", sessions=5)
    assert g(1000.0) == pytest.approx(10 * 5 * 10)
    assert "server_hbm" not in fp.reserved_map(["edge_dram", "server_hbm"], 5)
    y = tmp_path / "x.yaml"
    y.write_text(textwrap.dedent("""
        name: x
        cycle_s: 100
        components:
          - {name: a, tier: edge_dram, fixed_bytes: 2.0e9, status: assumed}
          - {name: b, tier: edge_dram, per_session_per_cycle_bytes: 3, retention_cycles: 1}
    """))
    lf = load_footprint(str(y))
    assert lf.reserved_fn("edge_dram", 2)(500.0) == pytest.approx(2e9 + 3 * 2 * 1)
    assert lf.sha256 and lf.name == "x"
    assert load_footprint("none").components == []


def test_unknown_component_key_is_rejected(tmp_path):
    y = tmp_path / "bad.yaml"
    y.write_text("name: bad\ncycle_s: 1\ncomponents:\n  - {name: a, tier: edge_dram, bytes: 1}\n")
    with pytest.raises(KeyError):
        load_footprint(str(y))


def test_vllm_budget_is_recorded_only_from_profiled_runs(tmp_path):
    import json
    from edgekv.analysis.footprint import record_vllm_budget, vllm_budget_from_run
    run = tmp_path / "run"
    run.mkdir()
    (run / "server.log").write_text("x\nINFO [gpu_worker.py] Available KV cache memory: 20.00 GiB\n"
                                    "INFO Model loading took 14.32 GiB memory and 75.8 seconds\n"
                                    "INFO [kv_cache_utils.py] GPU KV cache size: 374,000 tokens, Maximum concurrency 2.9x\n")
    (run / "run.json").write_text(json.dumps({"kv_budget_source": "flag", "gpu": "NVIDIA L40S"}))
    with pytest.raises(ValueError):
        vllm_budget_from_run(run)
    (run / "run.json").write_text(json.dumps({"kv_budget_source": "profiled", "gpu": "NVIDIA L40S",
                                              "gpu_memory_utilization": 0.9, "max_model_len": 131072}))
    e = vllm_budget_from_run(run)
    assert e["device"] == "l40s_48g" and e["kv_cache_size_tokens"] == 374000
    assert e["available_kv_bytes"] == 374000 * 57344 and e["available_kv_gib_logged"] == 20.0
    p = record_vllm_budget(e, tmp_path / "vllm_kv_budget.yaml")
    import yaml
    doc = yaml.safe_load(p.read_text())
    assert doc["devices"]["l40s_48g"]["measured"] is True and doc["devices"]["l40s_48g"]["slurm_job"] is None
