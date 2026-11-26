"""The sweep driver's sensitivity axes must (a) reach the simulated system, (b) be part
of a cell's identity so resume does not skip them, and (c) default so that rows written
before the axis existed keep their identity."""
import argparse
import json

from edgekv.analysis import tier_sweep as ts


def _args(**kw):
    base = dict(topologies="edge_gpu", devices="a100_80g", links="campus_wan_phoenix",
                regimes="coding", policies="lru_drop", sessions="40", arrival_window=7200.0,
                seed=0, model="qwen2.5-7b", cost_model="v2", edge_prefill_slowdown=1.0,
                kv_bytes_scale=1.0, edge_nvme_bytes=ts.DEFAULT_EDGE_NVME_BYTES,
                server_hbm_bytes=ts.DEFAULT_SERVER_HBM_BYTES,
                server_dram_bytes=ts.DEFAULT_SERVER_DRAM_BYTES,
                data_footprint="none", device_kv_budget_from="spec",
                gpu_model="none", gpu_calib="pace_gpu", duration_source="auto")
    base.update(kw)
    return argparse.Namespace(**base)


def test_edge_nvme_bytes_is_a_cell_field_and_part_of_the_key():
    small = ts.build_grid(_args(edge_nvme_bytes=128e9))[0]
    default = ts.build_grid(_args())[0]
    assert small["edge_nvme_bytes"] == 128e9
    assert ts.cell_key(small) != ts.cell_key(default)
    assert "edge_nvme_bytes" in ts.CELL_KEY


def test_duration_source_is_a_cell_axis():
    auto = ts.build_grid(_args())[0]
    planned = ts.build_grid(_args(duration_source="planned"))[0]
    assert planned["duration_source"] == "planned"
    assert ts.cell_key(auto) != ts.cell_key(planned)
    old = {k: v for k, v in auto.items() if k != "duration_source"}
    assert ts.cell_key(old) == ts.cell_key(auto)


def test_rows_written_before_the_axis_existed_keep_their_identity():
    # A 2026-10-11 row has no edge_nvme_bytes; it was produced under the 1 TB literal.
    old = {k: v for k, v in ts.build_grid(_args())[0].items() if k != "edge_nvme_bytes"}
    old["policy"] = "LRU-leaf"          # rows carry the class name, cells the registry key
    assert ts.cell_key(old) == ts.cell_key(ts.build_grid(_args())[0])


def test_edge_nvme_capacity_reaches_the_stack(monkeypatch):
    seen = {}
    real = ts.load_stack

    def spy(*a, **kw):
        seen["caps"] = kw["capacity_overrides"]
        raise RuntimeError("stop here")   # do not run the engine

    monkeypatch.setattr(ts, "load_stack", spy)
    monkeypatch.setattr(ts, "load_events", lambda *a, **k: ([], 64))
    cell = ts.build_grid(_args(edge_nvme_bytes=256e9))[0]
    try:
        ts.one_cell(cell)
    except RuntimeError:
        pass
    assert seen["caps"]["edge_nvme"] == 256e9
    assert seen["caps"]["edge_hbm"] == ts.DEVICES["a100_80g"]


def test_server_capacity_axes_reach_the_stack_and_the_key(monkeypatch):
    seen = {}

    def spy(*a, **kw):
        seen["caps"] = kw["capacity_overrides"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(ts, "load_stack", spy)
    monkeypatch.setattr(ts, "load_events", lambda *a, **k: ([], 64))
    busy = ts.build_grid(_args(server_hbm_bytes=8e9, server_dram_bytes=64e9))[0]
    assert ts.cell_key(busy) != ts.cell_key(ts.build_grid(_args())[0])
    try:
        ts.one_cell(busy)
    except RuntimeError:
        pass
    assert seen["caps"]["server_hbm"] == 8e9 and seen["caps"]["server_dram"] == 64e9
    old = {k: v for k, v in ts.build_grid(_args())[0].items()
           if k not in ("server_hbm_bytes", "server_dram_bytes", "edge_nvme_bytes")}
    old["policy"] = "LRU-leaf"
    assert ts.cell_key(old) == ts.cell_key(ts.build_grid(_args())[0])


def test_data_footprint_and_budget_source_are_cell_fields_and_in_the_key(tmp_path):
    y = tmp_path / "fp.yaml"
    y.write_text("name: fp\ncycle_s: 3000\ncomponents:\n  - {name: a, tier: edge_dram, fixed_bytes: 1.0e9}\n")
    base = _args(data_footprint="none", device_kv_budget_from="spec")
    with_fp = _args(data_footprint=str(y), device_kv_budget_from="spec")
    c0, c1 = ts.build_grid(base)[0], ts.build_grid(with_fp)[0]
    assert c1["data_footprint"] == str(y) and c0["data_footprint"] == "none"
    assert ts.cell_key(c0) != ts.cell_key(c1)
    assert "data_footprint" in ts.CELL_KEY and "device_kv_budget_from" in ts.CELL_KEY
    old = {k: v for k, v in c0.items() if k not in ("data_footprint", "device_kv_budget_from")}
    old["policy"] = "LRU-leaf"
    assert ts.cell_key(old) == ts.cell_key(c0)


def test_footprint_reaches_the_stack_as_reserved_callables(tmp_path, monkeypatch):
    y = tmp_path / "fp.yaml"
    y.write_text("name: fp\ncycle_s: 3000\ncomponents:\n"
                 "  - {name: a, tier: edge_dram, fixed_bytes: 1.0e9}\n"
                 "  - {name: b, tier: edge_hbm, per_session_bytes: 2.0e6}\n")
    seen = {}
    real_engine = ts.Engine

    class Spy:
        def __init__(self, ev, stack, *a, **kw):
            seen["reserved"] = stack.reserved
            raise RuntimeError("stop here")

    monkeypatch.setattr(ts, "Engine", Spy)
    monkeypatch.setattr(ts, "load_events", lambda *a, **k: ([(0.0, 0, (1,), 64, 1.0)], 64))
    cell = ts.build_grid(_args(data_footprint=str(y), sessions="3"))[0]
    try:
        ts.one_cell(cell)
    except RuntimeError:
        pass
    assert set(seen["reserved"]) == {"edge_dram", "edge_hbm"}
    assert seen["reserved"]["edge_dram"](0.0) == 1.0e9
    assert seen["reserved"]["edge_hbm"](0.0) == 3 * 2.0e6


def test_vllm_budget_source_refuses_unmeasured_devices(monkeypatch, tmp_path):
    f = tmp_path / "vllm_kv_budget.yaml"
    f.write_text("devices:\n  l40s_48g: {available_kv_bytes: 1.0e10}\n")
    monkeypatch.setattr(ts, "VLLM_KV_BUDGET_FILE", f)
    cell = ts.build_grid(_args(devices="l40s_48g", device_kv_budget_from="vllm"))[0]
    assert cell["device_bytes"] == 1.0e10
    import pytest
    with pytest.raises(KeyError):
        ts.build_grid(_args(devices="a100_80g", device_kv_budget_from="vllm"))


def test_gpu_model_and_calib_are_cell_fields_and_in_the_key():
    c0 = ts.build_grid(_args())[0]
    c1 = ts.build_grid(_args(gpu_model="fifo", gpu_calib="pace_gpu_a100"))[0]
    assert c1["gpu_model"] == "fifo" and c1["gpu_calib"] == "pace_gpu_a100"
    assert ts.cell_key(c0) != ts.cell_key(c1)
    assert "gpu_model" in ts.CELL_KEY and "gpu_calib" in ts.CELL_KEY
    # rows written before 2026-10-16 have neither field: Engine alone, L40S fit
    old = {k: v for k, v in c0.items() if k not in ("gpu_model", "gpu_calib")}
    old["policy"] = "LRU-leaf"
    assert ts.cell_key(old) == ts.cell_key(c0)


def test_nocache_is_a_distinct_row_policy_with_a_zero_byte_fast_tier(monkeypatch):
    seen = {}

    def spy(*a, **kw):
        seen["caps"] = kw["capacity_overrides"]
        raise RuntimeError("stop here")

    monkeypatch.setattr(ts, "load_stack", spy)
    monkeypatch.setattr(ts, "load_events", lambda *a, **k: ([], 64))
    cell = ts.build_grid(_args(topologies="server_only", policies="nocache"))[0]
    try:
        ts.one_cell(cell)
    except RuntimeError:
        pass
    assert seen["caps"]["server_hbm"] == 0.0
    assert ts.POLICY_NAMES["no-cache"] == "nocache" and ts.POLICY_NAMES["LRU-leaf"] == "lru_drop"
    assert ts.POLICY_NAMES["LRU-leaf-infinite"] == "lru_infinite"
    cell = ts.build_grid(_args(topologies="server_only", policies="lru_infinite"))[0]
    try:
        ts.one_cell(cell)
    except RuntimeError:
        pass
    assert seen["caps"]["server_hbm"] == 1e18
