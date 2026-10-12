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
                server_dram_bytes=ts.DEFAULT_SERVER_DRAM_BYTES)
    base.update(kw)
    return argparse.Namespace(**base)


def test_edge_nvme_bytes_is_a_cell_field_and_part_of_the_key():
    small = ts.build_grid(_args(edge_nvme_bytes=128e9))[0]
    default = ts.build_grid(_args())[0]
    assert small["edge_nvme_bytes"] == 128e9
    assert ts.cell_key(small) != ts.cell_key(default)
    assert "edge_nvme_bytes" in ts.CELL_KEY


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
