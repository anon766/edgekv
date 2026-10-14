"""Replay-backed instruments, observation pipeline, UniLabOS-shaped graph/registry/executor,
all on synthetic cells (no dataset needed)."""
import asyncio
import json

import numpy as np
import pytest

from edgekv.runner.clock import CampaignClock
from edgekv.runner.datasets.battery import CellRecord, CycleRecord
from edgekv.runner.instruments.cycler import ArbinCycler, protocol_distance, protocol_vector
from edgekv.runner.instruments.features import anomalies, early_prediction_features, observation
from edgekv.runner.instruments.stream import CycleStream
from edgekv.runner.protocol.actions import load_registry
from edgekv.runner.protocol.executor import EmulatedExecutor, UniLabOSHostAdapter
from edgekv.runner.protocol.graph import LabGraph, battery_campaign_graph


def synthetic_cell(cell_id="b1_c0", protocol="3.6C(80%)-3.6C", n=120, life=800, dur_min=55.0, drop_at=None):
    cycles = []
    rng = np.random.default_rng(hash(cell_id) % 2**32)
    for j in range(n):
        qd = 1.08 - 0.0004 * j
        if drop_at is not None and j >= drop_at:
            qd -= 0.1
        qdlin = np.linspace(qd, 0.0, 1000).astype(np.float32) + rng.normal(0, 1e-4, 1000).astype(np.float32)
        cycles.append(CycleRecord(cycle=j + 1, qd=qd, qc=qd + 0.002, ir=0.0165 + 1e-6 * j, t_max=31.0, t_avg=30.5,
                                  t_min=30.0, charge_time_min=10.4, duration_min=dur_min, n_samples=900,
                                  raw_bytes=900 * 48, qdlin=qdlin, tdlin=np.full(1000, 30.5, np.float32),
                                  dqdv=rng.normal(0, 1, 1000).astype(np.float32)))
    return CellRecord(cell_id, "b1", protocol, life, "bc", 1, cycles)


def test_observation_modes_and_dq_features_need_the_reference_cycle():
    c = synthetic_cell()
    o5 = observation(c.cycles, 4)                      # cycle 5: before the reference cycle 10
    assert "dq_log_var" not in o5.data and o5.data["cycle"] == 5 and o5.bytes_raw == 900 * 48
    o50 = observation(c.cycles, 49)
    assert "dq_log_var" in o50.data and o50.data["dq_vs_cycle"] == 10
    rich = observation(c.cycles, 49, mode="rich")
    assert len(rich.data["dqdv_sketch"]) == 20 and rich.bytes_processed > o50.bytes_processed
    assert len(o50.json().split()) < 600


def test_anomaly_rules_fire_on_injected_capacity_drop():
    c = synthetic_cell(drop_at=30)
    assert anomalies(c.cycles, 29) == []
    an = anomalies(c.cycles, 30)
    assert any(a.startswith("capacity_drop") for a in an)
    feats = early_prediction_features(c.cycles, 100, 10)
    assert feats is not None and "qd_slope_2_to_100" in feats


def test_cycle_stream_honours_recorded_durations_under_compression():
    clk = CampaignClock(K=6000.0)                      # 55 min -> 0.55 s
    c = synthetic_cell(n=3)
    s = CycleStream(c, clk, channel=0)
    ev = asyncio.run(s.next_cycle())
    assert ev.cycle_idx == 0 and 0.45 < (ev.wall_end - ev.wall_start) < 1.5
    assert abs((ev.phys_end_s - ev.phys_start_s) - 55 * 60) < 0.1 * 55 * 60
    assert s.remaining() == 2


def test_cycler_assigns_recorded_cells_and_logs_substitution():
    clk = CampaignClock(K=1e6)
    cells = {"b1_c0": synthetic_cell("b1_c0", "3.6C(80%)-3.6C"), "b1_c1": synthetic_cell("b1_c1", "5.4C(40%)-3.6C")}
    cy = ArbinCycler(cells, clk, n_channels=2, max_cycles=5, daq_hold_phys_s=1.0)
    r0 = cy.start_protocol(0, "3.6C(80%)-3.6C")
    assert r0["suc"] and not r0["return_value"]["substituted"] and r0["return_value"]["max_cycles"] == 5
    r1 = cy.start_protocol(1, "8.0C(20%)-3.6C")        # not recorded -> nearest tested protocol
    assert r1["suc"] and r1["return_value"]["substituted"] and r1["return_value"]["protocol"] == "5.4C(40%)-3.6C"
    assert cy.start_protocol(0, "3.6C(80%)-3.6C")["suc"] is False     # busy
    evs = [asyncio.run(cy.read_cycle(0)) for _ in range(6)]
    assert sum(e is not None for e in evs) == 5 and cy.channels[0].status == "finished"
    cy.stop(1, "predicted_short_life")
    assert json.loads(cy.export_status_json())[1]["status"] == "stopped"
    assert protocol_vector("7.0C-4.8C-5.2C-3.45C") == [7.0, 4.8, 5.2, 3.45]
    assert protocol_distance("3.6C(80%)-3.6C", "3.6C(80%)-3.6C") == 0.0


def test_lab_graph_round_trip_and_unilabos_fixture_loads(tmp_path):
    g = battery_campaign_graph(4)
    p = tmp_path / "g.json"
    g.dump(p)
    g2 = LabGraph.load(p)
    assert [n.id for n in g2.nodes] == [n.id for n in g.nodes]
    assert g2.workstations()[0].id == "BatteryStation" and len(g2.children("cycler_1")) == 4
    doc = json.loads(p.read_text())
    assert set(doc["nodes"][0]) >= {"id", "type", "class", "parent", "config", "data"}   # UniLabOS shape
    fixture = LabGraph.load("third_party/Uni-Lab-OS/unilabos/test/experiments/virtual_bench.json")
    assert any(n.id == "workbench_1" for n in fixture.nodes)


def test_registry_loads_and_adapter_refuses_resource_typed_actions():
    reg = load_registry()
    acts = reg["battery_cycler.replay"]
    assert {"start_protocol", "read_cycle", "stop_channel", "flag_channel"} <= set(acts)
    assert acts["read_cycle"].type == "UniLabJsonCommandAsync"
    from edgekv.runner.protocol.actions import ActionSpec
    adapter = UniLabOSHostAdapter("http://127.0.0.1:1", {"heat_chill": ActionSpec("heat_chill", resource_typed=True)})
    res = asyncio.run(adapter.run("heater", "heat_chill", {"temp": 60}, CampaignClock()))
    assert res.status == "REFUSED"


def test_emulated_executor_wraps_sync_and_async_actions():
    clk = CampaignClock(K=1e6)
    cy = ArbinCycler({"b1_c0": synthetic_cell(n=2)}, clk, n_channels=1, max_cycles=2, daq_hold_phys_s=0.0)
    ex = EmulatedExecutor({"cycler_1": cy})
    r = asyncio.run(ex.run("cycler_1", "start_protocol", {"channel": 0, "protocol": "3.6C(80%)-3.6C"}, clk))
    assert r.status == "SUCCEEDED" and r.result["suc"]
    r2 = asyncio.run(ex.run("cycler_1", "read_cycle", {"channel": 0}, clk))
    assert r2.status == "SUCCEEDED" and r2.result.cycle_idx == 0
    r3 = asyncio.run(ex.run("cycler_1", "no_such_action", {}, clk))
    assert r3.status == "ABORTED"
