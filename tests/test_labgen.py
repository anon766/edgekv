"""Tests for the labgen protocol graph and device simulation.

These do not require the LLM server (agent_runner's _plan_next/_safety_check are
exercised only in the live demo) -- they guard the parts that don't need a model:
graph readiness/completion, instrument contention actually serializing access, and
the block-hash chunking helper.
"""
import asyncio
import random

from edgekv.labgen.agent_runner import _block_hashes
from edgekv.labgen.agent_runner import run_session
from edgekv.labgen.devices import Device, HumanGate
from edgekv.labgen.workflow import ActionNode, ProtocolGraph, grignard_workup_protocol
from edgekv.traces.retime import Regime
from edgekv.traces.io import dump_trace, load_trace


def test_protocol_graph_ready_and_completion():
    protocol = grignard_workup_protocol()
    completed: set[str] = set()

    ready = protocol.ready_nodes(completed)
    assert [n.node_id for n in ready] == ["quench"]
    assert not protocol.is_done(completed)

    completed.add("quench")
    ready_ids = {n.node_id for n in protocol.ready_nodes(completed)}
    # extract_dcm and wash_acetone both depend only on quench -- a real choice
    # for the Planner agent to make.
    assert ready_ids == {"extract_dcm", "wash_acetone"}

    completed |= {"extract_dcm", "wash_acetone", "heatchill", "filter", "dry", "human_signoff"}
    assert protocol.is_done(completed)


def test_device_contention_serializes_access():
    """Two concurrent callers of the same Device.run() must not overlap -- this is
    the whole point of reimplementing workbench.py's arm-lock pattern. We check it
    by timing: if the lock serializes them, total wall time is close to the SUM of
    the two service times; if it (wrongly) let them run in parallel, wall time
    would be close to the max instead."""
    fast_regime = Regime("test_fast", 0.05, 0.05, "test fixture, not measured")
    device = Device("shared_pump", fast_regime, speed_factor=1.0)

    async def main():
        start = asyncio.get_event_loop().time()
        d1, d2 = await asyncio.gather(
            device.run("a", random.Random(1)),
            device.run("b", random.Random(2)),
        )
        elapsed = asyncio.get_event_loop().time() - start
        assert d1 > 0 and d2 > 0
        # Serialized: elapsed ~= 0.10s. Parallel (broken lock): elapsed ~= 0.05s.
        assert elapsed > 0.08

    asyncio.run(main())


def test_human_gate_returns_positive_duration():
    gate = HumanGate(speed_factor=1000.0, slow_fraction=0.0)
    duration = asyncio.run(gate.run(random.Random(0)))
    assert duration > 0


def test_block_hashes_chunks_and_hashes_text():
    text = " ".join(f"word{i}" for i in range(200))
    hashes = _block_hashes(text, tok_per_block=64)
    assert len(hashes) == 4  # 200 words / 64 per block, rounded up
    assert all(isinstance(h, int) for h in hashes)

    empty_hashes = _block_hashes("")
    assert empty_hashes == []


def test_labgen_records_noisy_planned_duration_separately_from_actual(tmp_path):
    protocol = ProtocolGraph(
        "one-step",
        {"mix": ActionNode("mix", "Mix sample", "mixer")},
    )
    device = Device(
        "mixer", Regime("fixed", 10.0, 10.0, "test fixture"), speed_factor=1000.0
    )

    session = asyncio.run(run_session(
        "s",
        protocol,
        {"mixer": device},
        HumanGate(speed_factor=1000.0),
        random.Random(1),
        planning_rng=random.Random(2),
        planning_error_sigma=0.2,
        narrate=False,
    ))
    call = session.requests[0].tool_calls[0]

    assert call.duration_s >= 10.0
    assert call.planned_duration_s > 0
    assert call.planning_error_sigma == 0.2
    assert call.planned_duration_s != call.duration_s

    path = tmp_path / "labgen-trace.json"
    dump_trace(path, [session])
    loaded, _meta = load_trace(path)
    loaded_call = loaded[0].requests[0].tool_calls[0]
    assert loaded_call.duration_s == call.duration_s
    assert loaded_call.planned_duration_s == call.planned_duration_s
