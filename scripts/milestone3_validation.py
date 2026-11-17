#!/usr/bin/env python3
"""Validate Milestone 3's vLLM registry flow with a synthetic KV block.

This constructs the real V1 Scheduler with the EdgeKV policy, sends tool
events through its scheduler methods, and uses a process-local simulated link
for a synthetic block payload. It does not start an API server, load model
weights, or connect to vLLM's KV cache/connector.

Run from the project root:

    vllm/.venv/bin/python scripts/milestone3_validation.py

The script uses the cached Qwen3-0.6B config by default. Pass ``--model`` with
a local model directory containing config.json if needed.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VLLM_SOURCE = PROJECT_ROOT / "vllm"
sys.path[:0] = [str(VLLM_SOURCE), str(PROJECT_ROOT / "src"), str(PROJECT_ROOT)]

from edgekv.transfer_backend import SimulatedLinkBackend  # noqa: E402
from vllm.edgekv.controller import Action, EdgeKVController  # noqa: E402
from vllm.edgekv.profile import CostCurve, EdgeKVProfile  # noqa: E402
from vllm.edgekv.registry import Residency, SessionState  # noqa: E402
from vllm.v1.core.sched.request_queue import SchedulingPolicy  # noqa: E402
from tests.v1.core.utils import create_scheduler  # noqa: E402


def check(condition: bool, description: str) -> None:
    if not condition:
        raise AssertionError(description)
    print(f"[PASS] {description}")


def cached_qwen_snapshot() -> str | None:
    snapshots_dir = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    )
    if snapshots_dir.is_dir():
        snapshots = [
            path for path in snapshots_dir.iterdir() if (path / "config.json").is_file()
        ]
        if snapshots:
            return str(max(snapshots, key=lambda path: path.stat().st_mtime))
    return None


def make_scheduler(model: str):
    return create_scheduler(
        model=model,
        max_num_seqs=2,
        max_num_batched_tokens=32,
        max_model_len=64,
        num_blocks=8,
        scheduling_policy="edgekv",
        skip_tokenizer_init=True,
        use_v2_model_runner=False,
    )


def make_profile() -> EdgeKVProfile:
    keys = {
        "model": "synthetic-validation",
        "gpu": "synthetic",
        "kv_dtype": "fp16",
        "block_layout": "synthetic-block-v1",
        "link": "simulated",
    }
    return EdgeKVProfile(
        keys=keys,
        recompute=CostCurve(((0, 2.0), (1024, 2.0))),
        upload=CostCurve(((0, 0.05), (1024, 0.05))),
        fetch=CostCurve(((0, 0.05), (1024, 0.05))),
    )


async def validate_transfer(
    scheduler,
    *,
    session_id: str,
    tool_call_id: str,
) -> None:
    registry = scheduler.edgekv_registry
    synthetic_block_id = "synthetic-block-0001"
    payload = bytes(range(256)) * 16
    session = registry.register_session(session_id)
    session.prefix_tokens = 512
    block = registry.attach_block(
        session_id, synthetic_block_id, now=time.monotonic(), prefix_tokens=512
    )
    check(
        block.holders == {session_id} and block.residency == Residency.GPU,
        "synthetic block is registered as GPU resident and held by the session",
    )

    now = time.monotonic()
    accepted = scheduler.edgekv_tool_start(
        session_id, tool_call_id, duration_s=5.0, tool_name="synthetic_tool"
    )
    check(accepted, "vLLM Scheduler accepts tool_start and records the session")
    check(
        not scheduler.edgekv_tool_start(
            session_id, tool_call_id, duration_s=5.0, tool_name="synthetic_tool"
        ),
        "duplicate tool_start is idempotently rejected by the vLLM registry",
    )
    check(
        registry.sessions[session_id].state == SessionState.STALLED,
        "tool_start transitions the persistent session to stalled",
    )

    profile = make_profile()
    controller = EdgeKVController(
        registry, profile, mode="proactive", amortization_factor=2.0
    )
    decision = controller.on_tool_start(
        session_id,
        now=now,
        tokens=512,
        pressure_high=True,
        first_synchronized_stall=False,
    )
    check(
        decision.action == Action.TRANSFER,
        "controller selects transfer for an economic proactive synthetic case",
    )
    check(
        controller.next_timer_at() is not None,
        "controller arms a JIT timer for the stalled synthetic session",
    )

    backend = SimulatedLinkBackend(
        uplink_bandwidth_bytes_s=2_000_000,
        downlink_bandwidth_bytes_s=2_000_000,
        uplink_latency_s=0.002,
        downlink_latency_s=0.002,
    )
    uploaded = await backend.upload(synthetic_block_id, payload)
    block.residency = Residency.BOTH
    check(
        await backend.exists(synthetic_block_id)
        and uploaded.direction == "upload"
        and block.residency == Residency.BOTH,
        "simulated upload completes and registry records GPU+server residency",
    )
    check(
        backend.Q_up >= 0 and backend.Q_down >= 0,
        "simulated backend exposes independent uplink/downlink queue times",
    )

    block.residency = Residency.SERVER
    fetched = await backend.fetch(synthetic_block_id)
    block.residency = Residency.BOTH
    check(
        fetched == payload,
        "synthetic block survives simulated GPU-to-server-to-GPU round trip",
    )

    ended = scheduler.edgekv_tool_end(session_id, tool_call_id, "ok")
    controller.on_tool_end(session_id)
    check(ended, "vLLM Scheduler accepts tool_end")
    check(
        registry.sessions[session_id].state == SessionState.ACTIVE
        and controller.next_timer_at() is None,
        "tool_end restores active state and cancels the controller JIT timer",
    )
    check(
        session_id in registry.sessions
        and synthetic_block_id in registry.blocks,
        "session and block metadata outlive the tool event/request boundary",
    )


async def run(model: str) -> None:
    scheduler = make_scheduler(model)
    try:
        await validate_transfer(
            scheduler,
            session_id="milestone3-synthetic-session",
            tool_call_id="milestone3-synthetic-tool-call",
        )
    finally:
        scheduler.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="local model directory containing config.json")
    args = parser.parse_args()
    model = args.model or cached_qwen_snapshot()
    if model is None:
        parser.error(
            "no cached Qwen3-0.6B snapshot found; pass --model with a local model path"
        )
    try:
        asyncio.run(run(model))
    except AssertionError as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    print(
        "Milestone 3 simulated vLLM registry validation passed. "
        "No real KV connector or model weights were used."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
