"""An LLM-driven agent that runs a ProtocolGraph against the device simulation in
devices.py, and records the run as a Session/Request/ToolCall trace matching
src/edgekv/traces/schema.py -- so an agent actually executing a protocol IS the
trace generator, rather than a separate statistical model of one.

Two agent roles per round, mirroring the paper's lab-robot example
(docs/... "Foresight -- The Theory, From Zero", Section 6):
  - Planner: given the set of currently-runnable actions, picks which to run next.
  - Safety Checker: for actions marked `risky` in the ProtocolGraph, must approve
    before the action executes.

Simplification, stated plainly: the Safety Checker's verdict is recorded in the
ToolCall's status field ("approved" / "flagged") but does not block execution in
this version -- there is no remediation path implemented yet for a rejection. A
real deployment would pause the workflow on a "flagged" verdict; this runner logs
that signal for later analysis instead.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import subprocess
import time
import zlib
from pathlib import Path

from edgekv.labgen.devices import Device, HumanGate, default_device_pool
from edgekv.labgen.workflow import ProtocolGraph, grignard_workup_protocol
from edgekv.traces.io import dump_trace
from edgekv.traces.schema import Request, Session, ToolCall

URL = "http://localhost:8080"
TOK_PER_BLOCK = 64

PLANNER_PROMPT = """You are the Planner agent for an autonomous chemistry lab. You \
are given the actions that are currently ready to run (their dependencies are \
already satisfied) in a Grignard-reaction workup protocol. Pick exactly one to run \
next. Reply with only its action id, nothing else."""

SAFETY_PROMPT = """You are the Safety Checker agent for an autonomous chemistry \
lab. You review one proposed action before it runs. Approve routine, well-specified \
steps of a standard Grignard workup (quenching, extraction, heating/chilling, \
filtering) unless the description indicates an out-of-spec condition (e.g. an \
unspecified reagent, a temperature or volume outside normal workup ranges). Reply \
with exactly one word: APPROVE or FLAG."""


def complete(prompt: str, n_predict: int = 20, temperature: float = 0.1) -> str:
    result = subprocess.run(
        [
            "curl", "-s", "-X", "POST", f"{URL}/completion",
            "-d", json.dumps({
                "prompt": prompt, "n_predict": n_predict,
                "temperature": temperature, "repeat_penalty": 1.15, "slot_id": 0,
            }),
        ],
        capture_output=True, text=True, check=False,
    )
    try:
        return json.loads(result.stdout).get("content", "").strip()
    except json.JSONDecodeError:
        return ""


def _block_hashes(text: str, tok_per_block: int = TOK_PER_BLOCK) -> list[int]:
    words = text.split()
    blocks = [" ".join(words[i:i + tok_per_block]) for i in range(0, len(words), tok_per_block)]
    return [zlib.crc32(b.encode()) for b in blocks]


def _planned_duration(actual_s: float, rng: random.Random,
                      error_sigma: float) -> float:
    """Make a positive, mean-unbiased noisy plan around the sampled actual time.

    ``error_sigma`` is the standard deviation in log space. The default 0.2 is
    about 20% relative standard deviation. This is a synthetic forecast-error
    model; actual duration remains separately recorded for outcome measurement.
    """
    if not math.isfinite(error_sigma) or error_sigma < 0:
        raise ValueError("planning_error_sigma must be finite and non-negative")
    if not math.isfinite(actual_s) or actual_s < 0:
        raise ValueError("actual tool duration must be finite and non-negative")
    if actual_s == 0 or error_sigma == 0:
        return actual_s
    return actual_s * math.exp(
        rng.gauss(-0.5 * error_sigma**2, error_sigma)
    )


async def _plan_next(ready_ids: list[str], descriptions: dict[str, str]) -> tuple[str, str, int, int]:
    """Returns (chosen_id, prompt_used, input_tokens, output_tokens)."""
    if len(ready_ids) == 1:
        return ready_ids[0], "", 0, 0
    listing = "\n".join(f"- {rid}: {descriptions[rid]}" for rid in ready_ids)
    prompt = PLANNER_PROMPT + f"\n\nReady actions:\n{listing}\n\nYour choice (id only):"
    response = await asyncio.to_thread(complete, prompt, 10)
    chosen = next((rid for rid in ready_ids if rid in response), ready_ids[0])
    return chosen, prompt, len(prompt.split()), len(response.split())


async def _safety_check(description: str) -> tuple[str, str, int, int]:
    prompt = SAFETY_PROMPT + f"\n\nProposed action: {description}\nVerdict:"
    response = await asyncio.to_thread(complete, prompt, 5)
    verdict = "approved" if "APPROVE" in response.upper() else "flagged"
    return verdict, prompt, len(prompt.split()), len(response.split())


async def run_session(
    session_id: str,
    protocol: ProtocolGraph,
    devices: dict[str, Device],
    human_gate: HumanGate,
    rng: random.Random,
    narrate: bool = True,
    planning_rng: random.Random | None = None,
    planning_error_sigma: float = 0.2,
) -> Session:
    if not math.isfinite(planning_error_sigma) or planning_error_sigma < 0:
        raise ValueError("planning_error_sigma must be finite and non-negative")
    planning_rng = planning_rng or random.Random(0)
    session = Session(session_id=session_id, start_time=time.time())
    completed: set[str] = set()
    round_idx = 0
    clock = 0.0

    while not protocol.is_done(completed):
        ready = protocol.ready_nodes(completed)
        ready_ids = [n.node_id for n in ready]
        descriptions = {n.node_id: n.description for n in ready}

        chosen_id, plan_prompt, plan_in, plan_out = await _plan_next(ready_ids, descriptions)
        node = protocol.nodes[chosen_id]

        tool_calls: list[ToolCall] = []
        input_tokens, output_tokens = plan_in, plan_out
        status = "ok"
        prompt_text = plan_prompt

        if node.risky:
            verdict, safety_prompt, s_in, s_out = await _safety_check(node.description)
            status = verdict
            input_tokens += s_in
            output_tokens += s_out
            prompt_text += safety_prompt
            if narrate:
                print(f"  [{session_id}] Safety Checker on '{node.node_id}': {verdict}")

        tool_start = clock
        if node.device_role is None:
            duration = await human_gate.run(rng)
            planned_duration = _planned_duration(
                duration, planning_rng, planning_error_sigma
            )
            tool_calls.append(ToolCall(name="human_signoff", start_time=tool_start,
                                        duration_s=duration, status=status,
                                        planned_duration_s=planned_duration,
                                        planning_error_sigma=planning_error_sigma))
        else:
            device = devices[node.device_role]
            duration = await device.run(node.node_id, rng)
            planned_duration = _planned_duration(
                duration, planning_rng, planning_error_sigma
            )
            tool_calls.append(ToolCall(name=node.node_id, start_time=tool_start,
                                        duration_s=duration, status=status,
                                        planned_duration_s=planned_duration,
                                        planning_error_sigma=planning_error_sigma))
        clock += duration

        if narrate:
            print(f"  [{session_id}] round {round_idx}: ran '{node.node_id}' "
                  f"({node.description}) -- planned {planned_duration:.1f}s, "
                  f"actual {duration:.1f}s, status={status}")

        session.requests.append(Request(
            session_id=session_id, round_idx=round_idx, arrival_time=clock - duration,
            block_hashes=_block_hashes(prompt_text), input_tokens=input_tokens,
            output_tokens=output_tokens, tool_calls=tool_calls,
        ))
        completed.add(chosen_id)
        round_idx += 1

    return session


async def run_demo(n_concurrent_sessions: int = 1, speed_factor: float = 200.0,
                   planning_error_sigma: float = 0.2, seed: int = 0) -> list[Session]:
    """Runs `n_concurrent_sessions` copies of the Grignard workup concurrently,
    sharing one device pool -- with more than one session, the shared instruments
    (liquid_handler, heatchill, filter_station, dryer) will genuinely contend."""
    devices = default_device_pool(speed_factor=speed_factor)
    human_gate = HumanGate(speed_factor=speed_factor)
    rng = random.Random(seed)

    sessions = await asyncio.gather(*[
        run_session(
            f"session-{i}", grignard_workup_protocol(), devices, human_gate, rng,
            planning_rng=random.Random(seed + 1_000_003 + i),
            planning_error_sigma=planning_error_sigma,
        )
        for i in range(n_concurrent_sessions)
    ])
    return list(sessions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n_concurrent_sessions", nargs="?", type=int, default=1)
    parser.add_argument("--planning-error-sigma", type=float, default=0.2,
                        help="log-space forecast error; 0 disables plan error")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        help="optional JSON trace path; stores actual and planned durations")
    args = parser.parse_args()
    results = asyncio.run(run_demo(
        n_concurrent_sessions=args.n_concurrent_sessions,
        planning_error_sigma=args.planning_error_sigma,
        seed=args.seed,
    ))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        dump_trace(args.output, results)
        print(f"Saved LabGen trace to {args.output}")
    for s in results:
        total = sum(tc.duration_s for r in s.requests for tc in r.tool_calls)
        print(f"\n{s.session_id}: {len(s.requests)} rounds, "
              f"{total:.1f}s of true (unscaled) protocol time")
