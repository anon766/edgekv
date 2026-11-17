#!/usr/bin/env python3
"""Validate EdgeKV policy primitives and the real V1 scheduler path.

Run from the project root with ``vllm/.venv/bin/python
scripts/milestone2_validation.py``. The scheduler checks allocate simulated KV
blocks and call ``Scheduler.schedule()``; no model weights or server are run.

For a separate live-server smoke run, start vLLM in one terminal from
``edgekv/vllm`` (replace the snapshot directory if yours differs)::

    ./.venv/bin/python -m vllm.entrypoints.cli.main serve \
      "/Users/anon/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca" \
      --served-model-name edgekv-smoke --host 127.0.0.1 --port 8000 \
      --dtype float16 --max-model-len 512 --max-num-seqs 2 \
      --kv-cache-memory-bytes 1073741824 --scheduling-policy edgekv

"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VLLM_SOURCE = PROJECT_ROOT / "vllm"
sys.path[:0] = [str(VLLM_SOURCE), str(PROJECT_ROOT)]

from vllm.edgekv.score import compute_score, select_preemption_victim  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.core.sched.request_queue import (  # noqa: E402
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402
from tests.v1.core.utils import create_requests, create_scheduler  # noqa: E402


def make_request(
    request_id: str,
    *,
    score: float = 0.0,
    arrival_time: float = 0.0,
    priority: int = 0,
) -> Request:
    request = Request(
        request_id,
        [1],
        SamplingParams(max_tokens=1),
        None,
        arrival_time=arrival_time,
        priority=priority,
    )
    request.score = score
    return request


def check(condition: bool, description: str) -> None:
    if not condition:
        raise AssertionError(description)
    print(f"[PASS] {description}")


def validate_score() -> None:
    request = make_request("score-case")
    request.expected_return = 108.0
    request.fetch_estimate = 3.0
    check(
        compute_score(request, now=100.0) == 105.0,
        "score equals expected return minus fetch estimate",
    )


def validate_edgekv_queue() -> None:
    queue = create_request_queue(SchedulingPolicy.EDGEKV)
    queue.add_request(make_request("later", score=2.0))
    queue.add_request(make_request("tie-b", score=1.0, arrival_time=2.0))
    queue.add_request(make_request("tie-a", score=1.0, arrival_time=2.0))
    queue.add_request(make_request("earlier-arrival", score=1.0, arrival_time=1.0))
    order = [request.request_id for request in queue]
    check(
        order == ["earlier-arrival", "tie-a", "tie-b", "later"],
        "EdgeKV queue orders by score, arrival time, then request ID",
    )
    check(
        queue.pop_request().request_id == "earlier-arrival",
        "EdgeKV pop returns the lowest-scored request",
    )


def validate_update_and_remove() -> None:
    queue = create_request_queue(SchedulingPolicy.EDGEKV)
    changed = make_request("changed", score=1.0)
    removed = make_request("removed", score=2.0)
    queue.add_request(changed)
    queue.add_request(removed)

    changed.score = 3.0
    queue.update_request(changed)
    queue.remove_request(removed)
    check(
        len(queue) == 1 and queue.peek_request() is changed,
        "score updates reheapify and removal invalidates a queued request",
    )
    queue.remove_request(changed)
    check(not queue, "removing the final request empties the EdgeKV queue")


def validate_preemption() -> None:
    earlier_need = make_request("earlier-need", score=10.0)
    later_need = make_request("later-need", score=20.0)
    check(
        select_preemption_victim([earlier_need, later_need]) is later_need,
        "preemption selects the request with the latest predicted need",
    )


def validate_default_policy_control() -> None:
    queue = create_request_queue(SchedulingPolicy.FCFS)
    queue.add_request(make_request("first", score=100.0))
    queue.add_request(make_request("second", score=-100.0))
    check(
        [request.request_id for request in queue]
        == ["first", "second"],
        "FCFS control remains FIFO regardless of EdgeKV score values",
    )


def make_scheduled_request(
    request_id: str, expected_return: float, *, num_tokens: int = 4
) -> Request:
    sampling_params = SamplingParams(
        max_tokens=2,
        extra_args={"expected_return": expected_return, "fetch_estimate": 0.0},
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        max_tokens=2,
        req_ids=[request_id],
        sampling_params=sampling_params,
    )
    return request


def make_scheduler(model: str, *, policy: str, max_num_seqs: int, num_blocks: int):
    return create_scheduler(
        model=model,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=32,
        max_model_len=64,
        num_blocks=num_blocks,
        scheduling_policy=policy,
        skip_tokenizer_init=True,
        use_v2_model_runner=False,
    )


def validate_scheduler_admission(model: str) -> None:
    scheduler = make_scheduler(
        model, policy="edgekv", max_num_seqs=1, num_blocks=8
    )
    try:
        now = time.monotonic()
        later = make_scheduled_request("later-need", now + 200.0)
        earlier = make_scheduled_request("earlier-need", now + 100.0)
        scheduler.add_request(later)
        scheduler.add_request(earlier)

        output = scheduler.schedule()
        check(
            set(output.num_scheduled_tokens) == {"earlier-need"},
            "Scheduler.schedule admits the lowest-scored EdgeKV request first",
        )
    finally:
        scheduler.shutdown()


def validate_scheduler_preemption(model: str) -> None:
    scheduler = make_scheduler(
        model, policy="edgekv", max_num_seqs=2, num_blocks=4
    )
    try:
        now = time.monotonic()
        earliest = make_scheduled_request("earliest", now + 100.0, num_tokens=16)
        middle = make_scheduled_request("middle", now + 200.0, num_tokens=16)
        for request in (middle, earliest):
            scheduler.add_request(request)

        prefill = scheduler.schedule()
        check(
            set(prefill.num_scheduled_tokens) == {"earliest", "middle"},
            "V1 Scheduler admits both requests before the cache-pressure step "
            f"(scheduled={set(prefill.num_scheduled_tokens)}, "
            f"running={[request.request_id for request in scheduler.running]}, "
            f"waiting={[request.request_id for request in scheduler.waiting]})",
        )
        scheduler.update_from_output(
            prefill,
            ModelRunnerOutput(
                req_ids=["earliest", "middle"],
                req_id_to_index={"earliest": 0, "middle": 1},
                sampled_token_ids=[[0], [0]],
            ),
        )

        decode = scheduler.schedule()
        preempted = decode.preempted_req_ids or set()
        check(
            preempted == {"middle"},
            "cache pressure in Scheduler.schedule preempts the latest-need "
            f"running request (preempted={preempted}, "
            f"scheduled={set(decode.num_scheduled_tokens)}, "
            f"running={[request.request_id for request in scheduler.running]}, "
            f"max_running={scheduler.max_num_running_reqs})",
        )
    finally:
        scheduler.shutdown()


def validate_default_scheduler_admission(model: str) -> None:
    scheduler = make_scheduler(
        model, policy="fcfs", max_num_seqs=1, num_blocks=8
    )
    try:
        now = time.monotonic()
        first = make_scheduled_request("first-added", now + 200.0)
        second = make_scheduled_request("second-added", now + 100.0)
        scheduler.add_request(first)
        scheduler.add_request(second)

        output = scheduler.schedule()
        check(
            scheduler.policy == SchedulingPolicy.FCFS
            and set(output.num_scheduled_tokens) == {"first-added"},
            "default FCFS Scheduler.schedule behavior remains unchanged",
        )
    finally:
        scheduler.shutdown()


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        help=(
            "local model path used to construct a V1 scheduler; defaults to "
            "the cached Qwen3-0.6B snapshot"
        ),
    )
    args = parser.parse_args()
    model = args.model or cached_qwen_snapshot()
    if model is None:
        parser.error(
            "no cached Qwen3-0.6B snapshot found; pass --model with a local model path"
        )
    validations = (
        validate_score,
        validate_edgekv_queue,
        validate_update_and_remove,
        validate_preemption,
        validate_default_policy_control,
        lambda: validate_scheduler_admission(model),
        lambda: validate_scheduler_preemption(model),
        lambda: validate_default_scheduler_admission(model),
    )
    try:
        for validation in validations:
            validation()
    except AssertionError as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    print("Milestone 2 scheduler validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
