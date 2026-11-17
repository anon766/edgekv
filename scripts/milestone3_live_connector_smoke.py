#!/usr/bin/env python3
"""Exercise live vLLM tool events and the simulated connector worker path.

This validates event/API/RPC wiring with synthetic bytes only. It does not
upload, restore, or compare real KV tensors.

Run with the vLLM server started using EdgeKVConnector and
``--scheduling-policy edgekv``. See PLAN_EDGEKV_CONNECTOR.md for setup.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from edgekv_client import EdgeKVClient, edgekv_session, edgekv_tool  # noqa: E402
from edgekv_client import edgekv_request_args  # noqa: E402


@edgekv_tool(duration_s=0.15, name="milestone3_live_smoke_tool")
def simulated_tool_wait() -> None:
    # Outlast the declared duration so the simulated JIT fetch can finish
    # before tool_end cancels any remaining work.
    time.sleep(0.30)


@edgekv_tool(duration_s=5.0, name="milestone3_early_return_tool")
def early_return_tool() -> None:
    time.sleep(0.02)


def chat_completion(base_url: str, model: str, body: dict) -> dict:
    request = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        return json.loads(response.read())


def post_event(base_url: str, path: str, body: dict) -> dict:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def validate_http_retries_and_overlapping_tools(base_url: str) -> None:
    session_id = "milestone3-http-retry-overlap"
    first = {"session_id": session_id, "tool_call_id": "overlap-a", "duration_s": 0.2}
    second = {"session_id": session_id, "tool_call_id": "overlap-b", "duration_s": 0.4}
    start = "/edgekv/tool_start"
    end = "/edgekv/tool_end"

    assert post_event(base_url, start, first) == {"accepted": True}
    assert post_event(base_url, start, second) == {"accepted": True}
    assert post_event(base_url, start, second) == {"accepted": False}
    assert post_event(
        base_url,
        end,
        {"session_id": session_id, "tool_call_id": "overlap-a", "status": "ok"},
    ) == {"accepted": True}
    assert post_event(
        base_url,
        end,
        {"session_id": session_id, "tool_call_id": "overlap-a", "status": "ok"},
    ) == {"accepted": False}
    assert post_event(
        base_url,
        end,
        {"session_id": session_id, "tool_call_id": "overlap-b", "status": "ok"},
    ) == {"accepted": True}
    print("HTTP event retry and overlapping-tool checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="edgekv-smoke")
    parser.add_argument("--session-id", default="milestone3-live-smoke")
    args = parser.parse_args()

    client = EdgeKVClient(base_url=args.base_url)
    prompt = "Remember this context: " + " edgekv-session-prefix" * 80
    try:
        # Finish a model request first so the connector has stable block hashes
        # to associate with this session before the tool_start event arrives.
        first = chat_completion(
            args.base_url,
            args.model,
            {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2,
                "vllm_xargs": {"edgekv_session_id": args.session_id},
            },
        )
        print("Initial request finished:", first["id"])

        with edgekv_session(args.session_id, client=client):
            early_return_tool()
            simulated_tool_wait()
            resume_args = edgekv_request_args()

        first_message = first["choices"][0]["message"]
        resumed = chat_completion(
            args.base_url,
            args.model,
            {
                "model": args.model,
                "messages": [
                    {"role": "user", "content": prompt},
                    first_message,
                    {"role": "user", "content": "Continue. Reply with OK."},
                ],
                "max_tokens": 3,
                **resume_args,
            },
        )
        print("Resumed request finished:", resumed["id"])
        print("Resumed vllm_xargs:", json.dumps(resume_args.get("vllm_xargs", {})))
        print(
            "Check the server log for `EdgeKV captured`, `tool_start`, "
            "`cancelled pending simulated fetches`, `simulated_transfer_complete`, "
            "and `tool_end`."
        )
        validate_http_retries_and_overlapping_tools(args.base_url)
    finally:
        client.close()


if __name__ == "__main__":
    main()
