#!/usr/bin/env python3
"""Send decorator-generated EdgeKV args to a running vLLM server."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

# The client package lives beside this script's parent directory and may not
# be installed in the active virtual environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edgekv_client import (  # noqa: E402
    EdgeKVClient,
    edgekv_request_args,
    edgekv_session,
    edgekv_tool,
)


@edgekv_tool(duration_s=0.25)
def sample_tool() -> None:
    """Simulate a tool wait so the decorator records timing metadata."""
    time.sleep(0.03)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="edgekv-smoke")
    parser.add_argument("--session-id", default="mac-integration-smoke")
    args = parser.parse_args()

    client = EdgeKVClient(base_url=args.base_url)
    try:
        with edgekv_session(args.session_id, client=client):
            sample_tool()
            body = {
                "model": args.model,
                "messages": [{"role": "user", "content": "Reply with OK"}],
                "max_tokens": 4,
                **edgekv_request_args(),
            }

        print("Sending vllm_xargs:")
        print(json.dumps(body["vllm_xargs"], indent=2, sort_keys=True))

        request = Request(
            f"{args.base_url.rstrip('/')}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=120) as response:
            payload = json.loads(response.read())

        message = payload["choices"][0]["message"].get("content")
        print(f"vLLM response (HTTP 200): {message!r}")
        print("Check the vLLM terminal for tool_start and request_args logs.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
