"""TTFT floor and cached-context slope measured THROUGH the serving path (HTTP + SSE + scheduler),
not in-process (docs/17 §8.2 "ttft_floor_bench"; M3 showed the in-process bench under-predicts
server TTFT by ~40 % at every context length).

    python -m edgekv.runner.ttft_floor_probe --base-url http://127.0.0.1:PORT --model qwen \
        --out calibration/pace_gpu.yaml --device server_gpu [--lengths 1024,4096,16384,24576] [--new 224]

For each context length L: send a random L-token prompt once (populates the prefix cache), then
`--reps` requests of the same L tokens + `--new` fresh tokens (max_tokens 1) and take the median
TTFT (first SSE chunk); also `--new` tokens alone (no context). Writes `ttft_server.<device>`:
raw points, a linear fit ttft_s = floor + b * L, and the no-context TTFT. runner_compare prefers
this section over the in-process `ttft_context` one."""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import httpx

from edgekv.calib._yaml_merge import merge_into_yaml, run_meta


def ttft_once(client: httpx.Client, base: str, model: str, ids: list[int]) -> tuple[float, int | None]:
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = None
    cached = None
    with client.stream("POST", f"{base}/v1/completions", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if first is None and any(ch.get("text") for ch in ev.get("choices", [])):
                first = time.perf_counter()
            u = ev.get("usage")
            if u and u.get("prompt_tokens_details"):
                cached = u["prompt_tokens_details"].get("cached_tokens")
    return ((first or time.perf_counter()) - t0), cached


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--lengths", default="1024,4096,8192,16384,24576")
    ap.add_argument("--new", type=int, default=224)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="server_gpu")
    ap.add_argument("--out", default=None, help="calibration yaml to merge into; omit to only print/write --json")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    vocab = 150_000
    client = httpx.Client(timeout=600.0)
    base = a.base_url.rstrip("/")
    points = []
    for L in [int(x) for x in a.lengths.split(",")]:
        ctx = [rng.randrange(100, vocab) for _ in range(L)]
        ttft_once(client, base, a.model, ctx)                       # populate
        reps, cached_seen = [], []
        for _ in range(a.reps):
            new = [rng.randrange(100, vocab) for _ in range(a.new)]
            t, c = ttft_once(client, base, a.model, ctx + new)
            reps.append(t); cached_seen.append(c)
        reps.sort()
        nc = sorted(ttft_once(client, base, a.model, [rng.randrange(100, vocab) for _ in range(a.new)])[0] for _ in range(a.reps))
        p = {"context_tokens": L, "uncached_tokens": a.new, "median_s": reps[len(reps) // 2], "min_s": reps[0],
             "no_context_median_s": nc[len(nc) // 2], "cached_tokens_seen": cached_seen[0]}
        points.append(p)
        print(f"# L={L:6d}: ttft {p['median_s']*1e3:7.1f} ms (min {p['min_s']*1e3:.1f}); no-context {p['no_context_median_s']*1e3:.1f} ms; cached={cached_seen[0]}", flush=True)
    xs = [p["context_tokens"] for p in points]; ys = [p["median_s"] for p in points]
    n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-12, sum((x - mx) ** 2 for x in xs))
    a0 = my - b * mx
    resid = max(abs(a0 + b * x - y) / y for x, y in zip(xs, ys)) * 100
    gpu = os.environ.get("EDGEKV_GPU_NAME", "")
    doc = {"ttft_server": {a.device: {
        "gpu": gpu, "model": a.model, "measured_on": time.strftime("%Y-%m-%d"), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "uncached_tokens": a.new, "reps": a.reps,
        "fit_linear": {"floor_s": float(f"{a0:.5g}"), "b_per_token": float(f"{b:.5g}"), "max_abs_resid_pct": float(f"{resid:.3g}")},
        "ms_per_1k_context_tokens": float(f"{b*1e6:.4g}"),
        "no_context_median_s": float(f"{min(p['no_context_median_s'] for p in points):.5g}"),
        "method": "through /v1/completions (stream, first chunk) on the running server; L random cached tokens + uncached fresh tokens; median of reps",
        "raw_points": [{k: (float(f"{v:.5g}") if isinstance(v, float) else v) for k, v in p.items()} for p in points]}}}
    if a.out:
        doc["meta"] = run_meta("ttft_floor_probe", gpu=gpu)
        merge_into_yaml(a.out, doc, section_comment=f"# ttft_server.{a.device} MEASURED by edgekv.runner.ttft_floor_probe -- do not hand-edit.")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(doc, f, indent=1)
    print(json.dumps({"floor_ms": a0 * 1e3, "ms_per_1k_context_tokens": b * 1e6, "max_resid_pct": resid}, indent=1))


if __name__ == "__main__":
    main()
