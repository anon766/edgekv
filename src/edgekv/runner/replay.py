"""Open-loop replay of a recorded run: the same token-id prompts at the recorded (compressed)
arrival times, independent of what the server answers (docs/17 §8.1, M3 "replay vs closed-loop").

    python -m edgekv.runner.replay --trace results/raw/pace/runner/bat8_k48_14035925 \
        --run-dir results/raw/pace/runner/replay_bat8_kv8g_<job> --base-url http://127.0.0.1:PORT --model qwen \
        --kv-cache-memory-bytes <bytes> [--scale 1.0] [--max-tokens-from recorded|fixed:32]

Each recorded request is re-posted to /v1/completions with `prompt` = its prompt token ids,
`max_tokens` = its recorded output length (ignore_eos so the decode length is reproduced),
at wall time t0 + scale * (submit - first submit). The rows written to requests.jsonl carry
the same fields `runner_compare` reads (prompt ids, block hashes, server cached tokens,
timestamps, prefix_len/input_len computed against the previous replayed prompt+output of the
session), so the comparison and the report run unchanged on a replay directory. The
closed-loop run's tool calls are copied through (they are what the arrival times encode).

Difference to the closed-loop run: here a slow answer does not delay the next request of
that session; in the campaign it does. That difference is the F6 measurement.

--passes N (T4, 2026-10-16): replay the whole trace N times back to back against the same
server. Pass 1 warms the prefix cache; from pass 2 on every repeated prompt is a full hit, so
the measured TTFT and request rate are the serving stack's all-hit ceiling for this prompt
mix. With the server started without --enable-prefix-caching the same run is the no-cache
floor. replay_summary.json carries a `throughput` block per pass (requests/s over the pass's
wall time, output tokens/s, TTFT p50/p95, cached fraction). A capacity measurement, so
compressing arrivals (--scale) is legitimate here; it is not a policy comparison.

--engine tokencake (M5): every request carries `vllm_xargs.tokencake` (a fresh `tc-<uuid>`
lifecycle id, agent_type = role, offload_eligible + reusable_prefix) and, after it completes,
POST /v1/tokencake/events stall_started with `estimated_duration_s` = the recorded tool
duration of the session's NEXT request divided by the effective compression (so TokenCake's
own predictor sees the wait the server will actually experience, labelled); stall_finished is
posted just before that next request. --engine continuum: nothing per request (the scheduling
policy is a server flag). Engine names are recorded in the manifest.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import pathlib
import time
import uuid
from typing import Any

import httpx

from edgekv.runner.manifest import RunManifest
from edgekv.runner.recorder import MetricsScraper
from edgekv.runner.to_schema import read_rows
from edgekv.traces.hashing import block_hashes, common_prefix_tokens


async def _complete(client: httpx.AsyncClient, base: str, model: str, ids: list[int], max_tokens: int, rid: str,
                    extra: dict | None = None) -> dict:
    body = {"model": model, "prompt": ids, "max_tokens": max(1, max_tokens), "temperature": 0.0, "seed": 0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
    if extra:
        body.update(extra)
    out_ids: list[int] = []
    usage: dict = {}
    first = None
    finish = None
    err = None
    submit = time.time()
    try:
        async with client.stream("POST", f"{base}/v1/completions", json=body, headers={"X-Request-Id": rid}) as r:
            if r.status_code != 200:
                err = f"http {r.status_code}: {(await r.aread())[:300]!r}"
            else:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices", []):
                        if first is None and (ch.get("text") or ch.get("token_ids")):
                            first = time.time()
                        if ch.get("token_ids"):
                            out_ids.extend(ch["token_ids"])
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
    except (httpx.HTTPError, OSError) as e:
        err = repr(e)
    done = time.time()
    ptd = (usage.get("prompt_tokens_details") or {}) if usage else {}
    return {"submit": submit, "first": first, "done": done, "out_ids": out_ids, "usage": usage, "finish": finish,
            "error": err, "cached": ptd.get("cached_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens")}


async def replay(a) -> dict:
    trace = pathlib.Path(a.trace)
    rows = [r for r in read_rows(trace) if r.get("status") == "ok" and not r.get("warmup") and r.get("prompt_token_ids")]
    rows.sort(key=lambda r: r["submit_timestamp"])
    out = pathlib.Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    src_manifest = RunManifest.load(trace)
    m = RunManifest(run=out.name, engine=a.engine, model=a.model, kv_cache_memory_bytes=a.kv_cache_memory_bytes,
                    max_num_seqs=a.max_num_seqs, dataset=src_manifest.dataset,
                    campaign={**src_manifest.campaign, "replay_of": str(trace), "replay_scale": a.scale,
                              "replay_max_tokens": a.max_tokens_from, "open_loop": True})
    m.write(out)
    client = httpx.AsyncClient(timeout=httpx.Timeout(1800.0, connect=30.0))
    scraper = MetricsScraper(a.base_url, out, every_s=a.metrics_every_s)
    stop = asyncio.Event()
    mtask = asyncio.create_task(scraper.run(stop))
    f = (out / "requests.jsonl").open("w")
    last_ids: dict[str, list[int]] = {}
    t0_rec = rows[0]["submit_timestamp"]
    t0 = time.time() + 2.0
    sem = asyncio.Semaphore(a.max_inflight) if a.max_inflight else None
    n_done = 0
    errors = 0
    lock = asyncio.Lock()
    # Posting order must be the recorded order even when due times tie (scale 0, or arrivals
    # within the loop's timer resolution): asyncio wakes equal deadlines in no useful order and
    # the first version posted a session's round 5 before its round 0. Each request waits for
    # the previous one to have been posted; posting is non-blocking so concurrency is kept.
    posted = [asyncio.Event() for _ in rows]
    # per session: index of the next request (for TokenCake's stall estimate = its tool duration)
    nxt: dict[tuple[str, int], int] = {}
    seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        if r["session_id"] in seen:
            nxt[(r["session_id"], seen[r["session_id"]])] = i
        seen[r["session_id"]] = i
    k_eff = float(m.campaign.get("K", 1.0)) / a.scale if a.scale else 1.0
    lifecycle: dict[str, str] = {}        # session -> lifecycle id of its last completed request
    current_pass = 0
    events_posted = {"stall_started": 0, "stall_finished": 0, "errors": 0}

    async def tc_event(body: dict) -> None:
        try:
            resp = await client.post(f"{a.base_url}/v1/tokencake/events", json=body)
            if resp.status_code >= 300:
                events_posted["errors"] += 1
                if events_posted["errors"] <= 5:
                    print(f"tokencake event {body.get('event')} -> {resp.status_code} {resp.text[:160]}", flush=True)
            else:
                events_posted[body["event"]] += 1
        except httpx.HTTPError as e:
            events_posted["errors"] += 1
            if events_posted["errors"] <= 5:
                print(f"tokencake event error {e!r}", flush=True)

    async def one(i: int, r: dict) -> None:
        nonlocal n_done, errors
        due = t0 + a.scale * (r["submit_timestamp"] - t0_rec)
        await asyncio.sleep(max(0.0, due - time.time()))
        if i > 0:
            await posted[i - 1].wait()
        ids = list(r["prompt_token_ids"])
        mt = int(r.get("output_len_actual") or 1) if a.max_tokens_from == "recorded" else int(a.max_tokens_from.split(":")[1])
        extra = None
        rid = f"replay-{i}"
        if a.engine in ("continuum", "continuum_lru"):
            # the fork keys its per-job history and TTL on `job_id` (top-level request field) and on
            # the tool a response calls; its parser knows only ```bash blocks, so the recorded tool
            # name of the session's next request is passed as a hint (fork shim, continuum_shim.patch)
            j = nxt.get((r["session_id"], i))
            tcs = (rows[j].get("tool_calls") or []) if j is not None else []
            extra = {"job_id": r["session_id"], "vllm_xargs": {"job_id": r["session_id"],
                                                                 "func_call": (tcs[0].get("name") if tcs else "none")}}
        if a.engine == "tokencake":
            prev = lifecycle.get(r["session_id"])
            if prev:
                await tc_event({"event": "stall_finished", "lifecycle_id": prev})
            rid = "tc-" + uuid.uuid4().hex
            extra = {"request_id": rid, "vllm_xargs": {"tokencake": {"lifecycle_id": rid, "agent_type": str(r.get("role") or "agent"),
                                                                      "offload_eligible": True, "reusable_prefix": True}}}
        if sem:
            await sem.acquire()
        try:
            task = asyncio.ensure_future(_complete(client, a.base_url, a.model, ids, mt, rid, extra))
            await asyncio.sleep(0)          # let the request go out before releasing the next one
            posted[i].set()
            res = await task
            if a.engine == "tokencake" and not res["error"]:
                j = nxt.get((r["session_id"], i))
                if j is not None:
                    tcs = rows[j].get("tool_calls") or []
                    est = (tcs[0].get("phys_duration_s") / k_eff) if tcs and tcs[0].get("phys_duration_s") else None
                    body = {"event": "stall_started", "lifecycle_id": rid, "kind": (tcs[0].get("name") if tcs else "stall")}
                    if est and est > 0:
                        body["estimated_duration_s"] = float(est)
                    await tc_event(body)
                    lifecycle[r["session_id"]] = rid
        finally:
            if sem:
                sem.release()
        async with lock:
            prev = last_ids.get(r["session_id"], [])
            prefix = common_prefix_tokens(prev, ids, 16) if prev else 0
            row = {
                "session_id": r["session_id"], "round_idx": r["round_idx"], "request_id": f"replay-{i}", "role": r.get("role"),
                "submit_timestamp": res["submit"], "post_timestamp": res["submit"], "first_token_timestamp": res["first"],
                "complete_timestamp": res["done"],
                "first_token_ms": ((res["first"] - res["submit"]) * 1000.0) if res["first"] else None,
                "total_duration_ms": (res["done"] - res["submit"]) * 1000.0,
                "phys_arrival_s": r.get("phys_arrival_s"), "prompt_len": len(ids), "prefix_len": prefix, "input_len": len(ids) - prefix,
                "output_len_target": mt, "output_len_actual": len(res["out_ids"]) or res["completion_tokens"],
                "finish_reason": res["finish"], "status": "ok" if not res["error"] else "error", "error": res["error"],
                "server_prompt_tokens": res["prompt_tokens"] or len(ids), "server_completion_tokens": res["completion_tokens"],
                "server_cached_prompt_tokens": res["cached"],
                "server_uncached_prompt_tokens": (len(ids) - res["cached"]) if res["cached"] is not None else None,
                "prompt_sha": r.get("prompt_sha"), "prompt_token_ids": ids, "output_token_ids": res["out_ids"],
                "block_hashes_16": block_hashes(ids, 16), "tool_calls": r.get("tool_calls", []),
                "kv_cache_memory_bytes": a.kv_cache_memory_bytes, "max_num_seqs": a.max_num_seqs, "warmup": False,
                "parsed_ok": True, "channel": r.get("channel"), "cell": r.get("cell"), "cycle": r.get("cycle"),
                "recorded_submit_timestamp": r["submit_timestamp"], "recorded_first_token_ms": r.get("first_token_ms"),
                "recorded_output_len": r.get("output_len_actual"), "recorded_cached": r.get("server_cached_prompt_tokens"),
                "replay_due_timestamp": due, "replay_lag_s": res["submit"] - due, "pass": current_pass,
            }
            f.write(json.dumps(row) + "\n"); f.flush()
            if not res["error"]:
                last_ids[r["session_id"]] = ids + list(res["out_ids"])
            else:
                errors += 1
            n_done += 1
            if n_done % 50 == 0:
                print(f"{n_done}/{len(rows)} replayed, {errors} errors, lag {res['submit'] - due:+.2f} s", flush=True)

    budget_task = None
    tasks: list = []
    if a.wall_budget_s:
        async def _budget():
            await asyncio.sleep(a.wall_budget_s)
            print("wall budget reached; cancelling remaining requests", flush=True)
            for t in tasks:
                t.cancel()
        budget_task = asyncio.create_task(_budget())
    results: list = []
    pass_stats: list[dict] = []
    for pass_idx in range(max(1, a.passes)):
        pass_rows_before = n_done
        t_pass0 = time.time()
        if pass_idx > 0:
            t0 = time.time() + 2.0
            for e in posted:
                e.clear()
            last_ids.clear()
            lifecycle.clear()
        current_pass = pass_idx
        tasks = [asyncio.create_task(one(i, r)) for i, r in enumerate(rows)]
        res_pass = await asyncio.gather(*tasks, return_exceptions=True)
        results.extend(res_pass)
        pass_stats.append({"pass": pass_idx, "requests": n_done - pass_rows_before,
                           "wall_s": time.time() - t_pass0,
                           "cancelled": sum(1 for x in res_pass if isinstance(x, asyncio.CancelledError))})
        if pass_stats[-1]["cancelled"]:
            break
    if budget_task:
        budget_task.cancel()
    stop.set()
    await mtask
    f.close()
    with (out / "requests.jsonl").open("rb") as fi, gzip.open(out / "requests.jsonl.gz", "wb") as fo:
        fo.writelines(fi)
    (out / "requests.jsonl").unlink()
    cancelled = sum(1 for x in results if isinstance(x, asyncio.CancelledError))
    m.campaign.update({"requests_recorded": n_done, "errors": errors, "cancelled": cancelled, "k_eff": k_eff,
                       "tokencake_events": events_posted if a.engine == "tokencake" else None})
    m.finish(out, "completed" if not cancelled else "stopped_wall_budget")
    await client.aclose()
    # how far the replay's cached-token counts sit from the recording's: the regenerated outputs
    # can differ from the recorded ones, so the next prompt of a session may miss their blocks
    deltas = []
    for line in gzip.open(out / "requests.jsonl.gz", "rt"):
        x = json.loads(line)
        if x.get("server_cached_prompt_tokens") is not None and x.get("recorded_cached") is not None:
            deltas.append(x["server_cached_prompt_tokens"] - x["recorded_cached"])
    # per-pass throughput: requests over the pass's wall time, output tokens/s, TTFT, cached share
    per_pass: dict[int, list] = {}
    for line in gzip.open(out / "requests.jsonl.gz", "rt"):
        x = json.loads(line)
        per_pass.setdefault(int(x.get("pass", 0)), []).append(x)
    for ps in pass_stats:
        xs = [x for x in per_pass.get(ps["pass"], []) if x.get("status") == "ok"]
        if not xs:
            ps["throughput"] = None
            continue
        t_first = min(x["submit_timestamp"] for x in xs)
        t_last = max(x["complete_timestamp"] for x in xs)
        span = max(1e-9, t_last - t_first)
        ttfts = sorted(x["first_token_ms"] for x in xs if x.get("first_token_ms") is not None)
        pct = lambda q: ttfts[min(len(ttfts) - 1, int(q * len(ttfts)))] if ttfts else None
        cached = sum(x.get("server_cached_prompt_tokens") or 0 for x in xs)
        prompt = sum(x.get("server_prompt_tokens") or 0 for x in xs)
        ps["throughput"] = {"span_s": span, "req_per_s": len(xs) / span,
                            "out_tok_per_s": sum(x.get("output_len_actual") or 0 for x in xs) / span,
                            "prompt_tok_per_s": prompt / span,
                            "ttft_p50_ms": pct(0.50), "ttft_p95_ms": pct(0.95), "ttft_mean_ms": (sum(ttfts) / len(ttfts)) if ttfts else None,
                            "cached_frac": (cached / prompt) if prompt else None,
                            "offered_req_per_s": (len(xs) / (a.scale * (rows[-1]["submit_timestamp"] - t0_rec))) if a.scale and len(rows) > 1 else None}
    summary = {"replayed": n_done, "errors": errors, "cancelled": cancelled, "source_requests": len(rows), "scale": a.scale,
               "passes": pass_stats,
               "engine": a.engine, "k_eff": k_eff, "tokencake_events": events_posted if a.engine == "tokencake" else None,
               "cached_minus_recorded_tokens": {"n": len(deltas), "within_2_blocks_frac": (sum(1 for d in deltas if abs(d) <= 32) / len(deltas)) if deltas else None,
                                                "mean": (sum(deltas) / len(deltas)) if deltas else None}}
    (out / "replay_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="recorded run directory (closed-loop)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--engine", default="vllm",
                    help="vllm | tokencake | tokencake_lru | continuum | continuum_lru (only 'tokencake' sends the lifecycle/stall protocol; the _lru "
                         "variants are the forks with their mechanism off, and get plain requests)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the recorded inter-arrival times")
    ap.add_argument("--max-tokens-from", default="recorded", help="recorded | fixed:<n>")
    ap.add_argument("--max-inflight", type=int, default=None)
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--metrics-every-s", type=float, default=10.0)
    ap.add_argument("--wall-budget-s", type=float, default=None)
    ap.add_argument("--passes", type=int, default=1,
                    help="replay the trace this many times back to back (pass 2+ = all-hit ceiling)")
    a = ap.parse_args()
    asyncio.run(replay(a))


if __name__ == "__main__":
    main()
