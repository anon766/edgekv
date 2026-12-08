"""Drive a real vLLM (+ the EdgeKV plugin) with the simulator's workload, closed loop per session.

    python -m edgekv.runner.simdrive --workload agentx --pool similar --sessions 8 --regime lab_mid --seed 0 \
        --max-req 10 --schedule sim --K 1 --arm edgekv_lazy --run-dir results/raw/pace/runner/<name>_<job> \
        --base-url http://127.0.0.1:PORT --model qwen [--max-tokens fixed:1|recorded_capped:64] [--jit-warm-request]
    python -m edgekv.runner.simdrive --workload battery --sessions 8 --max-req 20 ...     (real Qwen token ids)

What it does, per session (one asyncio task each, docs/17 §8.2 time compression K):
  wait arrival/K  ->  for each request: POST /v1/completions (prompt = synthetic token ids built
  from the AgentX chain, or the recorded ids), wait for the answer, record the row, then sleep
  the tool gap / K and continue. Every request carries
      kv_transfer_params = {session_id, ordinal, declared_duration_s (= gap/K), final, launch_wave, n_tokens}
  which is the whole interface between the lab orchestrator and the KV manager: the duration the
  tool call is DECLARED to take. The plugin logs its decisions to <run-dir>/decisions.jsonl; this
  script joins them to requests.jsonl afterwards (simdrive_summary.json).

Arms are labels (the sbatch picks the server flags): lru | cpu_lru | tiering_lru | edgekv_lazy |
edgekv_proactive. The params are sent regardless, so the same workload hits every arm.

Prompts: AgentX has block hashes and token counts only. Each 64-token hash becomes the same 64
token ids every time (vllm_ext.prompts), so shared prefixes are shared token runs. Decoded
tokens are NOT part of the next prompt's chain, so decode blocks never hit: --max-tokens fixed:1
(default) keeps that distortion to one token per request; recorded_capped:N reproduces decode
load at the price of N re-prefilled tokens per return. The battery recording has real prompts
and real outputs, no mismatch.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import gzip
import json
import pathlib
import statistics
import time
from collections import Counter, defaultdict

import httpx

from edgekv.runner.clock import CampaignClock
from edgekv.runner.manifest import RunManifest
from edgekv.runner.recorder import MetricsScraper
from edgekv.runner.replay import _complete
from edgekv.traces.hashing import block_hashes, common_prefix_tokens
from edgekv.vllm_ext.prompts import TPB, chain_mismatch, synth_prompt

ARMS = ("lru", "cpu_lru", "tiering_lru", "edgekv_lazy", "edgekv_proactive",
        "edgekv_place_stock_fetch", "edgekv_stock_place_fetch")


# --- workloads --------------------------------------------------------------------------------
def agentx_sessions(pool: str, n: int, regime: str, seed: int, max_req: int | None, schedule: str, vocab: int):
    """-> sessions {sid: [dict(ordinal, ids, chain, in_tokens, out_tokens, api_s, gap_s)]}, arrivals, meta"""
    from edgekv.analysis.offload_timing import agentx_workload, apply_schedule
    source_regime = "lab_mid" if regime == "stress_1s" else regime
    sessions, arrivals, meta = agentx_workload(pool, n, source_regime, seed, max_req)
    arrivals = apply_schedule(arrivals, schedule)
    out = {}
    mismatch = []
    for sid, reqs in sessions.items():
        lst = []
        for r in reqs:
            ids = synth_prompt(r.chain, r.in_tokens, vocab)
            mismatch.append(chain_mismatch(r.chain, r.in_tokens))
            lst.append({"ordinal": r.k, "ids": ids, "chain": r.chain, "in_tokens": r.in_tokens,
                        "out_tokens": None, "api_s": r.api_s,
                        "gap_s": r.gap_s})
        out[f"s{sid}"] = lst
    meta = dict(meta)
    meta["chain_len_mismatch_tokens"] = {"mean": statistics.fmean(mismatch) if mismatch else 0.0,
                                         "max": max(mismatch) if mismatch else 0,
                                         "frac_ge_64": (sum(1 for m in mismatch if m >= TPB) / len(mismatch)) if mismatch else 0.0}
    return out, {f"s{sid}": t for sid, t in arrivals.items()}, meta


def battery_sessions(run_dir: pathlib.Path, n: int, max_req: int | None, schedule: str, min_req: int = 10):
    """The E4 recording's channels with their real prompt token ids; the gap after a request is
    the recorded physical time between its completion and the channel's next request."""
    from edgekv.analysis.offload_timing import apply_schedule
    from edgekv.runner.to_schema import read_rows
    rows = [r for r in read_rows(run_dir) if r.get("status") == "ok" and not r.get("warmup") and r.get("prompt_token_ids")]
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["session_id"]].append(r)
    chans = sorted(s for s, rs in by.items() if len(rs) >= min_req)
    if len(chans) < n:
        raise SystemExit(f"battery recording {run_dir} has {len(chans)} channels with >= {min_req} requests, {n} requested")
    out = {}
    for i, ch in enumerate(chans[:n]):
        rs = sorted(by[ch], key=lambda r: r["phys_arrival_s"])
        if max_req:
            rs = rs[-max_req:]
        lst = []
        for k, r in enumerate(rs):
            gap = None
            if k + 1 < len(rs):
                done = r["phys_arrival_s"] + (r["total_duration_ms"] or 0.0) / 1000.0 * 1.0
                gap = max(0.0, rs[k + 1]["phys_arrival_s"] - done)
            ids = list(r["prompt_token_ids"])
            lst.append({"ordinal": k, "ids": ids, "chain": tuple(block_hashes(ids, TPB)), "in_tokens": len(ids),
                        "out_tokens": int(r.get("output_len_actual") or 1), "api_s": (r["total_duration_ms"] or 0.0) / 1000.0,
                        "gap_s": gap})
        out[f"b{i}"] = lst
    arrivals = apply_schedule({sid: 0.0 for sid in out}, schedule)
    meta = {"run_dir": str(run_dir), "channels": chans[:n], "window": f"last {max_req}" if max_req else "all"}
    return out, arrivals, meta


def labgen_sessions(trace_path: pathlib.Path, n: int, max_req: int | None, schedule: str, seed: int, vocab: int):
    """Build replay sessions from LabGen's recorded prompt chains and tool gaps.

    A smaller source trace is tiled to the requested concurrency. Copies receive
    unique prompt block IDs so they contend for capacity without sharing cache keys.
    """
    from edgekv.analysis.offload_timing import apply_schedule

    doc = json.loads(trace_path.read_text())
    source = doc if isinstance(doc, list) else doc.get("sessions", [])
    if not source:
        raise SystemExit(f"LabGen trace contains no sessions: {trace_path}")

    sessions = {}
    arrivals = {}
    for sid_num in range(n):
        original = source[sid_num % len(source)]
        requests = sorted(original.get("requests", []), key=lambda r: float(r["arrival_time"]))
        if max_req is not None:
            requests = requests[-max_req:]
        instance = sid_num // len(source)
        sid = f"labgen-{sid_num}"
        arrivals[sid] = float(requests[0].get("arrival_time", 0.0)) if requests else 0.0
        replay = []
        for index, req in enumerate(requests):
            chain = tuple(int(x) for x in req.get("block_hashes", []))
            if instance:
                chain = tuple((instance << 32) | (block & 0xFFFFFFFF) for block in chain)
            next_arrival = (float(requests[index + 1]["arrival_time"])
                            if index + 1 < len(requests) else None)
            calls = req.get("tool_calls") or []
            starts = [float(call["start_time"]) for call in calls if call.get("start_time") is not None]
            api_s = max(0.0, min(starts) - float(req["arrival_time"])) if starts else 0.0
            gap_s = max(0.0, next_arrival - float(req["arrival_time"]) - api_s) if next_arrival is not None else None
            if len(calls) == 1:
                call = calls[0]
                gap_s = float(call.get("planned_duration_s", call.get("declared_duration_s",
                                 call.get("duration_s", gap_s or 0.0)))) if gap_s is not None else None
            ids = synth_prompt(chain, int(req.get("input_tokens", 0)), vocab)
            replay.append({"ordinal": int(req.get("round_idx", index)), "ids": ids, "chain": chain,
                           "in_tokens": int(req.get("input_tokens", len(ids))),
                           "out_tokens": int(req.get("output_tokens", 1)), "api_s": api_s, "gap_s": gap_s})
        sessions[sid] = replay

    arrivals = apply_schedule(arrivals, schedule)
    return sessions, arrivals, {"trace_path": str(trace_path), "source_sessions": len(source),
                                "tiled_sessions": n, "max_req": max_req, "seed": seed}


def _common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def launch_waves(arrivals: dict) -> dict:
    """Sessions whose arrival offsets are equal were launched together (the design's 'simultaneous launch')."""
    waves = {}
    by_t: dict[float, int] = {}
    for sid in sorted(arrivals, key=lambda s: (arrivals[s], s)):
        t = round(arrivals[sid], 3)
        if t not in by_t:
            by_t[t] = len(by_t)
        waves[sid] = by_t[t]
    sizes = Counter(waves.values())
    return {sid: (w if sizes[w] > 1 else None) for sid, w in waves.items()}


def max_tokens_for(spec: str, out_tokens: int | None) -> int:
    kind, _, val = spec.partition(":")
    if kind == "fixed":
        return max(1, int(val))
    if kind == "recorded_capped":
        return max(1, min(int(val), int(out_tokens or 1)))
    raise ValueError(f"--max-tokens {spec!r}: fixed:<n> | recorded_capped:<n>")


# --- the loop ---------------------------------------------------------------------------------
async def run(a) -> dict:
    out = pathlib.Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.workload == "agentx":
        if a.regime not in ("lab_fast", "lab_mid", "stress_1s"):
            raise SystemExit("--regime must be lab_fast, lab_mid, or stress_1s")
        sessions, arrivals, wmeta = agentx_sessions(a.pool, a.sessions, a.regime, a.seed, a.max_req, a.schedule, a.vocab)
    elif a.workload == "battery":
        sessions, arrivals, wmeta = battery_sessions(pathlib.Path(a.battery_run), a.sessions, a.max_req, a.schedule)
    elif a.workload == "labgen":
        sessions, arrivals, wmeta = labgen_sessions(pathlib.Path(a.labgen_trace), a.sessions,
                                                     a.max_req, a.schedule, a.seed, a.vocab)
    else:
        raise SystemExit(f"--workload {a.workload}")
    if a.regime == "stress_1s":
        for reqs in sessions.values():
            for req in reqs:
                if req["gap_s"] is not None:
                    req["gap_s"] = 1.0
    waves = launch_waves(arrivals)
    clock = CampaignClock(a.K)
    n_req = sum(len(v) for v in sessions.values())
    gaps = [r["gap_s"] for v in sessions.values() for r in v if r["gap_s"] is not None]
    m = RunManifest(run=out.name, engine=a.arm, model=a.model, kv_cache_memory_bytes=a.kv_cache_memory_bytes,
                    max_num_seqs=a.max_num_seqs,
                    dataset={"name": a.workload, "pool": a.pool, "regime": a.regime, "seed": a.seed, "max_req": a.max_req,
                             "battery_run": a.battery_run if a.workload == "battery" else None, **wmeta},
                    campaign={"arm": a.arm, "sessions": a.sessions, "schedule": a.schedule, "K": a.K, "link": a.link,
                              "mode": a.mode, "placement_profile": a.placement_profile, "fetch_profile": a.fetch_profile,
                              "timing_mode": "stress_1s" if a.regime == "stress_1s" else "trace",
                              "synthetic_gap_s": 1.0 if a.regime == "stress_1s" else None,
                              "max_tokens": a.max_tokens, "jit_warm_request": a.jit_warm_request,
                              "n_requests": n_req, "median_gap_phys_s": statistics.median(gaps) if gaps else None,
                              "closed_loop": True, "declared_durations": "true gap / K (error-free)"},
                    notes=["kv_transfer_params per request = declared tool duration; see src/edgekv/runner/simdrive.py"])
    m.write(out)
    client = httpx.AsyncClient(timeout=httpx.Timeout(1800.0, connect=30.0))
    scraper = MetricsScraper(a.base_url, out, every_s=a.metrics_every_s)
    stop = asyncio.Event()
    mtask = asyncio.create_task(scraper.run(stop))
    f = (out / "requests.jsonl").open("w")
    lock = asyncio.Lock()
    done_count = 0
    errors = 0
    t_run0 = time.time()
    warm_sent = Counter()
    per_session: dict[str, dict] = {}

    def fetch_estimate_s(n_tokens: int) -> float:
        # lead time for the optional client-side warm request: the unloaded fetch of the whole prompt
        if a.fetch_bps <= 0:
            return 0.0
        return n_tokens * a.kv_bytes_per_token * 8.0 / a.fetch_bps / a.K

    async def warm(sid: str, ids: list[int], due_wall: float, ordinal: int) -> None:
        await asyncio.sleep(max(0.0, due_wall - time.time()))
        rid = f"warm-{sid}-{ordinal}"
        res = await _complete(client, a.base_url, a.model, ids, 1, rid,
                              extra={"kv_transfer_params": {"session_id": sid, "jit": True}})
        warm_sent[sid] += 1
        async with lock:
            f.write(json.dumps({"session_id": sid, "round_idx": ordinal, "request_id": rid, "role": "warm",
                                "submit_timestamp": res["submit"], "first_token_timestamp": res["first"],
                                "complete_timestamp": res["done"], "status": "ok" if not res["error"] else "error",
                                "error": res["error"], "server_cached_prompt_tokens": res["cached"],
                                "prompt_len": len(ids), "warmup": True}) + "\n")

    async def one_session(sid: str, reqs: list[dict]) -> None:
        nonlocal done_count, errors
        await clock.sleep_physical(arrivals[sid])
        last_ids: list[int] = []
        ps = per_session.setdefault(sid, {"n": 0, "ttft_s": [], "cached": 0, "prompt": 0, "gap_s": 0.0, "errors": 0,
                                          "t_first": None, "t_last": None})
        for i, r in enumerate(reqs):
            ids = r["ids"]
            final = r["gap_s"] is None
            declared = (r["gap_s"] / a.K) if r["gap_s"] is not None else None
            params = {"session_id": sid, "ordinal": r["ordinal"], "declared_duration_s": declared, "final": final,
                      "launch_wave": waves.get(sid), "n_tokens": len(ids)}
            mt = max_tokens_for(a.max_tokens, r["out_tokens"])
            rid = f"{sid}-{r['ordinal']}"
            res = await _complete(client, a.base_url, a.model, ids, mt, rid, extra={"kv_transfer_params": params})
            prefix = common_prefix_tokens(last_ids, ids, 16) if last_ids else 0
            # what a prefix cache holding everything the session sent so far could serve: the longest
            # common prefix with ANY earlier request (AgentX interleaves a short orchestrator chain with
            # the main chain, so the previous request alone under-states it -- smoke 15408195)
            exp_prefix = max((_common_prefix(q["chain"], r["chain"]) for q in reqs[:i]), default=0)
            row = {"session_id": sid, "round_idx": r["ordinal"], "request_id": rid, "role": "agent", "arm": a.arm, "K": a.K,
                   "submit_timestamp": res["submit"], "post_timestamp": res["submit"], "first_token_timestamp": res["first"],
                   "complete_timestamp": res["done"],
                   "first_token_ms": ((res["first"] - res["submit"]) * 1000.0) if res["first"] else None,
                   "total_duration_ms": (res["done"] - res["submit"]) * 1000.0,
                   "phys_arrival_s": clock.phys_of(res["submit"]), "prompt_len": len(ids), "prefix_len": prefix,
                   "input_len": len(ids) - prefix, "expected_prefix_tokens": exp_prefix * TPB, "chain_len": len(r["chain"]),
                   "output_len_target": mt, "output_len_actual": len(res["out_ids"]) or res["completion_tokens"],
                   "finish_reason": res["finish"], "status": "ok" if not res["error"] else "error", "error": res["error"],
                   "server_prompt_tokens": res["prompt_tokens"] or len(ids), "server_completion_tokens": res["completion_tokens"],
                   "server_cached_prompt_tokens": res["cached"],
                   "server_uncached_prompt_tokens": (len(ids) - res["cached"]) if res["cached"] is not None else None,
                   "prompt_token_ids": ids if a.keep_ids else None, "block_hashes_16": block_hashes(ids, 16) if a.keep_ids else None,
                   "declared_duration_s": declared, "gap_phys_s": r["gap_s"],
                   "timing_mode": "stress_1s" if a.regime == "stress_1s" else "trace",
                   "synthetic_stress_gap": a.regime == "stress_1s", "final": final, "launch_wave": waves.get(sid),
                   "trace_api_s": r["api_s"], "kv_cache_memory_bytes": a.kv_cache_memory_bytes, "max_num_seqs": a.max_num_seqs,
                   "warmup": False}
            async with lock:
                f.write(json.dumps(row) + "\n"); f.flush()
                done_count += 1
                if res["error"]:
                    errors += 1
                    ps["errors"] += 1
                else:
                    ps["n"] += 1
                    if res["first"]:
                        ps["ttft_s"].append(res["first"] - res["submit"])
                    ps["cached"] += res["cached"] or 0
                    ps["prompt"] += res["prompt_tokens"] or len(ids)
                ps["t_first"] = ps["t_first"] or res["submit"]
                ps["t_last"] = res["done"]
                if done_count % 10 == 0 or done_count == n_req:
                    timestamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                    if final:
                        next_call = "next_call=final"
                    else:
                        next_ordinal = reqs[i + 1]["ordinal"]
                        next_call = (f"next_call={sid}-{next_ordinal} "
                                     f"tool_gap_phys_s={r['gap_s']:.3f} "
                                     f"declared_tool_gap_s={declared:.3f} K={a.K:g}")
                    print(f"{timestamp} {done_count}/{n_req} done, {errors} errors, "
                          f"{time.time() - t_run0:.0f} s wall, {next_call}", flush=True)
            if not res["error"]:
                last_ids = ids + list(res["out_ids"])
            if final:
                break
            ps["gap_s"] += r["gap_s"]
            if a.jit_warm_request and i + 1 < len(reqs):
                nxt = reqs[i + 1]["ids"]
                lead = fetch_estimate_s(len(nxt)) * a.jit_slack
                due = time.time() + r["gap_s"] / a.K - lead
                if lead > 0 and due > time.time():
                    asyncio.create_task(warm(sid, nxt, due, r["ordinal"] + 1))
            await clock.sleep_physical(r["gap_s"])

    tasks = [asyncio.create_task(one_session(sid, reqs)) for sid, reqs in sessions.items()]
    budget_task = None
    if a.wall_budget_s:
        async def _budget():
            await asyncio.sleep(a.wall_budget_s)
            print("wall budget reached; cancelling remaining sessions", flush=True)
            for t in tasks:
                t.cancel()
        budget_task = asyncio.create_task(_budget())
    results = await asyncio.gather(*tasks, return_exceptions=True)
    if budget_task:
        budget_task.cancel()
    stop.set()
    await mtask
    f.close()
    await client.aclose()
    with (out / "requests.jsonl").open("rb") as fi, gzip.open(out / "requests.jsonl.gz", "wb") as fo:
        fo.writelines(fi)
    (out / "requests.jsonl").unlink()
    cancelled = sum(1 for x in results if isinstance(x, asyncio.CancelledError))
    summary = summarise(out, per_session, sessions, a, done_count, errors, cancelled, time.time() - t_run0, warm_sent)
    m.campaign.update({"requests_done": done_count, "errors": errors, "cancelled_sessions": cancelled})
    m.finish(out, "completed" if not cancelled else "stopped_wall_budget")
    (out / "simdrive_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_session"}, indent=1))
    return summary


def read_decisions(out: pathlib.Path) -> list[dict]:
    p = out / "decisions.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.open():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def summarise(out, per_session, sessions, a, done_count, errors, cancelled, wall_s, warm_sent) -> dict:
    ps_out = {}
    all_ttft = []
    return_ttft = []
    for sid, ps in per_session.items():
        ttfts = ps["ttft_s"]
        all_ttft.extend(ttfts)
        return_ttft.extend(ttfts[1:])
        ps_out[sid] = {"requests": ps["n"], "errors": ps["errors"], "sum_ttft_s": sum(ttfts),
                       "ttft_p50_s": statistics.median(ttfts) if ttfts else None,
                       "cached_frac": (ps["cached"] / ps["prompt"]) if ps["prompt"] else None,
                       "sum_gap_phys_s": ps["gap_s"],
                       "completion_s": (ps["t_last"] - ps["t_first"]) if ps["t_first"] and ps["t_last"] else None,
                       "warm_requests": warm_sent.get(sid, 0)}
    dec = read_decisions(out)
    counts = Counter(d["event"] for d in dec)
    bytes_by = Counter()
    for d in dec:
        if d["event"] in ("writeback", "job_done", "jit_fired", "offload"):
            bytes_by[d["event"]] += d.get("bytes") or 0
    link = {}
    lp = out / "link_counters.json"
    if lp.exists():
        try:
            link = json.loads(lp.read_text())
        except json.JSONDecodeError:
            link = {}
    pct = lambda xs, q: sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else None
    return {"arm": a.arm, "workload": a.workload, "sessions": len(sessions), "requests": done_count, "errors": errors,
            "cancelled_sessions": cancelled, "wall_s": wall_s, "K": a.K, "link": a.link, "mode": a.mode,
            "placement_profile": a.placement_profile, "fetch_profile": a.fetch_profile,
            "timing_mode": "stress_1s" if a.regime == "stress_1s" else "trace",
            "ttft_p50_s": pct(all_ttft, 0.5), "ttft_p95_s": pct(all_ttft, 0.95),
            "return_ttft_p50_s": pct(return_ttft, 0.5), "return_ttft_p95_s": pct(return_ttft, 0.95),
            "return_ttft_mean_s": statistics.fmean(return_ttft) if return_ttft else None,
            "cached_frac": (sum(p["cached"] for p in per_session.values()) / sum(p["prompt"] for p in per_session.values()))
            if sum(p["prompt"] for p in per_session.values()) else None,
            "completion_mean_s": statistics.fmean([p["completion_s"] for p in ps_out.values() if p["completion_s"]])
            if any(p["completion_s"] for p in ps_out.values()) else None,
            "decisions": dict(counts), "decision_bytes": dict(bytes_by), "link_counters": link,
            "warm_requests": sum(warm_sent.values()), "per_session": ps_out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", default="agentx", choices=["agentx", "battery", "labgen"])
    ap.add_argument("--pool", default="similar")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--regime", default="lab_mid", choices=["lab_fast", "lab_mid", "stress_1s"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-req", type=int, default=None)
    ap.add_argument("--schedule", default="sim")
    ap.add_argument("--battery-run", default=None, help="recorded run dir for --workload battery (default: offload_timing.BATTERY_RUN)")
    ap.add_argument("--labgen-trace", default="results/e7/job_6425462_h100/trace.json",
                    help="recorded LabGen trace used by --workload labgen")
    ap.add_argument("--K", type=float, default=1.0, help="time compression: tool gaps sleep gap/K; declared durations are sent as gap/K")
    ap.add_argument("--arm", default="edgekv_lazy", choices=ARMS)
    ap.add_argument("--mode", default=None, help="edgekv mode the server was started with (manifest only)")
    ap.add_argument("--placement-profile", choices=["stock", "edgekv"], default="edgekv")
    ap.add_argument("--fetch-profile", choices=["stock", "edgekv"], default="edgekv")
    ap.add_argument("--link", default=None, help="link profile the server tier was started with (manifest only)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--vocab", type=int, default=151_936, help="tokenizer vocab size for synthetic ids (Qwen2.5)")
    ap.add_argument("--max-tokens", default="fixed:1", help="fixed:<n> | recorded_capped:<n>")
    ap.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--metrics-every-s", type=float, default=10.0)
    ap.add_argument("--wall-budget-s", type=float, default=None)
    ap.add_argument("--keep-ids", action="store_true", help="write prompt token ids and block hashes into requests.jsonl")
    ap.add_argument("--jit-warm-request", action="store_true",
                    help="client-side JIT: send a 1-token request on the next prompt at t_return - fetch estimate")
    ap.add_argument("--jit-slack", type=float, default=1.0)
    ap.add_argument("--fetch-bps", type=float, default=0.0, help="down-link bit rate for the warm-request lead (0 = none)")
    ap.add_argument("--kv-bytes-per-token", type=int, default=57344)
    a = ap.parse_args()
    if a.workload == "battery" and a.battery_run is None:
        from edgekv.analysis.offload_timing import BATTERY_RUN
        a.battery_run = str(BATTERY_RUN)
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
