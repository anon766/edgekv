"""M2 -- does the analytical model reproduce what the executed run measured? (E4, docs/17 §5)

    python -m edgekv.analysis.runner_compare --run results/raw/pace/runner/<name>_<job>

Reads a runner directory (requests.jsonl[.gz], manifest.json, metrics.jsonl, run.json) and
reports, against the thresholds pre-registered in experiments/E4-real-system/README.md:

  M0  recorder integrity: token ids / cached tokens / first-token time present on every row;
      structured outputs parsed; the per-session prefix property
      prefix_len(i+1) >= prompt_len(i) - block (context accumulates, template byte-stable)
  M1  counters: recorder sums of prompt and cached tokens vs the /metrics prefix-cache
      queries/hits deltas over the run
  M2a cache model: calib.apc_sim.replay_concurrent on the recorded rows vs the server's
      cached tokens, per round (E1's standard: within one block on >= 95 % of rounds)
  M2b engine: sim.engine.Engine in server_only with capacity = --kv-cache-memory-bytes,
      16-token blocks, global namespace, replaying the recorded (wall-clock) arrivals;
      hit rate and per-request hit blocks vs the server
  M2c TTFT: for rows with no other request in flight at submission, predicted TTFT
      (prefill fit for the GPU + measured floor) vs measured; contended rows reported as
      measured/predicted per concurrency level with no threshold (pre-registered gap)

Refuses to run (exit 2) if any calibration file changed since the run was recorded, unless
--allow-calibration-drift is given (and then says so in the output). Writes compare.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
from collections import defaultdict

from edgekv.calib.apc_sim import replay_concurrent
from edgekv.runner.convert import events_from_sessions
from edgekv.runner.manifest import RunManifest, calibration_shas
from edgekv.runner.to_schema import read_rows, sessions_from_rows
from edgekv.sim.cost import load_calibration, load_stack, recompute_time
from edgekv.sim.engine import Engine
from edgekv.sim.policies.lru_leaf import LRULeafDrop
from edgekv.traces.hashing import block_hashes

THRESH = {"m0_prefix_frac": 0.95, "m0_parse_frac": 0.99, "m1_counter_tol": 0.01,
          "m2a_within_block_frac": 0.95, "m2b_hit_rate_pts": 1.0, "m2b_within_block_frac": 0.95,
          "m2c_uncontended_tol": 0.10, "m2c_uncontended_frac": 0.80}


def _ok_rows(rows):
    return [r for r in rows if r.get("status") == "ok" and not r.get("warmup")]


def recorder_integrity(rows: list[dict], bs: int) -> dict:
    ok = _ok_rows(rows)
    n = len(ok)
    has_ids = sum(1 for r in ok if r.get("prompt_token_ids"))
    has_cached = sum(1 for r in ok if r.get("server_cached_prompt_tokens") is not None)
    has_ttft = sum(1 for r in ok if r.get("first_token_ms") is not None)
    parsed = sum(1 for r in ok if r.get("parsed_ok"))
    by = defaultdict(list)
    for r in ok:
        by[r["session_id"]].append(r)
    pairs = good = strict = 0
    for rs in by.values():
        rs.sort(key=lambda r: r["submit_timestamp"])
        for a, b in zip(rs, rs[1:]):
            pairs += 1
            if b["prefix_len"] >= a["prompt_len"] - bs:
                good += 1
            if b["prefix_len"] >= a["prompt_len"] + (a.get("output_len_actual") or 0) - bs:
                strict += 1
    return {"rows_ok": n, "rows_total": len(rows), "rows_error": sum(1 for r in rows if r.get("status") != "ok"),
            "has_prompt_token_ids": has_ids, "has_server_cached_tokens": has_cached, "has_first_token_ms": has_ttft,
            "parsed_ok_frac": parsed / n if n else None,
            "prefix_pairs": pairs, "prefix_property_frac": good / pairs if pairs else None,
            "prefix_property_strict_frac": strict / pairs if pairs else None,
            "pass": bool(n and has_ids == n and has_cached == n and has_ttft == n
                         and parsed / n >= THRESH["m0_parse_frac"]
                         and (pairs == 0 or good / pairs >= THRESH["m0_prefix_frac"]))}


def counters_vs_metrics(rows: list[dict], metrics: list[dict], bs: int) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]          # warmups count on the server too
    rec_prompt = sum(int(r.get("server_prompt_tokens") or 0) for r in ok)
    rec_cached = sum(int(r.get("server_cached_prompt_tokens") or 0) for r in ok)
    if len(metrics) < 2:
        return {"available": False, "recorder_prompt_tokens": rec_prompt, "recorder_cached_tokens": rec_cached}

    def pick(d, needle):
        for k, v in d.items():
            if needle in k:
                return float(v)
        return None
    first, last = metrics[0], metrics[-1]
    dq = (pick(last, "prefix_cache_queries") or 0) - (pick(first, "prefix_cache_queries") or 0)
    dh = (pick(last, "prefix_cache_hits") or 0) - (pick(first, "prefix_cache_hits") or 0)
    out = {"available": True, "recorder_prompt_tokens": rec_prompt, "recorder_cached_tokens": rec_cached,
           "metrics_queries_delta": dq, "metrics_hits_delta": dh,
           "preemptions_delta": (pick(last, "num_preemptions") or 0) - (pick(first, "num_preemptions") or 0)}
    # vLLM V1 reports these in tokens; the fake server in blocks. Accept whichever unit agrees.
    for unit, scale in (("tokens", 1), ("blocks", bs)):
        out[f"queries_rel_err_{unit}"] = abs(dq * scale - rec_prompt) / rec_prompt if rec_prompt else None
        out[f"hits_rel_err_{unit}"] = abs(dh * scale - rec_cached) / rec_cached if rec_cached else None
    def _nz(v):
        return 9.0 if v is None else v
    best = min(_nz(out["queries_rel_err_tokens"]), _nz(out["queries_rel_err_blocks"]))
    besth = min(_nz(out["hits_rel_err_tokens"]), _nz(out["hits_rel_err_blocks"]))
    out["note"] = ("the metrics deltas span the scrapes, not the recorder's rows exactly (requests before the first "
                   "scrape or after the last are missed); a small drift is scrape timing, not the recorder")
    out["pass"] = best <= THRESH["m1_counter_tol"] and besth <= THRESH["m1_counter_tol"]
    return out


def cache_model(rows: list[dict], num_blocks: int, bs: int, content_keys: bool = True) -> dict:
    """content_keys=True: block keys from the recorded token ids (sessions sharing a system
    prompt share blocks, as on the server). False: the session_runner / E2 convention of one
    private chain per session, reported for reference."""
    ok = sorted(_ok_rows(rows), key=lambda r: r["submit_timestamp"])
    ok = [r for r in ok if r.get("server_cached_prompt_tokens") is not None]
    if not ok or not num_blocks:
        return {"available": False}
    res = replay_concurrent(ok, num_blocks, bs, content_keys=content_keys)
    n = res["rounds_with_server_usage"]
    frac = res["rounds_within_one_block"] / n if n else None
    return {"available": True, "keys": res["keys"], "rounds": n, "server_prefix_hit_rate": res["server_prefix_hit_rate"],
            "sim_prefix_hit_rate": res["sim_prefix_hit_rate"], "delta_points": res["delta_points"],
            "rounds_within_one_block_frac": frac, "rounds_exact_match": res["rounds_exact_match"],
            "sim_preemptions": res["preemptions"],
            "pass": frac is not None and frac >= THRESH["m2a_within_block_frac"]}


def engine_server_only(rows: list[dict], kv_bytes: int, bs: int, calib: dict, kvb: int,
                       chain: str = "prompt_and_output") -> dict:
    """Replay the recorded arrivals through the Engine (server_only, LRU-leaf drop).

    chain="prompt_and_output": a request's chain is its prompt plus its own output, hashed in
    16-token blocks, so the output blocks vLLM keeps after decode are in the cache for the
    session's next request (what vLLM does). chain="prompt_only" is the E2 convention; it
    under-counts hits by the previous output's blocks and is reported for reference."""
    ok = sorted(_ok_rows(rows), key=lambda r: r["submit_timestamp"])
    if not ok:
        return {"available": False}
    sessions = sessions_from_rows(ok, bs, clock="wall")
    if chain == "prompt_and_output":
        by = {(r["session_id"], r.get("request_id")): r for r in ok}
        for s in sessions:
            for q in s.requests:
                r = by.get((s.session_id, q.request_id))
                if r is not None:
                    q.block_hashes = block_hashes(list(r.get("prompt_token_ids") or []) + list(r.get("output_token_ids") or []), bs)
    events = events_from_sessions(sessions, namespace="global", allow_missing_api=True)
    caps = {"server_hbm": float(kv_bytes), "server_dram": 512e9, "server_nvme": 4e12}
    stack = load_stack("server_only", ["thinkpad_cpu_edge", "pace_gpu"], link_profile=None,
                       capacity_overrides=caps, allow_uncalibrated=["server_hbm", "server_nvme", "edge_hbm"])
    r = Engine(events, stack, LRULeafDrop(), bs, kvb, calib, occupancy_every=0, record_requests=True).run()
    # The engine's session index is the rank of the session by start time; rows within a
    # session are in submit order on both sides, so (session index, k-th request) aligns.
    sidx = {s.session_id: k for k, s in enumerate(sessions)}
    seq_rows = defaultdict(list)
    for row in ok:
        seq_rows[sidx[row["session_id"]]].append(row)
    eng_by_session = defaultdict(list)
    for p in r.per_request:
        eng_by_session[p["session"]].append(p)
    within = n = 0
    pairs = []
    for si, plist in eng_by_session.items():
        for p, row in zip(plist, seq_rows[si]):
            sc = row.get("server_cached_prompt_tokens")
            if sc is None:
                continue
            n += 1
            pred = min(p["hit_blocks"] * bs, (int(row["prompt_len"]) // bs) * bs)   # output blocks are not prompt hits
            if abs(pred - sc) <= bs:
                within += 1
            pairs.append({"session": row["session_id"], "request_id": row.get("request_id"),
                          "server_cached": sc, "engine_cached": pred, "prompt_len": row["prompt_len"],
                          "engine_ttft_s": p["ttft_s"], "measured_ttft_s": (row.get("first_token_ms") or 0) / 1000.0})
    tot_prompt = sum(int(x["prompt_len"]) for x in pairs)
    srv_hit = sum(x["server_cached"] for x in pairs) / tot_prompt if tot_prompt else None
    eng_hit = sum(x["engine_cached"] for x in pairs) / tot_prompt if tot_prompt else None
    return {"available": True, "chain": chain, "requests": n, "server_hit_rate": srv_hit, "engine_hit_rate": eng_hit,
            "delta_points": (eng_hit - srv_hit) * 100 if srv_hit is not None else None,
            "within_one_block_frac": within / n if n else None,
            "engine_evictions": r.evictions, "engine_blocked": r.blocked,
            "pass": bool(srv_hit is not None and abs(eng_hit - srv_hit) * 100 <= THRESH["m2b_hit_rate_pts"]
                         and n and within / n >= THRESH["m2b_within_block_frac"]),
            "pairs": pairs}


def ttft_check(rows: list[dict], calib: dict, device: str = "server_gpu") -> dict:
    """Predicted TTFT = floor + prefill(uncached tokens) + ctx_per_token * prompt_len. The last term
    is the attention over the cached prefix in the first decode step, measured by
    calib.ttft_context_bench (M1b showed TTFT doubling with context at constant uncached tokens);
    it is 0 when the calibration file has no `ttft_context` section (then the gate is reported
    as 'uncalibrated')."""
    srv = ((calib.get("ttft_server") or {}).get(device) or {}).get("fit_linear", {})
    ctx = ((calib.get("ttft_context") or {}).get(device) or {}).get("fit_linear", {})
    # prefer the floor and slope measured through the serving path (ttft_floor_probe) over the in-process bench
    ctx_per_token = float((srv or ctx).get("b_per_token", 0.0) or 0.0)
    server_floor = float(srv["floor_s"]) if srv.get("floor_s") is not None else None
    ok = sorted(_ok_rows(rows), key=lambda r: r["submit_timestamp"])
    ok = [r for r in ok if r.get("first_token_ms") is not None and r.get("server_cached_prompt_tokens") is not None]
    if not ok:
        return {"available": False}
    iv = [(r["post_timestamp"], r["complete_timestamp"]) for r in ok]
    conc = []
    for i, r in enumerate(ok):
        t = r["post_timestamp"]
        conc.append(sum(1 for j, (a, b) in enumerate(iv) if j != i and a <= t < b))
    full = [r["first_token_ms"] / 1000 for r in ok if r["server_cached_prompt_tokens"] >= r["prompt_len"] - 16]
    # Floor = the fixed part of TTFT (HTTP, scheduling, one decode step). Preferred: measured
    # full-hit rows (the planned ttft_floor_bench). Otherwise the floor IMPLIED by the run:
    # min over rows of (measured - predicted prefill of that row's own uncached tokens). The
    # smoke's first version used the fastest row's whole TTFT, which already contained its
    # prefill and so double-counted it (median predicted/measured 1.2).
    implied = min(r["first_token_ms"] / 1000 - recompute_time(int(r["prompt_len"]) - int(r["server_cached_prompt_tokens"]), device, calib)
                  - ctx_per_token * int(r["prompt_len"]) for r in ok)
    # Calibrated floor (preferred): the bench's TTFT with NO cached context minus the prefill of its
    # own uncached tokens -- a microbench constant, not a quantity read off the validated run. The
    # run-implied minimum is the luckiest row and sat 8-16 ms under it on every M3 run.
    bench = ((calib.get("ttft_context") or {}).get(device) or {})
    pts = bench.get("raw_points") or []
    cal_floor = None
    if pts and bench.get("uncached_tokens"):
        nc = min(float(p_.get("no_context_median_s", 0) or 0) for p_ in pts if p_.get("no_context_median_s")) if any(p_.get("no_context_median_s") for p_ in pts) else None
        if nc:
            cal_floor = max(0.0, nc - recompute_time(int(bench["uncached_tokens"]), device, calib))
    if server_floor is not None:
        cal_floor = server_floor
    floor = min(full) if full else (cal_floor if cal_floor is not None else max(0.0, implied))
    unc, con = [], defaultdict(list)
    for r, c in zip(ok, conc):
        miss = int(r["prompt_len"]) - int(r["server_cached_prompt_tokens"])
        pred = floor + recompute_time(miss, device, calib) + ctx_per_token * int(r["prompt_len"])
        meas = r["first_token_ms"] / 1000
        rec = {"pred": pred, "meas": meas, "ratio": meas / pred if pred else None, "miss_tokens": miss}
        (unc if c == 0 else con[c]).append(rec)
    within = sum(1 for x in unc if x["pred"] and abs(x["meas"] - x["pred"]) / x["pred"] <= THRESH["m2c_uncontended_tol"])
    return {"available": True, "ttft_floor_s": floor,
            "floor_from": "full-hit rows" if full else ("server probe (ttft_floor_probe)" if server_floor is not None else ("calibrated (ttft_context_bench no-context TTFT - its prefill)" if cal_floor is not None else "implied (min of measured - predicted prefill)")),
            "floor_calibrated_s": cal_floor,
            "ctx_ms_per_1k_tokens": ctx_per_token * 1e6, "context_term_calibrated": bool(ctx_per_token),
            "floor_fastest_row_s": min(r["first_token_ms"] / 1000 for r in ok), "floor_implied_s": implied,
            "prefill_device": device,
            "uncontended_rows": len(unc), "uncontended_within_10pct_frac": within / len(unc) if unc else None,
            "uncontended_median_ratio": statistics.median(x["ratio"] for x in unc) if unc else None,
            "contended_rows": sum(len(v) for v in con.values()),
            "contended_median_ratio_by_concurrency": {str(k): statistics.median(x["ratio"] for x in v) for k, v in sorted(con.items())},
            "pass": (bool(unc) and within / len(unc) >= THRESH["m2c_uncontended_frac"]) if unc else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--allow-calibration-drift", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--calibration", default="pace_gpu",
                    help="calibration file (stem under calibration/) whose prefill fit matches the GPU of the run: "
                         "pace_gpu = L40S (E1), pace_gpu_a100 = A100 80GB PCIe (job 14035926)")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    m = RunManifest.load(run)
    rows = read_rows(run)
    bs = a.block_size
    metrics = [json.loads(l) for l in (run / "metrics.jsonl").open() if l.strip()] if (run / "metrics.jsonl").exists() else []
    runj = {}
    if (run / "run.json").exists() and (run / "run.json").stat().st_size > 2:
        runj = json.loads((run / "run.json").read_text())
    kv_bytes = runj.get("kv_cache_memory_bytes") or m.kv_cache_memory_bytes
    kv_tokens = runj.get("kv_cache_size_tokens") or m.kv_cache_size_tokens
    calib, _ = load_calibration(a.calibration)
    kvb = int(calib["models"]["qwen2.5-7b"]["kv_bytes_per_token"])
    if not kv_tokens and kv_bytes:
        kv_tokens = int(kv_bytes // kvb)
    now = calibration_shas()
    drift = {k: (m.calibration.get(k), v) for k, v in now.items() if m.calibration.get(k) not in (None, v)}
    if drift and not a.allow_calibration_drift:
        raise SystemExit(f"calibration changed since the run was recorded: {drift}\n"
                         f"(refusing: validation must not use constants fitted after the measurement; "
                         f"pass --allow-calibration-drift to report anyway)")
    out = {"run": str(run), "manifest_status": m.status, "git_sha": m.git_sha, "calibration_drift": drift,
           "prefill_calibration": a.calibration, "gpu": runj.get("gpu") or m.gpu,
           "kv_cache_memory_bytes": kv_bytes, "kv_cache_size_tokens": kv_tokens, "block_size": bs,
           "thresholds": THRESH}
    out["m0_recorder"] = recorder_integrity(rows, bs)
    out["m1_counters"] = counters_vs_metrics(rows, metrics, bs)
    out["m2a_cache_model"] = cache_model(rows, int(kv_tokens // bs) if kv_tokens else 0, bs, content_keys=True)
    out["m2a_cache_model_session_chain"] = cache_model(rows, int(kv_tokens // bs) if kv_tokens else 0, bs, content_keys=False)
    eng = engine_server_only(rows, kv_bytes or 0, bs, calib, kvb) if kv_bytes else {"available": False}
    pairs = eng.pop("pairs", None)
    out["m2b_engine"] = eng
    po = engine_server_only(rows, kv_bytes or 0, bs, calib, kvb, "prompt_only") if kv_bytes else {"available": False}
    po.pop("pairs", None)
    out["m2b_engine_prompt_only"] = po
    out["m2c_ttft"] = ttft_check(rows, calib)
    dest = pathlib.Path(a.out) if a.out else run / "compare.json"
    dest.write_text(json.dumps(out, indent=1, default=str) + "\n")
    if pairs:
        (run / "compare_pairs.json").write_text(json.dumps(pairs, default=str))
    for k in ("m0_recorder", "m1_counters", "m2a_cache_model", "m2b_engine", "m2c_ttft"):
        v = out[k]
        print(f"{k:<16} pass={v.get('pass')}  " + "  ".join(
            f"{kk}={vv:.4g}" if isinstance(vv, float) else f"{kk}={vv}"
            for kk, vv in v.items() if kk not in ("pass", "note") and not isinstance(vv, dict)))
    if out["m2c_ttft"].get("available"):
        print("contended measured/predicted TTFT by concurrency:", out["m2c_ttft"]["contended_median_ratio_by_concurrency"])
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
