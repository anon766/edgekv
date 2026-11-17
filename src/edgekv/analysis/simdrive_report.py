"""Tables over edgekv_vllm.sbatch runs, and the gate-agreement check.

    python -B -m edgekv.analysis.simdrive_report table results/raw/pace/runner/ekv_*  [--md out.md]
    python -B -m edgekv.analysis.simdrive_report gates <run dir>      # replay logged inputs through vllm_ext.gates

`table`: one row per run (arm x link x schedule x K): requests, errors, return-TTFT p50/p95 (the
TTFT of every request after a session's first = what a tool return waits for), cached fraction,
decision counts, bytes written back / fetched, link queue wait, wall time.
`gates`: every logged stall decision carries the inputs the manager saw (R, U, F, declared,
demand, free); re-evaluating the same rule on those inputs must give the same action. A
disagreement means the plugin and the simulator rule have drifted apart.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import statistics


def _load(run_dir: pathlib.Path) -> dict:
    d = {"dir": str(run_dir), "name": run_dir.name}
    for name in ("run.json", "simdrive_summary.json", "manifest.json", "edgekv_counters.json", "link_counters.json"):
        p = run_dir / name
        if p.exists():
            try:
                d[name.split(".")[0]] = json.loads(p.read_text())
            except json.JSONDecodeError:
                d[name.split(".")[0]] = None
    return d


def _rows(run_dir: pathlib.Path) -> list[dict]:
    p = run_dir / "requests.jsonl.gz"
    if not p.exists():
        p = run_dir / "requests.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.open() if l.strip()]
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def expected_prefix_map(run: dict) -> dict[tuple[str, int], int] | None:
    """(session_id, ordinal) -> tokens a prefix cache holding everything the session sent so far
    could serve, rebuilt from the run's recorded workload parameters (deterministic). Needed for
    runs before 2026-11-10, whose logged `expected_prefix_tokens` compared with the previous request
    only (wrong for AgentX, whose sessions interleave two chains)."""
    if run.get("workload") != "agentx":
        return None
    try:
        from edgekv.runner.simdrive import _common_prefix, agentx_sessions
        sessions, _arr, _meta = agentx_sessions(run["pool"], int(run["sessions"]), run["regime"], int(run["seed"]),
                                                int(run["max_req"]), run.get("schedule", "sim"), int(run.get("vocab", 151_936)))
    except (KeyError, ValueError, SystemExit, ImportError):   # incomplete run.json or no AgentX data here
        return None
    out = {}
    for sid, reqs in sessions.items():
        for i, r in enumerate(reqs):
            out[(sid, r["ordinal"])] = 64 * max((_common_prefix(q["chain"], r["chain"]) for q in reqs[:i]), default=0)
    return out


def table(run_dirs: list[pathlib.Path]) -> list[dict]:
    out = []
    for rd in run_dirs:
        d = _load(rd)
        run, summ = d.get("run") or {}, d.get("simdrive_summary") or {}
        rows = [r for r in _rows(rd) if not r.get("warmup") and r.get("status") == "ok"]
        first = {}
        for r in sorted(rows, key=lambda r: r["submit_timestamp"]):
            first.setdefault(r["session_id"], r["request_id"])
        returns = [r for r in rows if first.get(r["session_id"]) != r["request_id"] and r.get("first_token_ms") is not None]
        ttft = [r["first_token_ms"] / 1000.0 for r in returns]
        cached = sum(r.get("server_cached_prompt_tokens") or 0 for r in returns)
        prompt = sum(r.get("server_prompt_tokens") or 0 for r in returns)
        exp_map = expected_prefix_map(run)
        if exp_map is not None:
            expected = sum(exp_map.get((r["session_id"], r["round_idx"]), 0) for r in returns)
        else:
            expected = sum(r.get("expected_prefix_tokens") or 0 for r in returns)
        reusable = [r for r in returns if (exp_map.get((r["session_id"], r["round_idx"]), 0) if exp_map is not None
                                           else r.get("expected_prefix_tokens") or 0) > 0]
        rttft = [r["first_token_ms"] / 1000.0 for r in reusable]
        dec = summ.get("decisions") or {}
        link = d.get("link_counters") or summ.get("link_counters") or {}
        out.append({"run": rd.name, "arm": run.get("arm"), "link": run.get("link_profile"), "schedule": run.get("schedule"),
                    "K": run.get("K"), "sessions": run.get("sessions"), "kv_gib": (run.get("kv_cache_memory_bytes") or 0) / 2**30,
                    "requests": len(rows), "errors": summ.get("errors"), "returns": len(returns),
                    "return_ttft_p50_s": _pct(ttft, 0.5), "return_ttft_p95_s": _pct(ttft, 0.95),
                    "return_ttft_mean_s": statistics.fmean(ttft) if ttft else None,
                    "reusable_returns": len(reusable), "reusable_ttft_p50_s": _pct(rttft, 0.5),
                    "reusable_ttft_mean_s": statistics.fmean(rttft) if rttft else None,
                    "cached_frac_returns": (cached / prompt) if prompt else None,
                    "cached_of_expected": (cached / expected) if expected else None,
                    "writebacks": dec.get("writeback", 0), "drops": dec.get("drop", 0) + dec.get("drop_mark", 0),
                    "jit_fired": dec.get("jit_fired", 0), "jit_skipped": dec.get("jit_skipped", 0),
                    "recompute_on_return": dec.get("recompute_on_return", 0),
                    # completed_bytes (tier >= 2026-11-15) counts transfers that landed; the shaper's
                    # "bytes" are reservations and include failed jobs (grid 15446671-77 reported TiB of those)
                    "gib_up": ((link.get("completed_bytes") or link.get("bytes") or {}).get("up", 0) / 2**30) if link else None,
                    "gib_down": ((link.get("completed_bytes") or link.get("bytes") or {}).get("down", 0) / 2**30) if link else None,
                    "failed_jobs": (sum((link.get("failed_jobs") or {}).values()) if link.get("failed_jobs") else None) if link else None,
                    "link_queue_wait_s": sum((link.get("queue_wait_s") or {}).values()) if link else None,
                    "wall_s": summ.get("wall_s"), "status": (d.get("manifest") or {}).get("status")})
    return out


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def markdown(rows: list[dict]) -> str:
    if not rows:
        return "(no runs)"
    cols = [c for c in rows[0] if c != "run"]
    head = "| run | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    body = "".join("| " + r["run"] + " | " + " | ".join(_fmt(r[c]) for c in cols) + " |\n" for r in rows)
    return head + body


def gates_check(run_dir: pathlib.Path) -> dict:
    """Re-run the stall gate on each logged decision's inputs; count agreements."""
    from edgekv.vllm_ext.costs import CostTables
    d = _load(run_dir)
    run = d.get("run") or {}
    p = run_dir / "decisions.jsonl"
    if not p.exists():
        return {"error": "no decisions.jsonl"}
    costs = CostTables(calibration=run.get("calibration", "pace_gpu"), link_profile=run.get("link_profile", "campus_wan_phoenix"),
                       K=float(run.get("K", 1.0)), recompute_scale=float(run.get("recompute_scale", 1.0)))
    agree = disagree = 0
    examples = []
    stall_events = {"retain", "retain_no_pressure", "offload", "drop_mark"}
    for line in p.open():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") not in stall_events or "R_s" not in e:
            continue
        n = e.get("chunks") or 0
        R, U, F = costs.recompute_s(n), e.get("U_s"), e.get("F_s")
        decl = e.get("declared_s")
        if run.get("mode") == "lazy" and e["event"] in ("retain",):
            agree += 1
            continue
        if "demand_chunks" in e:
            if e["demand_chunks"] <= e["free_chunks"]:
                want = "retain_no_pressure"
            else:
                amort = decl is not None and decl >= costs.amortisation_k * (U + F)
                want = "drop_mark" if (R <= F or not amort) else "offload"
        else:   # first stall after launch
            amort = decl is not None and decl >= costs.amortisation_k * (U + F)
            want = "offload" if (U + F < R and amort) else "drop_mark"
        if want == e["event"]:
            agree += 1
        else:
            disagree += 1
            if len(examples) < 5:
                examples.append({"logged": e["event"], "expected": want, "sid": e.get("sid"), "ordinal": e.get("ordinal"),
                                 "R": R, "U": U, "F": F, "declared": decl})
    return {"run": run_dir.name, "stall_decisions": agree + disagree, "agree": agree, "disagree": disagree, "examples": examples}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("runs", nargs="+")
    t.add_argument("--md", default=None)
    t.add_argument("--json", default=None)
    g = sub.add_parser("gates")
    g.add_argument("run")
    a = ap.parse_args()
    if a.cmd == "table":
        rows = table([pathlib.Path(r) for r in a.runs])
        rows.sort(key=lambda r: (str(r["link"]), str(r["schedule"]), str(r["arm"])))
        md = markdown(rows)
        print(md)
        if a.md:
            pathlib.Path(a.md).write_text(md)
        if a.json:
            pathlib.Path(a.json).write_text(json.dumps(rows, indent=1))
    else:
        print(json.dumps(gates_check(pathlib.Path(a.run)), indent=1))


if __name__ == "__main__":
    main()
