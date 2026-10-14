"""M3: what the executed runs show as channels, budgets and cadence change (docs/17 F3, F6).

    python -m edgekv.analysis.contention_executed --runs results/raw/pace/runner/bat*_* results/raw/pace/runner/replay_* \
        --out experiments/E4-real-system/figures

Per run (closed-loop campaign or open-loop replay) it computes from requests.jsonl.gz + metrics.jsonl:
  - cached fraction and TTFT per request, by the cell's cycle number (so runs of different
    channel counts line up on the same x axis);
  - the first cycle at which any channel LOST cached context (its cached tokens fell below the
    previous prompt's full blocks): the executed "first eviction";
  - preemptions, peak KV usage, requests running/waiting from /metrics;
  - for replays: the arrival shift vs the recording (replay submit offset - recorded offset) and
    per-request TTFT vs the recorded TTFT (F6: open- vs closed-loop).
Writes executed_runs_<tag>.csv (one row per run), executed_curves_<tag>.csv (per run x cycle),
F3_executed_contention_<tag>.png, F6_open_vs_closed_<tag>.png.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .e2_report import C, _frame  # noqa: E402
from ..runner.manifest import RunManifest  # noqa: E402
from ..runner.to_schema import read_rows  # noqa: E402

KVB = 57_344
BS = 16


def analyse_run(run: pathlib.Path) -> tuple[dict, pd.DataFrame]:
    rows = [r for r in read_rows(run) if r.get("status") == "ok" and not r.get("warmup")]
    rows.sort(key=lambda r: r["submit_timestamp"])
    m = RunManifest.load(run)
    runj = {}
    if (run / "run.json").exists() and (run / "run.json").stat().st_size > 2:
        runj = json.loads((run / "run.json").read_text())
    met = [json.loads(l) for l in (run / "metrics.jsonl").open() if l.strip()] if (run / "metrics.jsonl").exists() else []
    ch = [r for r in rows if r.get("role") == "channel"]
    by = defaultdict(list)
    for r in ch:
        by[r["session_id"]].append(r)
    # executed first eviction: a session's cached tokens below its previous prompt's full blocks
    first_evict_cycle = None
    lost_tokens = 0
    for rs in by.values():
        rs.sort(key=lambda r: r["submit_timestamp"])
        for a, b in zip(rs, rs[1:]):
            floor = (a["prompt_len"] // BS) * BS - BS
            if b.get("server_cached_prompt_tokens") is not None and b["server_cached_prompt_tokens"] < floor:
                lost_tokens += floor - b["server_cached_prompt_tokens"]
                c = b.get("cycle") or 0
                first_evict_cycle = c if first_evict_cycle is None else min(first_evict_cycle, c)
    cyc = defaultdict(lambda: {"cached": [], "prompt": [], "ttft": [], "n": 0})
    for r in ch:
        c = int(r.get("cycle") or 0)
        d = cyc[c]
        d["cached"].append(r.get("server_cached_prompt_tokens") or 0)
        d["prompt"].append(r["prompt_len"])
        d["ttft"].append(r["first_token_ms"] or 0)
        d["n"] += 1
    curves = pd.DataFrame([{"run": run.name, "cycle": c, "n": d["n"], "hit_frac": sum(d["cached"]) / max(1, sum(d["prompt"])),
                            "ttft_ms_p50": float(np.median(d["ttft"])), "ttft_ms_p95": float(np.percentile(d["ttft"], 95)),
                            "prompt_len_p50": float(np.median(d["prompt"]))} for c, d in sorted(cyc.items())])
    tot_prompt = sum(r["prompt_len"] for r in rows)
    kv = runj.get("kv_cache_memory_bytes") or m.kv_cache_memory_bytes
    summ = {
        "run": run.name, "job": runj.get("slurm_job") or m.slurm_job, "open_loop": bool(m.campaign.get("open_loop")),
        "replay_of": m.campaign.get("replay_of"), "engine": runj.get("engine") or m.engine, "arm": runj.get("arm"),
        "gpu": runj.get("gpu") or m.gpu, "kv_gb": (kv or 0) / 1e9, "channels": len(by),
        "K": m.campaign.get("K"), "k_eff": m.campaign.get("k_eff"), "max_num_seqs": runj.get("max_num_seqs") or m.max_num_seqs,
        "observation_mode": m.campaign.get("observation_mode"), "cadence": m.campaign.get("cadence"),
        "requests": len(rows), "errors": sum(1 for r in read_rows(run) if r.get("status") != "ok"),
        "cycles_max": max((r.get("cycle") or 0) for r in ch) if ch else 0,
        "hit_rate": sum((r.get("server_cached_prompt_tokens") or 0) for r in rows) / max(1, tot_prompt),
        "ttft_ms_p50": float(np.median([r["first_token_ms"] for r in rows if r.get("first_token_ms") is not None] or [0])),
        "ttft_ms_p95": float(np.percentile([r["first_token_ms"] for r in rows if r.get("first_token_ms") is not None] or [0], 95)),
        "first_evict_cycle": first_evict_cycle, "lost_cached_tokens": lost_tokens,
        "preemptions": (met[-1].get("num_preemptions", 0) - met[0].get("num_preemptions", 0)) if len(met) > 1 else None,
        "kv_usage_peak": max((x.get("kv_cache_usage_perc", 0) for x in met), default=None),
        "running_max": max((x.get("num_requests_running", 0) for x in met), default=None),
        "waiting_max": max((x.get("num_requests_waiting", 0) for x in met), default=None),
        "final_prompt_p50": float(np.median([max(r["prompt_len"] for r in rs) for rs in by.values()])) if by else None,
        "wall_min": float(m.campaign.get("wall_elapsed_s", 0)) / 60 if m.campaign.get("wall_elapsed_s") else None,
        "status": m.status,
    }
    if summ["open_loop"]:
        lag = [r.get("replay_lag_s") for r in rows if r.get("replay_lag_s") is not None]
        rt = [(r["first_token_ms"], r.get("recorded_first_token_ms")) for r in rows if r.get("first_token_ms") and r.get("recorded_first_token_ms")]
        summ["replay_lag_s_p50"] = float(np.median(lag)) if lag else None
        summ["replay_lag_s_max"] = float(max(lag)) if lag else None
        summ["ttft_ratio_replay_over_recorded_p50"] = float(np.median([a / b for a, b in rt])) if rt else None
        summ["cached_minus_recorded_p50"] = float(np.median([(r.get("server_cached_prompt_tokens") or 0) - (r.get("recorded_cached") or 0) for r in rows if r.get("recorded_cached") is not None] or [0]))
    return summ, curves


def fig_f3(summ: pd.DataFrame, curves: pd.DataFrame, out: pathlib.Path, tag: str) -> None:
    closed = summ[~summ.open_loop]
    if closed.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    cols = [C["blue"], C["orange"], C["aqua"], C["violet"], C["magenta"], C["yellow"], C["green"], C["red"], C["ink2"]]
    for i, (_, r) in enumerate(closed.sort_values(["channels", "kv_gb"]).iterrows()):
        cv = curves[curves.run == r.run]
        lab = f"{r.run.split('_1')[0]}: {int(r.channels)} ch, {r.kv_gb:.0f} GB" + (f", seqs {int(r.max_num_seqs)}" if r.max_num_seqs and r.max_num_seqs != 8 else "") + (f", {r.observation_mode}" if r.observation_mode == "rich" else "") + (", 2 obs/cycle" if r.cadence == "step" else "")
        axes[0].plot(cv.cycle, 100 * cv.hit_frac, "-", lw=1.6, color=cols[i % len(cols)], label=lab)
        axes[1].plot(cv.cycle, cv.ttft_ms_p50, "-", lw=1.6, color=cols[i % len(cols)])
        if pd.notna(r.first_evict_cycle) and r.first_evict_cycle:
            axes[0].axvline(r.first_evict_cycle, color=cols[i % len(cols)], lw=0.8, ls=":")
    axes[0].set_ylabel("cached fraction of prompt tokens (%), per cycle over channels")
    axes[0].set_xlabel("cycle number of the cell on the channel")
    axes[0].set_title("Hit rate vs cycle (dotted: first observed eviction)", loc="left")
    axes[0].legend(fontsize=6.5, loc="lower left")
    axes[1].set_ylabel("median TTFT (ms) per cycle")
    axes[1].set_xlabel("cycle number")
    axes[1].set_yscale("log")
    axes[1].set_title("TTFT vs cycle", loc="left")
    ax = axes[2]
    xs = np.arange(len(closed))
    fe = closed.first_evict_cycle.astype(float)
    ax.bar(xs, fe.fillna(0), color=[cols[i % len(cols)] for i in range(len(closed))])
    for i, v in enumerate(fe):
        ax.text(i, (0 if pd.isna(v) else v) + 1, "none" if pd.isna(v) else f"{int(v)}", ha="center", fontsize=7)
    ax.set_xticks(xs, [f"{int(r.channels)}ch\n{r.kv_gb:.0f}GB" for _, r in closed.iterrows()], fontsize=7)
    ax.set_ylabel("first cycle with a lost prefix (executed first eviction)")
    ax.set_title("Where contention started", loc="left")
    fig.tight_layout()
    _frame(fig, "Executed contention: hit rate and TTFT as channels and KV budgets change (M3)",
           "Closed-loop battery campaigns on real vLLM (Qwen2.5-7B, K = 48 unless stated), one line per run. A prefix is 'lost' when a channel's "
           "next prompt finds fewer cached tokens than its previous prompt had full blocks. Budgets are the bytes given to vLLM; 'auto' = profiled.",
           top=1.0)
    fig.savefig(out / f"F3_executed_contention_{tag}.png")
    plt.close(fig)


def fig_f6(summ: pd.DataFrame, out: pathlib.Path, tag: str, runs: dict[str, pathlib.Path]) -> None:
    rep = summ[summ.open_loop]
    if rep.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    cols = [C["blue"], C["orange"], C["aqua"], C["violet"], C["magenta"]]
    for i, (_, r) in enumerate(rep.iterrows()):
        rows = [x for x in read_rows(runs[r.run]) if x.get("status") == "ok" and x.get("recorded_first_token_ms")]
        rows.sort(key=lambda x: x["recorded_submit_timestamp"])
        t0 = rows[0]["recorded_submit_timestamp"]
        off = [(x["recorded_submit_timestamp"] - t0) / 60 for x in rows]
        lag = [x.get("replay_lag_s") or 0 for x in rows]
        axes[0].plot(off, lag, ".", ms=3, color=cols[i % len(cols)], label=f"{r.run}: {r.kv_gb:.0f} GB" + (f", {r.engine}" if r.engine and r.engine != 'vllm' else ""))
        ratio = [x["first_token_ms"] / x["recorded_first_token_ms"] for x in rows]
        axes[1].plot(off, ratio, ".", ms=3, color=cols[i % len(cols)])
    axes[0].set_xlabel("recorded wall time of the request (minutes from the first)")
    axes[0].set_ylabel("replay lag: posted − due (s)")
    axes[0].set_title("Does the open-loop replay keep the recorded schedule?", loc="left")
    axes[0].legend(fontsize=7)
    axes[1].axhline(1, color=C["ink2"], ls=":", lw=1)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("recorded wall time (minutes)")
    axes[1].set_ylabel("TTFT ratio: replay ÷ recorded (log)")
    axes[1].set_title("Same prompts, same arrivals: TTFT under the replay's budget", loc="left")
    fig.tight_layout()
    _frame(fig, "Open-loop replay vs the closed-loop recording (F6)",
           "The replay re-posts the recorded token-id prompts at the recorded arrival times regardless of what the server answers; the campaign "
           "waited for each answer. Left: scheduling fidelity of the replay. Right: per-request TTFT relative to the recording (a different KV "
           "budget or engine shows up here).", top=1.0)
    fig.savefig(out / f"F6_open_vs_closed_{tag}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="experiments/E4-real-system/figures")
    ap.add_argument("--tag", default="m3")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summs, curves, runs = [], [], {}
    for p in a.runs:
        p = pathlib.Path(p)
        if not (p / "manifest.json").exists() or not ((p / "requests.jsonl.gz").exists() or (p / "requests.jsonl").exists()):
            print(f"skip {p} (incomplete)")
            continue
        s, c = analyse_run(p)
        summs.append(s); curves.append(c); runs[p.name] = p
    summ = pd.DataFrame(summs)
    cv = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    summ.to_csv(out / f"executed_runs_{a.tag}.csv", index=False)
    cv.to_csv(out / f"executed_curves_{a.tag}.csv", index=False)
    fig_f3(summ, cv, out, a.tag)
    fig_f6(summ, out, a.tag, runs)
    cols = ["run", "channels", "kv_gb", "requests", "hit_rate", "ttft_ms_p50", "first_evict_cycle", "preemptions", "kv_usage_peak", "running_max", "waiting_max", "status"]
    print(summ[cols].to_string(index=False))
    print(f"wrote {out}/executed_runs_{a.tag}.csv, executed_curves_{a.tag}.csv, F3/F6")


if __name__ == "__main__":
    main()
