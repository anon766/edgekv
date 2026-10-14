"""E4 figures from a recorded runner directory (docs/17 §9: F1 workload portrait, F2 tool-duration CDF).

    python -m edgekv.analysis.runner_report --run results/raw/pace/runner/<name>_<job> --out experiments/E4-real-system/figures

F1  per-channel timeline (instrument waits vs model calls, physical clock), request arrivals per
    physical hour, context growth per channel (prompt tokens and KV bytes vs cycle), and the
    byte chain raw stream -> processed observation -> prompt tokens added -> KV bytes per cycle.
F2  the tool-duration distribution a TTL / EWMA learner sees (physical, and wall under K), against
    the ranges the datacenter baselines were evaluated on.
Also writes workload_<tag>.json with the numbers quoted in the write-up.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .e2_report import C, _frame  # noqa: E402
from ..runner.manifest import RunManifest  # noqa: E402
from ..runner.to_schema import read_rows  # noqa: E402

KVB = 57_344   # bytes per token, Qwen2.5-7B fp16 (calibration/pace_gpu.yaml)
# Tool-call durations the datacenter systems were evaluated on (their papers; docs/16 §1.1)
BASELINE_RANGES = [("TokenCake eval tools 0.1–30 s", 0.1, 30.0, C["orange"]),
                   ("Continuum means 0.9–1.9 s (SWE-Bench, BFCL)", 0.9, 1.9, C["violet"]),
                   ("CacheScout AutoGen inter-turn 0.3 s", 0.25, 0.35, C["magenta"])]


def load(run: pathlib.Path):
    rows = [r for r in read_rows(run) if r.get("status") == "ok" and not r.get("warmup")]
    rows.sort(key=lambda r: r["submit_timestamp"])
    m = RunManifest.load(run)
    runj = {}
    if (run / "run.json").exists() and (run / "run.json").stat().st_size > 2:
        runj = json.loads((run / "run.json").read_text())
    return rows, m, runj


def summarise(rows, m, runj) -> dict:
    ch = [r for r in rows if r.get("role") == "channel"]
    by = defaultdict(list)
    for r in ch:
        by[r["session_id"]].append(r)
    growth = []
    for rs in by.values():
        rs.sort(key=lambda r: r["round_idx"])
        if len(rs) > 2:
            growth.append((rs[-1]["prompt_len"] - rs[0]["prompt_len"]) / (len(rs) - 1))
    tools = [t for r in ch for t in r.get("tool_calls", [])]
    phys = [t["phys_duration_s"] for t in tools if t.get("phys_duration_s")]
    wall = [t["wall_duration_s"] for t in tools if t.get("wall_duration_s")]
    K = float(m.campaign.get("K", 1.0))
    t0 = rows[0]["submit_timestamp"]
    ttft = [r["first_token_ms"] for r in rows if r.get("first_token_ms") is not None]
    q = lambda a, p: float(np.percentile(a, p)) if a else float("nan")  # noqa: E731
    return {
        "run": m.run, "gpu": runj.get("gpu") or m.gpu, "K": K, "channels": len(by), "requests": len(rows),
        "channel_requests": len(ch), "campaign_requests": len(rows) - len(ch),
        "cycles_per_channel": {sid: len(rs) for sid, rs in by.items()},
        "phys_elapsed_h": float(m.campaign.get("phys_elapsed_s", 0)) / 3600, "wall_elapsed_min": float(m.campaign.get("wall_elapsed_s", 0)) / 60,
        "prompt_tokens_first_median": st.median(rs[0]["prompt_len"] for rs in by.values()) if by else None,
        "prompt_tokens_last_median": st.median(rs[-1]["prompt_len"] for rs in by.values()) if by else None,
        "prompt_tokens_max": max(r["prompt_len"] for r in rows),
        "growth_tokens_per_cycle": {"median": st.median(growth) if growth else None, "min": min(growth) if growth else None, "max": max(growth) if growth else None},
        "kv_bytes_per_channel_at_last_cycle_median": (st.median(rs[-1]["prompt_len"] for rs in by.values()) * KVB) if by else None,
        "output_tokens_median": st.median(r["output_len_actual"] for r in ch) if ch else None,
        "bytes_raw_per_cycle_median": st.median(r["bytes_raw"] for r in ch if r.get("bytes_raw")) if ch else None,
        "bytes_processed_per_cycle_median": st.median(r["bytes_processed"] for r in ch if r.get("bytes_processed")) if ch else None,
        "tokens_added_per_cycle_median": st.median(growth) if growth else None,
        "tool_phys_s": {"p10": q(phys, 10), "p50": q(phys, 50), "p90": q(phys, 90), "max": max(phys) if phys else None},
        "tool_wall_s": {"p50": q(wall, 50), "p90": q(wall, 90)},
        "llm_latency_ms": {"p50": q([r["total_duration_ms"] for r in rows], 50), "p95": q([r["total_duration_ms"] for r in rows], 95)},
        "ttft_ms": {"p50": q(ttft, 50), "p95": q(ttft, 95), "max": max(ttft) if ttft else None},
        "server_hit_rate": sum(r["server_cached_prompt_tokens"] or 0 for r in rows) / max(1, sum(r["prompt_len"] for r in rows)),
        "compression_guard": {"K_x_ttft_p95_s": K * q(ttft, 95) / 1000, "median_tool_phys_s": q(phys, 50),
                              "ratio": (K * q(ttft, 95) / 1000) / q(phys, 50) if phys else None},
        "wall_start": t0,
    }


def fig_f1(rows, m, runj, out: pathlib.Path, tag: str, summ: dict) -> None:
    ch = [r for r in rows if r.get("role") == "channel"]
    by = defaultdict(list)
    for r in ch:
        by[r["channel"]].append(r)
    chans = sorted(by)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    # (a) timeline
    ax = axes[0][0]
    for i, c in enumerate(chans):
        rs = sorted(by[c], key=lambda r: r["phys_arrival_s"])
        for r in rs:
            for t in r.get("tool_calls", []):
                ax.barh(i, t["phys_duration_s"] / 3600, left=t["phys_start_s"] / 3600, height=0.6, color=C["aqua"], alpha=0.55, lw=0)
        ax.plot([r["phys_arrival_s"] / 3600 for r in rs], [i] * len(rs), "|", color=C["ink"], ms=9, mew=1.2)
    camp = [r for r in rows if r.get("role") == "campaign"]
    for r in camp:
        ax.axvline(r["phys_arrival_s"] / 3600, color=C["red"], lw=1, ls="--")
    ax.set_yticks(range(len(chans)), [f"channel {c}" for c in chans], fontsize=8)
    ax.set_xlabel("physical campaign time (hours)")
    ax.set_title("What each channel is doing: cycling (bars) vs model calls (ticks)", loc="left")
    ax.plot([], [], color=C["aqua"], lw=6, alpha=0.55, label="instrument busy: one charge–discharge cycle (recorded duration)")
    ax.plot([], [], "|", color=C["ink"], ms=9, label="channel agent request to the model")
    if camp:
        ax.plot([], [], color=C["red"], ls="--", label="campaign agent checkpoint")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    # (b) arrivals per physical hour
    ax = axes[0][1]
    hrs = [r["phys_arrival_s"] / 3600 for r in rows]
    ax.hist(hrs, bins=max(10, int(max(hrs)) + 1), color=C["blue"], alpha=0.8)
    ax.set_xlabel("physical campaign time (hours)")
    ax.set_ylabel("model requests per hour")
    ax.set_title(f"Request arrivals: {len(rows)} requests over {max(hrs):.1f} physical hours", loc="left")
    # (c) context growth
    ax = axes[1][0]
    for i, c in enumerate(chans):
        rs = sorted(by[c], key=lambda r: r["cycle"])
        ax.plot([r["cycle"] for r in rs], [r["prompt_len"] for r in rs], "-", lw=1.5, alpha=0.9, label=f"channel {c}")
    ax.set_xlabel("cycle number of the cell on that channel")
    ax.set_ylabel("prompt tokens sent to the model")
    sec = ax.secondary_yaxis("right", functions=(lambda t: t * KVB / 1e9, lambda b: b * 1e9 / KVB))
    sec.set_ylabel("KV cache bytes of that prompt (GB at 57,344 B/token)")
    g = summ["growth_tokens_per_cycle"]
    ax.set_title(f"Context accumulates: +{g['median']:.0f} tokens per cycle (median; {g['min']:.0f}–{g['max']:.0f})", loc="left")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left")
    # (d) byte chain
    ax = axes[1][1]
    labels = ["raw instrument\nstream per cycle", "processed\nobservation (JSON)", "prompt tokens\nadded per cycle", "KV bytes added\nper cycle", "KV bytes of the\nwhole context (last cycle)"]
    vals = [summ["bytes_raw_per_cycle_median"], summ["bytes_processed_per_cycle_median"],
            summ["tokens_added_per_cycle_median"], summ["tokens_added_per_cycle_median"] * KVB,
            summ["kv_bytes_per_channel_at_last_cycle_median"]]
    units = ["B", "B", "tokens", "B", "B"]
    cols = [C["aqua"], C["aqua"], C["blue"], C["violet"], C["violet"]]
    ax.bar(range(5), vals, color=cols)
    for i, (v, u) in enumerate(zip(vals, units)):
        ax.text(i, v * 1.15, f"{v:,.0f} {u}" if v < 1e6 else f"{v/1e6:,.1f} M{u}", ha="center", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_xticks(range(5), labels, fontsize=7)
    ax.set_ylabel("bytes or tokens per channel (log scale)")
    ax.set_title("Large raw data does not become context; the KV cache does", loc="left")
    fig.tight_layout()
    _frame(fig, f"Workload portrait of the executed battery campaign ({summ['channels']} channels, {m.campaign.get('n_cycles')} cycles planned)",
           f"Run {m.run} (job {m.slurm_job}) on {summ['gpu']}: {summ['requests']} requests, {summ['phys_elapsed_h']:.1f} physical hours in "
           f"{summ['wall_elapsed_min']:.0f} wall minutes (time compression K = {summ['K']:g}; instrument waits are shortened K-fold, model calls run at real speed). "
           f"Top left: each channel waits for its cell's recorded charge–discharge cycle (median {summ['tool_phys_s']['p50']/60:.0f} min), then calls the model once. "
           f"Top right: arrivals bunch at the start and drift apart as cycle lengths differ. Bottom left: the channel agent's transcript grows every cycle, so the prompt "
           f"and its KV footprint grow linearly. Bottom right: per cycle the cycler streams ~{summ['bytes_raw_per_cycle_median']/1e3:.0f} KB, the analysis reduces it to a "
           f"~{summ['bytes_processed_per_cycle_median']:.0f}-byte observation, which adds ~{summ['tokens_added_per_cycle_median']:.0f} tokens = "
           f"{summ['tokens_added_per_cycle_median']*KVB/1e6:.1f} MB of KV; the whole context is {summ['kv_bytes_per_channel_at_last_cycle_median']/1e9:.2f} GB by the last recorded cycle.",
           top=1.0)
    fig.savefig(out / f"F1_workload_portrait_{tag}.png")
    plt.close(fig)


def fig_f2(rows, m, out: pathlib.Path, tag: str, summ: dict) -> None:
    tools = [t for r in rows for t in r.get("tool_calls", [])]
    phys = np.sort([t["phys_duration_s"] for t in tools if t.get("phys_duration_s")])
    wall = np.sort([t["wall_duration_s"] for t in tools if t.get("wall_duration_s")])
    if phys.size == 0:
        return
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y = np.arange(1, phys.size + 1) / phys.size
    ax.step(phys, y, where="post", color=C["blue"], lw=2.2, label=f"this campaign, physical duration of a cycle (n = {phys.size})")
    ax.step(wall, np.arange(1, wall.size + 1) / wall.size, where="post", color=C["blue"], lw=1.4, ls="--",
            label=f"the same waits as the server experienced them under K = {summ['K']:g} (wall)")
    for lab, lo, hi, col in BASELINE_RANGES:
        ax.axvspan(lo, hi, color=col, alpha=0.18, lw=0)
        ax.text(np.sqrt(lo * hi), 0.03 + 0.07 * BASELINE_RANGES.index((lab, lo, hi, col)), lab, fontsize=7, color=col, ha="center")
    ax.axvline(188.4, color=C["ink2"], lw=1, ls=":")
    ax.text(188.4 * 1.1, 0.5, "TraceLab p99 tool round 188 s\n(calibration/tool_latency.yaml)", fontsize=7, color=C["ink2"])
    ax.set_xscale("log")
    ax.set_xlabel("tool-call duration (seconds, log scale): the gap between a channel's model calls")
    ax.set_ylabel("fraction of tool calls shorter than x")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Tool-call durations a TTL / EWMA learner sees on this workload", loc="left")
    fig.tight_layout()
    _frame(fig, "The wait between model calls: minutes to an hour, not seconds",
           f"Run {m.run}: every tool call is one recorded charge–discharge cycle of a MATR cell (p10 / p50 / p90 = "
           f"{summ['tool_phys_s']['p10']/60:.0f} / {summ['tool_phys_s']['p50']/60:.0f} / {summ['tool_phys_s']['p90']/60:.0f} min physical). Shaded bands: the tool-call "
           f"durations the datacenter KV systems were designed and evaluated on. The dashed curve is what the serving engine actually waited under "
           f"time compression, i.e. what a time-thresholded policy would have learned from this run if it were not given the physical durations.",
           top=1.0)
    fig.savefig(out / f"F2_tool_duration_cdf_{tag}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="experiments/E4-real-system/figures")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, m, runj = load(run)
    tag = a.tag or run.name
    summ = summarise(rows, m, runj)
    (out / f"workload_{tag}.json").write_text(json.dumps(summ, indent=1, default=str) + "\n")
    fig_f1(rows, m, runj, out, tag, summ)
    fig_f2(rows, m, out, tag, summ)
    for k in ("requests", "channels", "phys_elapsed_h", "wall_elapsed_min", "growth_tokens_per_cycle", "tool_phys_s", "ttft_ms", "server_hit_rate", "compression_guard"):
        print(f"{k}: {summ[k]}")
    print(f"wrote {out}/F1_workload_portrait_{tag}.png, F2_tool_duration_cdf_{tag}.png, workload_{tag}.json")


if __name__ == "__main__":
    main()
