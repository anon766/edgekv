"""Reproducible summaries and figures for E6 placement/fetch ablation runs.

Example: python -m edgekv.analysis.e6_ablation_figs --runs-glob 'results/raw/pace/runner/e6pilot_*' --out results/e6pilot/report
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import glob
import itertools
import json
import math
import pathlib
import statistics

from .e6_metrics import request_metrics

ARMS = ("lru", "tiering_lru", "edgekv_place_stock_fetch", "edgekv_stock_place_fetch", "edgekv_lazy")
PROACTIVE_ARMS = (*ARMS[:-1], "edgekv_proactive")
GAPS = ("lab_mid", "lab_fast", "stress_1s")
OUTPUTS = ("fixed:1", "fixed:64")
LABELS = {"lru": "vLLM LRU", "tiering_lru": "Tiering LRU",
          "edgekv_place_stock_fetch": "EdgeKV placement / stock fetch",
          "edgekv_stock_place_fetch": "Stock placement / EdgeKV fetch",
          "edgekv_lazy": "EdgeKV placement / EdgeKV fetch"}
PROFILE_BY_ARM = {"lru": ("stock", "stock"), "tiering_lru": ("stock", "stock"),
                  "edgekv_place_stock_fetch": ("edgekv", "stock"),
                  "edgekv_stock_place_fetch": ("stock", "edgekv"),
                  "edgekv_lazy": ("edgekv", "edgekv")}
COLORS = {"lru": "#64748b", "tiering_lru": "#2563eb", "edgekv_place_stock_fetch": "#f59e0b",
          "edgekv_stock_place_fetch": "#10b981", "edgekv_lazy": "#7c3aed"}


LABELS["edgekv_proactive"] = "EdgeKV proactive"
PROFILE_BY_ARM["edgekv_proactive"] = ("edgekv", "edgekv")
COLORS["edgekv_proactive"] = COLORS["edgekv_lazy"]


def _read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _request_rows(run_dir: pathlib.Path):
    p = run_dir / "requests.jsonl.gz"
    if not p.exists():
        p = run_dir / "requests.jsonl"
        opener = open
    else:
        opener = gzip.open
    if not p.exists():
        return []
    rows = []
    try:
        with opener(p, "rt") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows


def _percentile(values, q):
    xs = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)))
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


def _local_tier_failure(directory, runmeta):
    if runmeta.get("kv_tier") != "remote" or runmeta.get("kv_server_mode") != "local":
        return None
    if runmeta.get("kvserver_unexpected_exit") is not None:
        return f"local KV server exited during replay (status {runmeta['kvserver_unexpected_exit']})"
    # Older runs only tracked HTTP request success. vLLM could fall back to
    # recompute for hours after its dedicated KV server stopped listening.
    log = directory / "server.log"
    if log.is_file():
        with log.open(errors="replace") as stream:
            for line in stream:
                if "block I/O failed" in line and "Connection refused" in line:
                    return "local KV connection refused during block I/O"
    return None


def collect(run_dirs: list[pathlib.Path]):
    records, excluded = [], []
    for d in sorted(set(run_dirs), key=str):
        manifest = _read_json(d / "manifest.json")
        summary = _read_json(d / "simdrive_summary.json") or {}
        runmeta = _read_json(d / "run.json") or {}
        tier_failure = _local_tier_failure(d, runmeta)
        if tier_failure:
            excluded.append({"run_dir": str(d), "reason": tier_failure})
            continue
        if not manifest:
            excluded.append({"run_dir": str(d), "reason": "missing manifest.json"})
            continue
        campaign = manifest.get("campaign") or {}
        dataset = manifest.get("dataset") or {}
        arm = campaign.get("arm") or summary.get("arm") or runmeta.get("arm")
        regime = dataset.get("regime") or runmeta.get("regime")
        timing = campaign.get("timing_mode") or runmeta.get("timing_mode") or ("stress_1s" if regime == "stress_1s" else "trace")
        gap = "stress_1s" if timing == "stress_1s" else regime
        placement = campaign.get("placement_profile") or runmeta.get("placement_profile")
        fetch = campaign.get("fetch_profile") or runmeta.get("fetch_profile")
        max_tokens = campaign.get("max_tokens") or runmeta.get("max_tokens")
        errors = summary.get("errors")
        rows = [r for r in _request_rows(d) if r.get("role", "agent") == "agent" and not r.get("warmup")]
        ttft = [r.get("first_token_ms") for r in rows if r.get("status") == "ok"]
        started = [r.get("submit_timestamp") for r in rows if r.get("submit_timestamp") is not None]
        ended = [r.get("complete_timestamp") for r in rows if r.get("complete_timestamp") is not None]
        elapsed = max(ended) - min(started) if started and ended else None
        output_tokens = sum(int(r.get("output_len_actual") or 0) for r in rows if r.get("status") == "ok")
        prompt_tokens = sum(int(r.get("server_prompt_tokens") or 0) for r in rows if r.get("status") == "ok")
        concurrency = _max_overlap(rows)
        reasons = []
        if arm not in PROFILE_BY_ARM:
            reasons.append(f"unknown arm {arm!r}")
        if gap not in GAPS:
            reasons.append(f"unknown gap profile {gap!r}")
        if max_tokens not in OUTPUTS:
            reasons.append(f"unknown output mode {max_tokens!r}")
        if placement not in ("stock", "edgekv") or fetch not in ("stock", "edgekv"):
            reasons.append(f"invalid/missing placement/fetch profile {placement!r}/{fetch!r}")
        elif arm in PROFILE_BY_ARM and (placement, fetch) != PROFILE_BY_ARM[arm]:
            reasons.append(f"arm/profile mismatch: {arm} is configured as {placement}/{fetch}")
        seed = dataset.get("seed", 0)
        if not isinstance(seed, int) or seed < 0:
            reasons.append(f"invalid seed {seed!r}")
        if reasons:
            excluded.append({"run_dir": str(d), "reason": "; ".join(reasons)})
            continue
        edgekv_mode = campaign.get("mode") or runmeta.get("mode") or summary.get("mode")
        status = manifest.get("status", "incomplete")
        if not summary and runmeta:
            status = "failed" if runmeta.get("simdrive_rc", 0) else "incomplete"
        records.append({"run_dir": str(d), "run": manifest.get("run", d.name), "arm": arm,
                        "edgekv_mode": edgekv_mode if arm.startswith("edgekv_") else None,
                        "placement_profile": placement, "fetch_profile": fetch, "gap_profile": gap,
                        "timing_mode": timing, "max_tokens": max_tokens,
                        "seed": seed, "sessions": summary.get("sessions"),
                        "configured_sessions": campaign.get("sessions", runmeta.get("sessions")),
                        "max_req": dataset.get("max_req", runmeta.get("max_req")),
                        "requests": summary.get("requests", len(rows)), "errors": errors or 0,
                        "status": status, "ttft_p50_ms": _percentile(ttft, .5),
                        "ttft_p95_ms": _percentile(ttft, .95),
                        "return_ttft_p95_ms": summary.get("return_ttft_p95_s") * 1000 if summary.get("return_ttft_p95_s") is not None else None,
                        "throughput_output_tokens_s": output_tokens / elapsed if elapsed and elapsed > 0 else None,
                        "throughput_all_tokens_s": (output_tokens + prompt_tokens) / elapsed if elapsed and elapsed > 0 else None,
                        "peak_request_concurrency": concurrency, "wall_elapsed_s": elapsed,
                        "gpu": runmeta.get("gpu"),
                        "n_requests_observed": len(rows), "runner_rc": runmeta.get("simdrive_rc"),
                        **request_metrics(rows, elapsed)})
    return records, excluded


def _max_overlap(rows):
    events = []
    for r in rows:
        a, b = r.get("submit_timestamp"), r.get("complete_timestamp")
        if a is not None and b is not None and b >= a:
            events.extend(((float(a), 1), (float(b), -1)))
    # Finishes sort before starts at the same timestamp (half-open windows).
    active = peak = 0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):
        active += delta
        peak = max(peak, active)
    return peak


def _write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _figures(records, out, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 180, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    _write_csv(out / "placement_fetch_interaction_data.csv", records,
               ["run", "arm", "placement_profile", "fetch_profile", "gap_profile", "max_tokens", "seed", "configured_sessions",
                "ttft_p95_ms", "return_ttft_p95_ms", "throughput_output_tokens_s", "peak_request_concurrency"])

    def save(fig, stem):
        fig.tight_layout()
        fig.savefig(out / f"{stem}.png", metadata={"Software": "edgekv.analysis.e6_ablation_figs"})
        fig.savefig(out / f"{stem}.pdf", metadata={"Creator": "edgekv.analysis.e6_ablation_figs",
                                                      "CreationDate": datetime.datetime(2000, 1, 1),
                                                      "ModDate": datetime.datetime(2000, 1, 1)})
        plt.close(fig)

    # Profile interaction: paired conditions are grouped by workload timing and output length.
    plot_gaps = [g for g in GAPS if any(r["gap_profile"] == g for r in records)]
    combos = [(g, m) for g in plot_gaps for m in OUTPUTS]
    fig, axes = plt.subplots(len(plot_gaps), len(OUTPUTS),
                             figsize=(11, 3 * len(plot_gaps)), sharey=False, squeeze=False)
    for ax, (gap, mode) in zip(axes.flat, combos):
        subset = [r for r in records if r["gap_profile"] == gap and r["max_tokens"] == mode]
        for arm in arms:
            rr = [r for r in subset if r["arm"] == arm and r["ttft_p95_ms"] is not None]
            rr.sort(key=lambda x: x["seed"])
            if rr:
                ax.bar(arms.index(arm), statistics.mean(r["ttft_p95_ms"] for r in rr), color=COLORS[arm], label=LABELS[arm])
        gap_label = "stress_1s (synthetic)" if gap == "stress_1s" else gap
        ax.set_title(f"{gap_label} · {mode}")
        ax.set_ylabel("p95 TTFT (ms)")
        ax.tick_params(axis="x", labelrotation=35)
        ax.set_xticks(range(len(arms)), [a.replace("edgekv_", "") for a in arms], rotation=30, ha="right")
    save(fig, "placement_fetch_interaction")

    # Factorial interaction (difference in differences), paired on seed/gap/output length.
    cell = {(r["arm"], r["gap_profile"], r["max_tokens"], r["seed"], r["configured_sessions"]): r["ttft_p95_ms"]
            for r in records if r["ttft_p95_ms"] is not None}
    interaction = []
    for gap, mode, seed, sessions in sorted({(r["gap_profile"], r["max_tokens"], r["seed"], r["configured_sessions"]) for r in records}):
        stock = cell.get(("tiering_lru", gap, mode, seed, sessions))
        place = cell.get(("edgekv_place_stock_fetch", gap, mode, seed, sessions))
        fetch = cell.get(("edgekv_stock_place_fetch", gap, mode, seed, sessions))
        both = cell.get((arms[-1], gap, mode, seed, sessions))
        if None not in (stock, place, fetch, both):
            interaction.append({"gap_profile": gap, "max_tokens": mode, "seed": seed, "sessions": sessions,
                                "stock_stock_p95_ms": stock, "edgekv_placement_only_p95_ms": place,
                                "edgekv_fetch_only_p95_ms": fetch, "both_edgekv_p95_ms": both,
                                "interaction_delta_ms": both - place - fetch + stock})
    _write_csv(out / "profile_interaction_effects.csv", interaction,
               ["gap_profile", "max_tokens", "seed", "sessions", "stock_stock_p95_ms", "edgekv_placement_only_p95_ms",
                "edgekv_fetch_only_p95_ms", "both_edgekv_p95_ms", "interaction_delta_ms"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = [(g, m) for g in plot_gaps for m in OUTPUTS]
    means = [statistics.mean(x["interaction_delta_ms"] for x in interaction
                             if x["gap_profile"] == g and x["max_tokens"] == m)
             for g, m in groups if any(x["gap_profile"] == g and x["max_tokens"] == m for x in interaction)]
    labels = [f"{g}{' (synthetic)' if g == 'stress_1s' else ''}\n{m}" for g, m in groups
              if any(x["gap_profile"] == g and x["max_tokens"] == m for x in interaction)]
    ax.bar(range(len(means)), means, color="#7c3aed")
    ax.axhline(0, color="#334155", linewidth=.8)
    ax.set_xticks(range(len(means)), labels, rotation=15, ha="right")
    ax.set_ylabel("Factorial interaction in p95 TTFT (ms)")
    save(fig, "placement_fetch_interaction_effect")

    # Solo effects relative to the vLLM tiering LRU baseline, computed only for matched gap/output/seed cells.
    deltas = []
    for gap, mode in itertools.product(plot_gaps, OUTPUTS):
        base = {(r["seed"], r["configured_sessions"]): r for r in records if r["arm"] == "tiering_lru" and r["gap_profile"] == gap and r["max_tokens"] == mode and r["ttft_p95_ms"] is not None}
        for arm in ("edgekv_place_stock_fetch", "edgekv_stock_place_fetch", arms[-1]):
            for r in records:
                b = base.get((r["seed"], r["configured_sessions"]))
                if r["arm"] == arm and r["gap_profile"] == gap and r["max_tokens"] == mode and b and r["ttft_p95_ms"] is not None:
                    deltas.append({"arm": arm, "gap_profile": gap, "max_tokens": mode, "seed": r["seed"], "sessions": r["configured_sessions"],
                                   "baseline_ttft_p95_ms": b["ttft_p95_ms"], "arm_ttft_p95_ms": r["ttft_p95_ms"],
                                   "delta_ttft_p95_ms": r["ttft_p95_ms"] - b["ttft_p95_ms"]})
    _write_csv(out / "solo_rule_effects.csv", deltas,
               ["arm", "gap_profile", "max_tokens", "seed", "sessions", "baseline_ttft_p95_ms", "arm_ttft_p95_ms", "delta_ttft_p95_ms"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    solo_arms = ("edgekv_place_stock_fetch", "edgekv_stock_place_fetch", arms[-1])
    for arm in solo_arms:
        vals = [d["delta_ttft_p95_ms"] for d in deltas if d["arm"] == arm]
        if vals:
            ax.bar(solo_arms.index(arm), statistics.mean(vals), color=COLORS[arm], label=LABELS[arm])
    ax.axhline(0, color="#334155", linewidth=.8)
    ax.set_ylabel("Change in p95 TTFT vs Tiering LRU (ms)")
    ax.set_xticks(range(3), ["EdgeKV placement only", "EdgeKV fetch only", "Both EdgeKV rules"], rotation=15, ha="right")
    save(fig, "solo_rule_effects")

    trade = [r for r in records if r["throughput_output_tokens_s"] is not None and r["ttft_p95_ms"] is not None]
    _write_csv(out / "throughput_ttft_data.csv", trade,
               ["run", "arm", "gap_profile", "max_tokens", "seed", "peak_request_concurrency", "throughput_output_tokens_s", "ttft_p95_ms"])
    fig, ax = plt.subplots(figsize=(7, 5))
    for arm in arms:
        rr = [r for r in trade if r["arm"] == arm]
        if rr:
            ax.scatter([r["throughput_output_tokens_s"] for r in rr], [r["ttft_p95_ms"] for r in rr],
                       color=COLORS[arm], label=LABELS[arm], alpha=.8)
    ax.set_xlabel("Output throughput (tokens/s)")
    ax.set_ylabel("p95 TTFT (ms)")
    ax.legend(fontsize=7)
    save(fig, "ttft_throughput_tradeoff")

    # Pilot fixes session count at six; this view exposes the observed concurrency and deliberately does not
    # interpolate a saturation curve from a single load level.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for arm in arms:
        rr = [r for r in records if r["arm"] == arm and r["peak_request_concurrency"] and r["ttft_p95_ms"] is not None]
        if rr:
            axes[0].scatter([r["peak_request_concurrency"] for r in rr], [r["ttft_p95_ms"] for r in rr], color=COLORS[arm], label=LABELS[arm])
            axes[1].scatter([r["peak_request_concurrency"] for r in rr], [r["throughput_output_tokens_s"] or 0 for r in rr], color=COLORS[arm], label=LABELS[arm])
    axes[0].set_xlabel("Observed overlapping requests (peak)"); axes[0].set_ylabel("p95 TTFT (ms)")
    axes[1].set_xlabel("Observed overlapping requests (peak)"); axes[1].set_ylabel("Output throughput (tokens/s)")
    axes[0].legend(fontsize=6, loc="best")
    save(fig, "ttft_throughput_by_concurrency")


def _selected_arm_figures(records, out, arms):
    """Plot the directly comparable placement-ablation cell for a partial report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The placement ablation is the 8-session, one-output-token lab_mid cell.
    # Restrict to successful runs so failed/incomplete retries cannot distort bars.
    selected = [r for r in records
                if r["gap_profile"] == "lab_mid" and r["max_tokens"] == "fixed:1"
                and r["configured_sessions"] == 8 and r["status"] == "completed"
                and r["errors"] == 0 and r["requests"] > 0]
    if not selected:
        return

    columns = ["run", "arm", "gpu", "gap_profile", "max_tokens", "seed",
               "configured_sessions", "status", "errors", "ttft_p95_ms", "reusable_returns_timed",
               "reusable_goodput_1s_per_min", "reusable_ttft_p50_s"]
    _write_csv(out / "selected_arm_comparison_data.csv", selected, columns)

    # A campaign may contain retries. The report's analysis_records already keeps
    # one best attempt per arm/cell; average only across seeds if present.
    values = []
    for arm in arms:
        rr = [r for r in selected if r["arm"] == arm]
        goodput = [r["reusable_goodput_1s_per_min"] for r in rr
                   if r.get("reusable_goodput_1s_per_min") is not None]
        ttft = [r["reusable_ttft_p50_s"] for r in rr
                if r.get("reusable_ttft_p50_s") is not None]
        p95 = [r["ttft_p95_ms"] for r in rr if r.get("ttft_p95_ms") is not None]
        values.append((statistics.mean(goodput) if goodput else None,
                       statistics.mean(ttft) if ttft else None,
                       statistics.mean(p95) if p95 else None))

    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 180, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    panels = ((0, "Reusable returns within 1 s (returns/min)"),
              (1, "Median reusable-return TTFT (s)"),
              (2, "Overall p95 TTFT (ms)"))
    for ax, (metric_idx, ylabel) in zip(axes, panels):
        for i, (arm, metric_values) in enumerate(zip(arms, values)):
            value = metric_values[metric_idx]
            if value is None:
                continue
            ax.bar(i, value, color=COLORS[arm], width=.68)
            ax.annotate(f"{value:.2f}", (i, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(arms)), [LABELS[a] for a in arms], rotation=25, ha="right")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Placement ablation · lab_mid · 8 sessions · fixed:1")
    fig.tight_layout()
    for suffix, kwargs in (("png", {"metadata": {"Software": "edgekv.analysis.e6_ablation_figs"}}),
                           ("pdf", {"metadata": {"Creator": "edgekv.analysis.e6_ablation_figs",
                                                   "CreationDate": datetime.datetime(2000, 1, 1),
                                                   "ModDate": datetime.datetime(2000, 1, 1)}})):
        fig.savefig(out / f"placement_ablation_comparison.{suffix}", **kwargs)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-glob", required=True, help="glob of run directories")
    ap.add_argument("--out", required=True, help="report output directory")
    ap.add_argument("--edgekv-mode", choices=("lazy", "proactive"),
                    help="select EdgeKV runs by recorded mode and retain stock baselines")
    ap.add_argument("--design", choices=("auto", "pilot30", "full75", "compact30", "proactive5", "session64", "session"), default="auto",
                    help="expected cell layout used by the completeness report")
    ap.add_argument("--include-arm", action="append", choices=tuple(PROFILE_BY_ARM),
                    help="limit this report to selected arms; may be repeated")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    records, excluded = collect([pathlib.Path(p) for p in glob.glob(a.runs_glob)])
    if a.edgekv_mode:
        matching = []
        for row in records:
            if row["arm"].startswith("edgekv_") and row["edgekv_mode"] != a.edgekv_mode:
                excluded.append({"run_dir": row["run_dir"],
                                 "reason": f"expected EdgeKV mode {a.edgekv_mode}, found {row['edgekv_mode']}"})
            else:
                matching.append(row)
        records = matching
    if a.include_arm:
        selected_arms = tuple(a.include_arm)
        records = [r for r in records if r["arm"] in selected_arms]
    else:
        selected_arms = None
    cols = list(records[0]) if records else ["run_dir", "arm", "placement_profile", "fetch_profile", "gap_profile", "max_tokens"]
    _write_csv(out / "run_summary.csv", records, cols)
    _write_csv(out / "excluded_runs.csv", excluded, ["run_dir", "reason"])
    # A resumed campaign can leave failed attempts beside a later successful retry.
    # Keep every attempt in run_summary.csv, but use one best attempt per cell for
    # completeness and plots so retries do not double-count or hide a success.
    best_by_cell = {}
    for r in records:
        key = (r["arm"], r["gap_profile"], r["max_tokens"], r["seed"], r["configured_sessions"])
        good = r["status"] == "completed" and r["errors"] == 0 and r["requests"] > 0
        old = best_by_cell.get(key)
        old_good = old and old["status"] == "completed" and old["errors"] == 0 and old["requests"] > 0
        if old is None or (good and not old_good) or (good == old_good and r["run_dir"] > old["run_dir"]):
            best_by_cell[key] = r
    analysis_records = list(best_by_cell.values())
    expected = []
    design = a.design
    if design == "auto":
        design = "full75" if any((r.get("max_req") or 0) >= 10 for r in records) else "pilot30"
    proactive = (a.edgekv_mode == "proactive" or design in ("proactive5", "session64", "session")
                 or any(r["arm"] == "edgekv_proactive" for r in records))
    arms = PROACTIVE_ARMS if proactive and a.edgekv_mode != "lazy" else ARMS
    if selected_arms is not None:
        arms = tuple(arm for arm in arms if arm in selected_arms)
    if design == "proactive5":
        expected = [(arm, "lab_mid", "fixed:1", 8) for arm in arms]
    elif design in ("session64", "session"):
        session_counts = sorted({r["configured_sessions"] for r in records if r.get("configured_sessions")})
        if not session_counts and design == "session64":
            session_counts = [64]
        expected = [(arm, "lab_mid", mode, sessions)
                    for arm in arms for mode in OUTPUTS for sessions in session_counts]
    elif design == "full75":
        for arm, gap in itertools.product(arms, GAPS):
            expected.append((arm, gap, "fixed:1", 8))
            for sessions in (2, 4, 6, 8):
                expected.append((arm, gap, "fixed:64", sessions))
    elif design == "pilot30":
        for arm, gap in itertools.product(arms, GAPS):
            expected.extend(((arm, gap, "fixed:1", 6), (arm, gap, "fixed:64", 6)))
    else:  # compact30: lab_mid + synthetic stress, TTFT at 8, throughput endpoints 2 and 8.
        for arm, gap in itertools.product(arms, ("lab_mid", "stress_1s")):
            expected.extend(((arm, gap, "fixed:1", 8),
                             (arm, gap, "fixed:64", 2),
                             (arm, gap, "fixed:64", 8)))
    bycell = {(r["arm"], r["gap_profile"], r["max_tokens"], r["configured_sessions"]): r
              for r in analysis_records}
    completeness = []
    for arm, gap, mode, sessions in expected:
        r = bycell.get((arm, gap, mode, sessions))
        reason = "present" if r and r["status"] == "completed" and r["errors"] == 0 else (
            ("failed run" if r and r["status"] == "failed" else "incomplete run") if r else "missing")
        completeness.append({"arm": arm, "gap_profile": gap, "max_tokens": mode, "sessions": sessions,
                             "run_dir": r["run_dir"] if r else "", "status": r["status"] if r else "missing",
                             "errors": r["errors"] if r else "", "completeness": reason})
    _write_csv(out / "completeness.csv", completeness,
               ["arm", "gap_profile", "max_tokens", "sessions", "run_dir", "status", "errors", "completeness"])
    if analysis_records and selected_arms is None:
        plot_records = analysis_records
        if design in ("session64", "session"):
            # Failed cells remain visible in run_summary/completeness, but should
            # not be presented as performance points in the campaign figures.
            plot_records = [r for r in analysis_records
                            if r["status"] == "completed" and r["errors"] == 0 and r["requests"] > 0]
        if plot_records:
            _figures(plot_records, out, arms)
    if analysis_records and selected_arms is not None:
        _selected_arm_figures(analysis_records, out, arms)
        print("selected-arm report: placement_ablation_comparison.png/.pdf contain the lab_mid 8-session fixed:1 comparison when matching successful runs are present")
    print(f"loaded={len(records)} excluded={len(excluded)} complete_cells={sum(x['completeness']=='present' for x in completeness)}/{len(completeness)} output={out}")


if __name__ == "__main__":
    main()
