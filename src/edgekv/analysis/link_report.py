"""M4/M5: compare replays of ONE recorded trace under different KV tiers and engines (docs/17 F5, §7).

    python -m edgekv.analysis.link_report --runs results/raw/pace/runner/link_*_bat8_kv4g_* results/raw/pace/runner/tokencake*_bat8_kv4g_* \
        --reference results/raw/pace/runner/link_none_bat8_kv4g_<job> --out experiments/E4-real-system/figures --tag m4m5

Each run is an open-loop replay of the same prompts at the same (scaled) arrivals, so rows
align by (session, round). Per run: hit rate, TTFT p50/p95, per-request TTFT ratio to the
reference run (same engine family's own LRU for forks; the no-connector vLLM arm for the link
arms), the first lost-prefix cycle, proxy byte counters (link arms), LMCache / TokenCake
counters from metrics_after.txt, TokenCake event counts. Writes arms_<tag>.csv and
F5_arms_<tag>.png (TTFT CDF per arm; hit rate vs cycle per arm; bytes over the link).
Cross-fork TTFT is never compared absolutely: every fork row carries its ratio to its own LRU.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .contention_executed import analyse_run  # noqa: E402
from .e2_report import C, _frame  # noqa: E402
from ..runner.to_schema import read_rows  # noqa: E402

BS = 16


def metrics_after(run: pathlib.Path) -> dict:
    out: dict = {}
    p = run / "metrics_after.txt"
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        m = re.match(r"^([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line.strip())
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def per_request(run: pathlib.Path) -> dict[tuple, dict]:
    return {(r["session_id"], r["round_idx"]): r for r in read_rows(run) if r.get("status") == "ok" and r.get("first_token_ms") is not None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--reference", default=None, help="run whose per-request TTFT is the denominator for non-fork runs")
    ap.add_argument("--out", default="experiments/E4-real-system/figures")
    ap.add_argument("--tag", default="m4m5")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = [pathlib.Path(p) for p in a.runs if (pathlib.Path(p) / "manifest.json").exists()]
    rows_by = {r.name: per_request(r) for r in runs}
    summ, curves = [], {}
    # reference per family: forks -> their own _lru run if present; else --reference
    ref_for: dict[str, str] = {}
    for r in runs:
        eng = (json.loads((r / "run.json").read_text()).get("engine") if (r / "run.json").exists() and (r / "run.json").stat().st_size > 2 else None) or "vllm"
        fam = eng.replace("_lru", "")
        if eng.endswith("_lru"):
            for r2 in runs:
                e2 = (json.loads((r2 / "run.json").read_text()).get("engine") if (r2 / "run.json").exists() and (r2 / "run.json").stat().st_size > 2 else None) or "vllm"
                if e2 == fam:
                    ref_for[r2.name] = r.name
    for r in runs:
        s, cv = analyse_run(r)
        runj = json.loads((r / "run.json").read_text()) if (r / "run.json").exists() and (r / "run.json").stat().st_size > 2 else {}
        s["arm"] = runj.get("arm") or runj.get("engine") or "vllm"
        ref = ref_for.get(r.name) or (pathlib.Path(a.reference).name if a.reference else None)
        s["reference"] = ref
        if ref and ref in rows_by and ref != r.name:
            mine, theirs = rows_by[r.name], rows_by[ref]
            ratios = [mine[k]["first_token_ms"] / theirs[k]["first_token_ms"] for k in mine if k in theirs and theirs[k]["first_token_ms"]]
            s["ttft_ratio_vs_reference_p50"] = float(np.median(ratios)) if ratios else None
            s["ttft_ratio_vs_reference_p95"] = float(np.percentile(ratios, 95)) if ratios else None
            s["ratio_rows"] = len(ratios)
        pc = r / "proxy_counters.json"
        if pc.exists():
            c = json.loads(pc.read_text())
            s["link_up_bytes"] = c["up"]["bytes"]; s["link_down_bytes"] = c["down"]["bytes"]
            s["link_up_busy_s"] = c["up"]["busy_s"]; s["link_down_busy_s"] = c["down"]["busy_s"]
            s["link_max_backlog_s"] = max(c["up"]["max_backlog_s"], c["down"]["max_backlog_s"])
        st = r / "link_selftest.json"
        if st.exists():
            try:
                t = json.loads(st.read_text()); s["link_selftest_pass"] = t.get("pass"); s["link_down_err_pct"] = t.get("down_err_pct"); s["link_rtt_err_ms"] = t.get("rtt_err_ms")
            except json.JSONDecodeError:
                pass
        ma = metrics_after(r)
        for k, v in ma.items():
            if any(x in k for x in ("lmcache", "tokencake", "offload", "preempt")):
                s[f"metric:{k}"] = v
        m = json.loads((r / "manifest.json").read_text())
        s["tokencake_events"] = (m.get("campaign") or {}).get("tokencake_events")
        summ.append(s); curves[r.name] = cv
    df = pd.DataFrame(summ)
    df.to_csv(out / f"arms_{a.tag}.csv", index=False)
    # figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    cols = [C["blue"], C["orange"], C["aqua"], C["violet"], C["magenta"], C["yellow"], C["green"], C["red"]]
    for i, r in enumerate(runs):
        rows = sorted(x["first_token_ms"] for x in rows_by[r.name].values())
        if not rows:
            continue
        lab = f"{df.loc[df.run == r.name, 'arm'].iloc[0]} ({r.name.split('_')[-1]})"
        axes[0].step(rows, np.arange(1, len(rows) + 1) / len(rows), where="post", color=cols[i % len(cols)], lw=1.6, label=lab)
        cv = curves[r.name]
        axes[1].plot(cv.cycle, 100 * cv.hit_frac, "-", lw=1.5, color=cols[i % len(cols)], label=lab)
    axes[0].set_xscale("log"); axes[0].set_xlabel("TTFT (ms, log)"); axes[0].set_ylabel("fraction of requests"); axes[0].set_title("TTFT distribution per arm", loc="left"); axes[0].legend(fontsize=7)
    axes[1].set_xlabel("cycle"); axes[1].set_ylabel("cached fraction of prompt tokens (%)"); axes[1].set_title("Hit rate vs cycle per arm", loc="left")
    ax = axes[2]
    link = df[df.get("link_up_bytes", pd.Series(dtype=float)).notna()] if "link_up_bytes" in df else df.iloc[0:0]
    if not link.empty:
        xs = np.arange(len(link))
        ax.bar(xs - 0.2, link.link_up_bytes / 1e9, 0.4, color=C["orange"], label="edge → server (store)")
        ax.bar(xs + 0.2, link.link_down_bytes / 1e9, 0.4, color=C["blue"], label="server → edge (fetch)")
        ax.set_xticks(xs, link.arm, fontsize=8); ax.set_ylabel("GB over the emulated link"); ax.legend(fontsize=7)
    ax.set_title("Bytes across the link (proxy counters)", loc="left")
    fig.tight_layout()
    _frame(fig, "One recorded trace replayed under different KV tiers and engines (M4 / M5)",
           "Same prompts and arrivals in every run; differences are the engine's tiering. Link arms: vLLM 0.29 + LMCache, remote tier behind the shaped "
           "campus-link proxy (scaled by K). Fork arms: TokenCake / Continuum with their mechanism on, and the same fork with it off (own LRU). "
           "TTFT across forks is only meaningful as the ratio to that fork's own LRU (arms CSV).", top=1.0)
    fig.savefig(out / f"F5_arms_{a.tag}.png"); plt.close(fig)
    cols_show = [c for c in ("run", "arm", "requests", "hit_rate", "ttft_ms_p50", "ttft_ms_p95", "first_evict_cycle", "ttft_ratio_vs_reference_p50", "link_up_bytes", "link_down_bytes", "status") if c in df]
    print(df[cols_show].to_string(index=False))
    print(f"wrote {out}/arms_{a.tag}.csv, F5_arms_{a.tag}.png")


if __name__ == "__main__":
    main()
