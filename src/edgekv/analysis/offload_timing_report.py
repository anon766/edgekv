"""Tables for E5 from analysis/offload_timing.py rows and search JSONs.

    python -m edgekv.analysis.offload_timing_report --rows results/e5 --out experiments/E5-offload-timing/figures

Writes E5_tables.md (markdown, pasted into result.md) and the CSVs behind it.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import pathlib

import numpy as np
import pandas as pd

from .offload_timing_figs import LABEL, _sel, load_rows

OBJ = [("mean_added_delay_s", "mean added delay / session (s)"), ("makespan_s", "makespan (s)"),
       ("max_added_delay_s", "max added delay (s)")]
CONG = [("down_demand_wait_sum_s", "down demand queueing (s, summed)"), ("up_demand_wait_sum_s", "up demand queueing (s, summed)"),
        ("down_peak_queued_bytes", "peak queued down (GB)"), ("up_peak_queued_bytes", "peak queued up (GB)"),
        ("down_demand_behind_bg_n", "demand fetches behind background (n)"), ("down_demand_behind_bg_s", "… seconds"),
        ("link_bytes", "bytes over link (GB)"), ("up_util", "up-link utilisation"), ("down_util", "down-link utilisation")]
ARM_ORDER = list(LABEL)


def _fmt(v, col):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if "bytes" in col:
        return f"{v / 1e9:.2f}"
    if col.endswith("_n") or col in ("evictions", "offload_blocks", "prefetch_blocks", "proactive_drop_blocks", "recomputed_tokens"):
        return f"{int(v):,}"
    if "util" in col or col == "hit_rate":
        return f"{v:.2f}"
    return f"{v:,.0f}"


def md_table(df: pd.DataFrame, index_col: str, cols: list[tuple[str, str]], col_labels=None) -> str:
    hdr = [index_col] + [lab for _c, lab in cols]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for _i, r in df.iterrows():
        lines.append("| " + " | ".join([str(r[index_col])] + [_fmt(r[c], c) for c, _l in cols]) + " |")
    return "\n".join(lines)


def pivot_block(d: pd.DataFrame, value: str, label: str) -> str:
    """arms x sessions table of one value."""
    p = d.pivot_table(index="arm", columns="sessions", values=value, aggfunc="mean")
    p = p.reindex([a for a in ARM_ORDER if a in p.index])
    cols = list(p.columns)
    lines = [f"**{label}**", "", "| arm | " + " | ".join(f"{c} sess." for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for a, row in p.iterrows():
        lines.append("| " + LABEL.get(a, a) + " | " + " | ".join(_fmt(row[c], value) for c in cols) + " |")
    return "\n".join(lines)


def best_arm_table(d: pd.DataFrame, obj: str) -> str:
    rows = []
    for n, g in d.groupby("sessions"):
        g = g.sort_values(obj)
        b = g.iloc[0]
        base = g[g["arm"] == "retain/lru_drop"][obj].mean()
        rows.append(f"| {n} | {LABEL.get(b['arm'], b['arm'])} ({b['discipline']}) | {b[obj]:,.0f} | {base:,.0f} | "
                    f"{(base - b[obj]):,.0f} |")
    return "\n".join([f"| sessions | best arm by {obj} | value | retain (LRU-leaf) | retain − best |", "|---|---|---|---|---|"] + rows)


def section_case(df, title, **sel):
    d = _sel(df, **sel)
    if d.empty:
        return f"### {title}\n\n(no rows)\n"
    out = [f"### {title}", ""]
    out.append(f"{len(d)} rows; cell: " + ", ".join(f"{k}={v}" for k, v in sel.items()) + "\n")
    for disc in ("fifo", "priority"):
        dd = d[(d["discipline"] == disc) | (~d["rule"].isin(BG))] if disc == "fifo" else d[d["discipline"] == "priority"]
        if dd.empty:
            continue
        out.append(f"#### link discipline: {disc}\n")
        for col, lab in OBJ[:2]:
            out.append(pivot_block(dd, col, lab))
            out.append("")
        out.append(pivot_block(dd, "down_demand_wait_sum_s", "down-link demand queueing, summed over fetches (s)"))
        out.append("")
        out.append(pivot_block(dd, "down_peak_queued_bytes", "peak queued bytes, down link (GB)"))
        out.append("")
        out.append(pivot_block(dd, "link_bytes", "bytes over the link (GB)"))
        out.append("")
        out.append(pivot_block(dd, "hit_rate", "prefix hit rate"))
        out.append("")
        for col, _l in OBJ[:2]:
            out.append(best_arm_table(dd, col))
            out.append("")
    return "\n".join(out)


BG = set()


def seeds_block(df) -> str:
    d = df[(df["workload"] == "agentx") & (df["pool"] == "similar") & (df["regime"] == "lab_mid") & (df["device"] == "rtx3090_24g")
           & (df["link"] == "campus_wan_phoenix") & (df["local_spill"] == False) & (df["gpu"] == "fifo") & (df["discipline"] == "fifo")
           & (df["slowdown"] == 1.0)]
    if d["seed"].nunique() < 2:
        return "(single seed)"
    out = ["| schedule | sessions | arm | mean added delay s (seed 0 / 1 / 2) | makespan s (0 / 1 / 2) |", "|---|---|---|---|---|"]
    for (sch, n), g in d.groupby(["schedule", "sessions"]):
        if sch not in ("sim", "stagger600"):
            continue
        for a in ("retain/lru_drop", "offload_now_300/lru_drop", "offload_amort/lru_drop", "pressure_cheapest/lru_drop", "drop_or_offload/lru_drop"):
            ga = g[g["arm"] == a].sort_values("seed")
            if ga.empty:
                continue
            out.append(f"| {sch} | {n} | {LABEL[a]} | " + " / ".join(f"{v:,.0f}" for v in ga['mean_added_delay_s'])
                       + " | " + " / ".join(f"{v:,.0f}" for v in ga['makespan_s']) + " |")
    return "\n".join(out)


def priority_block(df) -> str:
    d = df[df["rule"].isin(BG) & (df["slowdown"] == 1.0)]
    if d.empty:
        return ""
    key = ["workload", "pool", "sessions", "schedule", "regime", "seed", "device", "link", "local_spill", "gpu", "rule", "policy", "max_req", "kv_scale"]
    f = d[d["discipline"] == "fifo"].set_index(key)
    p = d[d["discipline"] == "priority"].set_index(key)
    j = f.join(p, lsuffix="_f", rsuffix="_p", how="inner").reset_index()
    rows = []
    for (wl, pool, sch), g in j.groupby(["workload", "pool", "schedule"]):
        for a in sorted(set(g["rule"])):
            ga = g[g["rule"] == a]
            rows.append(f"| {wl}/{pool} | {sch} | {a} | {len(ga)} | "
                        f"{(ga['mean_added_delay_s_p'] - ga['mean_added_delay_s_f']).mean():+,.0f} | "
                        f"{(ga['makespan_s_p'] - ga['makespan_s_f']).mean():+,.0f} | "
                        f"{(ga['down_demand_wait_sum_s_p'] - ga['down_demand_wait_sum_s_f']).mean():+,.0f} | "
                        f"{(ga['prefetch_late_p'] - ga['prefetch_late_f']).mean():+.1f} |")
    return "\n".join(["| workload | schedule | rule | cells | Δ mean added delay (s, priority − fifo) | Δ makespan (s) | Δ down demand queueing (s) | Δ late prefetches |",
                      "|---|---|---|---|---|---|---|---|"] + rows)


def search_block(root) -> str:
    out = []
    for p in sorted(glob.glob(str(pathlib.Path(root) / "search" / "*.json*"))):
        r = json.load(gzip.open(p, "rt") if p.endswith(".gz") else open(p))
        c = r["cell"]
        out.append(f"#### {pathlib.Path(p).stem}\n")
        out.append(f"{c['sessions']} sessions, launch {c['schedule']}, {c['regime']}, {c['device']}, link {c['discipline']}, "
                   f"requests/session {c.get('max_req') or 'all (prefix)'}; {len(r['stalls'])} decided stalls (gap ≥ 60 s); menu {r['menu']}; "
                   f"mode {r['mode']}; {r['n_evaluations']:,} evaluations in {r['wall_s']:.0f} s.\n")
        out.append("| schedule | mean added delay (s) | makespan (s) | max added delay (s) | bytes (GB) | down demand queueing (s) | peak queued down (GB) | offloaded blocks | prefetched | dropped |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")

        def line(name, e):
            if e is None:
                return f"| {name} | – |"
            return (f"| {name} | {e['mean_added_delay_s']:,.0f} | {e['makespan_s']:,.0f} | {e['max_added_delay_s']:,.0f} | "
                    f"{e['link_bytes'] / 1e9:.2f} | {e['down_demand_wait_sum_s']:,.0f} | {e['down_peak_queued_bytes'] / 1e9:.2f} | "
                    f"{e['offload_blocks']:,} | {e['prefetch_blocks']:,} | {e['proactive_drop_blocks']:,} |")
        for obj in ("mean_completion_s", "makespan_s"):
            b = r["best"][obj]
            nz = {tuple(st): d for st, d in zip(r["stalls"], b["choice"]) if d != "retain"}
            out.append(line(f"**best found, {obj}**: " + (", ".join(f"s{s}#{k}:{d}" for (s, k), d in nz.items()) or "all retain"), b))
        out.append(line("all retain", r.get("all_retain")))
        out.append(line("all offload+JIT", r.get("all_offload_jit")))
        out.append(line("all drop", r.get("all_drop")))
        for name, e in sorted(r["baselines"].items(), key=lambda kv: kv[1]["mean_added_delay_s"]):
            out.append(line(name, e))
        if "evaluations" in r:
            ev = r["evaluations"]
            vals = sorted(e["mean_added_delay_s"] for e in ev)
            out.append(f"\nDistribution of mean added delay over all {len(ev):,} schedules: min {vals[0]:,.0f}, p10 {vals[len(vals) // 10]:,.0f}, "
                       f"median {vals[len(vals) // 2]:,.0f}, p90 {vals[9 * len(vals) // 10]:,.0f}, max {vals[-1]:,.0f} s; "
                       f"schedules within 1 % of the best: {sum(1 for v in vals if v <= vals[0] * 1.01 + 1):,}.")
            # which single decisions hurt most: marginal effect of each stall's decision vs retain
            import collections
            marg = collections.defaultdict(list)
            by = {tuple(e["choice"]): e for e in ev}
            for e in ev:
                ch = tuple(e["choice"])
                for i, d in enumerate(ch):
                    if d != "retain":
                        base = ch[:i] + ("retain",) + ch[i + 1:]
                        if base in by:
                            marg[(r["stalls"][i][0], r["stalls"][i][1], d)].append(e["mean_added_delay_s"] - by[base]["mean_added_delay_s"])
            if marg:
                out.append("\nMarginal effect of one decision vs retaining that stall (mean added delay, s; mean over all other decisions):\n")
                out.append("| session | stall | decision | Δ mean (s) | Δ min (s) | Δ max (s) |")
                out.append("|---|---|---|---|---|---|")
                for (s, k, d), v in sorted(marg.items()):
                    out.append(f"| {s} | {k} | {d} | {np.mean(v):+,.1f} | {min(v):+,.1f} | {max(v):+,.1f} |")
        out.append("")
    return "\n".join(out)


def main():
    global BG
    from .offload_timing import BG_RULES
    BG = set(BG_RULES)
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="results/e5")
    ap.add_argument("--out", default="experiments/E5-offload-timing/figures")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_rows(a.rows)
    if "slowdown" not in df.columns:
        df["slowdown"] = 1.0
    df["slowdown"] = df["slowdown"].fillna(1.0)
    base = dict(workload="agentx", regime="lab_mid", device="rtx3090_24g", link="campus_wan_phoenix", seed=0,
                local_spill=False, gpu="fifo", slowdown=1.0)
    parts = ["# E5 tables (generated by edgekv.analysis.offload_timing_report)\n",
             f"{len(df)} rows from {a.rows}.\n"]
    parts.append(section_case(df, "AgentX similar pool, simultaneous launch", pool="similar", schedule="sim", **base))
    parts.append(section_case(df, "AgentX similar pool, staggered 600 s", pool="similar", schedule="stagger600", **base))
    parts.append(section_case(df, "AgentX similar pool, groups of 2 every 300 s", pool="similar", schedule="groups2x300", **base))
    parts.append(section_case(df, "AgentX heterogeneous pool, simultaneous", pool="hetero", schedule="sim", **base))
    parts.append(section_case(df, "AgentX heterogeneous pool, staggered 600 s", pool="hetero", schedule="stagger600", **base))
    bat = dict(workload="battery", pool="battery", regime="recorded", link="campus_wan_phoenix", seed=0, local_spill=False, gpu="fifo", slowdown=1.0, max_req=12)
    parts.append(section_case(df, "Battery recording (last 12 cycles), 8 GB, simultaneous", schedule="sim", device="rtx3090_24g", **bat))
    parts.append(section_case(df, "Battery recording (last 12 cycles), 8 GB, staggered 600 s", schedule="stagger600", device="rtx3090_24g", **bat))
    parts.append(section_case(df, "Battery recording (last 12 cycles), 4 GB, simultaneous", schedule="sim", device="jetson_orin_8g", **bat))
    parts.append(section_case(df, "Battery recording, all 100 cycles, 8 GB, simultaneous", schedule="sim", device="rtx3090_24g", **{**bat, "max_req": None}))
    for reg in ("lab_slow", "coding"):
        parts.append(section_case(df, f"similar, sim, regime {reg}", pool="similar", schedule="sim", **{**base, "regime": reg}))
    for dev in ("jetson_orin_8g", "jetson_agx_64g"):
        parts.append(section_case(df, f"similar, sim, device {dev}", pool="similar", schedule="sim", **{**base, "device": dev}))
    parts.append(section_case(df, "similar, sim, link campus_x8", pool="similar", schedule="sim", **{**base, "link": "campus_x8"}))
    parts.append(section_case(df, "similar, sim, with 16 GB local DRAM spill", pool="similar", schedule="sim", **{**base, "local_spill": True}))
    parts.append(section_case(df, "similar, sim, GPU never busy", pool="similar", schedule="sim", **{**base, "gpu": "none"}))
    for slow in (4.0, 10.0):
        for link in ("campus_wan_phoenix", "campus_x8"):
            parts.append(section_case(df, f"similar, sim, edge prefill {slow:g}x slower, link {link}", pool="similar", schedule="sim",
                                      **{**base, "slowdown": slow, "link": link}))
            parts.append(section_case(df, f"similar, stagger600, edge prefill {slow:g}x slower, link {link}", pool="similar", schedule="stagger600",
                                      **{**base, "slowdown": slow, "link": link}))
    parts.append("### Seeds (similar pool, fifo)\n\n" + seeds_block(df) + "\n")
    parts.append("### Priority vs FIFO link discipline (background-transfer arms)\n\n" + priority_block(df) + "\n")
    parts.append("### Offline schedule search (oracle; best found)\n\n" + search_block(a.rows))
    (out / "E5_tables.md").write_text("\n\n".join(parts))
    cols = [c for c in df.columns if c not in ("provenance",)]
    df[cols].to_csv(out / "E5_all_rows.csv", index=False)
    print(out / "E5_tables.md", len(df))


if __name__ == "__main__":
    main()


PRESSURE_ARMS = ["retain/lru_drop", "retain/pred_known", "retain/belady_approx", "retain/lru_demote", "retain/lru_cost_aware",
                 "retain/pred_known_demote", "retain/pred_known_costaware", "jit_prefetch/lru_demote",
                 "jit_prefetch/pred_known_demote", "jit_prefetch/pred_known_costaware", "jit_prefetch_backlog/pred_known_demote",
                 "jit_prefetch_backlog/lru_demote", "pressure_offload/lru_drop", "pressure_cheapest/lru_drop",
                 "offload_idle/lru_drop", "offload_amort/lru_drop", "drop_or_offload/lru_drop"]
PRESSURE_LINKS = ["lan_1g", "umass_dmz", "broadband_business", "campus_wan_phoenix"]


def pressure_tables(df) -> str:
    """Loss above the no-pressure floor (40 GB device, retain) for every arm, per link x prefill x
    launch x sessions; plus the best arm and its loss as a share of LRU's."""
    d = _sel(df, workload="agentx", pool="similar", regime="lab_mid", seed=0, local_spill=False, gpu="fifo",
             discipline="fifo", kv_scale=1.0)
    d = d[d["link"].isin(PRESSURE_LINKS)]
    out = ["# Pressure set: loss above the no-pressure floor (added delay, s)\n",
           "floor = retain/LRU on an unbounded device (holds every session); loss = added delay − floor.\n"]
    rows_csv = []
    for dev in ("rtx3090_24g", "jetson_orin_8g"):
        for sch in ("sim", "stagger600"):
            for slow in sorted(d["slowdown"].unique()):
                for lk in PRESSURE_LINKS:
                    sub = d[(d["device"] == dev) & (d["schedule"] == sch) & (d["slowdown"] == slow) & (d["link"] == lk)]
                    fl = d[(d["device"] == "unbounded_1pb") & (d["schedule"] == sch) & (d["slowdown"] == slow) & (d["link"] == lk)
                           & (d["arm"] == "retain/lru_drop")]
                    if sub.empty:
                        continue
                    sess = sorted(sub["sessions"].unique())
                    out.append(f"\n## {dev}, launch {sch}, prefill x{slow:g}, link {lk}\n")
                    out.append("| arm | " + " | ".join(f"{n} sess." for n in sess) + " |")
                    out.append("|---|" + "---|" * len(sess))
                    floor = {n: fl[fl["sessions"] == n]["mean_added_delay_s"].mean() for n in sess}
                    out.append("| floor (unbounded device, retain) | " + " | ".join(f"{floor[n]:,.0f}" if np.isfinite(floor[n]) else "–" for n in sess) + " |")
                    best = {}
                    for a in PRESSURE_ARMS:
                        vals = []
                        for n in sess:
                            v = sub[(sub["arm"] == a) & (sub["sessions"] == n)]["mean_added_delay_s"].mean()
                            loss = v - floor[n] if np.isfinite(v) and np.isfinite(floor[n]) else np.nan
                            vals.append(loss)
                            if np.isfinite(loss) and (n not in best or loss < best[n][1]):
                                best[n] = (a, loss)
                            rows_csv.append({"device": dev, "schedule": sch, "slowdown": slow, "link": lk, "sessions": n,
                                             "arm": a, "added_delay_s": v, "floor_s": floor[n], "loss_s": loss})
                        out.append(f"| {LABEL.get(a, a)} | " + " | ".join(f"{x:,.0f}" if np.isfinite(x) else "–" for x in vals) + " |")
                    lru = {n: sub[(sub["arm"] == "retain/lru_drop") & (sub["sessions"] == n)]["mean_added_delay_s"].mean() - floor[n] for n in sess}
                    out.append("| **best arm** | " + " | ".join(
                        f"{LABEL.get(best[n][0], best[n][0])}: {best[n][1]:,.0f} ({100 * best[n][1] / lru[n]:.0f} % of LRU’s loss)"
                        if n in best and np.isfinite(lru[n]) and lru[n] > 0 else "–" for n in sess) + " |")
    pd.DataFrame(rows_csv).to_csv(pathlib.Path(OUT_DIR) / "E5g_pressure_losses.csv", index=False)
    return "\n".join(out)


OUT_DIR = "experiments/E5-offload-timing/figures"


def pressure_main():
    import sys
    rows = sys.argv[1] if len(sys.argv) > 1 else "results/e5"
    df = load_rows(rows)
    txt = pressure_tables(df)
    pathlib.Path(OUT_DIR, "E5g_pressure_tables.md").write_text(txt)
    print(txt)
