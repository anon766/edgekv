"""E2c / fig13 -- the minimum number of edge sessions at which the device is contended, with
and without the instrument-data footprint (analytical model v3, docs/17-runner-plan.md M2b).

Reads the v3 sweep rows (results/e2c, one device x one footprint per job), and for each
(topology, device, regime, footprint) finds, on the plain LRU baseline:

  first_eviction_sessions   the smallest session count whose run evicted anything
  below95_sessions          the smallest session count whose hit rate fell under 95 %
  first_infeasible_sessions the smallest session count with a request that could not fit

and, for local spill (LRU-leaf+demote-local), the TTFT ratio to LRU at every session count,
to see whether its 4-5x advantage survives the edge DRAM holding buffers and analysis.

    python -m edgekv.analysis.contention_threshold --rows results/e2c --out experiments/E2-tier-sweep/figures

Outputs: contention_threshold_v3.csv (one row per group, thresholds), contention_curves_v3.csv
(one row per group x sessions) and fig13_contention_threshold_v3.png. Seed 0 unless more
seeds are present (then medians over seeds).
"""
from __future__ import annotations

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .e2_report import C, DEVICE_LABEL, LINK_LABEL, TOPO_LABEL, _frame, load_rows  # noqa: E402

FP_STYLE = {"none": ("-", "o", "no data footprint (v2: all memory is KV)"),
            "battery_measured": ("--", "s", "measured battery footprint (38 KB/cycle raw, 2 GB analysis)"),
            "battery_rich": (":", "^", "rich footprint (10-cycle raw retention, 6 GB analysis, 6 KB observations)")}
DEV_COLOR = {"a100_80g": C["blue"], "jetson_agx_64g": C["aqua"], "rtx3090_24g": C["orange"],
             "jetson_orin_8g": C["violet"], "l40s_48g": C["magenta"]}
HIT_FLOOR = 0.95
PLATEAU_DROP = 0.03      # "contended" = hit rate 3 points under the 1-3-session plateau (the trace's own
                         # first-request misses put the plateau at ~95.5 %, so an absolute 95 % line flickers)
TTFT_RISE = 1.5          # ... or mean TTFT 1.5x the plateau's


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    if "data_footprint" not in df:
        df["data_footprint"] = "none"
    if "device_kv_budget_from" not in df:
        df["device_kv_budget_from"] = "spec"
    d = df[(df.cost_model == "v2") & (df.edge_prefill_slowdown == 1.0) & (df.kv_bytes_scale == 1.0)]
    d = d.copy()
    d["footprint"] = d.data_footprint.map(lambda s: pathlib.Path(str(s)).stem if "/" in str(s) else str(s))
    return d


def curves(d: pd.DataFrame) -> pd.DataFrame:
    key = ["topology", "device", "device_kv_budget_from", "regime", "footprint", "policy", "sessions"]
    cols = ["hit_rate", "ttft_mean", "ttft_p95", "evictions", "blocked", "fast_capacity_bytes",
            "fast_reserved_bytes_end"]
    cols = [c for c in cols if c in d]
    g = d.groupby(key)[cols].median().reset_index()
    base = g[g.policy == "LRU-leaf"][key[:-1] + ["sessions", "ttft_mean", "hit_rate"]].drop(columns="policy") \
        .rename(columns={"ttft_mean": "lru_ttft_mean", "hit_rate": "lru_hit_rate"})
    g = g.merge(base, on=[k for k in key if k != "policy"], how="left")
    g["ttft_ratio_vs_lru"] = g.ttft_mean / g.lru_ttft_mean
    return g


def thresholds(cv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    key = ["topology", "device", "device_kv_budget_from", "regime", "footprint"]
    for k, grp in cv[cv.policy == "LRU-leaf"].groupby(key):
        grp = grp.sort_values("sessions")
        ev = grp[grp.evictions > 0].sessions
        lo = grp[grp.hit_rate < HIT_FLOOR].sessions
        bl = grp[grp.blocked > 0].sessions
        plateau = grp[grp.sessions <= 3]
        p_hit = float(plateau.hit_rate.median()) if len(plateau) else float("nan")
        p_ttft = float(plateau.ttft_mean.median()) if len(plateau) else float("nan")
        # sustained: the first session count from which every larger swept count stays under the line
        def sustained(mask):
            idx = [int(s_) for s_, m in zip(grp.sessions, mask) if m]
            for s_ in idx:
                if all(m for s2, m in zip(grp.sessions, mask) if s2 >= s_):
                    return s_
            return None
        rows.append(dict(zip(key, k), **{
            "sessions_swept": ",".join(str(int(s)) for s in grp.sessions),
            "plateau_hit_rate": p_hit, "plateau_ttft_mean": p_ttft,
            "first_eviction_sessions": int(ev.min()) if len(ev) else None,
            "contended_sessions": sustained(grp.hit_rate < p_hit - PLATEAU_DROP) if p_hit == p_hit else None,
            "ttft_rise_sessions": sustained(grp.ttft_mean > TTFT_RISE * p_ttft) if p_ttft == p_ttft else None,
            "below95_sessions": int(lo.min()) if len(lo) else None,
            "first_infeasible_sessions": int(bl.min()) if len(bl) else None,
            "hit_rate_at_max_sessions": float(grp.hit_rate.iloc[-1]),
            "fast_capacity_gb": float(grp.fast_capacity_bytes.iloc[-1]) / 1e9,
            "reserved_gb_at_end_max_sessions": float(grp.fast_reserved_bytes_end.iloc[-1]) / 1e9
            if "fast_reserved_bytes_end" in grp else 0.0,
        }))
    return pd.DataFrame(rows)


def fig13(cv: pd.DataFrame, th: pd.DataFrame, out: pathlib.Path, tag: str, link: str) -> None:
    # edge_cpu rows are kept in the CSVs but not drawn: that topology reuses the GPU device table
    # as DRAM capacity and the GPU prefill fit, so its curves duplicate edge_gpu's (seen 2026-10-13).
    topos = [t for t in ("edge_gpu",) if t in set(cv.topology)]
    if not topos:
        return
    devs = [x for x in DEV_COLOR if x in set(cv.device)]
    fps = [f for f in FP_STYLE if f in set(cv.footprint)]
    fig, axes = plt.subplots(len(topos), 3, figsize=(14.5, 4.6 * len(topos)), squeeze=False)
    for i, topo in enumerate(topos):
        c = cv[(cv.topology == topo)]
        sess = sorted(c.sessions.unique())
        x = {s: j for j, s in enumerate(sess)}
        # (a) LRU hit rate vs sessions
        ax = axes[i][0]
        for dev in devs:
            for fp in fps:
                r = c[(c.policy == "LRU-leaf") & (c.device == dev) & (c.footprint == fp)] \
                    .groupby("sessions").hit_rate.median().reindex(sess)
                if r.notna().sum() == 0:
                    continue
                ls, mk, _ = FP_STYLE[fp]
                ax.plot([x[s] for s in sess], 100 * r.values, ls, marker=mk, ms=4, lw=1.7,
                        color=DEV_COLOR[dev], label=DEVICE_LABEL.get(dev, dev) if fp == fps[0] else None)
        ax.axhline(100 * HIT_FLOOR, color=C["ink2"], lw=1, ls=":")
        ax.text(0.2, 100 * HIT_FLOOR + 0.8, f"{100*HIT_FLOOR:.0f} %; the 1–3-session plateau is the trace's own first-request misses", fontsize=6.8, color=C["ink2"])
        ax.set_title(f"{'GPU' if topo == 'edge_gpu' else 'CPU'} edge: plain LRU hit rate vs sessions", loc="left")
        ax.set_ylabel("hit rate (% of needed KV blocks found on the device)")
        ax.set_ylim(0, 101)
        ax.legend(title="device (colour); line style = footprint, see right", fontsize=7, title_fontsize=7.5, loc="lower left")
        # (b) local spill ratio vs sessions
        ax = axes[i][1]
        for dev in devs:
            for fp in fps:
                r = c[(c.policy == "LRU-leaf+demote-local") & (c.device == dev) & (c.footprint == fp)] \
                    .groupby("sessions").ttft_ratio_vs_lru.median().reindex(sess)
                if r.notna().sum() == 0:
                    continue
                ls, mk, _ = FP_STYLE[fp]
                ax.plot([x[s] for s in sess], r.values, ls, marker=mk, ms=4, lw=1.7, color=DEV_COLOR[dev])
        ax.axhline(1, color=C["ink2"], lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_title("Local spill (evict to edge DRAM/NVMe) vs LRU", loc="left")
        ax.set_ylabel("TTFT ratio: local spill ÷ LRU-leaf\n(log; <1 faster, >1 slower)")
        # (c) thresholds
        ax = axes[i][2]
        t = th[th.topology == topo]
        xs = np.arange(len(devs))
        width = 0.8 / max(1, len(fps))
        for j, fp in enumerate(fps):
            vals, errs = [], []
            for dev in devs:
                tt = t[(t.device == dev) & (t.footprint == fp)]
                v = tt.contended_sessions.dropna()
                vals.append(float(v.median()) if len(v) else np.nan)
                e = tt.first_eviction_sessions.dropna()
                errs.append(float(e.median()) if len(e) else np.nan)
            ls, mk, lab = FP_STYLE[fp]
            ax.bar(xs + (j - (len(fps) - 1) / 2) * width, vals, width, color=[DEV_COLOR[d] for d in devs],
                   alpha=0.35 + 0.3 * j, edgecolor=C["ink"], lw=0.6, label=lab)
            ax.scatter(xs + (j - (len(fps) - 1) / 2) * width, errs, marker=mk, color=C["ink"], s=22, zorder=3)
        ax.set_xticks(xs, [DEVICE_LABEL.get(d, d).split(" (")[0] for d in devs], fontsize=7.5)
        ax.set_ylabel("sessions at which contention starts\n(bar: hit rate 3 pt under the 1–3-session plateau, sustained;\nmarker: first eviction)")
        ax.set_title("Minimum sessions for contention, by footprint", loc="left")
        ax.legend(title="bars/markers per footprint", fontsize=6.5, title_fontsize=7, loc="upper right")
        for ax in axes[i][:2]:
            ax.set_xticks(list(x.values()), [str(int(s)) for s in sess], fontsize=7)
            ax.set_xlabel("concurrent agent sessions on the edge node (one per cycler channel)")
    fig.tight_layout()
    regs = sorted(cv.regime.unique())
    _frame(fig, "Where contention starts once the instrument data shares the edge's memory (model v3)",
           f"{' / '.join(TOPO_LABEL.get(t, t) for t in topos)}; {LINK_LABEL.get(link, link).replace(chr(10), ' ')} link; "
           f"seed 0; median over regimes {', '.join(regs)}. Sessions 1-120 at fixed arrival window. Line style / bar "
           f"shade = footprint: solid/light = none (v2), dashed/mid = measured battery footprint (38 KB raw per cycle "
           f"per channel, Qdlin feature store, 2 GB analysis working set in edge DRAM), dotted/dark = rich footprint. "
           f"A GPU edge only loses HBM to the serving stack itself (measured separately); the CPU edge serves from the "
           f"same DRAM that holds the buffers, so the threshold moves there first.",
           top=1.0)
    fig.savefig(out / f"fig13_contention_threshold_{tag}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", nargs="+", default=["results/e2c"])
    ap.add_argument("--out", default="experiments/E2-tier-sweep/figures")
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--link", default="campus_wan_phoenix")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_rows(a.rows)
    if df.empty:
        raise SystemExit("no rows")
    d = prepare(df)
    d = d[d.link == a.link]
    cv = curves(d)
    th = thresholds(cv)
    cv.to_csv(out / f"contention_curves_{a.tag}.csv", index=False)
    th.to_csv(out / f"contention_threshold_{a.tag}.csv", index=False)
    fig13(cv, th, out, a.tag, a.link)
    cols = ["topology", "device", "regime", "footprint", "first_eviction_sessions", "contended_sessions",
            "ttft_rise_sessions", "below95_sessions", "first_infeasible_sessions", "hit_rate_at_max_sessions"]
    print(th[cols].to_string(index=False))
    print(f"\nwrote {out}/contention_threshold_{a.tag}.csv, contention_curves_{a.tag}.csv, fig13_contention_threshold_{a.tag}.png")


if __name__ == "__main__":
    main()
