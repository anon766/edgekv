"""E2b CacheScout-proxy figure and tables (result.md §5b.12).

    python -m edgekv.analysis.cachescout_report --rows results/e2b --out experiments/E2-tier-sweep/figures

Reads the e2b-cachescout rows (policies survival-score*, with LRU-leaf as the base) and writes
  cachescout_proxy_<tag>.csv     TTFT ratio vs LRU-leaf and link bytes per (topology, device, link, regime, sessions, policy)
  cachescout_learner_<tag>.csv   the learned-prefetch tallies (early / late / none, median abs error) per cell
  fig14_cachescout_proxy_<tag>.png
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .e2_report import C, DEVICE_LABEL, LINK_LABEL, LINK_ORDER, REGIMES, REGIME_LABEL, _frame, load_rows  # noqa: E402

PROXIES = {
    "survival-score": ("eviction score only (drop)", C["blue"], "o"),
    "survival-score+local": ("score + spill to local DRAM/NVMe, no prefetch", C["aqua"], "s"),
    "survival-score+local+learned-prefetch": ("score + local spill + learned prefetch", C["green"], "^"),
    "survival-score+demote+learned-prefetch": ("score + spill across the link + learned prefetch", C["orange"], "D"),
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.cost_model == "v2") & (df.edge_prefill_slowdown == 1.0) & (df.kv_bytes_scale == 1.0)
           & (df.arrival_window_s == 7200.0) & (df.data_footprint == "none")].copy()
    d = d[d.policy.isin(list(PROXIES) + ["LRU-leaf"])]
    return d


def ratios(d: pd.DataFrame) -> pd.DataFrame:
    key = ["topology", "device", "link", "regime", "sessions", "seed"]
    base = d[d.policy == "LRU-leaf"][key + ["ttft_mean", "hit_rate", "link_bytes"]].rename(
        columns={"ttft_mean": "lru_ttft_mean", "hit_rate": "lru_hit_rate", "link_bytes": "lru_link_bytes"})
    m = d[d.policy != "LRU-leaf"].merge(base, on=key)
    m["ttft_ratio"] = m.ttft_mean / m.lru_ttft_mean
    m["hit_delta_pts"] = 100 * (m.hit_rate - m.lru_hit_rate)
    return m


def learner(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in d[d.policy.str.contains("learned-prefetch")].iterrows():
        ps = r.get("policy_stats")
        if isinstance(ps, str):
            try:
                ps = json.loads(ps)
            except json.JSONDecodeError:
                ps = None
        if not isinstance(ps, dict):
            continue
        rows.append({k: r[k] for k in ("topology", "device", "link", "regime", "sessions", "seed", "policy")} | ps)
    return pd.DataFrame(rows)


def fig14(m: pd.DataFrame, lr: pd.DataFrame, out: pathlib.Path, tag: str) -> None:
    devs = [x for x in ("a100_80g", "jetson_agx_64g", "rtx3090_24g") if x in set(m.device)]
    links = [x for x in LINK_ORDER if x in set(m.link) and x != "none"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    # (a) ratio vs LRU per regime at the measured link, 120 sessions, edge_gpu, by proxy (device = subplots? use device markers)
    ax = axes[0][0]
    e = m[(m.topology == "edge_gpu") & (m.link == "campus_wan_phoenix") & (m.sessions == m.sessions.max())]
    x = np.arange(len(REGIMES))
    w = 0.8 / max(1, len(PROXIES))
    for j, (pol, (desc, col, mk)) in enumerate(PROXIES.items()):
        for di, dev in enumerate(devs):
            s = e[(e.policy == pol) & (e.device == dev)].groupby("regime").ttft_ratio.median().reindex(REGIMES)
            ax.scatter(x + (j - 1.5) * w, s.values, color=col, marker=mk, s=28 + 18 * di, alpha=0.55 + 0.15 * di,
                       label=desc if di == 0 else None, edgecolor=C["ink"], lw=0.4)
    ax.axhline(1, color=C["ink2"], lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=7.5)
    ax.set_ylabel("mean TTFT ÷ LRU-leaf (log; <1 faster, >1 slower)")
    ax.set_title(f"Edge GPU, measured 75 Mb/s link, {int(m.sessions.max())} sessions (marker size = device: small A100, mid AGX, large 3090)", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", title="proxy variant", title_fontsize=7.5)
    # (b) ratio vs link, lab_slow, 120 sessions
    ax = axes[0][1]
    e2 = m[(m.topology == "edge_gpu") & (m.regime == "lab_slow") & (m.sessions == m.sessions.max())]
    xl = np.arange(len(links))
    for j, (pol, (desc, col, mk)) in enumerate(PROXIES.items()):
        for di, dev in enumerate(devs):
            s = e2[(e2.policy == pol) & (e2.device == dev)].groupby("link").ttft_ratio.median().reindex(links)
            ax.plot(xl, s.values, "-", marker=mk, color=col, lw=1.2 + 0.5 * di, ms=5, alpha=0.6 + 0.13 * di)
    ax.axhline(1, color=C["ink2"], lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_xticks(xl, [LINK_LABEL[l] for l in links], fontsize=7.5)
    ax.set_ylabel("mean TTFT ÷ LRU-leaf (log)")
    ax.set_title("Lab-slow regime vs link speed (line width = device)", loc="left", fontsize=9)
    # (c) hit-rate delta in server_only (the control) and edge, by proxy and device
    ax = axes[1][0]
    g = m.groupby(["topology", "device", "policy"]).hit_delta_pts.median().reset_index()
    cats = [(t, d) for t in ("server_only", "edge_gpu") for d in devs if ((g.topology == t) & (g.device == d)).any()]
    xc = np.arange(len(cats))
    for j, (pol, (desc, col, mk)) in enumerate(PROXIES.items()):
        vals = [g[(g.topology == t) & (g.device == d) & (g.policy == pol)].hit_delta_pts.median() for t, d in cats]
        ax.bar(xc + (j - 1.5) * w, vals, w, color=col, alpha=0.85, label=desc)
    ax.axhline(0, color=C["ink2"], lw=1)
    ax.set_xticks(xc, [f"{'datacenter' if t == 'server_only' else 'edge GPU'}\n{DEVICE_LABEL[d].split(' (')[0]}" for t, d in cats], fontsize=7)
    ax.set_ylabel("hit rate − LRU-leaf (percentage points; median over links, regimes, sessions)")
    ax.set_title("Control (datacenter) and edge: does the score beat recency?", loc="left", fontsize=9)
    # (d) learner behaviour
    ax = axes[1][1]
    if len(lr):
        l2 = lr[(lr.topology == "edge_gpu")]
        tot = l2[["pf_early", "pf_late", "pf_none"]].sum()
        reg = l2.groupby("regime")[["pf_early", "pf_late", "pf_none"]].sum().reindex(REGIMES).fillna(0)
        bottom = np.zeros(len(REGIMES))
        for col_name, col, lab in (("pf_early", C["aqua"], "predicted too early (prefetch issued, return came later)"),
                                   ("pf_late", C["orange"], "predicted too late (return before the prefetch)"),
                                   ("pf_none", C["ink2"], "no prediction yet (nothing learned)")):
            v = reg[col_name].values
            ax.bar(x, v, bottom=bottom, color=col, alpha=0.85, label=lab)
            bottom += v
        ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=7.5)
        ax.set_ylabel("stalls (count, summed over cells)")
        med = l2.pf_abs_err_median_s.median() if "pf_abs_err_median_s" in l2 else float("nan")
        ax.set_title(f"What the learned return-time predictor did (median |error| {med:.0f} s)", loc="left", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    else:
        ax.text(0.5, 0.5, "no policy_stats in rows", ha="center", transform=ax.transAxes)
    fig.tight_layout()
    _frame(fig, "CacheScout's mechanism as a proxy: survival-scored eviction and learned-time prefetch on the edge",
           "Mechanism proxy, NOT CacheScout (code unreleased): eviction prefers the session least likely to return soon (survival × recency × size, "
           "learned online from the gaps seen so far), and a stalled session's spilled KV is fetched back at its learned median return time. "
           "The multi-agent handoff and anchor sharing the paper exploits do not exist on this single-agent trace. Seed 0, cost model v2, "
           "AgentX trace retimed per regime. A ratio below 1 means the proxy's mean time-to-first-token beat plain LRU.", top=1.0)
    fig.savefig(out / f"fig14_cachescout_proxy_{tag}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", nargs="+", default=["results/e2b"])
    ap.add_argument("--out", default="experiments/E2-tier-sweep/figures")
    ap.add_argument("--tag", default="v2")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_rows(a.rows)
    if "policy_stats" not in df:
        df["policy_stats"] = None
    d = prepare(df)
    m = ratios(d)
    lr = learner(d)
    m.to_csv(out / f"cachescout_proxy_{a.tag}.csv", index=False)
    lr.to_csv(out / f"cachescout_learner_{a.tag}.csv", index=False)
    fig14(m, lr, out, a.tag)
    summ = m.groupby(["topology", "device", "link", "sessions", "policy"]).agg(ttft_ratio=("ttft_ratio", "median"), hit_delta_pts=("hit_delta_pts", "median"), link_tb=("link_bytes", lambda s: s.median() / 1e12)).reset_index()
    print(summ[summ.link.isin(["campus_wan_phoenix", "none"])].to_string(index=False))
    print(f"wrote {out}/cachescout_proxy_{a.tag}.csv, cachescout_learner_{a.tag}.csv, fig14_cachescout_proxy_{a.tag}.png")


if __name__ == "__main__":
    main()
