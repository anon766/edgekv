"""E2 analysis: tables and figures from tier-sweep rows (results/e2, results/e2b).

    python -m edgekv.analysis.e2_report --rows results/e2 --out experiments/E2-tier-sweep/figures --tag v1
    python -m edgekv.analysis.e2_report --rows results/e2b --out experiments/E2-tier-sweep/figures --tag v2

Every number in experiments/E2-tier-sweep/result.md and docs/12-problem-statement.md
comes out of this module, from rows that carry their own parameters (CLAUDE.md rule 3).
Nothing here decides a verdict; it aggregates, classifies by a stated rule, and draws.

WHAT "LOSES TO LRU" MEANS HERE (the definition docs/11-handoff-e2-sweep.md asked us
to agree on before drawing the phase diagram):

    For a cell (topology, device, link, regime, sessions), a policy LOSES to LRU-leaf
    if its mean TTFT is higher than LRU-leaf's in every seed -- i.e. the policy's
    minimum over seeds exceeds LRU-leaf's maximum over seeds -- and BEATS it if its
    maximum is below LRU-leaf's minimum. Anything else is SAME. With one seed this
    degenerates to a 2% ratio band.

Mean TTFT is the headline because it is what a user of the lab agent waits for in
total; p95 is reported alongside because the hypothesis is about tail behaviour at
long stalls. Hit rate is NOT comparable across policies that keep a slow tier
(a hit in server DRAM still costs a fetch), so it is reported but never ranked.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reference categorical palette (dataviz skill), fixed slot order.
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "green": "#008300", "violet": "#4a3aa7", "red": "#e34948",
     "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8984", "grid": "#e6e5e1",
     "surface": "#fcfcfb"}
POLICY_COLOR = {
    "LRU-leaf": C["ink2"],
    "LRU-leaf+demote": C["orange"],
    "Belady-leaf (offline)": C["blue"],
    "LRU-leaf+demote-local": C["aqua"],
    "LRU-leaf+cost-aware": C["violet"],
    "stall-offload(300s)": C["red"],
    "stall-offload(60s)": C["magenta"],
    "stall-offload(amortised×2,JIT-prefetch)": C["yellow"],
    "stall-offload(amortised×2)": C["green"],
}
POLICY_SHORT = {
    "LRU-leaf": "LRU-leaf (drop+recompute)",
    "LRU-leaf+demote": "LRU+demote (offload)",
    "Belady-leaf (offline)": "Belady-leaf (offline, drop)",
    "LRU-leaf+demote-local": "LRU+demote-local",
    "LRU-leaf+cost-aware": "LRU+cost-aware",
    "stall-offload(300s)": "stall-offload(300 s)",
    "stall-offload(60s)": "stall-offload(60 s)",
    "stall-offload(amortised×2,JIT-prefetch)": "stall-offload (amortised, JIT prefetch)",
    "stall-offload(amortised×2)": "stall-offload (amortised)",
}
REGIMES = ["coding", "lab_fast", "lab_mid", "lab_slow", "lab_mixed"]
REGIME_LABEL = {"coding": "coding\n(as traced)", "lab_fast": "lab_fast\n30–120 s",
                "lab_mid": "lab_mid\n2–20 min", "lab_slow": "lab_slow\n20 min–4 h",
                "lab_mixed": "lab_mixed"}
DEVICES = ["jetson_orin_8g", "rtx3090_24g", "jetson_agx_64g", "a100_80g"]
DEVICE_LABEL = {"jetson_orin_8g": "Jetson Orin 8 GB (4 GB KV)",
                "rtx3090_24g": "RTX 3090 24 GB (8 GB KV)",
                "jetson_agx_64g": "Jetson AGX Orin 64 GB (40 GB KV)",
                "a100_80g": "A100 80 GB (64 GB KV)"}
LINK_ORDER = ["constrained_10m", "campus_wan_phoenix", "campus_wan_ice", "constrained_100m",
              "cloud_wan", "lan_1g", "none"]
LINK_LABEL = {"constrained_10m": "10 Mb/s\n(cellular)", "campus_wan_phoenix": "75 Mb/s\n(measured)",
              "campus_wan_ice": "79 Mb/s\n(measured ICE)", "constrained_100m": "100 Mb/s",
              "cloud_wan": "500 Mb/s\n(cloud)", "lan_1g": "1 Gb/s\n(LAN)",
              "none": "local DRAM\n(server_only)"}
CELL = ["topology", "device", "link", "regime", "policy", "sessions"]
# Every field that changes the simulated system. Missing one here makes
# drop_duplicates() treat two different cells as one and keep whichever file sorted
# last -- which is how the arrival-window rows silently displaced the amortised
# stall-offload cells until 2026-10-12.
OPT = ["cost_model", "edge_prefill_slowdown", "kv_bytes_scale", "arrival_window_s", "edge_nvme_bytes"]
DEFAULT_EDGE_NVME = 1e12   # the literal every row before 2026-10-12 was produced under

plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
    "axes.edgecolor": C["grid"], "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": C["ink"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
    "ytick.color": C["ink2"], "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
    "legend.fontsize": 8, "savefig.dpi": 160, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------ loading
def load_rows(paths) -> pd.DataFrame:
    rows = []
    for p in paths:
        p = pathlib.Path(p)
        files = sorted(p.glob("sweep_*seed*.jsonl")) if p.is_dir() else [p]
        for f in files:
            with f.open() as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
    df = pd.DataFrame(rows)
    for k, v in (("cost_model", "legacy"), ("edge_prefill_slowdown", 1.0), ("kv_bytes_scale", 1.0),
                 ("arrival_window_s", 7200.0), ("edge_nvme_bytes", DEFAULT_EDGE_NVME),
                 ("evict_wait_seconds", 0.0), ("link_queue_wait_seconds", 0.0),
                 ("ttft_p99", np.nan), ("link_backlog_max_s", 0.0), ("oracle_stalls", False)):
        if k not in df:
            df[k] = v
        df[k] = df[k].fillna(v) if k != "ttft_p99" else df[k]
    df["blocked_frac"] = df["blocked"] / df["n_requests"]
    df["recompute_share"] = df["recompute_seconds"] / (
        df["recompute_seconds"] + df["transfer_seconds"] + df["evict_wait_seconds"]).replace(0, np.nan)
    # drop exact duplicate cells (a resumed job may have re-run a cut-off row)
    df = df.drop_duplicates(subset=CELL + OPT + ["seed"], keep="last")
    return df


METRICS = ["hit_rate", "ttft_mean", "ttft_p50", "ttft_p95", "ttft_p99", "recompute_seconds",
           "transfer_seconds", "evict_wait_seconds", "link_queue_wait_seconds", "link_bytes",
           "blocked_frac", "evictions", "demotions", "promotions", "recompute_share",
           "link_backlog_max_s", "idle_hbm_byte_seconds"]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean / min / max over seeds per cell."""
    g = df.groupby(CELL + OPT, dropna=False)
    agg = g[METRICS].agg(["mean", "min", "max"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = g["seed"].nunique()
    return agg.reset_index()


def classify(agg: pd.DataFrame, baseline="LRU-leaf", metric="ttft_mean") -> pd.DataFrame:
    """Join each policy cell to its LRU-leaf cell and label loses/same/beats."""
    key = ["topology", "device", "link", "regime", "sessions"] + OPT
    base = agg[agg.policy == baseline][key + [f"{metric}_mean", f"{metric}_min", f"{metric}_max"]]
    base = base.rename(columns={f"{metric}_mean": "base_mean", f"{metric}_min": "base_min",
                                f"{metric}_max": "base_max"})
    m = agg.merge(base, on=key, how="inner")
    m["ratio"] = m[f"{metric}_mean"] / m["base_mean"]
    single = m["n_seeds"] <= 1
    loses = np.where(single, m["ratio"] > 1.02, m[f"{metric}_min"] > m["base_max"])
    beats = np.where(single, m["ratio"] < 0.98, m[f"{metric}_max"] < m["base_min"])
    m["verdict"] = np.select([loses, beats], ["loses", "beats"], default="same")
    return m


# ------------------------------------------------------------------ tables
def write_tables(df, agg, cls, out: pathlib.Path, tag: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / f"cells_{tag}.csv", index=False)
    cls.to_csv(out / f"verdicts_{tag}.csv", index=False)
    info = {}

    # Baseline: LRU-leaf, server_only, every device x sessions x regime
    b = agg[(agg.policy == "LRU-leaf") & (agg.topology == "server_only")]
    cols = ["device", "sessions", "regime", "hit_rate_mean", "ttft_mean_mean", "ttft_p95_mean",
            "blocked_frac_mean", "recompute_seconds_mean", "n_seeds"]
    b[cols].sort_values(["device", "sessions", "regime"]).to_csv(out / f"baseline_{tag}.csv", index=False)

    # Seed spread, feasible devices
    sp = df[(df.n_seeds if "n_seeds" in df else True)] if False else df
    feas = sp[sp.device.isin(["jetson_agx_64g", "a100_80g"])]
    rng = feas.groupby(CELL + OPT)["hit_rate"].agg(lambda s: 100 * (s.max() - s.min()))
    rng2 = feas.groupby(CELL + OPT)["ttft_mean"].agg(lambda s: (s.max() - s.min()) / max(s.mean(), 1e-9))
    info["seed_hit_range_pt"] = {"median": float(rng.median()), "p90": float(rng.quantile(0.9)),
                                 "max": float(rng.max())}
    info["seed_ttft_relrange"] = {"median": float(rng2.median()), "p90": float(rng2.quantile(0.9)),
                                  "max": float(rng2.max())}

    # Verdict counts per policy x topology
    vc = cls.groupby(["policy", "topology", "verdict"]).size().unstack(fill_value=0)
    vc.to_csv(out / f"verdict_counts_{tag}.csv")
    info["verdict_counts"] = {f"{p}|{t}": r.to_dict() for (p, t), r in vc.iterrows()}

    # Link-obliviousness: link bytes per link for each policy (edge_gpu, 120 sessions, a100)
    lo = agg[(agg.topology == "edge_gpu") & (agg.device == "a100_80g") & (agg.sessions == 120)]
    lo.pivot_table(index=["regime", "policy"], columns="link", values="link_bytes_mean").to_csv(
        out / f"link_bytes_by_link_{tag}.csv")
    (out / f"summary_{tag}.json").write_text(json.dumps(info, indent=2))
    return info


# ------------------------------------------------------------------ figures
def fig_baseline(agg, out, tag):
    """LRU-leaf hit rate and mean TTFT vs tool-call regime, per device (server_only, 120 sessions)."""
    b = agg[(agg.policy == "LRU-leaf") & (agg.topology == "server_only") & (agg.sessions == 120)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    colors = [C["yellow"], C["orange"], C["aqua"], C["blue"]]
    x = np.arange(len(REGIMES))
    for ax, metric, lab in ((axes[0], "hit_rate", "LRU-leaf block hit rate"),
                            (axes[1], "ttft_mean", "LRU-leaf mean TTFT (s)")):
        scale = 100 if metric == "hit_rate" else 1
        for dev, col in zip(DEVICES, colors):
            d = b[b.device == dev].set_index("regime").reindex(REGIMES)
            y = d[f"{metric}_mean"].values * scale
            lo = d[f"{metric}_min"].values * scale
            hi = d[f"{metric}_max"].values * scale
            ax.plot(x, y, "-o", color=col, lw=2, ms=5, label=DEVICE_LABEL[dev])
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=8)
        ax.set_title(lab, loc="left")
        if metric == "hit_rate":
            ax.set_ylim(0, 100)
            ax.set_ylabel("% of referenced blocks hit")
        else:
            ax.set_ylabel("seconds")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=2)
    fig.suptitle("Baseline: plain LRU-leaf vs tool-call duration — server_only, 120 sessions, "
                 "AgentX trace, Qwen2.5-7B KV geometry (band = seed range)", x=0.01, ha="left", fontsize=10)
    fig.savefig(out / f"fig1_baseline_regime_{tag}.png")
    plt.close(fig)


def fig_gap_to_oracle(agg, out, tag):
    """Gap between LRU-leaf and the offline drop-only oracle, hit-rate points and TTFT ratio."""
    b = agg[(agg.topology == "server_only") & (agg.sessions == 120)]
    lru = b[b.policy == "LRU-leaf"].set_index(["device", "regime"])
    bel = b[b.policy == "Belady-leaf (offline)"].set_index(["device", "regime"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    colors = [C["yellow"], C["orange"], C["aqua"], C["blue"]]
    x = np.arange(len(REGIMES))
    w = 0.2
    for i, (dev, col) in enumerate(zip(DEVICES, colors)):
        gap_pts = [100 * (bel.loc[(dev, r), "hit_rate_mean"] - lru.loc[(dev, r), "hit_rate_mean"])
                   if (dev, r) in bel.index else np.nan for r in REGIMES]
        ttft_ratio = [lru.loc[(dev, r), "ttft_mean_mean"] / bel.loc[(dev, r), "ttft_mean_mean"]
                      if (dev, r) in bel.index else np.nan for r in REGIMES]
        axes[0].bar(x + (i - 1.5) * w, gap_pts, w * 0.9, color=col, label=DEVICE_LABEL[dev])
        axes[1].bar(x + (i - 1.5) * w, ttft_ratio, w * 0.9, color=col)
    axes[0].set_title("Hit-rate headroom: Belady-leaf − LRU-leaf (points)", loc="left")
    axes[0].set_ylabel("percentage points")
    axes[1].set_title("TTFT headroom: LRU-leaf ÷ Belady-leaf", loc="left")
    axes[1].set_ylabel("ratio (1 = no headroom)")
    axes[1].axhline(1, color=C["muted"], lw=1)
    for ax in axes:
        ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=8)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=2)
    fig.suptitle("Gap to the offline oracle grows with tool-call duration — server_only, 120 sessions "
                 "(oracle = Belady over the 256 LRU-most leaves, drop-only)", x=0.01, ha="left", fontsize=10)
    fig.savefig(out / f"fig2_gap_to_oracle_{tag}.png")
    plt.close(fig)


def fig_phase(cls, out, tag, policy, devices=("jetson_agx_64g", "a100_80g"), sessions=120,
              topology="edge_gpu", title_note=""):
    """Phase diagram: log2(policy TTFT / LRU-leaf TTFT) over link x regime, one panel per device.
    Diverging: blue = beats LRU, grey = same, orange/red = loses."""
    d = cls[(cls.policy == policy) & (cls.sessions == sessions) & (cls.device.isin(devices))]
    d = d[(d.topology == topology) | (d.topology == "server_only")]
    links = [l for l in LINK_ORDER if l in set(d.link)]
    fig, axes = plt.subplots(1, len(devices), figsize=(2.1 + 1.25 * len(links) * len(devices), 3.6),
                             squeeze=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", [C["blue"], "#f1f0ec", C["orange"], C["red"]], N=256)
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=4)
    for ax, dev in zip(axes[0], devices):
        dd = d[d.device == dev]
        M = np.full((len(REGIMES), len(links)), np.nan)
        V = np.full((len(REGIMES), len(links)), "", dtype=object)
        for i, r in enumerate(REGIMES):
            for j, l in enumerate(links):
                c = dd[(dd.regime == r) & (dd.link == l)]
                if len(c):
                    M[i, j] = np.log2(c.ratio.iloc[0])
                    V[i, j] = c.verdict.iloc[0]
        ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(REGIMES)):
            for j in range(len(links)):
                if np.isnan(M[i, j]):
                    continue
                ratio = 2 ** M[i, j]
                txt = f"{ratio:.2f}×" if ratio < 10 else f"{ratio:.0f}×"
                mark = {"loses": "▼", "beats": "▲", "same": "="}[V[i, j]]
                ax.text(j, i, f"{txt}\n{mark}", ha="center", va="center", fontsize=7.5,
                        color=C["ink"] if abs(M[i, j]) < 2.2 else "white")
        ax.set_xticks(range(len(links)), [LINK_LABEL.get(l, l) for l in links], fontsize=7.5)
        ax.set_yticks(range(len(REGIMES)), [r for r in REGIMES], fontsize=8)
        ax.set_title(DEVICE_LABEL[dev], loc="left")
        ax.grid(False)
    fig.suptitle(f"{POLICY_SHORT.get(policy, policy)} vs LRU-leaf: mean-TTFT ratio over link × tool-call "
                 f"regime ({topology}, {sessions} sessions). ▼ loses in every seed, ▲ beats in every "
                 f"seed, = overlapping seeds{title_note}", x=0.01, ha="left", fontsize=9.5)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", policy.replace("+", "_")).strip("_")
    fig.savefig(out / f"fig3_phase_{safe}_{topology}_{sessions}s_{tag}.png")
    plt.close(fig)


def fig_cost_decomposition(agg, out, tag, device="a100_80g", sessions=120, topology="edge_gpu",
                           links=None, regime="lab_mid"):
    """Where a request's TTFT goes (recompute / fetch / write-back wait), per policy and
    link, for one device and regime. Stacked on a linear axis when the spread is under
    ~50x; otherwise one log-scale bar per policy, coloured by its DOMINANT component,
    with the components' shares in the label -- a log-stacked bar lies about shares."""
    d = agg[(agg.device == device) & (agg.sessions == sessions) & (agg.regime == regime)
            & (agg.topology.isin([topology, "server_only"]))]
    if d.empty:
        return
    links = links or [l for l in LINK_ORDER if l in set(d.link)]
    pols = [p for p in POLICY_COLOR if p in set(d.policy)]
    parts = [("recompute_seconds_mean", "prefill (recompute)", C["blue"]),
             ("transfer_seconds_mean", "fetch (promotion)", C["orange"]),
             ("evict_wait_seconds_mean", "write-back wait", C["red"])]
    n_req = d["n_requests"].iloc[0] if "n_requests" in d else 1
    totals = d["ttft_mean_mean"]
    wide = totals.max() / max(totals[totals > 0].min(), 1e-9) > 50
    fig, axes = plt.subplots(1, len(links), figsize=(1.6 + 1.9 * len(links), 3.8), sharey=True,
                             squeeze=False)
    for ax, l in zip(axes[0], links):
        dl = d[d.link == l].set_index("policy").reindex(pols)
        vals = np.array([[dl[col].iloc[i] / n_req if not np.isnan(dl[col].iloc[i]) else 0.0
                          for col, _, _ in parts] for i in range(len(pols))])
        tot = vals.sum(axis=1)
        if not wide:
            bottom = np.zeros(len(pols))
            for j, (col, lab, colr) in enumerate(parts):
                ax.bar(range(len(pols)), vals[:, j], 0.7, bottom=bottom, color=colr, label=lab,
                       edgecolor=C["surface"], linewidth=1)
                bottom += vals[:, j]
            for i in range(len(pols)):
                ax.text(i, tot[i], f"{tot[i]:.1f}", ha="center", va="bottom", fontsize=7, color=C["ink2"])
        else:
            dom = vals.argmax(axis=1)
            cols = [parts[k][2] for k in dom]
            ax.bar(range(len(pols)), np.maximum(tot, 1e-3), 0.7, color=cols, edgecolor=C["surface"], linewidth=1)
            ax.set_yscale("log")
            for i in range(len(pols)):
                if tot[i] <= 0:
                    continue
                share = 100 * vals[i, dom[i]] / tot[i]
                txt = f"{tot[i]:.1f}" if tot[i] < 100 else f"{tot[i]:,.0f}"
                ax.text(i, tot[i] * 1.15, f"{txt} s\n{share:.0f}%", ha="center", va="bottom", fontsize=6.5,
                        color=C["ink2"])
            if ax is axes[0][0]:
                for _, lab, colr in parts:
                    ax.bar([0], [0], color=colr, label=f"dominated by {lab}")
        ax.set_xticks(range(len(pols)), [POLICY_SHORT.get(p, p).replace(" (", "\n(") for p in pols],
                      rotation=90, fontsize=7)
        ax.set_title(LINK_LABEL.get(l, l).replace("\n", " "), loc="left", fontsize=9, pad=4)
    axes[0][0].set_ylabel("mean TTFT per request (s)" + (", log" if wide else ""))
    if wide:
        axes[0][0].set_ylim(bottom=0.1, top=totals.max() * 8)
    axes[0][0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.75), ncol=3, fontsize=7)
    fig.suptitle(f"Where TTFT goes — {DEVICE_LABEL[device]}, {regime}, {sessions} sessions, {topology}"
                 + ("   (log scale; label = total and the dominant component's share)" if wide else ""),
                 x=0.01, y=1.02, ha="left", fontsize=10)
    fig.savefig(out / f"fig4_cost_decomp_{device}_{regime}_{tag}.png")
    plt.close(fig)


def fig_infeasibility(agg, out, tag):
    b = agg[(agg.policy == "LRU-leaf") & (agg.topology == "server_only") & (agg.regime == "coding")]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    for i, s in enumerate((40, 120)):
        d = b[b.sessions == s].set_index("device").reindex(DEVICES)
        ax.bar(np.arange(len(DEVICES)) + (i - 0.5) * 0.36, 100 * d["blocked_frac_mean"], 0.34,
               color=[C["yellow"], C["blue"]][i], label=f"{s} sessions")
    ax.set_xticks(range(len(DEVICES)), [DEVICE_LABEL[d].replace(" (", "\n(") for d in DEVICES], fontsize=8)
    ax.set_ylabel("% of requests whose KV\ncannot fit the device at all")
    ax.set_title("Infeasibility: a single request's KV exceeds the device budget", loc="left")
    ax.legend()
    fig.savefig(out / f"fig5_infeasibility_{tag}.png")
    plt.close(fig)


def fig_idle_kv(agg, out, tag, topology="server_only", sessions=120):
    """Share of fast-tier byte-seconds held by sessions mid-stall, by stall length."""
    cols = [c for c in agg.columns if c.startswith("stall_held_bs_") and c.endswith("_mean")]
    if not cols:
        return
    d = agg[(agg.policy == "LRU-leaf") & (agg.topology == topology) & (agg.sessions == sessions)]
    if topology != "server_only":
        # LRU-leaf never touches the link, so any one link profile is representative
        d = d[d.link == sorted(set(d.link))[0]] if len(d) else d
    if d.empty:
        return
    fig, axes = plt.subplots(1, len(DEVICES), figsize=(10, 3), sharey=True)
    buckets = ["lt10s", "10s_5m", "5m_1h", "gt1h"]
    blabel = {"lt10s": "< 10 s", "10s_5m": "10 s – 5 min", "5m_1h": "5 min – 1 h", "gt1h": "> 1 h"}
    bcol = [C["blue"], C["aqua"], C["orange"], C["red"]]
    for ax, dev in zip(axes, DEVICES):
        dd = d[d.device == dev].set_index("regime").reindex(REGIMES)
        cap_bs = dd["fast_capacity_bytes_mean"] * dd["sim_span_s_mean"]
        bottom = np.zeros(len(REGIMES))
        for bk, colr in zip(buckets, bcol):
            v = 100 * dd[f"stall_held_bs_{bk}_mean"].values / cap_bs.values
            ax.bar(range(len(REGIMES)), v, 0.7, bottom=bottom, color=colr, label=blabel[bk],
                   edgecolor=C["surface"], linewidth=1)
            bottom += np.nan_to_num(v)
        ax.set_xticks(range(len(REGIMES)), REGIMES, rotation=45, fontsize=7.5, ha="right")
        ax.set_title(DEVICE_LABEL[dev].replace(" (", "\n("), loc="left", fontsize=8.5)
    axes[0].set_ylabel("% of device KV byte-seconds\nretained through a stall")
    axes[-1].legend(title="stall length", loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle(f"Device KV that sat idle through an ENTIRE tool-call stall and was still there when the "
                 f"session returned — LRU-leaf, {topology}, {sessions} sessions", x=0.01, y=1.06, ha="left",
                 fontsize=10)
    fig.savefig(out / f"fig6_idle_kv_{topology}_{tag}.png")
    plt.close(fig)


def fig_sensitivity_prefill(df, out, tag, device="jetson_agx_64g", sessions=120, link="campus_wan_phoenix"):
    """Mean TTFT vs edge-prefill slowdown factor, per policy, one panel per regime.
    The slowdown is UNCALIBRATED (no Jetson prefill measurement exists)."""
    d = df[(df.cost_model == "v2") & (df.device == device) & (df.sessions == sessions)
           & (df.link == link) & (df.topology == "edge_gpu") & (df.kv_bytes_scale == 1.0)
           & (df.edge_nvme_bytes == DEFAULT_EDGE_NVME)]
    if d.edge_prefill_slowdown.nunique() < 2:
        return
    factors = sorted(d.edge_prefill_slowdown.unique())
    pols = [p for p in POLICY_COLOR if p in set(d.policy)]
    fig, axes = plt.subplots(1, len(REGIMES), figsize=(2.4 * len(REGIMES), 3.2), sharey=True)
    for ax, reg in zip(axes, REGIMES):
        for p in pols:
            dd = d[(d.regime == reg) & (d.policy == p)].groupby("edge_prefill_slowdown")["ttft_mean"].mean()
            dd = dd.reindex(factors)
            ax.plot(factors, dd.values, "-o", color=POLICY_COLOR[p], lw=2, ms=5, label=POLICY_SHORT.get(p, p))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(factors, [f"×{f:g}" for f in factors])
        ax.set_title(reg, loc="left")
        ax.set_xlabel("edge prefill slowdown vs L40S")
    axes[0].set_ylabel("mean TTFT (s), log")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle(f"Sensitivity to edge prefill speed — {DEVICE_LABEL[device]}, {sessions} sessions, "
                 f"{LINK_LABEL[link].replace(chr(10), ' ')} (slowdown factor is UNCALIBRATED)", x=0.01, ha="left", fontsize=10)
    fig.savefig(out / f"fig7_sens_prefill_{device}_{tag}.png")
    plt.close(fig)


def fig_sensitivity_kv(df, out, tag, link="campus_wan_phoenix"):
    """Blocked fraction and LRU-leaf TTFT vs KV bytes/token scale on the small devices."""
    d = df[(df.cost_model == "v2") & (df.link.isin([link, "none"])) & (df.edge_prefill_slowdown == 1.0)
           & (df.device.isin(["jetson_orin_8g", "rtx3090_24g"])) & (df.topology == "server_only")
           & (df.edge_nvme_bytes == DEFAULT_EDGE_NVME)]
    if d.kv_bytes_scale.nunique() < 2:
        return
    scales = sorted(d.kv_bytes_scale.unique(), reverse=True)
    lab = {1.0: "fp16\n(measured)", 0.5: "int8\n(×0.5)", 0.25: "int4\n(×0.25)"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    cols = {"jetson_orin_8g": C["yellow"], "rtx3090_24g": C["orange"]}
    for dev in ("jetson_orin_8g", "rtx3090_24g"):
        for sess, ls in ((40, "--"), (120, "-")):
            dd = d[(d.device == dev) & (d.sessions == sess) & (d.policy == "LRU-leaf") & (d.regime == "coding")]
            g = dd.groupby("kv_bytes_scale")[["blocked_frac", "ttft_mean", "hit_rate"]].mean().reindex(scales)
            x = range(len(scales))
            axes[0].plot(x, 100 * g.blocked_frac, ls, marker="o", color=cols[dev], lw=2,
                         label=f"{DEVICE_LABEL[dev].split(' (')[0]}, {sess} sess")
            axes[1].plot(x, 100 * g.hit_rate, ls, marker="o", color=cols[dev], lw=2)
            axes[2].plot(x, g.ttft_mean, ls, marker="o", color=cols[dev], lw=2)
    for ax, t, yl in zip(axes, ("Requests that cannot fit (%)", "LRU-leaf hit rate (%)", "LRU-leaf mean TTFT (s)"),
                         ("% of requests", "%", "seconds")):
        ax.set_xticks(range(len(scales)), [lab.get(s, f"×{s:g}") for s in scales])
        ax.set_title(t, loc="left"); ax.set_ylabel(yl)
    axes[0].legend(fontsize=7)
    fig.suptitle("Small devices: what a quantised KV would buy — server_only, coding regime "
                 "(KV scale is a sensitivity axis, not a measurement)", x=0.01, ha="left", fontsize=10)
    fig.savefig(out / f"fig8_sens_kv_scale_{tag}.png")
    plt.close(fig)


def fig_sensitivity_nvme(df, out, tag, links=("campus_wan_phoenix", "lan_1g")):
    """Edge local storage as an axis. Until 2026-10-12 edge NVMe was a 1 TB literal that
    happened to equal the 40-session working set (1.08 TB unique KV), so offload never
    crossed the link at 40 sessions. This shows, per NVMe size: offload's and local
    spill's TTFT relative to LRU-leaf at the SAME size, and the bytes offload pushes
    across the link. Seed-0 means; a sensitivity read-out, not a three-seed verdict."""
    d = df[(df.cost_model == "v2") & (df.topology == "edge_gpu") & (df.edge_prefill_slowdown == 1.0)
           & (df.kv_bytes_scale == 1.0) & (df.arrival_window_s == 7200.0) & (df.link.isin(links))]
    if d.edge_nvme_bytes.nunique() < 2:
        return
    sizes = sorted(d.edge_nvme_bytes.unique())
    # only sizes that have LRU-leaf AND the two policies on every device/link present
    g = d.groupby(["device", "link", "regime", "sessions", "edge_nvme_bytes", "policy"])[
        ["ttft_mean", "link_bytes", "hit_rate"]].mean().reset_index()
    base = g[g.policy == "LRU-leaf"].rename(columns={"ttft_mean": "base_ttft"})[
        ["device", "link", "regime", "sessions", "edge_nvme_bytes", "base_ttft"]]
    m = g[g.policy != "LRU-leaf"].merge(base, on=["device", "link", "regime", "sessions", "edge_nvme_bytes"])
    m["ratio"] = m.ttft_mean / m.base_ttft
    m["link_TB"] = m.link_bytes / 1e12
    m.to_csv(out / f"nvme_sensitivity_{tag}.csv", index=False)
    pols = [p for p in ("LRU-leaf+demote", "LRU-leaf+demote-local") if p in set(m.policy)]
    if not pols:
        return
    devs = [x for x in ("a100_80g", "jetson_agx_64g", "rtx3090_24g") if x in set(m.device)]
    dcol = {"a100_80g": C["blue"], "jetson_agx_64g": C["aqua"], "rtx3090_24g": C["orange"]}
    nrow = len(pols) + 1
    fig, axes = plt.subplots(nrow, len(links), figsize=(4.6 * len(links), 2.9 * nrow), squeeze=False)
    lab = lambda b: f"{b/1e9:.0f} GB" if b < 1e12 else f"{b/1e12:g} TB"
    for j, link in enumerate(links):
        for i, pol in enumerate(pols):
            ax = axes[i][j]
            for dev in devs:
                for sess, ls in ((40, "--"), (120, "-")):
                    dd = m[(m.policy == pol) & (m.link == link) & (m.device == dev) & (m.sessions == sess)]
                    r = dd.groupby("edge_nvme_bytes").ratio.median().reindex(sizes)
                    ax.plot(range(len(sizes)), r.values, ls, marker="o", color=dcol[dev], lw=2,
                            label=f"{DEVICE_LABEL[dev].split(' (')[0]}, {sess} sess")
            ax.axhline(1.0, color=C["ink2"], lw=1, ls=":")
            ax.set_yscale("log")
            ax.set_xticks(range(len(sizes)), [lab(b) for b in sizes])
            ax.set_title(f"{pol} ÷ LRU-leaf mean TTFT, {LINK_LABEL[link].replace(chr(10), ' ')}", loc="left")
            ax.set_ylabel("ratio (median over regimes)")
        ax = axes[-1][j]
        for dev in devs:
            for sess, ls in ((40, "--"), (120, "-")):
                dd = m[(m.policy == "LRU-leaf+demote") & (m.link == link) & (m.device == dev) & (m.sessions == sess)]
                r = dd.groupby("edge_nvme_bytes").link_TB.mean().reindex(sizes)
                ax.plot(range(len(sizes)), r.values, ls, marker="o", color=dcol[dev], lw=2)
        ax.set_xticks(range(len(sizes)), [lab(b) for b in sizes])
        ax.set_title(f"LRU-leaf+demote: bytes across the link (TB), {LINK_LABEL[link].replace(chr(10), ' ')}", loc="left")
        ax.set_ylabel("TB per run")
    axes[0][0].legend(fontsize=7, ncol=2)
    for row in axes:
        for ax in row:
            ax.set_xlabel("edge NVMe capacity (assumed; 1 TB was the fixed value)")
    fig.suptitle("Edge local storage as an axis: when the working set no longer fits locally, offload "
                 "must cross the link (seed 0, v2 cost model)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"fig10_sens_edge_nvme_{tag}.png")
    plt.close(fig)


def candidates_table(cls, out, tag, topology="edge_gpu"):
    """For each (device, link, regime, sessions): LRU-leaf TTFT, best of {drop, demote},
    and each candidate's TTFT and ratio to LRU-leaf. Median/min/max over cells per policy."""
    d = cls[(cls.topology == topology)]
    if d.empty:
        return
    piv = d.pivot_table(index=["device", "link", "regime", "sessions"], columns="policy",
                        values="ttft_mean_mean")
    piv.to_csv(out / f"candidates_ttft_{topology}_{tag}.csv")
    rows = []
    for p in piv.columns:
        if p == "LRU-leaf":
            continue
        r = piv[p] / piv["LRU-leaf"]
        v = d[d.policy == p].verdict.value_counts()
        rows.append({"policy": p, "cells": int(r.notna().sum()), "ratio_median": float(r.median()),
                     "ratio_min": float(r.min()), "ratio_max": float(r.max()),
                     "beats": int(v.get("beats", 0)), "same": int(v.get("same", 0)),
                     "loses": int(v.get("loses", 0))})
    pd.DataFrame(rows).to_csv(out / f"candidates_summary_{topology}_{tag}.csv", index=False)
    return rows


def fig_headline(agg, out, tag, link="campus_wan_phoenix", sessions=120, topology="edge_gpu",
                 devices=("a100_80g", "jetson_agx_64g")):
    """One chart: mean TTFT of every policy at the MEASURED link, per regime, log scale,
    one panel per feasible device. Seed range as a thin bar. LRU-leaf is the reference line."""
    d = agg[(agg.link == link) & (agg.sessions == sessions) & (agg.topology == topology)
            & (agg.device.isin(devices))]
    if d.empty:
        return
    pols = [p for p in POLICY_COLOR if p in set(d.policy)]
    fig, axes = plt.subplots(1, len(devices), figsize=(5.2 * len(devices), 4.0), sharey=True, squeeze=False)
    w = 0.8 / len(pols)
    x = np.arange(len(REGIMES))
    for ax, dev in zip(axes[0], devices):
        dd = d[d.device == dev]
        for i, p in enumerate(pols):
            g = dd[dd.policy == p].set_index("regime").reindex(REGIMES)
            y = g["ttft_mean_mean"].values
            lo, hi = g["ttft_mean_min"].values, g["ttft_mean_max"].values
            xs = x + (i - (len(pols) - 1) / 2) * w
            ax.bar(xs, np.maximum(y, 1e-2), w * 0.92, color=POLICY_COLOR[p], label=POLICY_SHORT.get(p, p),
                   edgecolor=C["surface"], linewidth=0.8)
            ax.vlines(xs, np.maximum(lo, 1e-2), np.maximum(hi, 1e-2), color=C["ink"], lw=1)
        base = dd[dd.policy == "LRU-leaf"].set_index("regime").reindex(REGIMES)["ttft_mean_mean"].values
        for j in range(len(REGIMES)):
            if not np.isnan(base[j]):
                ax.hlines(base[j], x[j] - 0.45, x[j] + 0.45, color=C["ink"], lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=8)
        ax.set_title(DEVICE_LABEL[dev], loc="left")
        for yv, lab in ((60, "1 min"), (3600, "1 h"), (86400, "1 day")):
            ax.axhline(yv, color=C["grid"], lw=0.8)
            ax.text(len(REGIMES) - 0.5, yv, lab, fontsize=7, color=C["muted"], va="bottom", ha="right")
    axes[0][0].set_ylabel("mean TTFT per request (s), log; dotted = LRU-leaf")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5)
    fig.suptitle(f"Every policy at the measured link ({LINK_LABEL[link].replace(chr(10), ' ')}), "
                 f"{sessions} sessions, {topology}; whiskers = seed range", x=0.01, ha="left", fontsize=10)
    fig.savefig(out / f"fig9_headline_{link}_{sessions}s_{tag}.png")
    plt.close(fig)


def ablation_table(df_all, out, tag, device="a100_80g", sessions=120, topology="edge_gpu"):
    """Side by side: mean TTFT per policy x link x regime under legacy / v2_unconstrained /
    v2 (FIFO). Separates the units fix from the queue. Also link utilisation and peak
    backlog under v2, which say whether the queue is a burst or a steady overload."""
    d = df_all[(df_all.device == device) & (df_all.sessions == sessions) & (df_all.topology == topology)
               & (df_all.edge_prefill_slowdown == 1.0) & (df_all.kv_bytes_scale == 1.0)
               & (df_all.edge_nvme_bytes == DEFAULT_EDGE_NVME)]
    if d.cost_model.nunique() < 2:
        return None
    t = d.pivot_table(index=["policy", "regime", "link"], columns="cost_model", values="ttft_mean", aggfunc="mean")
    t.to_csv(out / f"ablation_cost_model_{device}_{tag}.csv")
    v2 = d[d.cost_model == "v2"].copy()
    if len(v2):
        v2["up_util"] = v2.get("link_busy_up_s", 0) / v2.sim_span_s.replace(0, np.nan)
        v2["down_util"] = v2.get("link_busy_down_s", 0) / v2.sim_span_s.replace(0, np.nan)
        u = v2.groupby(["policy", "regime", "link"])[["up_util", "down_util", "link_backlog_max_s",
                                                      "evict_wait_seconds", "transfer_seconds"]].mean()
        u.to_csv(out / f"link_utilisation_{device}_{tag}.csv")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", nargs="+", default=["results/e2"])
    ap.add_argument("--out", default="experiments/E2-tier-sweep/figures")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--cost-model", default=None, help="filter rows to one cost model")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df_all = load_rows(a.rows)
    df = df_all[df_all.cost_model == a.cost_model] if a.cost_model else df_all
    # the headline analysis is at the default sensitivity settings
    base = df[(df.edge_prefill_slowdown == 1.0) & (df.kv_bytes_scale == 1.0)
              & (df.arrival_window_s == 7200.0) & (df.edge_nvme_bytes == DEFAULT_EDGE_NVME)]
    agg = aggregate(base)
    extra = [c for c in ("fast_capacity_bytes", "sim_span_s", "n_requests")
             if c in base.columns] + [c for c in base.columns if c.startswith("stall_held_bs_")]
    if extra:
        e = base.groupby(CELL + OPT, dropna=False)[extra].mean().reset_index()
        e.columns = [c if c in CELL + OPT else f"{c}_mean" for c in e.columns]
        e = e.rename(columns={"n_requests_mean": "n_requests"})
        agg = agg.merge(e, on=CELL + OPT, how="left")
    cls = classify(agg)
    info = write_tables(base, agg, cls, out, a.tag)
    print(json.dumps(info, indent=1)[:2000])

    fig_baseline(agg, out, a.tag)
    fig_gap_to_oracle(agg, out, a.tag)
    fig_infeasibility(agg, out, a.tag)
    for pol in [p for p in POLICY_COLOR if p in set(cls.policy) and p != "LRU-leaf"]:
        for topo in [t for t in ("edge_gpu", "edge_cpu") if t in set(cls.topology)]:
            fig_phase(cls, out, a.tag, pol, topology=topo,
                      title_note="" if a.tag != "v1" else "; OLD cost model (link 8× too cheap, write-back free)")
            fig_phase(cls, out, a.tag, pol, topology=topo, sessions=40,
                      title_note="" if a.tag != "v1" else "; OLD cost model")
    for reg in ("coding", "lab_mid", "lab_slow"):
        for dev in ("a100_80g", "jetson_agx_64g"):
            fig_cost_decomposition(agg, out, a.tag, device=dev, regime=reg)
    fig_idle_kv(agg, out, a.tag, "server_only")
    fig_idle_kv(agg, out, a.tag, "edge_gpu")
    fig_headline(agg, out, a.tag)
    fig_headline(agg, out, a.tag, sessions=40)
    fig_headline(agg, out, a.tag, link="lan_1g")
    fig_sensitivity_prefill(df, out, a.tag)
    fig_sensitivity_kv(df, out, a.tag)
    fig_sensitivity_nvme(df, out, a.tag)
    ablation_table(df_all, out, a.tag)
    for topo in ("edge_gpu", "server_only"):
        rows = candidates_table(cls, out, a.tag, topo)
        if rows:
            print(topo, json.dumps(rows, indent=1))
    print(f"wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
