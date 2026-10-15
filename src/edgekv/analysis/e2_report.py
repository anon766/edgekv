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
import textwrap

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
REGIME_LABEL = {"coding": "coding\n(seconds)", "lab_fast": "lab fast\n30 s–2 min",
                "lab_mid": "lab medium\n2–20 min", "lab_slow": "lab slow\n20 min–4 h",
                "lab_mixed": "lab mixed\n55/35/10 %"}
REGIME_AXIS = "tool-call regime (how long the agent waits on its instruments between requests)"
TOPO_LABEL = {"server_only": "datacenter control (one host, no network link)",
              "edge_gpu": "edge GPU next to the lab + server GPU across the link",
              "edge_cpu": "CPU-only edge + server GPU across the link"}
# Plain-English legend entries: what each policy DOES.
POLICY_DESC = {
    "LRU-leaf": "LRU-leaf (baseline): drop least-recently-used KV, recompute on return",
    "LRU-leaf+demote": "offload: move evicted KV down the tiers and across the link, fetch it back on use",
    "Belady-leaf (offline)": "oracle (offline): drops the KV needed furthest in the future; an upper bound",
    "LRU-leaf+demote-local": "local spill: move evicted KV to edge DRAM/NVMe only, never across the link",
    "LRU-leaf+cost-aware": "cost-aware: cross the link only if fetching back beats recomputing",
    "stall-offload(300s)": "stall-offload 300 s: ship a session's KV to the server when its tool call will exceed 5 min",
    "stall-offload(60s)": "stall-offload 60 s: same, threshold 1 min",
    "stall-offload(amortised×2,JIT-prefetch)": "stall-offload, amortised + prefetch: ship only if the wait is ≥ 2× the round trip; fetch back just before return",
    "stall-offload(amortised×2)": "stall-offload, amortised: ship only if the wait is ≥ 2× the round trip",
}
# Very short tick labels for dense bar charts; the key is spelled out in the subtitle.
POLICY_TINY = {
    "LRU-leaf": "LRU\n(baseline)", "LRU-leaf+demote": "offload", "Belady-leaf (offline)": "oracle",
    "LRU-leaf+demote-local": "local\nspill", "LRU-leaf+cost-aware": "cost-\naware",
    "stall-offload(300s)": "stall-\noffload\n300 s", "stall-offload(60s)": "stall-\noffload\n60 s",
    "stall-offload(amortised×2,JIT-prefetch)": "stall-\namort.\n+prefetch", "stall-offload(amortised×2)": "stall-\namort.",
}
DEVICES = ["jetson_orin_8g", "rtx3090_24g", "jetson_agx_64g", "a100_80g"]
DEVICE_LABEL = {"jetson_orin_8g": "Jetson Orin 8 GB (4 GB KV)",
                "rtx3090_24g": "RTX 3090 24 GB (8 GB KV)",
                "jetson_agx_64g": "Jetson AGX Orin 64 GB (40 GB KV)",
                "a100_80g": "A100 80 GB (64 GB KV)"}
LINK_ORDER = ["constrained_10m", "campus_wan_phoenix", "campus_wan_ice", "constrained_100m",
              "cloud_wan", "lan_1g", "none"]
# Faster-than-measured sweep points (multiples of campus_wan_phoenix, same RTT), in order.
FAST_LINKS = ["campus_rtt1ms", "campus_wan_phoenix", "campus_x2", "campus_x4", "campus_x8",
              "campus_x16", "campus_x32", "campus_x128"]
# Every edge<->server profile the link-axis figure may show, with the class the survey
# (docs/14-autolab-link-survey.md) assigns it. Positions come from the profile's UPLOAD
# bandwidth (the offload direction), read from calibration/link_profiles.yaml.
LINK_CLASS = {"cellular_field": "cellular", "constrained_10m": "10 Mb/s", "starlink": "LEO sat.",
              "vessel_vsat": "vessel VSAT", "broadband_business": "business line",
              "campus_wan_phoenix": "measured campus", "campus_rtt1ms": "measured, 1 ms RTT",
              "campus_x2": "×2", "campus_x4": "×4", "campus_x8": "×8", "campus_x16": "×16",
              "campus_x32": "×32", "campus_x128": "×128", "cloud_wan": "500 Mb/s sym.", "lan_1g": "1 Gb/s LAN"}
LINK_LABEL = {"constrained_10m": "10 Mb/s\ncellular (assumed)", "campus_wan_phoenix": "75 Mb/s\nmeasured campus",
              "campus_wan_ice": "79 Mb/s\nmeasured (ICE)", "constrained_100m": "100 Mb/s\n(assumed)",
              "cloud_wan": "500 Mb/s\ncloud (assumed)", "lan_1g": "1 Gb/s\nLAN (assumed)",
              "none": "no link\n(datacenter)",
              "campus_rtt1ms": "×1, 1 ms RTT\n75 Mb/s", "campus_x2": "×2\n149 Mb/s", "campus_x4": "×4\n299 Mb/s",
              "campus_x8": "×8\n597 Mb/s", "campus_x16": "×16\n1.2 Gb/s", "campus_x32": "×32\n2.4 Gb/s",
              "campus_x128": "×128\n9.6 Gb/s",
              "cellular_field": "cellular\n30/5 Mb/s", "starlink": "LEO satellite\n100/15 Mb/s",
              "broadband_business": "business line\n300/30 Mb/s", "vessel_vsat": "vessel VSAT\n20/20 Mb/s, 600 ms"}
CELL = ["topology", "device", "link", "regime", "policy", "sessions"]
# Every field that changes the simulated system. Missing one here makes
# drop_duplicates() treat two different cells as one and keep whichever file sorted
# last -- which is how the arrival-window rows silently displaced the amortised
# stall-offload cells until 2026-10-12.
OPT = ["cost_model", "edge_prefill_slowdown", "kv_bytes_scale", "arrival_window_s", "edge_nvme_bytes",
       "server_hbm_bytes", "server_dram_bytes",
       "data_footprint", "device_kv_budget_from"]
DEFAULT_SERVER_HBM, DEFAULT_SERVER_DRAM = 64e9, 512e9
DEFAULT_EDGE_NVME = 1e12   # the literal every row before 2026-10-12 was produced under

plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
    "axes.edgecolor": C["grid"], "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": C["ink"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
    "ytick.color": C["ink2"], "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
    "legend.fontsize": 8, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def _frame(fig, title, subtitle, top=1.0):
    """Title + plain-English subtitle above the axes, written for a reader who has not seen
    the project. The subtitle must say what is plotted, under what conditions, and in what
    units; the figure is read without its caption more often than with it."""
    width_chars = max(60, int(fig.get_figwidth() * 15))
    sub = "\n".join(textwrap.wrap(subtitle, width_chars))
    n = sub.count("\n") + 1
    line_h = 8.2 * 1.35 / 72.0 / fig.get_figheight()      # one subtitle line, figure fraction
    fig.text(0.01, top + 0.03, sub, ha="left", va="bottom", fontsize=8.2, color=C["ink2"],
             linespacing=1.35, transform=fig.transFigure)
    fig.text(0.01, top + 0.03 + line_h * n + 0.02, title, ha="left", va="bottom", fontsize=11.5,
             weight="bold", color=C["ink"], transform=fig.transFigure)


# ------------------------------------------------------------------ loading
def load_rows(paths) -> pd.DataFrame:
    rows = []
    for p in paths:
        p = pathlib.Path(p)
        # The CacheScout mechanism-proxy files (sweep_*cachescout*) are a labelled approximation
        # with their own report (analysis/cachescout_report.py, §5b.12); keep them out of the
        # main E2 tables and figures so the proxy never appears beside the policies by accident.
        files = sorted(f for f in p.glob("sweep_*seed*.jsonl") if "cachescout" not in f.name) if p.is_dir() else [p]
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
                 ("server_hbm_bytes", DEFAULT_SERVER_HBM), ("server_dram_bytes", DEFAULT_SERVER_DRAM),
                 ("evict_wait_seconds", 0.0), ("link_queue_wait_seconds", 0.0),
                 ("ttft_p99", np.nan), ("link_backlog_max_s", 0.0), ("oracle_stalls", False),
                 ("data_footprint", "none"), ("device_kv_budget_from", "spec")):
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
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    colors = [C["yellow"], C["orange"], C["aqua"], C["blue"]]
    x = np.arange(len(REGIMES))
    for ax, metric, lab in ((axes[0], "hit_rate", "Cache hit rate"),
                            (axes[1], "ttft_mean", "Mean time-to-first-token")):
        scale = 100 if metric == "hit_rate" else 1
        for dev, col in zip(DEVICES, colors):
            d = b[b.device == dev].set_index("regime").reindex(REGIMES)
            y = d[f"{metric}_mean"].values * scale
            lo = d[f"{metric}_min"].values * scale
            hi = d[f"{metric}_max"].values * scale
            ax.plot(x, y, "-o", color=col, lw=2, ms=5, label=DEVICE_LABEL[dev])
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=7.5)
        ax.set_title(lab, loc="left")
        if metric == "hit_rate":
            ax.set_ylim(0, 100)
            ax.set_ylabel("hit rate (% of needed KV blocks found in cache)")
        else:
            ax.set_ylabel("TTFT (seconds per request)")
    fig.supxlabel(REGIME_AXIS, fontsize=8.5, y=-0.06)
    axes[1].legend(title="device (GPU memory available for KV)", loc="upper left",
                   bbox_to_anchor=(1.02, 1.0), fontsize=8, title_fontsize=8.5)
    _frame(fig, "A plain LRU cache gets worse as the agent's tool calls get longer",
           "Baseline policy LRU-leaf (what vLLM / SGLang ship: drop the least-recently-used KV, recompute "
           "it when the session returns). Datacenter control (one host, no network link), 120 concurrent "
           "agent sessions, same requests in every regime; only the waiting time between requests is "
           "rescaled. Shaded band = range over 3 random seeds. Lower TTFT is better.")
    fig.savefig(out / f"fig1_baseline_regime_{tag}.png")
    plt.close(fig)


def fig_gap_to_oracle(agg, out, tag):
    """Gap between LRU-leaf and the offline drop-only oracle, hit-rate points and TTFT ratio."""
    b = agg[(agg.topology == "server_only") & (agg.sessions == 120)]
    lru = b[b.policy == "LRU-leaf"].set_index(["device", "regime"])
    bel = b[b.policy == "Belady-leaf (offline)"].set_index(["device", "regime"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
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
    axes[0].set_title("Hit rate the oracle gains over LRU", loc="left")
    axes[0].set_ylabel("hit-rate gain (percentage points)")
    axes[1].set_title("How much slower LRU is than the oracle", loc="left")
    axes[1].set_ylabel("TTFT ratio: LRU ÷ oracle (1 = no gain)")
    axes[1].axhline(1, color=C["muted"], lw=1)
    for ax in axes:
        ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=7.5)
    fig.supxlabel(REGIME_AXIS, fontsize=8.5, y=-0.06)
    h, l = axes[0].get_legend_handles_labels()
    axes[1].legend(h, l, title="device (GPU memory available for KV)", loc="upper left",
                   bbox_to_anchor=(1.02, 1.0), fontsize=8, title_fontsize=8.5)
    _frame(fig, "How much a perfect eviction policy could gain over LRU (the headroom)",
           "Oracle = Belady-leaf: an offline policy that knows the future and drops the KV that will be "
           "needed last (drop-only, chosen among the 256 least-recent candidates, so a lower bound on the "
           "true headroom). Datacenter control, 120 sessions, 3-seed means. Small devices show ~0 "
           "headroom because most of their requests do not fit in the cache at all (see fig5).")
    fig.savefig(out / f"fig2_gap_to_oracle_{tag}.png")
    plt.close(fig)


def fig_phase(cls, out, tag, policy, devices=("jetson_agx_64g", "a100_80g"), sessions=120,
              topology="edge_gpu", title_note=""):
    """Phase diagram: log2(policy TTFT / LRU-leaf TTFT) over link x regime, one panel per device.
    Diverging: blue = beats LRU, grey = same, orange/red = loses."""
    d = cls[(cls.policy == policy) & (cls.sessions == sessions) & (cls.device.isin(devices))]
    d = d[(d.topology == topology) | (d.topology == "server_only")]
    links = [l for l in LINK_ORDER if l in set(d.link)]
    fig, axes = plt.subplots(1, len(devices), figsize=(2.6 + 1.3 * len(links) * len(devices), 4.0),
                             squeeze=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", [C["blue"], "#f1f0ec", C["orange"], C["red"]], N=256)
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=4)
    im = None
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
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(REGIMES)):
            for j in range(len(links)):
                if np.isnan(M[i, j]):
                    continue
                ratio = 2 ** M[i, j]
                txt = f"{ratio:.2f}×" if ratio < 10 else f"{ratio:,.0f}×"
                mark = {"loses": "▼", "beats": "▲", "same": "="}[V[i, j]]
                ax.text(j, i, f"{txt}\n{mark}", ha="center", va="center", fontsize=7.5,
                        color=C["ink"] if abs(M[i, j]) < 2.2 else "white")
        ax.set_xticks(range(len(links)), [LINK_LABEL.get(l, l) for l in links], fontsize=7)
        ax.set_yticks(range(len(REGIMES)), [REGIME_LABEL[r].replace("\n", " ") for r in REGIMES]
                      if ax is axes[0][0] else [""] * len(REGIMES), fontsize=7.5)
        ax.set_xlabel("edge ↔ server link (download bandwidth)")
        ax.set_title(DEVICE_LABEL[dev], loc="left")
        ax.grid(False)
    axes[0][0].set_ylabel("tool-call regime (wait between requests)")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02,
                      ticks=[-2, -1, 0, 1, 2, 3, 4])
    cb.set_ticklabels(["¼× (faster)", "½×", "1× (same as LRU)", "2×", "4×", "8×", "≥16× (slower)"])
    cb.ax.tick_params(labelsize=7)
    cb.set_label("policy TTFT ÷ LRU-leaf TTFT", fontsize=8)
    short = POLICY_SHORT.get(policy, policy)
    _frame(fig, f"Where does “{short}” beat plain LRU, and where does it lose?",
           f"Each cell: the policy's mean time-to-first-token divided by LRU-leaf's, for one link speed "
           f"and one tool-call regime ({TOPO_LABEL.get(topology, topology)}, {sessions} sessions, 3 seeds). "
           f"Blue = faster than LRU, red = slower. ▼ slower in every seed, ▲ faster in every seed, = seeds "
           f"overlap. Right-most column: the same policy in the datacenter control (no link). "
           f"Policy: {POLICY_DESC.get(policy, '')}{title_note}", top=1.0)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", policy.replace("+", "_")).strip("_")
    fig.savefig(out / f"fig3_phase_{safe}_{topology}_{sessions}s_{tag}.png")
    plt.close(fig)


def fig_cost_decomposition(agg, out, tag, device="a100_80g", sessions=120, topology="edge_gpu",
                           links=None, regime="lab_mid"):
    """Where a request's TTFT goes (recompute / fetch / write-back wait), per policy and
    link, for one device and regime. Stacked on a linear axis when the spread is under
    ~50x; otherwise one log-scale bar per policy, coloured by its DOMINANT component --
    a log-stacked bar lies about shares."""
    d = agg[(agg.device == device) & (agg.sessions == sessions) & (agg.regime == regime)
            & (agg.topology.isin([topology, "server_only"]))]
    if d.empty:
        return
    links = links or [l for l in LINK_ORDER if l in set(d.link)]
    pols = [p for p in POLICY_COLOR if p in set(d.policy)]
    parts = [("recompute_seconds_mean", "re-prefilling KV that was dropped", C["blue"]),
             ("transfer_seconds_mean", "fetching KV back from a slower tier or the server", C["orange"]),
             ("evict_wait_seconds_mean", "waiting for evicted KV to finish writing out", C["red"])]
    n_req = d["n_requests"].iloc[0] if "n_requests" in d else 1
    totals = d["ttft_mean_mean"]
    wide = totals.max() / max(totals[totals > 0].min(), 1e-9) > 50
    fig, axes = plt.subplots(1, len(links), figsize=(1.8 + 2.2 * len(links), 4.2), sharey=True,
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
                ax.text(i, tot[i], f"{tot[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color=C["ink2"])
        else:
            dom = vals.argmax(axis=1)
            cols = [parts[k][2] for k in dom]
            ax.bar(range(len(pols)), np.maximum(tot, 1e-3), 0.7, color=cols, edgecolor=C["surface"], linewidth=1)
            ax.set_yscale("log")
            for i in range(len(pols)):
                if tot[i] <= 0:
                    continue
                txt = f"{tot[i]:.1f}" if tot[i] < 100 else f"{tot[i]:,.0f}"
                ax.text(i, tot[i] * 1.2, txt, ha="center", va="bottom", fontsize=6, color=C["ink2"],
                        rotation=90)
            if ax is axes[0][0]:
                for _, lab, colr in parts:
                    ax.bar([0], [0], color=colr, label=lab)
        ax.set_xticks(range(len(pols)), [str(i + 1) for i in range(len(pols))], fontsize=7)
        ax.set_title(LINK_LABEL.get(l, l).replace("\n", " "), loc="left", fontsize=8.5, pad=4)
        for yv, lab in ((60, "1 min"), (3600, "1 h"), (86400, "1 day")):
            if wide and yv < totals.max() * 8:
                ax.axhline(yv, color=C["grid"], lw=0.8)
                if ax is axes[0][-1]:
                    ax.text(len(pols) - 0.5, yv, lab, fontsize=6.5, color=C["muted"], va="bottom", ha="right")
    axes[0][0].set_ylabel("mean TTFT (seconds per request" + (", log scale)" if wide else ")"))
    if wide:
        axes[0][0].set_ylim(bottom=0.1, top=totals.max() * 12)
    fig.supxlabel("cache policy, numbered as in the key above (one panel per link speed)", fontsize=8, y=-0.02)
    axes[0][0].legend(title="bar colour = what the request spent most of its wait on",
                      loc="upper left", bbox_to_anchor=(0.0, -0.42), ncol=3, fontsize=7, title_fontsize=7.5)
    _frame(fig, f"Where the waiting time comes from — {DEVICE_LABEL[device]}, "
                f"{REGIME_LABEL[regime].replace(chr(10), ' ')} regime",
           f"{sessions} concurrent sessions, {TOPO_LABEL.get(topology, topology)}; the right-most panel is "
           f"the datacenter control. One bar per cache policy; its height is the mean time-to-first-token "
           f"(number above the bar, in seconds)" + (", log scale" if wide else "") +
           ". The colour says which of three costs dominates that policy's TTFT. Policy key: "
           + "; ".join(f"{i + 1} = {POLICY_SHORT.get(p, p)}" for i, p in enumerate(pols)) + ".")
    fig.savefig(out / f"fig4_cost_decomp_{device}_{regime}_{tag}.png")
    plt.close(fig)


def fig_infeasibility(agg, out, tag):
    b = agg[(agg.policy == "LRU-leaf") & (agg.topology == "server_only") & (agg.regime == "coding")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, s in enumerate((40, 120)):
        d = b[b.sessions == s].set_index("device").reindex(DEVICES)
        ax.bar(np.arange(len(DEVICES)) + (i - 0.5) * 0.36, 100 * d["blocked_frac_mean"], 0.34,
               color=[C["yellow"], C["blue"]][i], label=f"{s} sessions")
        for j, v in enumerate(100 * d["blocked_frac_mean"].values):
            if v > 0:
                ax.text(j + (i - 0.5) * 0.36, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(DEVICES)), [DEVICE_LABEL[d].replace(" (", "\n(") for d in DEVICES], fontsize=8)
    ax.set_xlabel("device (GPU memory available for the KV cache)")
    ax.set_ylabel("requests that cannot fit (% of all requests)")
    ax.legend(title="concurrent agent sessions")
    _frame(fig, "On the small devices, many requests cannot fit in the cache at all",
           "Share of requests whose context's KV is larger than the device's entire KV budget. Such a "
           "request pays the full prefill every time and no eviction policy can help it; the fix is a "
           "smaller footprint (fig8). AgentX trace, coding regime, 3-seed means. The share differs by "
           "session count because a different random sample of sessions is drawn.")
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
    fig, axes = plt.subplots(1, len(DEVICES), figsize=(11, 3.4), sharey=True)
    buckets = ["lt10s", "10s_5m", "5m_1h", "gt1h"]
    blabel = {"lt10s": "under 10 s", "10s_5m": "10 s – 5 min", "5m_1h": "5 min – 1 h", "gt1h": "over 1 h"}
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
        ax.set_xticks(range(len(REGIMES)), [REGIME_LABEL[r].split("\n")[0] for r in REGIMES],
                      rotation=40, fontsize=7.5, ha="right")
        ax.set_xlabel(REGIME_AXIS.split(" (")[0], fontsize=8)
        ax.set_title(DEVICE_LABEL[dev].replace(" (", "\n("), loc="left", fontsize=8.5)
    axes[0].set_ylabel("share of the device's KV capacity × time\n(% of byte-seconds)")
    axes[-1].legend(title="how long the session\nwaited on its tool", loc="upper left", bbox_to_anchor=(1.02, 1))
    _frame(fig, "KV that sat on the device through a whole tool-call wait, unused, and was still there "
                "when the session returned",
           f"LRU-leaf baseline, {TOPO_LABEL.get(topology, topology)}, {sessions} sessions. For every "
           f"tool-call wait we multiply the KV the session still had on the device when it returned by "
           f"the length of the wait, and divide by the device's capacity × the whole run. This is the "
           f"resource that stall-aware policies try to reclaim; the rest of each session's KV was "
           f"already evicted by other sessions during the wait.")
    fig.savefig(out / f"fig6_idle_kv_{topology}_{tag}.png")
    plt.close(fig)


def fig_sensitivity_prefill(df, out, tag, device="jetson_agx_64g", sessions=120, link="campus_wan_phoenix"):
    """Mean TTFT vs edge-prefill slowdown factor, per policy, one panel per regime.
    The slowdown is UNCALIBRATED (no Jetson prefill measurement exists)."""
    d = df[(df.cost_model == "v2") & (df.device == device) & (df.sessions == sessions)
           & (df.link == link) & (df.topology == "edge_gpu") & (df.kv_bytes_scale == 1.0)
           & (df.edge_nvme_bytes == DEFAULT_EDGE_NVME) & (df.server_hbm_bytes == DEFAULT_SERVER_HBM) & (df.server_dram_bytes == DEFAULT_SERVER_DRAM)]
    if d.edge_prefill_slowdown.nunique() < 2:
        return
    factors = sorted(d.edge_prefill_slowdown.unique())
    # only policies that were run at every slowdown; a lone point at x1 says nothing about sensitivity
    pols = [p for p in POLICY_COLOR if p in set(d.policy)
            and d[d.policy == p].edge_prefill_slowdown.nunique() == len(factors)]
    fig, axes = plt.subplots(1, len(REGIMES), figsize=(2.5 * len(REGIMES), 3.6), sharey=True)
    for ax, reg in zip(axes, REGIMES):
        for p in pols:
            dd = d[(d.regime == reg) & (d.policy == p)].groupby("edge_prefill_slowdown")["ttft_mean"].mean()
            dd = dd.reindex(factors)
            ax.plot(factors, dd.values, "-o", color=POLICY_COLOR[p], lw=2, ms=5, label=POLICY_DESC.get(p, p))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(factors, [f"×{f:g}" for f in factors])
        ax.set_title(REGIME_LABEL[reg].replace("\n", " "), loc="left", fontsize=9)
        for yv, lab in ((60, "1 min"), (3600, "1 h"), (86400, "1 day")):
            ax.axhline(yv, color=C["grid"], lw=0.8)
            if ax is axes[-1]:
                ax.text(factors[-1], yv, lab, fontsize=6.5, color=C["muted"], va="bottom", ha="right")
    axes[0].set_ylabel("mean TTFT (seconds per request, log scale)")
    fig.supxlabel("edge GPU prefill speed relative to the measured L40S (×1 = as fast; ×10 = ten times slower). "
                  "A sensitivity axis, not a measurement.", fontsize=8.5)
    axes[-1].legend(title="cache policy", loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7.5)
    _frame(fig, "Does a slower edge GPU change which policy wins? (no, it widens local spill's lead)",
           f"{DEVICE_LABEL[device]}, {sessions} sessions, {LINK_LABEL[link].replace(chr(10), ' ')} link, "
           f"seed 0, one panel per tool-call regime. No Jetson prefill curve has been measured, so the "
           f"L40S curve is scaled by ×1, ×3 and ×10. Only policies run at every factor are shown.")
    fig.savefig(out / f"fig7_sens_prefill_{device}_{tag}.png")
    plt.close(fig)


def fig_sensitivity_kv(df, out, tag, link="campus_wan_phoenix"):
    """Blocked fraction and LRU-leaf TTFT vs KV bytes/token scale on the small devices."""
    d = df[(df.cost_model == "v2") & (df.link.isin([link, "none"])) & (df.edge_prefill_slowdown == 1.0)
           & (df.device.isin(["jetson_orin_8g", "rtx3090_24g"])) & (df.topology == "server_only")
           & (df.edge_nvme_bytes == DEFAULT_EDGE_NVME) & (df.server_hbm_bytes == DEFAULT_SERVER_HBM) & (df.server_dram_bytes == DEFAULT_SERVER_DRAM)]
    if d.kv_bytes_scale.nunique() < 2:
        return
    scales = sorted(d.kv_bytes_scale.unique(), reverse=True)
    lab = {1.0: "fp16\nmeasured", 0.5: "int8\n½ bytes", 0.25: "int4\n¼ bytes"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    fig.subplots_adjust(wspace=0.38)
    cols = {"jetson_orin_8g": C["yellow"], "rtx3090_24g": C["orange"]}
    for dev in ("jetson_orin_8g", "rtx3090_24g"):
        for sess, ls in ((40, "--"), (120, "-")):
            dd = d[(d.device == dev) & (d.sessions == sess) & (d.policy == "LRU-leaf") & (d.regime == "coding")]
            g = dd.groupby("kv_bytes_scale")[["blocked_frac", "ttft_mean", "hit_rate"]].mean().reindex(scales)
            x = range(len(scales))
            axes[0].plot(x, 100 * g.blocked_frac, ls, marker="o", color=cols[dev], lw=2,
                         label=f"{DEVICE_LABEL[dev].split(' (')[0]}, {sess} sessions")
            axes[1].plot(x, 100 * g.hit_rate, ls, marker="o", color=cols[dev], lw=2)
            axes[2].plot(x, g.ttft_mean, ls, marker="o", color=cols[dev], lw=2)
    for ax, t, yl in zip(axes, ("Requests that cannot fit the device", "Cache hit rate", "Mean time-to-first-token"),
                         ("% of all requests", "hit rate (% of needed KV blocks found)", "TTFT (seconds per request)")):
        ax.set_xticks(range(len(scales)), [lab.get(s, f"×{s:g}") for s in scales])
        ax.set_title(t, loc="left"); ax.set_ylabel(yl)
        ax.set_xlabel("KV precision (bytes per token vs measured fp16)", fontsize=8)
    axes[0].legend(title="device, concurrent sessions", fontsize=7, title_fontsize=7.5)
    _frame(fig, "What a smaller KV footprint would buy on the two small devices",
           "KV bytes per token scaled from the measured fp16 value (int8 = half, int4 = a quarter). This is a "
           "sensitivity axis, not a measurement of a quantised engine. LRU-leaf baseline, datacenter "
           "control, coding regime, seed 0. Solid = 120 sessions, dashed = 40.")
    fig.savefig(out / f"fig8_sens_kv_scale_{tag}.png")
    plt.close(fig)


def fig_sensitivity_nvme(df, out, tag, links=("campus_wan_phoenix", "lan_1g")):
    """Edge local storage as an axis. Until 2026-10-12 edge NVMe was a 1 TB literal that
    happened to equal the 40-session working set (1.08 TB unique KV), so offload never
    crossed the link at 40 sessions. Seed-0 means; a sensitivity read-out, not a verdict."""
    d = df[(df.cost_model == "v2") & (df.topology == "edge_gpu") & (df.edge_prefill_slowdown == 1.0)
           & (df.kv_bytes_scale == 1.0) & (df.arrival_window_s == 7200.0) & (df.link.isin(links))
           & (df.server_hbm_bytes == DEFAULT_SERVER_HBM) & (df.server_dram_bytes == DEFAULT_SERVER_DRAM)]
    if d.edge_nvme_bytes.nunique() < 2:
        return
    sizes = sorted(d.edge_nvme_bytes.unique())
    g = d.groupby(["device", "link", "regime", "sessions", "edge_nvme_bytes", "policy"])[
        ["ttft_mean", "link_bytes", "hit_rate"]].mean().reset_index()
    base = g[g.policy == "LRU-leaf"].rename(columns={"ttft_mean": "base_ttft"})[
        ["device", "link", "regime", "sessions", "edge_nvme_bytes", "base_ttft"]]
    m = g[g.policy != "LRU-leaf"].merge(base, on=["device", "link", "regime", "sessions", "edge_nvme_bytes"])
    m["ratio"] = m.ttft_mean / m.base_ttft
    m["link_TB"] = m.link_bytes / 1e12
    m.to_csv(out / f"nvme_sensitivity_{tag}.csv", index=False)
    if "LRU-leaf+demote" not in set(m.policy):
        return
    devs = [x for x in ("a100_80g", "jetson_agx_64g", "rtx3090_24g") if x in set(m.device)]
    dcol = {"a100_80g": C["blue"], "jetson_agx_64g": C["aqua"], "rtx3090_24g": C["orange"]}
    lab = lambda b: f"{b/1e9:.0f} GB" if b < 1e12 else f"{b/1e12:g} TB"
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

    def lines(ax, pol, link, col):
        for dev in devs:
            for sess, ls in ((40, "--"), (120, "-")):
                dd = m[(m.policy == pol) & (m.link == link) & (m.device == dev) & (m.sessions == sess)]
                r = dd.groupby("edge_nvme_bytes")[col].median().reindex(sizes)
                ax.plot(range(len(sizes)), r.values, ls, marker="o", color=dcol[dev], lw=2,
                        label=f"{DEVICE_LABEL[dev].split(' (')[0]}, {sess} sessions")
        ax.set_xticks(range(len(sizes)), [lab(b) for b in sizes])
        ax.set_xlabel("edge NVMe capacity (an assumption; 1 TB was the fixed value)", fontsize=8)

    for j, link in enumerate(links):
        ax = axes[0][j]
        lines(ax, "LRU-leaf+demote", link, "ratio")
        ax.axhline(1.0, color=C["ink2"], lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_title(f"Offload vs LRU — {LINK_LABEL[link].split(chr(10))[0]} link", loc="left")
        ax.set_ylabel("TTFT ratio: offload ÷ LRU-leaf\n(log; <1 faster, >1 slower)")
    ax = axes[1][0]
    lines(ax, "LRU-leaf+demote-local", links[0], "ratio")
    ax.axhline(1.0, color=C["ink2"], lw=1, ls=":")
    ax.set_ylim(0, 1.1)
    ax.set_title("Local spill vs LRU (uses no link)", loc="left")
    ax.set_ylabel("TTFT ratio: local spill ÷ LRU-leaf\n(<1 faster, >1 slower)")
    ax = axes[1][1]
    lines(ax, "LRU-leaf+demote", links[0], "link_TB")
    ax.set_title("Data offload pushes across the link", loc="left")
    ax.set_ylabel("terabytes per run (any link speed)")
    axes[0][1].legend(title="device, concurrent sessions", loc="upper left", bbox_to_anchor=(1.02, 1),
                      fontsize=7.5, title_fontsize=8)
    fig.tight_layout()
    _frame(fig, "How much local storage the edge node has decides whether offload touches the link at all",
           "Edge NVMe capacity swept from 128 GB to 1 TB (1 TB was the fixed assumption in every other "
           "figure). Top: the offload policy's mean time-to-first-token relative to plain LRU at the same "
           "capacity (median over the 5 tool-call regimes). Bottom left: the local-spill policy, same "
           "ratio. Bottom right: how many terabytes the offload policy sends over the link. Seed 0; the "
           "40-session working set is 1.08 TB, which is why 1 TB keeps the link idle at 40 sessions.",
           top=1.0)
    fig.savefig(out / f"fig10_sens_edge_nvme_{tag}.png")
    plt.close(fig)


def fig_low_edge(df, out, tag, link="campus_wan_phoenix"):
    """Few sessions at the edge (one node runs one lab component) against a cloud that is
    busy with other streams, proxied by the server HBM/DRAM left for this edge's spill.
    Sessions 1-20 from the low-edge jobs, 40 and 120 from the main grid (default caps).
    Seed-0 means; a sensitivity read-out."""
    d = df[(df.cost_model == "v2") & (df.topology == "edge_gpu") & (df.edge_prefill_slowdown == 1.0)
           & (df.kv_bytes_scale == 1.0) & (df.arrival_window_s == 7200.0) & (df.link == link)
           & (df.seed == 0)]
    if d.sessions.nunique() < 4 or "server_hbm_bytes" not in d:
        return
    key = ["device", "regime", "sessions", "edge_nvme_bytes", "server_hbm_bytes", "server_dram_bytes"]
    g = d.groupby(key + ["policy"])[["ttft_mean", "hit_rate", "link_bytes"]].mean().reset_index()
    base = g[g.policy == "LRU-leaf"].rename(columns={"ttft_mean": "base", "hit_rate": "base_hit"})[key + ["base", "base_hit"]]
    m = g[g.policy != "LRU-leaf"].merge(base, on=key)
    m["ratio"] = m.ttft_mean / m.base
    m.to_csv(out / f"low_edge_{tag}.csv", index=False)
    sess = sorted(d.sessions.unique())
    devs = [x for x in ("a100_80g", "jetson_agx_64g", "rtx3090_24g") if x in set(d.device)]
    dcol = {"a100_80g": C["blue"], "jetson_agx_64g": C["aqua"], "rtx3090_24g": C["orange"]}
    full = (DEFAULT_SERVER_HBM, DEFAULT_SERVER_DRAM)
    srv_vals = sorted(set(zip(d.server_hbm_bytes, d.server_dram_bytes)))
    tiny = min(srv_vals)
    x = range(len(sess))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

    def sel(frame, pol, dev, nvme, srv):
        return frame[(frame.policy == pol) & (frame.device == dev) & (frame.edge_nvme_bytes == nvme)
                     & (frame.server_hbm_bytes == srv[0]) & (frame.server_dram_bytes == srv[1])]

    # (a) baseline hit rate, (b) baseline TTFT -- 1 TB NVMe, full server (the only caps present at 40/120)
    for dev in devs:
        b = base[(base.device == dev) & (base.edge_nvme_bytes == DEFAULT_EDGE_NVME)
                 & (base.server_hbm_bytes == full[0]) & (base.server_dram_bytes == full[1])]
        h = b.groupby("sessions").base_hit.median().reindex(sess)
        t = b.groupby("sessions").base.median().reindex(sess)
        axes[0][0].plot(x, 100 * h.values, "-o", color=dcol[dev], lw=2, label=DEVICE_LABEL[dev])
        axes[0][1].plot(x, t.values, "-o", color=dcol[dev], lw=2, label=DEVICE_LABEL[dev])
    axes[0][0].set_title("Plain LRU baseline: cache hit rate", loc="left")
    axes[0][0].set_ylabel("hit rate (% of needed KV blocks found)")
    axes[0][0].set_ylim(0, 100)
    axes[0][1].set_title("Plain LRU baseline: mean time-to-first-token", loc="left")
    axes[0][1].set_ylabel("TTFT (seconds per request, log scale)")
    axes[0][1].set_yscale("log")
    axes[0][0].legend(title="device", fontsize=7.5, title_fontsize=8, loc="lower left")
    # (c) offload and local spill vs sessions, 128 GB vs 1 TB edge NVMe, full server
    ax = axes[1][0]
    for dev in devs:
        for nvme, ls in ((128e9, "-"), (DEFAULT_EDGE_NVME, "--")):
            for pol, mk in (("LRU-leaf+demote", "o"), ("LRU-leaf+demote-local", "s")):
                r = sel(m, pol, dev, nvme, full).groupby("sessions").ratio.median().reindex(sess)
                ax.plot(x, r.values, ls, marker=mk, color=dcol[dev], lw=1.8, ms=5,
                        label=(f"{POLICY_SHORT[pol].split(' (')[0]}, "
                               f"{'1 TB' if nvme >= 1e12 else f'{nvme/1e9:.0f} GB'} edge NVMe"
                               + (" (dashed)" if ls == "--" else " (solid)")) if dev == devs[0] else None)
    ax.axhline(1, color=C["ink2"], lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_title("Offload (circles) and local spill (squares) vs LRU", loc="left")
    ax.set_ylabel("TTFT ratio: policy ÷ LRU-leaf\n(log; <1 faster, >1 slower)")
    ax.legend(title="line = edge NVMe size (colour = device as above)", fontsize=7, title_fontsize=7.5, loc="upper left")
    # (d) stall-offload vs sessions, full vs nearly-full server
    ax = axes[1][1]
    for dev in devs:
        for srv, ls, lab in ((full, "-", f"server spill space {full[0]/1e9:.0f} GB HBM + {full[1]/1e9:.0f} GB DRAM (idle cloud)"),
                             (tiny, "--", f"server spill space {tiny[0]/1e9:.0f} GB + {tiny[1]/1e9:.0f} GB (busy cloud)")):
            r = sel(m, "stall-offload(300s)", dev, 128e9, srv).groupby("sessions").ratio.median().reindex(sess)
            ax.plot(x, r.values, ls, marker="o", color=dcol[dev], lw=1.8, ms=5, label=lab if dev == devs[0] else None)
    ax.axhline(1, color=C["ink2"], lw=1, ls=":")
    ax.set_yscale("log")
    ax.set_title("Stall-offload (ship KV during tool calls) vs LRU", loc="left")
    ax.set_ylabel("TTFT ratio: policy ÷ LRU-leaf\n(log; <1 faster, >1 slower)")
    ax.legend(title="line = how much of the cloud is free for this lab", fontsize=7, title_fontsize=7.5, loc="lower right")
    for row in axes:
        for ax in row:
            ax.set_xticks(list(x), [str(s_) for s_ in sess])
            ax.set_xlabel("concurrent agent sessions on the edge node")
    fig.tight_layout()
    _frame(fig, "Few sessions at the edge, a busy cloud: what changes, and what does not",
           f"{TOPO_LABEL['edge_gpu']}, {LINK_LABEL[link].replace(chr(10), ' ')} link, seed 0, median over "
           f"the five tool-call regimes. Sessions 1–20 are the low-edge sweep (jobs 13986440–45); 40 and "
           f"120 are the main grid. Top: the plain LRU baseline is uncontended below ~20 sessions. Bottom "
           f"left: offload only differs from local spill once the working set exceeds the edge's own "
           f"storage. Bottom right: shipping KV during tool calls loses even with a single session, "
           f"because one 5 GB round trip costs ~15 min against 15 s of recompute; a busier cloud "
           f"(less spill space) makes it less bad, not better, since less can be parked and fetched back.",
           top=1.0)
    fig.savefig(out / f"fig11_low_edge_busy_cloud_{tag}.png")
    plt.close(fig)


def fig_link_speed(df, out, tag, devices=("a100_80g", "jetson_agx_64g"), sessions_shown=(40, 120)):
    """The link axis in one figure: policy TTFT relative to LRU-leaf against the link's
    UPLOAD bandwidth (the offload direction), over every edge<->server profile present,
    from field cellular (5 Mb/s up) to 128x the measured campus link (15.5 Gb/s up).
    Profiles are placed at their upload bandwidth and labelled with the survey class.
    Seed 0, default capacities, 1 TB edge NVMe."""
    from edgekv.sim.cost import load_link
    present = [l for l in LINK_CLASS if l in set(df.link) and l not in ("cloud_wan", "lan_1g")]
    if len(present) < 4:
        return
    up = {}
    for l in present:
        lk = load_link(l)
        up[l] = (lk.bandwidth_up_bps or lk.bandwidth_bps) / 1e6
    links = sorted(present, key=lambda l: (up[l], l))
    d = df[(df.cost_model == "v2") & (df.topology == "edge_gpu") & (df.edge_prefill_slowdown == 1.0)
           & (df.kv_bytes_scale == 1.0) & (df.arrival_window_s == 7200.0) & (df.seed == 0)
           & (df.edge_nvme_bytes == DEFAULT_EDGE_NVME) & (df.server_hbm_bytes == DEFAULT_SERVER_HBM)
           & (df.server_dram_bytes == DEFAULT_SERVER_DRAM) & (df.link.isin(links)) & (df.device.isin(devices))
           & (df.sessions.isin(sessions_shown))]
    key = ["device", "regime", "sessions", "link"]
    g = d.groupby(key + ["policy"])[["ttft_mean", "link_bytes"]].mean().reset_index()
    base = g[g.policy == "LRU-leaf"].rename(columns={"ttft_mean": "base"})[key + ["base"]]
    m = g[g.policy != "LRU-leaf"].merge(base, on=key)
    m["ratio"] = m.ttft_mean / m.base
    m["link_up_mbps"] = m.link.map(up)
    m.to_csv(out / f"link_speed_{tag}.csv", index=False)
    pols = [p for p in POLICY_COLOR if p in set(m.policy)]
    sessions = sorted(m.sessions.unique())
    fig, axes = plt.subplots(len(sessions), len(devices), figsize=(7.2 * len(devices), 4.3 * len(sessions)),
                             sharey=True, squeeze=False)
    for i, sess in enumerate(sessions):
        for j, dev in enumerate(devices):
            ax = axes[i][j]
            for p in pols:
                dd = m[(m.policy == p) & (m.device == dev) & (m.sessions == sess)]
                r = dd.groupby("link").ratio.median()
                xs = [up[l] for l in links if l in r.index]
                ys = [r[l] for l in links if l in r.index]
                # the 1 ms RTT variant shares the measured bandwidth: plot it as a hollow marker
                main = [(x_, y_) for x_, y_, l in zip(xs, ys, [l for l in links if l in r.index]) if l != "campus_rtt1ms"]
                if main:
                    ax.plot([a_ for a_, _ in main], [b_ for _, b_ in main], "-o", color=POLICY_COLOR[p], lw=2, ms=5,
                            label=POLICY_DESC.get(p, p))
                if "campus_rtt1ms" in r.index:
                    ax.plot([up["campus_rtt1ms"]], [r["campus_rtt1ms"]], "o", mfc="none", mec=POLICY_COLOR[p], ms=8, mew=1.5)
            ax.axhline(1, color=C["ink2"], lw=1, ls=":")
            ax.axvline(up.get("campus_wan_phoenix", 121.2), color=C["grid"], lw=6, zorder=0)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xticks([up[l] for l in links if l != "campus_rtt1ms"])
            ax.set_xticklabels([f"{LINK_CLASS[l]}  ({up[l]:g} Mb/s up)" for l in links if l != "campus_rtt1ms"],
                               fontsize=6, rotation=90)
            ax.set_xticks([], minor=True)
            ax.set_title(f"{DEVICE_LABEL[dev]}, {sess} sessions", loc="left")
            if j == 0:
                ax.set_ylabel("TTFT ratio: policy ÷ LRU-leaf\n(log; <1 faster, >1 slower)")
    fig.supxlabel("link upload bandwidth, edge → server (Mb/s, log scale; tick label = profile class). "
                  "Grey band = the measured campus link; hollow marker = measured bandwidth at 1 ms RTT",
                  fontsize=8.5, y=-0.01)
    axes[0][-1].legend(title="cache policy", loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7.5, title_fontsize=8)
    fig.tight_layout()
    _frame(fig, "The whole link axis: from a field cellular modem to a 10 GbE path, when does offloading pay?",
           "Mean time-to-first-token of each policy relative to plain LRU-leaf (median over the five "
           "tool-call regimes) against the link's upload bandwidth, the direction KV is offloaded in. "
           "Profiles below the measured campus link come from the deployment classes in "
           "docs/14-autolab-link-survey.md (cellular, LEO satellite, research-vessel VSAT, business line); "
           "profiles above it are multiples of the measured link with its asymmetry and 14 ms RTT. Edge GPU "
           "+ server over the link, 1 TB edge NVMe, idle server, seed 0. Below the dotted line the policy "
           "beats LRU; above it loses.", top=1.0)
    fig.savefig(out / f"fig12_link_speed_{tag}.png")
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
    fig, axes = plt.subplots(1, len(devices), figsize=(5.4 * len(devices), 4.4), sharey=True, squeeze=False)
    w = 0.8 / len(pols)
    x = np.arange(len(REGIMES))
    for ax, dev in zip(axes[0], devices):
        dd = d[d.device == dev]
        for i, p in enumerate(pols):
            g = dd[dd.policy == p].set_index("regime").reindex(REGIMES)
            y = g["ttft_mean_mean"].values
            lo, hi = g["ttft_mean_min"].values, g["ttft_mean_max"].values
            xs = x + (i - (len(pols) - 1) / 2) * w
            ax.bar(xs, np.maximum(y, 1e-2), w * 0.92, color=POLICY_COLOR[p], label=POLICY_DESC.get(p, p),
                   edgecolor=C["surface"], linewidth=0.8)
            ax.vlines(xs, np.maximum(lo, 1e-2), np.maximum(hi, 1e-2), color=C["ink"], lw=1)
        base = dd[dd.policy == "LRU-leaf"].set_index("regime").reindex(REGIMES)["ttft_mean_mean"].values
        for j in range(len(REGIMES)):
            if not np.isnan(base[j]):
                ax.hlines(base[j], x[j] - 0.45, x[j] + 0.45, color=C["ink"], lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_xticks(x, [REGIME_LABEL[r] for r in REGIMES], fontsize=7.5)
        ax.set_title(DEVICE_LABEL[dev], loc="left")
        for yv, lab in ((60, "1 min"), (3600, "1 h"), (86400, "1 day")):
            ax.axhline(yv, color=C["grid"], lw=0.8)
            ax.text(len(REGIMES) - 0.5, yv, lab, fontsize=7, color=C["muted"], va="bottom", ha="right")
    fig.supxlabel(REGIME_AXIS, fontsize=8.5, y=-0.05)
    axes[0][0].set_ylabel("mean TTFT (seconds per request, log scale)")
    axes[0][-1].legend(title="cache policy (dotted line = LRU-leaf baseline)", loc="upper left",
                       bbox_to_anchor=(1.01, 1.0), fontsize=7.5, title_fontsize=8)
    _frame(fig, f"Every cache policy at the {LINK_LABEL[link].replace(chr(10), ' ')} link: "
                f"how long a request waits for its first token",
           f"{TOPO_LABEL.get(topology, topology)}, {sessions} concurrent sessions, 3 seeds (thin black "
           f"whisker = range over seeds), log scale, lower is better. Horizontal guides mark one minute, "
           f"one hour and one day of waiting. Bars at or above the dotted line are no better than the "
           f"plain LRU baseline.")
    fig.savefig(out / f"fig9_headline_{link}_{sessions}s_{tag}.png")
    plt.close(fig)


def ablation_table(df_all, out, tag, device="a100_80g", sessions=120, topology="edge_gpu"):
    """Side by side: mean TTFT per policy x link x regime under legacy / v2_unconstrained /
    v2 (FIFO). Separates the units fix from the queue. Also link utilisation and peak
    backlog under v2, which say whether the queue is a burst or a steady overload."""
    d = df_all[(df_all.device == device) & (df_all.sessions == sessions) & (df_all.topology == topology)
               & (df_all.edge_prefill_slowdown == 1.0) & (df_all.kv_bytes_scale == 1.0)
               & (df_all.edge_nvme_bytes == DEFAULT_EDGE_NVME) & (df_all.server_hbm_bytes == DEFAULT_SERVER_HBM) & (df_all.server_dram_bytes == DEFAULT_SERVER_DRAM)]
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
              & (df.arrival_window_s == 7200.0) & (df.edge_nvme_bytes == DEFAULT_EDGE_NVME) & (df.server_hbm_bytes == DEFAULT_SERVER_HBM) & (df.server_dram_bytes == DEFAULT_SERVER_DRAM)]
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
    fig_low_edge(df, out, a.tag)
    fig_link_speed(df, out, a.tag)
    ablation_table(df_all, out, a.tag)
    for topo in ("edge_gpu", "server_only"):
        rows = candidates_table(cls, out, a.tag, topo)
        if rows:
            print(topo, json.dumps(rows, indent=1))
    print(f"wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
