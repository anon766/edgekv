"""Six figures, two per takeaway of the Phase-I write-up, drawn from the EXISTING E2/E2b
sweep rows, the F3 gap analysis and the calibration files. Nothing is re-simulated.

    python -m edgekv.analysis.takeaway_figs --out experiments/E2-tier-sweep/figures/takeaways

Takeaway 1  moving KV is not always cheaper than recomputing it once a network is in the path
    T1a  per-transfer physics: fetch time vs prefill time against context length, per link class
    T1b  system outcome: offload policies' mean TTFT relative to LRU-leaf across the link axis
Takeaway 2  the link is shared by every session, even if it is private; combined transfers
            overwhelm it at low session counts
    T2a  what one request waits for (recompute / own fetch / queue behind others / write-back)
         as the session count grows at the measured campus link
    T2b  the link as a resource: worst queue backlog and offered load vs capacity, by link class
Takeaway 3  short retention timers expire before experiments finish; step counts do not
            distinguish a quick instrument action from hours of synthesis
    T3a  where the recompute falls relative to the SOTA timers, per regime (F3 gap buckets)
    T3b  "one step" spans six orders of magnitude; the same trace, same request count, in each
         regime: wall-clock span and KV byte-seconds held through stalls

Every CSV beside a figure holds exactly the numbers plotted (CLAUDE.md rule 3).
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from edgekv.analysis.e2_report import C, DEVICE_LABEL, REGIME_LABEL, _frame  # noqa: E402
from edgekv.paths import REPO  # noqa: E402

CELL = ["topology", "device", "link", "regime", "policy", "sessions"]
DEFAULTS = {"edge_nvme_bytes": 1e12, "server_hbm_bytes": 64e9, "server_dram_bytes": 512e9,
            "arrival_window_s": 7200.0, "edge_prefill_slowdown": 1.0, "kv_bytes_scale": 1.0,
            "data_footprint": None, "device_kv_budget_from": None}
OFFLOAD = "LRU-leaf+demote"
LRU = "LRU-leaf"
KV_BPT = 57344  # measured, calibration/pace_gpu.yaml (Qwen2.5-7B-Instruct fp16)
N_MAX = 1_048_576       # context axis upper end: streaming instrument data can push contexts past the usual agent sizes
N_FIT_MAX = 131_072     # the prefill fits were measured up to here; beyond it the quadratic is extrapolated


def _mark_extrapolation(ax, axis="x"):
    """Shade the part of the context axis where the prefill fit is extrapolated past its measured range."""
    if axis == "x":
        ax.axvspan(N_FIT_MAX, N_MAX * 1.5, color=C["grid"], alpha=0.45, lw=0, zorder=0)
        ax.text(N_FIT_MAX * 1.05, ax.get_ylim()[0] * 1.3, "prefill fit extrapolated\nbeyond its measured 131k", fontsize=6.8,
                color=C["ink2"], va="bottom")
    else:
        ax.axhspan(N_FIT_MAX, N_MAX * 1.5, color=C["grid"], alpha=0.45, lw=0, zorder=0)
        ax.text(ax.get_xlim()[0] * 1.2, N_FIT_MAX * 1.08, "prefill fit extrapolated beyond its measured 131k", fontsize=6.8, color=C["ink2"])


# ------------------------------------------------------------------ data
def load_rows(root, **override) -> pd.DataFrame:
    """All cost-model-v2, seed-0, default-configuration rows in results/e2b, last write wins
    per cell. The CacheScout proxy files and the corrupt-append directory are excluded.
    `override` replaces a default (e.g. edge_nvme_bytes=128e9 selects the small-NVMe sweep).
    `root` may be a list of directories; rows from later directories win (results/e2b_attrib
    re-ran the T2a cells with the own-vs-other queue-wait split, 2026-10-15)."""
    DEFAULTS_ = {**DEFAULTS, **override}
    roots = root if isinstance(root, (list, tuple)) else [root]
    files = [f for r in roots for f in sorted(glob.glob(str(pathlib.Path(r) / "*.jsonl")))]
    rows = []
    for f in files:
        if "cachescout" in f:
            continue
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("cost_model") != "v2" or r.get("seed") != 0:
                continue
            ok = True
            for k, v in DEFAULTS_.items():
                got = r.get(k)
                if v is None:
                    # rows written after the v3 work carry device_kv_budget_from="spec" (the pre-v3 default)
                    ok &= got in (None, "none", "", "spec")
                else:
                    ok &= (got is None) or abs(float(got) - v) < 1e-6 * max(1.0, v)
            if ok:
                r["_file"] = pathlib.Path(f).name
                rows.append(r)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(CELL, keep="last")
    return df


def profiles() -> dict:
    doc = yaml.safe_load((REPO / "calibration" / "link_profiles.yaml").read_text())
    out = {}
    for p in doc["profiles"]:
        out[p["name"]] = dict(down=float(p["bandwidth_bps"]),
                             up=float(p.get("bandwidth_up_bps", p["bandwidth_bps"])),
                             rtt=float(p["rtt_s"]), measured=bool(p.get("measured", False)))
    return out


def prefill_fit(name: str) -> dict:
    d = yaml.safe_load((REPO / "calibration" / f"{name}.yaml").read_text())
    q = d["prefill"]["server_gpu"]["fit_quadratic"]
    return {k: float(q[k]) for k in ("c0", "c1", "c2")}


def prefill_s(n: np.ndarray, q: dict) -> np.ndarray:
    t = q["c0"] + q["c1"] * n + q["c2"] * n * n
    return np.maximum(t, q["c1"] * n)


def ratio_vs_lru(df: pd.DataFrame, policy: str, metric: str = "ttft_mean") -> pd.DataFrame:
    base = df[df.policy == LRU].set_index(["topology", "device", "link", "regime", "sessions"])[metric]
    pol = df[df.policy == policy].set_index(["topology", "device", "link", "regime", "sessions"])
    out = pol.join(base.rename("base"), how="inner")
    out["ratio"] = out[metric] / out["base"]
    return out.reset_index()


# ------------------------------------------------------------------ T1a
def fig_t1a(out: pathlib.Path, lab_ctx_tokens: int | None):
    prof = profiles()
    n = np.logspace(3, np.log10(N_MAX), 160)
    kv = n * KV_BPT
    q_l40s, q_a100 = prefill_fit("pace_gpu"), prefill_fit("pace_gpu_a100")
    rec_l40s, rec_a100 = prefill_s(n, q_l40s), prefill_s(n, q_a100)
    rec_slow = rec_l40s * 10.0
    dram = 27.03e9  # measured HBM<->pinned DRAM, calibration/pace_gpu.yaml tiers.server_dram.read_bw
    links = [("host DRAM, 27 GB/s (measured)", None, dram, 1e-5, C["ink2"], "-"),
             ("10 GbE LAN (assumed)", "lan_10g", None, None, C["violet"], "-"),
             ("1 Gb/s LAN (assumed)", "lan_1g", None, None, C["blue"], "-"),
             ("500 Mb/s cloud WAN (assumed)", "cloud_wan", None, None, C["aqua"], "-"),
             ("campus 75 Mb/s down (measured)", "campus_wan_phoenix", None, None, C["orange"], "-"),
             ("cellular 30 Mb/s down (survey)", "cellular_field", None, None, C["red"], "--"),
             ("vessel VSAT 20 Mb/s, 600 ms (survey)", "vessel_vsat", None, None, C["magenta"], "--")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.28})
    rows = []
    for label, pname, bw, rtt, col, ls in links:
        if pname:
            bw, rtt = prof[pname]["down"] / 8.0, prof[pname]["rtt"]
        t = rtt + kv / bw
        ax.plot(n, t, color=col, ls=ls, lw=1.6, label=label)
        ax2.plot(n, t / rec_l40s, color=col, ls=ls, lw=1.6)
        for ni, ti, ri in zip(n, t, rec_l40s):
            rows.append(dict(link=label, context_tokens=ni, fetch_s=ti, recompute_l40s_s=ri))
    ax.fill_between(n, rec_a100, rec_slow, color=C["yellow"], alpha=0.18, lw=0)
    ax.plot(n, rec_l40s, color=C["yellow"], lw=2.4, label="recompute (prefill) on the L40S, measured fit")
    ax.plot(n, rec_a100, color=C["yellow"], lw=1.0, ls=":", label="recompute on the A100, measured fit")
    ax.plot(n, rec_slow, color=C["yellow"], lw=1.0, ls="--", label="recompute at 10× the L40S time (slow-edge assumption)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("context length (tokens); KV = 57,344 B/token")
    ax.set_ylabel("time to bring the context's KV back onto the GPU (s)")
    ax.set_title("absolute: fetch over each path vs recompute", loc="left", fontsize=9)
    ax2.axhline(1.0, color=C["ink"], lw=0.8)
    ax2.axhspan(1.0, 1e5, color=C["grid"], alpha=0.5, lw=0)
    ax2.text(1.1e3, 1.4, "above the line: recomputing is cheaper than fetching", fontsize=7.5, color=C["ink2"])
    ax2.text(1.1e3, 0.6, "below: fetching is cheaper", fontsize=7.5, color=C["ink2"], va="top")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(1e-3, 1e4)
    ax2.set_xlabel("context length (tokens)")
    ax2.set_ylabel("fetch time ÷ L40S recompute time")
    ax2.set_title("ratio: which is cheaper, and by how much", loc="left", fontsize=9)
    for a in (ax, ax2):
        _mark_extrapolation(a)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    _frame(fig, "Moving a context's KV is only cheaper than recomputing it when the path is fast enough",
           "Unloaded time to move one context's KV (one RTT + bytes ÷ bandwidth, fetch direction) for each path, "
           "against the time to recompute (prefill) the same tokens from the measured L40S quadratic fit "
           "(calibration/pace_gpu.yaml; A100 fit dotted; 10× slower edge GPU dashed, an assumption). Links from "
           "calibration/link_profiles.yaml; campus and host DRAM are measured, the rest are survey classes. No queueing: "
           "this is the price every prior system reasons about, one transfer with the path to itself.", top=0.98)
    fig.savefig(out / "T1a_fetch_vs_recompute_by_path.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T1a_fetch_vs_recompute_by_path.csv", index=False)


# ------------------------------------------------------------------ T1a, survey-only
# Every path below is a MEASURED or SURVEYED figure with a source in docs/14-autolab-link-survey.md
# (§1 table and Sources) or docs/17-runner-plan.md §6; none of the sweep's assumed profiles
# (lan_1g, lan_10g, cloud_wan, constrained_*) appears. Bandwidth = fetch direction (server → edge
# = download at the lab). A (lo, hi) pair draws the published range as a band.
SURVEY_PATHS = [
    # label, down Mb/s (or (lo, hi)), RTT s, source, colour, linestyle
    ("host DRAM 27 GB/s, measured here (E1 hbm_bench)", 27.03e9 * 8 / 1e6, 1e-5, "ours", "ink2", "-"),
    ("Science DMZ host, 6.7–9.4 Gb/s achieved (UMass→MGHPCC, Xu et al. SC17)", (6680.0, 9400.0), 3.48e-3, "literature, measured", "violet", "-"),
    ("Science DMZ host ≈ 1 Gb/s achieved on a 10 Gb/s port (Mutter & Shannigrahi 2024)", 1000.0, 10e-3, "literature, measured", "blue", "-"),
    ("US fixed broadband median ≈ 100 Mb/s down (Ookla 2025)", 100.0, 20e-3, "survey median", "aqua", "--"),
    ("US mobile median 235 Mb/s down, 48 ms (Ookla 1H 2024)", 235.0, 48e-3, "survey median", "green", "--"),
    ("campus host, untuned: 50–96 Mb/s (Mutter & Shannigrahi; UMass campus iperf)", (50.0, 95.6), 14.4e-3, "literature, measured", "yellow", "-"),
    ("campus over GT VPN 74.7 Mb/s down, 14.4 ms, measured here (F-4)", 74.7, 14.4e-3, "ours", "orange", "-"),
    ("Starlink 25–220 Mb/s down, < 50 ms (RIPE / arXiv measurements)", (25.0, 220.0), 50e-3, "literature, measured", "magenta", "-"),
    ("research vessel VSAT 20 Mb/s, ~600 ms GEO (UNOLS 2023 trial)", 20.0, 600e-3, "literature, trial", "red", "-"),
    ("McMurdo pre-Starlink 17 Mb/s shared by the station (Polar Journal)", 17.0, 600e-3, "literature", "red", ":"),
    ("field cellular ≈ 5 Mb/s down, ~100 ms (UAV connectivity study)", 5.0, 100e-3, "literature, measured", "ink2", ":"),
]


def fig_t1a_survey(out: pathlib.Path, lab_ctx_tokens: int | None):
    n = np.logspace(3, np.log10(N_MAX), 160)
    kv = n * KV_BPT
    q_l40s, q_a100 = prefill_fit("pace_gpu"), prefill_fit("pace_gpu_a100")
    rec_l40s, rec_a100 = prefill_s(n, q_l40s), prefill_s(n, q_a100)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0), gridspec_kw={"wspace": 0.26})
    rows = []
    for label, bw, rtt, src, col, ls in SURVEY_PATHS:
        c = C[col]
        if isinstance(bw, tuple):
            lo, hi = bw
            t_lo, t_hi = rtt + kv / (hi * 1e6 / 8), rtt + kv / (lo * 1e6 / 8)   # faster link → lower time
            ax.fill_between(n, t_lo, t_hi, color=c, alpha=0.22, lw=0)
            ax.plot(n, np.sqrt(t_lo * t_hi), color=c, lw=1.2, ls=ls, label=label)
            ax2.fill_between(n, t_lo / rec_l40s, t_hi / rec_l40s, color=c, alpha=0.22, lw=0)
            ax2.plot(n, np.sqrt(t_lo * t_hi) / rec_l40s, color=c, lw=1.2, ls=ls)
            for ni, a, b, ri in zip(n, t_lo, t_hi, rec_l40s):
                rows.append(dict(path=label, source=src, down_mbps_lo=lo, down_mbps_hi=hi, rtt_s=rtt, context_tokens=ni,
                                 fetch_s_fast=a, fetch_s_slow=b, recompute_l40s_s=ri))
        else:
            t = rtt + kv / (bw * 1e6 / 8)
            ax.plot(n, t, color=c, lw=1.6, ls=ls, label=label)
            ax2.plot(n, t / rec_l40s, color=c, lw=1.6, ls=ls)
            for ni, ti, ri in zip(n, t, rec_l40s):
                rows.append(dict(path=label, source=src, down_mbps_lo=bw, down_mbps_hi=bw, rtt_s=rtt, context_tokens=ni,
                                 fetch_s_fast=ti, fetch_s_slow=ti, recompute_l40s_s=ri))
    ax.plot(n, rec_l40s, color=C["ink"], lw=2.6, label="recompute (prefill) on the L40S, measured fit (E1)")
    ax.plot(n, rec_a100, color=C["ink"], lw=1.2, ls=":", label="recompute on the A100, measured fit")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("context length (tokens); KV = 57,344 B/token, measured")
    ax.set_ylabel("time to bring the context's KV back onto the GPU (s)")
    ax.set_title("absolute: fetch over each surveyed path vs recompute", loc="left", fontsize=9)
    ax2.axhline(1.0, color=C["ink"], lw=0.9)
    ax2.axhspan(1.0, 1e5, color=C["grid"], alpha=0.5, lw=0)
    ax2.text(1.1e3, 1.4, "above the line: recomputing is cheaper than fetching", fontsize=7.5, color=C["ink2"])
    ax2.text(1.1e3, 0.6, "below: fetching is cheaper", fontsize=7.5, color=C["ink2"], va="top")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(1e-3, 1e4)
    ax2.set_xlabel("context length (tokens)")
    ax2.set_ylabel("fetch time ÷ L40S recompute time")
    ax2.set_title("ratio: which is cheaper, and by how much", loc="left", fontsize=9)
    for a in (ax, ax2):
        _mark_extrapolation(a)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    _frame(fig, "On every path a lab has been measured to sit on, moving a context's KV costs more than recomputing it, except inside the host",
           "Unloaded time to move one context's KV (one RTT + bytes ÷ fetch-direction bandwidth) over paths whose speeds are measured or "
           "surveyed, never assumed: our own campus-VPN and host-DRAM measurements, two published campus-vs-Science-DMZ measurements, "
           "Ookla medians, Starlink measurement studies, the UNOLS vessel trial and McMurdo (docs/14-autolab-link-survey.md; "
           "docs/17 §6). Bands = the published range. Against the measured L40S / A100 prefill fits. No queueing: one transfer with "
           "the path to itself.", top=0.98)
    fig.savefig(out / "T1a_survey_fetch_vs_recompute.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T1a_survey_fetch_vs_recompute.csv", index=False)


# ------------------------------------------------------------------ T1c: the crossover itself
def fig_t1c_crossover(out: pathlib.Path, lab_ctx_tokens: int | None):
    """Break-even link bandwidth B*(n) = KV bytes(n) / recompute_time(n): fetching a context's KV
    beats recomputing it only on a path faster than B*. Left: B* vs context length for the measured
    L40S and A100 fits and for hypothetically slower edge GPUs; surveyed paths as horizontal lines
    (RTT ignored: it moves the boundary only below ~2k tokens on every path but GEO VSAT). Right:
    the prefill slowdown (relative to the L40S) at which each surveyed path breaks even, at the two
    reference contexts."""
    q_l40s, q_a100 = prefill_fit("pace_gpu"), prefill_fit("pace_gpu_a100")
    n = np.logspace(3, np.log10(N_MAX), 240)
    kv_bits = n * KV_BPT * 8
    paths = [("host DRAM 27 GB/s (measured here)", 27.03e9 * 8, C["ink2"], "host DRAM"),
             ("Science DMZ 6.7–9.4 Gb/s achieved (Xu et al.)", (6.68e9, 9.4e9), C["violet"], "DMZ 6.7–9.4 Gb/s"),
             ("Science DMZ ≈ 1 Gb/s achieved (Mutter & Shannigrahi)", 1e9, C["blue"], "DMZ ≈ 1 Gb/s"),
             ("US mobile median 235 Mb/s (Ookla)", 235e6, C["green"], "US mobile 235"),
             ("Starlink 25–220 Mb/s (measured studies)", (25e6, 220e6), C["magenta"], "Starlink 25–220"),
             ("US fixed median ≈ 100 Mb/s (Ookla)", 100e6, C["aqua"], "US fixed 100"),
             ("campus over VPN 74.7 Mb/s (measured here)", 74.7e6, C["orange"], "campus VPN 74.7"),
             ("vessel VSAT 20 Mb/s (UNOLS trial)", 20e6, C["red"], "vessel VSAT 20"),
             ("field cellular ≈ 5 Mb/s (UAV study)", 5e6, C["ink"], "field cellular 5")]
    fits = [("L40S, measured fit", prefill_s(n, q_l40s), C["ink"], "-", 2.4),
            ("A100, measured fit", prefill_s(n, q_a100), C["ink"], ":", 1.4),
            ("edge GPU 3× slower than the L40S (assumption)", 3 * prefill_s(n, q_l40s), C["yellow"], "--", 1.4),
            ("edge GPU 10× slower (assumption)", 10 * prefill_s(n, q_l40s), C["yellow"], "-", 1.8),
            ("edge GPU 30× slower (assumption)", 30 * prefill_s(n, q_l40s), C["yellow"], "-.", 1.4)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"wspace": 0.42, "width_ratios": [1.3, 1]})
    rows = []
    for label, rec, col, ls, lw in fits:
        bstar = kv_bits / rec
        ax.plot(bstar / 1e6, n, color=col, ls=ls, lw=lw, label=f"break-even: {label}")
        for ni, bi in zip(n, bstar):
            rows.append(dict(panel="breakeven_bandwidth", fit=label, context_tokens=ni, breakeven_mbps=bi / 1e6))
    ax.fill_betweenx(n, kv_bits / prefill_s(n, q_l40s) / 1e6, 1e7, color=C["aqua"], alpha=0.08, lw=0)
    ax.text(3e4, 1.2e3, "right of a GPU's line:\nfetching beats recomputing\non that GPU", fontsize=7.5, color=C["ink2"])
    ax.text(1.2, 1.2e3, "left: recomputing\nis cheaper", fontsize=7.5, color=C["ink2"])
    for label, bw, col, short in paths:
        if isinstance(bw, tuple):
            ax.axvspan(bw[0] / 1e6, bw[1] / 1e6, color=col, alpha=0.18, lw=0, label=label)
            ax.axvline(np.sqrt(bw[0] * bw[1]) / 1e6, color=col, lw=0.8, ls=":")
        else:
            ax.axvline(bw / 1e6, color=col, lw=1.0, label=label)
    ax.axhline(63460, color=C["muted"], lw=0.8, ls=":")
    ax.text(1.2, 63460 * 1.08, "63k tokens: attention cost = linear cost on the L40S (fit crossover)", fontsize=6.8, color=C["muted"])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 1e7); ax.set_ylim(1e3, N_MAX * 1.2)
    _mark_extrapolation(ax, axis="y")
    ax.set_xlabel("path bandwidth in the fetch direction (Mb/s, log)")
    ax.set_ylabel("context length (tokens, log)")
    ax.set_title("where fetching a context's KV breaks even with recomputing it", loc="left", fontsize=9)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    # right: slowdown needed for each path to break even, at two contexts
    ctxs = [(100_000, "100k-token context", C["orange"]),
            (1_000_000, "1M-token context (fit extrapolated)", C["blue"])]
    ys = np.arange(len(paths))[::-1]
    for k, (nc, lab, col) in enumerate(ctxs):
        rec = prefill_s(np.array([nc]), q_l40s)[0]
        for y, (label, bw, pc, short) in zip(ys, paths):
            if isinstance(bw, tuple):
                lo, hi = [(nc * KV_BPT * 8 / b) / rec for b in bw]   # slowdown s* = fetch_time / recompute_time
                ax2.plot([hi, lo], [y + (0.18 if k == 0 else -0.18)] * 2, color=col, lw=5, alpha=0.85, solid_capstyle="butt")
                rows.append(dict(panel="slowdown_to_breakeven", path=label, context_tokens=nc, slowdown_lo=hi, slowdown_hi=lo))
            else:
                sstar = (nc * KV_BPT * 8 / bw) / rec
                ax2.plot([sstar], [y + (0.18 if k == 0 else -0.18)], marker="o", ms=6, color=col, label=lab if y == ys[0] else None)
                rows.append(dict(panel="slowdown_to_breakeven", path=label, context_tokens=nc, slowdown_lo=sstar, slowdown_hi=sstar))
    ax2.axvline(1.0, color=C["ink"], lw=1.0)
    ax2.axvspan(1e-3, 1.0, color=C["aqua"], alpha=0.08, lw=0)
    ax2.text(0.8, 0.3, "fetch already\ncheaper on\nthe L40S", fontsize=7, color=C["ink2"], ha="right", va="bottom")
    ax2.axvline(10, color=C["yellow"], lw=0.8, ls="--"); ax2.text(11, 0.3, "10× slower:\nthe sweep's\nslow-edge\nsensitivity", fontsize=6.5, color=C["ink2"], va="bottom")
    ax2.set_yticks(ys); ax2.set_yticklabels([pth[3] for pth in paths], fontsize=7.5)
    ax2.set_ylim(-0.7, len(paths) - 0.3)
    ax2.set_xscale("log"); ax2.set_xlim(1e-3, 1e4)
    ax2.set_xlabel("how many times slower than the L40S the edge GPU's prefill must be\nbefore fetching over this path breaks even (log)")
    ax2.set_title("the device lever: slowdown needed per path", loc="left", fontsize=9)
    ax2.legend(fontsize=7, loc="upper right")
    _frame(fig, "The crossover: outside the host, only a Science-DMZ path beats recompute on an L40S-class GPU at 100k tokens; the campus link needs a GPU 35× slower",
           "Break-even bandwidth B*(n) = KV bytes of the context ÷ time to recompute it (prefill), from the measured L40S and A100 fits and "
           "hypothetically slower edge GPUs (RTT ignored: it matters only below ~2k tokens, except on 600 ms GEO VSAT). A path to the "
           "right of a GPU's line makes fetching cheaper for that GPU. Vertical lines / bands: the measured or surveyed paths of "
           "T1a_survey. Right: the same break-even expressed as the prefill slowdown each path needs, at 100k and 1M tokens.", top=0.98)
    fig.savefig(out / "T1c_crossover_map.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T1c_crossover_map.csv", index=False)


# ------------------------------------------------------------------ T1d: one figure per GPU
GPU_CASES = [
    # key, short name (title), long description (subtitle), calibration, slowdown, kind
    ("l40s", "NVIDIA L40S (measured)", "NVIDIA L40S, measured prefill fit (E1, calibration/pace_gpu.yaml)", "pace_gpu", 1.0, "measured"),
    ("a100", "NVIDIA A100 80 GB (measured)", "NVIDIA A100 80 GB, measured prefill fit (calibration/pace_gpu_a100.yaml)", "pace_gpu_a100", 1.0, "measured"),
    ("edge3x", "an edge GPU 3× slower than the L40S (assumption)", "hypothetical edge GPU, 3× the L40S prefill time", "pace_gpu", 3.0, "assumption"),
    ("edge10x", "an edge GPU 10× slower than the L40S (assumption)", "hypothetical edge GPU, 10× the L40S prefill time (the sweep's slow-edge sensitivity)", "pace_gpu", 10.0, "assumption"),
    ("edge30x", "an edge GPU 30× slower than the L40S (assumption)", "hypothetical edge GPU, 30× the L40S prefill time", "pace_gpu", 30.0, "assumption"),
]
N_MIN_CROSS = 2000   # below this the RTT, not the bytes, decides; a crossing there says nothing about context


def _short(label: str) -> str:
    import re
    return re.split(r",| \(| achieved| shared| down|, measured", label)[0].replace("Science DMZ host", "Science DMZ")


def _crossings(n, fetch, rec):
    """Context lengths where fetch − recompute changes sign (linear interpolation in log n)."""
    d = fetch - rec
    idx = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    out = []
    for i in idx:
        x0, x1 = np.log(n[i]), np.log(n[i + 1])
        w = d[i] / (d[i] - d[i + 1])
        out.append(float(np.exp(x0 + w * (x1 - x0))))
    return out


def fig_t1d_per_gpu(out: pathlib.Path, lab_ctx_tokens: int | None):
    n = np.logspace(np.log10(500), np.log10(N_MAX), 800)
    kv = n * KV_BPT
    rows = []
    for key, short_name, title, calib, slow, kind in GPU_CASES:
        rec = slow * prefill_s(n, prefill_fit(calib))
        fig, ax = plt.subplots(figsize=(10.5, 6.0))
        ax.plot(n, rec, color=C["ink"], lw=3.0, label=f"recompute (prefill) on this GPU [{kind}]", zorder=5)
        table = []
        for label, bw, rtt, src, col, ls in SURVEY_PATHS:
            c = C[col]
            if isinstance(bw, tuple):
                lo, hi = bw
                t_fast, t_slow = rtt + kv / (hi * 1e6 / 8), rtt + kv / (lo * 1e6 / 8)
                ax.fill_between(n, t_fast, t_slow, color=c, alpha=0.18, lw=0)
                ax.plot(n, np.sqrt(t_fast * t_slow), color=c, lw=1.1, ls=ls, label=label)
                xf = [x for x in _crossings(n, t_fast, rec) if x >= N_MIN_CROSS]
                xs_ = [x for x in _crossings(n, t_slow, rec) if x >= N_MIN_CROSS]
                for x in xf + xs_:
                    ax.plot([x], [np.interp(x, n, rec)], marker="o", ms=7, mfc="white", mec=c, mew=1.8, zorder=6)
                    ax.annotate(f"{x/1e3:.0f}k", (x, np.interp(x, n, rec)), textcoords="offset points", xytext=(6, -12), fontsize=7, color=c)
                if xf and xs_:
                    cross = f"crosses at {min(xf+xs_)/1e3:.0f}k–{max(xf+xs_)/1e3:.0f}k (band)"
                elif xf or xs_:
                    cross = f"crosses at {(xf or xs_)[0]/1e3:.0f}k on its {'fast' if xf else 'slow'} edge; the other edge never"
                else:
                    cross = None
                end_ratio = (np.sqrt(t_fast[-1] * t_slow[-1])) / rec[-1]
                rows.append(dict(gpu=key, path=label, crossover_fast_edge=xf[0] if xf else None, crossover_slow_edge=xs_[0] if xs_ else None,
                                 ratio_at_1m=end_ratio))
            else:
                t = rtt + kv / (bw * 1e6 / 8)
                ax.plot(n, t, color=c, lw=1.6, ls=ls, label=label)
                xc = [x for x in _crossings(n, t, rec) if x >= N_MIN_CROSS]
                for x in xc:
                    ax.plot([x], [np.interp(x, n, rec)], marker="o", ms=7, mfc="white", mec=c, mew=1.8, zorder=6)
                    ax.annotate(f"{x/1e3:.0f}k", (x, np.interp(x, n, rec)), textcoords="offset points", xytext=(6, -12), fontsize=7, color=c)
                cross = f"crosses at {xc[0]/1e3:.0f}k tokens" if xc else None
                end_ratio = t[-1] / rec[-1]
                rows.append(dict(gpu=key, path=label, crossover_fast_edge=xc[0] if xc else None, crossover_slow_edge=None, ratio_at_1m=end_ratio))
            short = _short(label)
            if cross:
                table.append(f"{short:<22s} {cross}")
            else:
                side = "fetch always cheaper" if end_ratio < 1 else "recompute always cheaper"
                table.append(f"{short:<22s} {side} ({end_ratio:.2g}× at 1M)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(500, N_MAX)
        ax.set_xlabel("context length (tokens, log); KV = 57,344 B/token")
        ax.set_ylabel("time to have the context's KV on the GPU (s, log)")
        _mark_extrapolation(ax)
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
        _frame(fig, f"Crossover on {short_name}: where fetching a context's KV stops being cheaper than recomputing it",
               f"{title}. Each coloured line is the unloaded time to fetch the context's KV over one measured or surveyed path "
               "(one RTT + bytes ÷ fetch-direction bandwidth; bands = published range). An open marker is where that path's fetch "
               "time equals this GPU's recompute time; left of the marker fetching is cheaper, right of it recomputing is. Paths "
               "without a marker never cross between 2k and 1M tokens (below 2k the RTT, not the bytes, decides). Shaded: the prefill fit "
               "extrapolated beyond its measured 131k. No queueing, one transfer with the path to itself.", top=0.98)
        fig.savefig(out / f"T1d_crossover_{key}.png")
        plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T1d_crossover_per_gpu.csv", index=False)


# ------------------------------------------------------------------ slide: 10x edge GPU, pared down
def fig_slide_crossover_edge10x(out: pathlib.Path, slow: float = 10.0, n_lo: int = 50_000, n_hi: int = 500_000):
    """Slide version of T1d_crossover_edge10x: white background, no shading, 50k-500k tokens, only the
    paths an autolab would plausibly sit on that cross in the window, plus one DMZ reference line."""
    n = np.logspace(np.log10(n_lo), np.log10(n_hi), 600)
    kv = n * KV_BPT
    rec = slow * prefill_s(n, prefill_fit("pace_gpu"))
    paths = [  # label, down Mb/s or (lo, hi), rtt s, colour, linestyle
        ("Science DMZ host, ≈ 1 Gb/s achieved (reference)", 1000.0, 10e-3, C["blue"], "-"),
        ("US fixed broadband median, ≈ 100 Mb/s down (Ookla)", 100.0, 20e-3, C["aqua"], "--"),
        ("untuned campus host, 50–96 Mb/s (two published measurements)", (50.0, 95.6), 14.4e-3, C["yellow"], "-"),
        ("campus over the GT VPN, 74.7 Mb/s down (measured here)", 74.7, 14.4e-3, C["orange"], "-"),
    ]
    with plt.rc_context({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#bbbbbb",
                         "grid.color": "#e8e8e8", "font.size": 11, "axes.labelsize": 12, "legend.fontsize": 10}):
        fig, ax = plt.subplots(figsize=(10, 6.2))
        ax.plot(n, rec, color="black", lw=3.2, label=f"recompute (prefill) on an edge GPU {slow:.0f}× slower than the L40S", zorder=5)
        rows = []
        for label, bw, rtt, col, ls in paths:
            if isinstance(bw, tuple):
                lo, hi = bw
                t_fast, t_slow = rtt + kv / (hi * 1e6 / 8), rtt + kv / (lo * 1e6 / 8)
                ax.fill_between(n, t_fast, t_slow, color=col, alpha=0.18, lw=0)
                ax.plot(n, np.sqrt(t_fast * t_slow), color=col, lw=1.6, ls=ls, label=label)
                xs = [x for x in _crossings(n, t_fast, rec) + _crossings(n, t_slow, rec)]
                mid = _crossings(n, np.sqrt(t_fast * t_slow), rec)
                for x, tag in [(x, "") for x in mid] + ([(xs[0], " (fast edge)")] if (xs and not mid) else []):
                    ax.plot([x], [np.interp(x, n, rec)], marker="o", ms=10, mfc="white", mec=col, mew=2.2, zorder=6)
                    ax.annotate(f"{x/1e3:.0f}k{tag}", (x, np.interp(x, n, rec)), textcoords="offset points", xytext=(-10, 26), fontsize=10, color=col, ha="right")
                rows.append(dict(path=label, crossover_mid=mid[0] if mid else None, crossover_edges=xs))
            else:
                t = rtt + kv / (bw * 1e6 / 8)
                ax.plot(n, t, color=col, lw=2.0, ls=ls, label=label)
                xc = _crossings(n, t, rec)
                for x in xc:
                    ax.plot([x], [np.interp(x, n, rec)], marker="o", ms=10, mfc="white", mec=col, mew=2.2, zorder=6)
                    ax.annotate(f"{x/1e3:.0f}k", (x, np.interp(x, n, rec)), textcoords="offset points", xytext=(8, -16), fontsize=10, color=col)
                rows.append(dict(path=label, crossover_mid=xc[0] if xc else None, crossover_edges=xc))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(n_lo, n_hi)
        ax.set_xticks([50e3, 100e3, 200e3, 500e3]); ax.set_xticklabels(["50k", "100k", "200k", "500k"])
        ax.set_xticks([], minor=True)
        ax.set_xlabel("context length (tokens)")
        ax.set_ylabel("time to have the context's KV on the GPU (s)")
        ax.grid(True, which="major", lw=0.6); ax.grid(False, which="minor")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.text(0.02, 0.97, "below the black line: fetching the KV is cheaper\nabove it: recomputing is cheaper", transform=ax.transAxes,
                fontsize=10, va="top", color="#444444")
        ax.legend(loc="lower right", frameon=False)
        fig.text(0.01, 0.005, "Fetch = one RTT + KV bytes ÷ fetch-direction bandwidth (57,344 B/token, measured). Recompute = 10 × the L40S prefill fit measured in E1 "
                 "(extrapolated above 131k). Markers: fetch time = recompute time.".replace("10 ×", f"{slow:.0f} ×"), fontsize=8, color="#666666")
        stem = f"slide_crossover_edge{slow:.0f}x"
        fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
        fig.savefig(out / f"{stem}.svg", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    pd.DataFrame(rows).to_csv(out / f"{stem}.csv", index=False)


# ------------------------------------------------------------------ T1b
def fig_t1b(df: pd.DataFrame, out: pathlib.Path, devices=("a100_80g", "jetson_agx_64g"), sessions=120):
    prof = profiles()
    pols = [(OFFLOAD, "offload: move evicted KV across the link, fetch back on use", C["orange"], "o"),
            ("stall-offload(300s)", "stall-offload 300 s: ship a session's KV when its tool call will exceed 5 min", C["red"], "s"),
            ("LRU-leaf+cost-aware", "cost-aware: cross the link only if fetching back beats recomputing", C["violet"], "^")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    rows = []
    for ax, device in zip(axes, devices):
        for pol, desc, col, mk in pols:
            r = ratio_vs_lru(df, pol)
            r = r[(r.device == device) & (r.sessions == sessions)]
            edge = r[(r.topology == "edge_gpu") & (r.link != "none")].copy()
            edge["bw"] = edge.link.map(lambda l: prof[l]["down"] / 1e6)
            g = edge.groupby(["link", "bw"]).ratio.agg(["median", "min", "max"]).reset_index().sort_values("bw")
            ax.plot(g.bw, g["median"], color=col, marker=mk, ms=4, lw=1.4, label=desc if device == devices[0] else None)
            ax.fill_between(g.bw, g["min"], g["max"], color=col, alpha=0.15, lw=0)
            for _, rr in g.iterrows():
                rows.append(dict(device=device, sessions=sessions, policy=pol, link=rr.link, down_mbps=rr.bw, ratio_median=rr["median"],
                                 ratio_min=rr["min"], ratio_max=rr["max"], n_regimes=int((edge.link == rr.link).sum())))
            so = r[r.topology == "server_only"]
            if len(so):
                x = 27.03e9 * 8 / 1e6
                ax.errorbar([x], [so.ratio.median()], yerr=[[so.ratio.median() - so.ratio.min()], [so.ratio.max() - so.ratio.median()]],
                            color=col, marker=mk, ms=6, mfc="white", capsize=2, lw=1)
                rows.append(dict(device=device, sessions=sessions, policy=pol, link="server_only (host DRAM)", down_mbps=x,
                                 ratio_median=so.ratio.median(), ratio_min=so.ratio.min(), ratio_max=so.ratio.max(), n_regimes=len(so)))
        ax.axhline(1.0, color=C["ink"], lw=0.9)
        ax.axvspan(1e4 * 5, 1e6, color=C["grid"], alpha=0.6, lw=0)
        ax.text(27.03e9 * 8 / 1e6, 1.3, "datacenter:\nhost DRAM\n27 GB/s", ha="center", fontsize=7, color=C["ink2"])
        ax.axvline(prof["campus_wan_phoenix"]["down"] / 1e6, color=C["muted"], lw=0.8, ls=":")
        ax.text(prof["campus_wan_phoenix"]["down"] / 1e6, 2e-1, " measured\n campus", fontsize=7, color=C["muted"])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{DEVICE_LABEL[device]}, {sessions} edge sessions", loc="left", fontsize=9)
        ax.set_xlabel("edge ↔ server path bandwidth, fetch direction (Mb/s, log)")
    axes[0].set_ylabel("mean TTFT ÷ LRU-leaf's (log)\n1 = same as recompute; above = worse")
    axes[0].legend(fontsize=7, loc="upper right")
    _frame(fig, "The same offload mechanisms win in the datacenter and lose by 10³–10⁵× across a measured campus link",
           f"Simulated mean TTFT of each link-crossing policy divided by plain LRU-leaf (drop and recompute), {sessions} edge sessions "
           "(the working set exceeds the 1 TB edge NVMe, so evicted KV crosses the link), edge topology, cost model v2, seed 0. "
           "Line = median over the five tool-call regimes, band = their range. x = fetch-direction bandwidth of the profile (cellular "
           "30 Mb/s … 10 GbE; campus measured, others survey classes). Open markers at the right: the same policies with no link at all "
           "(server_only, host DRAM as the lower tier), where they were designed to run.", top=0.98)
    fig.savefig(out / "T1b_offload_ratio_vs_link_axis.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T1b_offload_ratio_vs_link_axis.csv", index=False)


# ------------------------------------------------------------------ T2a
STALL = "stall-offload(300s)"


T2A_LINKS = {   # profile -> (plain-English description with its source, filename tag)
    "campus_wan_phoenix": ("the measured campus link (74.7 Mb/s down / 121 Mb/s up, 14 ms, over the GT VPN)", "campus"),
    "lan_1g": ("an assumed 1 Gb/s symmetric LAN, 1 ms", "lan1g"),
    "broadband_business": ("a business broadband line, 300 Mb/s down / 30 Mb/s up, 20 ms (survey class D)", "business"),
    "starlink": ("Starlink, 100 Mb/s down / 15 Mb/s up, 40 ms (survey class E)", "starlink"),
    "cellular_field": ("a field cellular modem, 30 Mb/s down / 5 Mb/s up, 60 ms (survey class D)", "cellular"),
    "vessel_vsat": ("a research vessel's GEO VSAT, 20 / 20 Mb/s, 600 ms (UNOLS trial; survey class E)", "vsat"),
    "umass_campus": ("the UMass campus host → MGHPCC Internet path, iperf 95.6 Mb/s, 5.4 ms (Xu et al. SC17; literature-measured, symmetric assumed)", "umass_campus"),
    "umass_dmz": ("the UMass Science-DMZ → MGHPCC path, iperf 9.40 Gb/s, 3.5 ms (Xu et al. SC17; literature-measured, symmetric assumed)", "umass_dmz"),
}


def fig_t2a(df: pd.DataFrame, out: pathlib.Path, link="campus_wan_phoenix", regime="lab_mid",
            devices=("a100_80g", "jetson_agx_64g"), policy=STALL, drop_self: bool = False):
    """`drop_self` (2026-10-20, dax): the same figure with the session's SELF-interference taken out of the
    policy's TTFT: the time a request spent queued behind its own session's earlier transfers and the time
    it waited for its own upload to land. What remains is the cost of the link itself plus contention with
    OTHER sessions, i.e. the view in which an orchestrator never lets a session trip over its own traffic.
    Needs rows with the own-vs-other split (results/e2b_attrib); silently skipped otherwise."""
    link_desc, link_tag = T2A_LINKS.get(link, (link, link))
    # the own-vs-other split exists only for cells re-run after 2026-10-15; decide per link and
    # regime, over the rows this figure draws, not over the whole frame (a global test made the
    # other links' figures use NaN splits, i.e. a zero queue share -- 2026-10-20)
    mine = df[(df.topology == "edge_gpu") & (df.device.isin(devices)) & (df.link == link)
              & (df.regime == regime) & (df.policy == policy)]
    have_split = ("link_queue_wait_other_s" in df.columns and len(mine) > 0
                  and mine.link_queue_wait_other_s.notna().all())
    if drop_self and not have_split:
        return
    if drop_self:
        comps = [("recompute_s", "recompute the missed prefix (also paid by LRU-leaf)", C["yellow"]),
                 ("fetch_own_s", "this request's own fetch: RTT + bytes ÷ bandwidth, link to itself", C["blue"]),
                 ("queue_other_s", "waiting behind OTHER sessions' transfers on the link", C["magenta"]),
                 ("evict_wait_s", "waiting for its own evictions' write-back to leave the host", C["red"])]
    elif have_split:
        comps = [("recompute_s", "recompute the missed prefix (also paid by LRU-leaf)", C["yellow"]),
                 ("fetch_own_s", "this request's own fetch: RTT + bytes ÷ bandwidth, link to itself", C["blue"]),
                 ("queue_self_s", "waiting on ITS OWN earlier transfers (upload not yet landed, or queued behind itself)", C["orange"]),
                 ("queue_other_s", "waiting behind OTHER sessions' transfers on the link", C["magenta"]),
                 ("evict_wait_s", "waiting for its own evictions' write-back to leave the host", C["red"])]
    else:
        comps = [("recompute_s", "recompute the missed prefix (also paid by LRU-leaf)", C["yellow"]),
                 ("fetch_own_s", "this request's own fetch: RTT + bytes ÷ bandwidth, link to itself", C["blue"]),
                 ("queue_s", "waiting in the link's queue behind the other transfers in flight", C["orange"]),
                 ("evict_wait_s", "waiting for its own evictions' write-back to leave the host", C["red"])]
    fig, axes = plt.subplots(2, len(devices), figsize=(11, 6.4), sharex="col",
                             gridspec_kw={"hspace": 0.12, "wspace": 0.18, "height_ratios": [1.1, 1]})
    rows = []
    for j, dev in enumerate(devices):
        sel = df[(df.topology == "edge_gpu") & (df.device == dev) & (df.link == link) & (df.regime == regime)]
        off = sel[sel.policy == policy].sort_values("sessions")
        lru = sel[sel.policy == LRU].set_index("sessions").ttft_mean
        xs = np.arange(len(off))
        per = pd.DataFrame({
            "sessions": off.sessions.values,
            "recompute_s": off.recompute_seconds.values / off.n_requests.values,
            "fetch_own_s": (off.transfer_seconds.values - off.link_queue_wait_seconds.values) / off.n_requests.values,
            "queue_s": off.link_queue_wait_seconds.values / off.n_requests.values,
            "queue_self_s": ((off.link_queue_wait_self_s.fillna(0) + off.link_queue_wait_avail_s.fillna(0)).values / off.n_requests.values
                             if have_split else np.nan),
            "queue_other_s": (off.link_queue_wait_other_s.fillna(0).values / off.n_requests.values if have_split else np.nan),
            "evict_wait_s": off.evict_wait_seconds.values / off.n_requests.values,
            "ttft_mean_offload": off.ttft_mean.values,
            "ttft_mean_lru": [lru.get(s, np.nan) for s in off.sessions.values],
            "device": dev, "link": link, "regime": regime})
        rows.append(per)
        if have_split:
            per["ttft_mean_offload_noself"] = per.ttft_mean_offload - per.queue_self_s
        top, bot = axes[0, j], axes[1, j]
        if drop_self:
            top.plot(xs, per.ttft_mean_offload, color=C["red"], marker="s", ms=3, lw=0.9, alpha=0.35,
                     label="stall-offload 300 s as simulated (open-loop: a session can queue behind its own transfers)")
            top.plot(xs, per.ttft_mean_offload_noself, color=C["red"], marker="s", ms=4, lw=1.6,
                     label="stall-offload 300 s with self-interference removed (own-queue and own-upload waits taken out)")
        else:
            top.plot(xs, per.ttft_mean_offload, color=C["red"], marker="s", ms=4, lw=1.6,
                     label="stall-offload 300 s: ship a session's KV to the server when its tool call will exceed 5 min")
        top.plot(xs, per.ttft_mean_lru, color=C["ink2"], marker="o", ms=4, lw=1.6, label="LRU-leaf (drop + recompute)")
        top.plot(xs, per.fetch_own_s + per.recompute_s, color=C["blue"], ls="--", lw=1.1,
                 label="the same policy if every transfer had the link to itself (own fetch + recompute)")
        top.set_yscale("log")
        top.set_title(DEVICE_LABEL[dev], loc="left", fontsize=9)
        total = per[[c for c, _, _ in comps]].sum(axis=1).replace(0, np.nan)
        bottom = np.zeros(len(per))
        for c, lab, col in comps:
            share = 100 * per[c] / total
            bot.bar(xs, share, bottom=bottom, color=col, width=0.7, label=lab)
            bottom += share.fillna(0).values
        bot.set_ylim(0, 100)
        bot.set_xticks(xs); bot.set_xticklabels([str(int(s)) for s in per.sessions])
        bot.set_xlabel("concurrent edge sessions (the swept points: " + ", ".join(str(int(v)) for v in per.sessions) + ")")
        if j == 0:
            top.set_ylabel("mean TTFT per request (s, log)")
            bot.set_ylabel("share of the policy's mean TTFT (%)")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
    allrows = pd.concat(rows)
    qshare = (allrows.queue_s / (allrows.recompute_s + allrows.fetch_own_s + allrows.queue_s + allrows.evict_wait_s)).max()
    if have_split:
        link_desc += ("; the queue wait is split into time behind the session's OWN earlier transfers (including an upload "
                      "that had not landed when it returned) and time behind other sessions'")
    worst = ((allrows.ttft_mean_offload_noself if drop_self else allrows.ttft_mean_offload) / allrows.ttft_mean_lru).max()
    if drop_self:
        other_share = (allrows.queue_other_s / (allrows.recompute_s + allrows.fetch_own_s + allrows.queue_other_s + allrows.evict_wait_s)).max()
        title = (f"Self-interference removed, the stall offload is still {worst:,.0f}× LRU-leaf at worst ({link_tag}): "
                 f"the link's own serialisation does it, before any contention"
                 if other_share < 0.5 else
                 f"Self-interference removed, the stall offload still queues behind the other sessions on the link ({link_tag})")
    elif qshare < 0.2 and worst < 20:
        title = (f"On this path the stall offload prices honestly: the link never queues up to 120 sessions ({link_tag}); "
                 "it still trails recompute until the device itself is contended")
    else:
        title = f"Priced one transfer at a time the stall offload is minutes; on the shared link it queues for hours, from one session ({link_tag})"
    if drop_self:
        link_desc += ("; SELF-INTERFERENCE REMOVED: the time a request waited behind its own session's earlier transfers, and the "
                      "time it waited for its own upload to land, are subtracted from the policy's TTFT and left out of the shares. "
                      "The replay is open-loop (a session's next request arrives at its trace time even if its last transfer has "
                      "not finished), so that self-wait is partly an artefact; removing all of it is the optimistic bound")
    _frame(fig, title,
           "Top: simulated mean time-to-first-token of the stall-offload policy (TokenCake's mechanism given the TRUE stall length) vs "
           f"plain LRU-leaf as the number of concurrent edge sessions grows, over {link_desc}, "
           f"{REGIME_LABEL[regime].replace(chr(10), ' ')} regime, cost model v2, seed 0 (low-session points from the low-edge sweeps, "
           "40/120 from the main grid and link sweeps; 1 TB edge NVMe, full server). Dashed: what it would cost if each transfer had the "
           "link to itself. Bottom: where the waiting goes. The link is private to this lab; the only competition is the lab's own transfers.", top=0.98)
    name = "T2a_request_wait_decomposition_vs_sessions" if link == "campus_wan_phoenix" else f"T2a_{link_tag}_request_wait_vs_sessions"
    if drop_self:
        name += "_noself"
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    pd.concat(rows).to_csv(out / f"{name}.csv", index=False)


# ------------------------------------------------------------------ T2b
def fig_t2b(df: pd.DataFrame, out: pathlib.Path, df_small_nvme: pd.DataFrame | None = None,
            device="a100_80g", regime="lab_mid"):
    prof = profiles()
    base = df[(df.topology == "edge_gpu") & (df.device == device) & (df.regime == regime) & (df.link != "none")]
    sel = base[base.policy == STALL].copy()
    sel["series"] = sel.link
    extra = []
    off1t = base[(base.policy == OFFLOAD) & (base.link == "campus_wan_phoenix")].copy()
    off1t["series"] = "offload_nvme1000"
    extra.append(off1t)
    if df_small_nvme is not None and len(df_small_nvme):
        o = df_small_nvme[(df_small_nvme.topology == "edge_gpu") & (df_small_nvme.device == device) & (df_small_nvme.regime == regime)
                          & (df_small_nvme.policy == OFFLOAD) & (df_small_nvme.link == "campus_wan_phoenix")].copy()
        o["series"] = "offload_nvme128"
        extra.append(o)
    sel = pd.concat([sel] + extra, ignore_index=True)
    sel["up_mbps"] = sel.link.map(lambda l: prof[l]["up"] / 1e6)
    sel["down_mbps"] = sel.link.map(lambda l: prof[l]["down"] / 1e6)
    # offered load: bytes the policy pushed up the link during the run vs what the link carries
    # in the 2-hour arrival window in which those sessions start (the burst every lab round has)
    sel["offered_up_window"] = sel.link_up_bytes / (prof_bw(prof, sel.link, "up") * sel.arrival_window_s.fillna(7200.0))
    sel["offered_down_window"] = sel.link_down_bytes / (prof_bw(prof, sel.link, "down") * sel.arrival_window_s.fillna(7200.0))
    sel["busy_frac_up"] = sel.link_busy_up_s / sel.sim_span_s
    one = sel[(sel.sessions == 1) & (sel.policy == STALL) & (sel.link == "campus_wan_phoenix")]
    single_fetch_s = np.nan
    if len(one):
        o = one.iloc[0]   # one session: its own transfers' unloaded time per request (no other session to queue behind)
        single_fetch_s = (o.transfer_seconds - o.link_queue_wait_seconds) / o.n_requests
    style = {"campus_wan_phoenix": ("stall-offload 300 s, measured campus 75/121 Mb/s", C["red"], "-", "s"),
             "lan_1g": ("stall-offload 300 s, 1 Gb/s LAN (assumed)", C["blue"], "-", "s"),
             "offload_nvme128": ("offload (LRU+demote), campus, 128 GB edge NVMe", C["orange"], "-", "o"),
             "offload_nvme1000": ("offload (LRU+demote), campus, 1 TB edge NVMe (default)", C["yellow"], "-", "o"),
             "cellular_field": ("stall-offload, cellular 30/5 Mb/s (survey)", C["magenta"], "", "v"),
             "broadband_business": ("stall-offload, business line 300/30 (survey)", C["violet"], "", "D"),
             "cloud_wan": ("stall-offload, 500 Mb/s cloud WAN (assumed)", C["aqua"], "", "P"),
             "campus_x128": ("stall-offload, campus ×128 = 9.6/15.5 Gb/s", C["green"], "", "X")}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"wspace": 0.25})
    rows = []
    for key, (lab, col, ls, mk) in style.items():
        g = sel[sel.series == key].sort_values("sessions")
        g = g[(g.link_backlog_max_s > 0) | (g.sessions >= 40)]
        if not len(g):
            continue
        ax.plot(g.sessions, (g.link_backlog_max_s / 3600.0).clip(lower=1e-4), color=col, ls=ls or "none", marker=mk, ms=5, lw=1.4, label=lab)
        ax2.plot(g.sessions, g.offered_up_window.clip(lower=1e-4), color=col, ls=ls or "none", marker=mk, ms=5, lw=1.4)
        for _, r in g.iterrows():
            rows.append(dict(series=key, link=r.link, policy=r.policy, edge_nvme_bytes=r.get("edge_nvme_bytes", 1e12) or 1e12,
                             sessions=r.sessions, backlog_max_h=r.link_backlog_max_s / 3600, offered_up_over_window=r.offered_up_window,
                             offered_down_over_window=r.offered_down_window, link_up_bytes=r.link_up_bytes, link_down_bytes=r.link_down_bytes,
                             busy_frac_up_whole_run=r.busy_frac_up, sim_span_h=r.sim_span_s / 3600))
    if np.isfinite(single_fetch_s):
        ax.axhline(single_fetch_s / 3600, color=C["muted"], lw=0.9, ls=":")
        ax.text(0.95, single_fetch_s / 3600 * 1.35, f"one request's own fetch with the campus link to itself: {single_fetch_s/60:.1f} min",
                fontsize=7, color=C["ink2"])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-3, 3e4)
    ax.set_xlabel("concurrent edge sessions (log)")
    ax.set_ylabel("worst queue backlog on the link during the run (hours, log)")
    ax.set_title("how long one more transfer would have to wait", loc="left", fontsize=9)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False)
    ax2.axhline(1.0, color=C["ink"], lw=0.9)
    ax2.text(0.95, 1.3, "above 1: the offload traffic alone exceeds what the link carries in the 2 h arrival window", fontsize=7, color=C["ink2"])
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(1e-3, 3e4)
    ax2.set_xlabel("concurrent edge sessions (log)")
    ax2.set_ylabel("bytes sent up the link ÷ (upload bandwidth × 2 h arrival window)")
    ax2.set_title("offered load vs the link's capacity", loc="left", fontsize=9)
    _frame(fig, "A private link is saturated by the lab's own transfers from one session; local storage only delays the point",
           f"{DEVICE_LABEL[device]}, {REGIME_LABEL[regime].replace(chr(10), ' ')} regime, cost model v2, seed 0; sessions 1–20 from the low-edge "
           "sweeps, 40/120 from the main grid and link sweeps. Left: the largest backlog the simulated per-direction FIFO reached, vs sessions. "
           "Right: bytes sent up the link in the run divided by what the upload direction carries in the 2-hour window the sessions arrive in. "
           "Stall-offload ships whole contexts across the link at every long stall and loads it from one session; plain offload (LRU+demote) "
           "fills edge DRAM and NVMe first and reaches the link at 10 sessions with 128 GB of NVMe or 120 with 1 TB. Nobody else is on the link.",
           top=0.98)
    fig.savefig(out / "T2b_link_backlog_and_offered_load.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T2b_link_backlog_and_offered_load.csv", index=False)


def prof_bw(prof, links, direction):
    return np.array([prof[l][direction] / 8.0 for l in links])


# ------------------------------------------------------------------ T3a
BUCKETS = ["<10s", "10-60s", "1-5min", "5-30min", "30-60min", ">1h"]
BUCKET_LABEL = ["< 10 s", "10–60 s", "1–5 min", "5–30 min", "30–60 min", "> 1 h"]
BUCKET_COLOR = [C["aqua"], C["blue"], C["violet"], C["yellow"], C["orange"], C["red"]]
REG_ORDER = ["coding", "lab_fast", "lab_mid", "lab_slow", "lab_mixed"]


def fig_t3a(out: pathlib.Path, lab_gap_s: float | None):
    d = json.load(open(REPO / "experiments" / "F3-retimed-gaps" / "gaps_v3_thr188.json"))["results"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ys = np.arange(len(REG_ORDER))[::-1]
    rows = []
    for y, reg in zip(ys, REG_ORDER):
        left = 0.0
        pct = {b["name"]: b["pct"] for b in d[reg]["buckets"]}
        for b, lab, col in zip(BUCKETS, BUCKET_LABEL, BUCKET_COLOR):
            ax.barh(y, pct[b], left=left, color=col, height=0.62, label=lab if reg == "coding" else None)
            if pct[b] >= 6:
                ax.text(left + pct[b] / 2, y, f"{pct[b]:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if col in (C["violet"], C["red"], C["blue"]) else C["ink"])
            left += pct[b]
            rows.append(dict(regime=reg, bucket=b, pct_recompute=pct[b], requests=[x for x in d[reg]["buckets"] if x["name"] == b][0]["requests"]))
        ax.text(101, y, f"{d[reg]['pct_past_5min_ttl']:.0f}% past a\n5-min timer", va="center", fontsize=7.5, color=C["ink2"])
    ax.set_yticks(ys); ax.set_yticklabels([REGIME_LABEL[r].replace("\n", " ") for r in REG_ORDER], fontsize=8)
    ax.set_xlim(0, 118); ax.set_xlabel("share of all recomputed prefix tokens, by how long the session had been away when it returned (%)")
    ax.legend(title="gap before the request (the tool call it waited on)", fontsize=7.5, title_fontsize=7.5, loc="lower center",
              bbox_to_anchor=(0.42, -0.30), ncol=6)
    # timers of the prior systems, placed in the bucket they fall into (text, not positions)
    note = ("Timers in the prior systems, for scale: Continuum pins KV only when the expected tool time is ≤ 2 s and "
            "learns its TTL from tool calls averaging 0.9–1.9 s; CacheWise's tool latencies are 0.1–30 s; TokenCake's "
            "stall thresholds are 60 s and 300 s; a 5-min TTL (E0) never fires on the coding trace. All sit in the first "
            "three buckets.")
    if lab_gap_s:
        note += f" The executed battery campaign's measured gap is {lab_gap_s/60:.0f} min per cycle (E4 M1b), in the 30–60 min bucket."
    ax.text(0.0, -0.40, "\n".join(_wrap(note, 160)), transform=ax.transAxes, fontsize=7.3, color=C["ink2"], va="top", clip_on=False)
    _frame(fig, "At lab timescales most of the recompute happens after any seconds-to-minutes retention timer has expired",
           "Where the recomputed prefix tokens fall by gap length, for the same AgentX trace (120 sessions, 17,622 requests, 20,000-block "
           "cache) with tool-call gaps retimed onto each regime (experiments/F3-retimed-gaps, gaps_v3_thr188.json; human pauses above the "
           "measured 188 s threshold left untouched). Lab regimes are literature-derived log-normals (p10–p90: 30 s–2 min, 2–20 min, "
           "20 min–4 h; mixed 55/35/10 %). Right margin: the share a 5-minute timer would have already released.", top=1.0)
    fig.savefig(out / "T3a_recompute_by_gap_bucket_vs_timers.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T3a_recompute_by_gap_bucket_vs_timers.csv", index=False)


def _wrap(s, n):
    import textwrap
    return textwrap.wrap(s, n)


# ------------------------------------------------------------------ T3b
def fig_t3b(df: pd.DataFrame, out: pathlib.Path, lab_tool: dict | None):
    tl = yaml.safe_load((REPO / "calibration" / "tool_latency.yaml").read_text())["per_round_tool_seconds"]
    f3 = json.load(open(REPO / "experiments" / "F3-retimed-gaps" / "gaps_v3_thr188.json"))["results"]
    # one "step" = one tool round between two LLM requests. Ranges on a log axis.
    steps = [("AutoGen inter-turn gap (CacheScout's evaluation)", 0.3, 0.3, "literature", C["muted"]),
             ("tool-call means in Continuum's traces (SWE-bench, BFCL)", 0.9, 1.9, "literature", C["muted"]),
             ("tool latencies in TokenCake's evaluation", 0.1, 30, "literature", C["muted"]),
             ("TraceLab coding agents, measured per-round tool time (p50 → p99 → p99.9)", tl["p50"], tl["p99.9"], "measured", C["ink2"]),
             ("lab fast: liquid handling, plate transfer (p10–p90)", 30, 120, "literature-derived", C["aqua"]),
             ("lab medium: characterisation, imaging, chromatography (p10–p90)", 120, 1200, "literature-derived", C["violet"]),
             ("lab slow: synthesis step, reaction, overnight run (p10–p90)", 1200, 14400, "literature-derived", C["red"])]
    if lab_tool:
        steps.append(("battery cycler, one cycle, EXECUTED campaign (E4 M1b, p10–p90)", lab_tool["p10"], lab_tool["p90"], "measured", C["orange"]))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 7.2), gridspec_kw={"hspace": 0.5, "height_ratios": [1.15, 1]})
    rows = []
    for i, (lab, lo, hi, kind, col) in enumerate(steps):
        y = len(steps) - i
        if lo == hi:
            ax.plot([lo], [y], marker="o", color=col, ms=6)
        else:
            ax.plot([lo, hi], [y, y], color=col, lw=6, solid_capstyle="butt", alpha=0.9)
        if "TraceLab" in lab:
            for p, v in (("p50", tl["p50"]), ("p90", tl["p90"]), ("p99", tl["p99"]), ("p99.9", tl["p99.9"])):
                ax.plot([v], [y], marker="|", color=C["ink"], ms=12, mew=1.4)
                ax.text(v, y + 0.32, p, ha="center", fontsize=6.5, color=C["ink2"])
        ax.text(hi * 1.25 if lo != hi else lo * 1.4, y, f"{lab}  [{kind}]", va="center", fontsize=7.5, color=C["ink"])
        rows.append(dict(panel="one_step_duration", item=lab, low_s=lo, high_s=hi, kind=kind))
    for v, t in ((2, "Continuum pin\nthreshold 2 s"), (60, "TokenCake\n60 s"), (300, "5-min TTL /\nTokenCake 300 s")):
        ax.axvline(v, color=C["muted"], lw=0.8, ls=":")
        ax.text(v, len(steps) + 0.9, t, ha="center", fontsize=6.5, color=C["ink2"])
    ax.set_xscale("log"); ax.set_xlim(0.05, 3e5); ax.set_yticks([]); ax.set_ylim(0.3, len(steps) + 1.6)
    ax.set_xlabel("duration of ONE step between two LLM requests (s, log): 0.1 s … 4 h; vertical dotted lines = the prior systems' timers")
    ax.set_title("a step counter sees every one of these as “1”", loc="left", fontsize=9)
    # bottom: same trace, same request count, per regime: span and KV byte-seconds held through stalls
    sel = df[(df.topology == "server_only") & (df.device == "a100_80g") & (df.sessions == 120) & (df.policy == LRU)]
    sel = sel.set_index("regime")
    xs = np.arange(len(REG_ORDER)); w = 0.26
    reqs = [f3[r]["session_stats"]["n_sessions"] and f3[r] and 17622 for r in REG_ORDER]
    span = [f3[r]["session_stats"]["wallclock_h"] for r in REG_ORDER]
    held = [sum(sel.loc[r, f"stall_held_bs_{b}"] for b in ("lt10s", "10s_5m", "5m_1h", "gt1h")) / 1e9 / 3600 if r in sel.index else np.nan for r in REG_ORDER]
    demand = [sum(sel.loc[r, f"stall_demand_bs_{b}"] for b in ("lt10s", "10s_5m", "5m_1h", "gt1h")) / 1e9 / 3600 if r in sel.index else np.nan for r in REG_ORDER]
    nreq = [int(sel.loc[r, "n_requests"]) if r in sel.index else np.nan for r in REG_ORDER]
    b1 = ax2.bar(xs - w, [n / 1e3 for n in nreq], w, color=C["ink2"], label="LLM requests in the trace (thousands) — identical by construction")
    b2 = ax2.bar(xs, span, w, color=C["blue"], label="wall-clock span of the campaign (hours)")
    b3 = ax2.bar(xs + w, demand, w, color=C["orange"], label="KV byte-hours sessions needed kept through their stalls (GB·h)")
    ax2.set_yscale("log")
    for b in (b1, b2, b3):
        for rect in b:
            h = rect.get_height()
            if np.isfinite(h) and h > 0:
                ax2.text(rect.get_x() + rect.get_width() / 2, h * 1.12, f"{h:,.0f}", ha="center", fontsize=6.8, color=C["ink2"])
    ax2.set_xticks(xs); ax2.set_xticklabels([REGIME_LABEL[r] for r in REG_ORDER], fontsize=8)
    ax2.set_ylabel("log scale (units per bar colour)")
    ax2.set_title("the same trace in each regime: the step count does not move, the time and the memory-time do", loc="left", fontsize=9)
    ax2.legend(fontsize=7, loc="upper left", ncol=1)
    for r, n, s, hd, dm in zip(REG_ORDER, nreq, span, held, demand):
        rows.append(dict(panel="same_trace_per_regime", item=r, n_requests=n, wallclock_h=s, stall_demand_GBh=dm, stall_held_GBh_lru=hd))
    _frame(fig, "Step counts do not distinguish a 0.3-second tool call from a four-hour synthesis; only time does",
           "Top: how long one step (one tool round between two LLM requests) lasts, per source: the prior systems' evaluation workloads "
           "(their papers), TraceLab's measured per-round tool time (calibration/tool_latency.yaml), the three lab regimes used in E2 "
           "(literature-derived log-normals, src/edgekv/traces/retime.py), and the executed battery campaign's measured cycle gap. Bottom: the "
           "AgentX trace replayed in each regime, 120 sessions, A100 64 GB KV, server_only, LRU-leaf, cost model v2 — requests per run, "
           "wall-clock span (F3), and the KV byte-hours sessions needed held through their stalls (engine stall_demand counters).", top=0.99)
    fig.savefig(out / "T3b_one_step_duration_and_same_trace_per_regime.png")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "T3b_one_step_duration_and_same_trace_per_regime.csv", index=False)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", default=[str(REPO / "results" / "e2b"), str(REPO / "results" / "e2b_attrib")])
    ap.add_argument("--out", default=str(REPO / "experiments" / "E2-tier-sweep" / "figures" / "takeaways"))
    ap.add_argument("--m1b-workload", default=str(REPO / "experiments" / "E4-real-system" / "figures" / "workload_m1b_14035925.json"))
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_rows(a.rows)
    df_small = load_rows(a.rows, edge_nvme_bytes=128e9)
    print(f"rows: {len(df)} cells; files: {sorted(df._file.unique())}; small-NVMe rows: {len(df_small)}")
    lab_ctx = lab_gap = lab_tool = None
    p = pathlib.Path(a.m1b_workload)
    if p.exists():
        w = json.load(open(p))
        lab_ctx = int(w.get("prompt_tokens_last_median") or 0) or None
        lab_tool = w.get("tool_phys_s")
        lab_gap = lab_tool["p50"] if lab_tool else None
    fig_t1a(out, lab_ctx)
    fig_t1a_survey(out, lab_ctx)
    fig_t1c_crossover(out, lab_ctx)
    fig_t1d_per_gpu(out, lab_ctx)
    fig_slide_crossover_edge10x(out)
    fig_slide_crossover_edge10x(out, slow=30.0)
    fig_t1b(df, out)
    for lk in T2A_LINKS:
        if (df.link == lk).any():
            fig_t2a(df, out, link=lk)
            fig_t2a(df, out, link=lk, drop_self=True)      # only drawn where the own-vs-other split exists
    fig_t2b(df, out, df_small)
    fig_t3a(out, lab_gap)
    fig_t3b(df, out, lab_tool)
    print("wrote", sorted(q.name for q in out.iterdir()))


if __name__ == "__main__":
    main()
