"""T4: peak sustainable throughput vs tool-call timescale (2026-10-16).

Reads the T4 sweep rows (`tier_sweep --gpu-model fifo`, results/t4) and writes, next to the
other takeaway figures:

  T4a_peak_throughput_by_regime.png/.csv   peak sustainable load per policy and regime
  T4b_ttft_vs_offered_load.png/.csv        the load curves behind it (p95 TTFT incl. queueing
                                           vs achieved request rate), one panel per regime
  T4c_mechanism_misjudgement.png/.csv      what the mechanism proxies misjudged: pinned
                                           memory-time that expired unused, prediction error

Peak sustainable load (gpu_queue.peak_sustainable): the largest achieved request rate at
which p95 TTFT including GPU queueing stays under the SLO, log-log interpolated between the
last passing and first failing session count. Where no session count fails, the figure shows
the largest passing load as a lower bound (hollow marker) and the CSV says `reached = False`.

    EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src .venv/bin/python -m edgekv.analysis.throughput_figs --rows results/t4
"""
from __future__ import annotations

import argparse
import glob
import json
import textwrap
import warnings
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from edgekv.analysis.e2_report import C, REGIME_LABEL, _frame  # noqa: E402
from edgekv.paths import REPO  # noqa: E402
from edgekv.sim.gpu_queue import peak_sustainable  # noqa: E402

REGIMES = ["coding", "lab_fast", "lab_mid", "lab_slow"]
# Two arrival designs share the row schema. E2's 7,200 s session-start window puts every
# session's start inside two hours: the right design for cache pressure by resident-session
# count (capacity figure), but a start burst that saturates the GPU for a day whatever the
# policy, so the queue knee is meaningless there (measured 2026-10-16). The knee figures read
# only rows whose start window is at least STATIONARY_WINDOW_S (48 h), where the session-start
# rate is the load.
PRESSURE_WINDOW_S = 7200.0
STATIONARY_WINDOW_S = 172800.0
SLOS = (2.0, 10.0, 30.0)
SLO_MAIN = 10.0

# row `policy` name -> (legend label, colour, kind). Bounds are drawn as a band, not lines.
POLICY = {
    "no-cache":             ("no prefix cache (floor)", C["muted"], "bound"),
    "LRU-leaf-infinite":    ("infinite memory, never evicts (ceiling)", C["ink"], "bound"),
    "LRU-leaf":             ("LRU-leaf (vLLM default)", C["ink2"], "policy"),
    "Belady-leaf (offline)": ("Belady, offline oracle", C["blue"], "policy"),
    "pin-ttl-2s":           ("pin-TTL 2 s, the fork's constant (Continuum proxy)", C["orange"], "policy"),
    "pin-ttl-300s":         ("pin-TTL 300 s, A2's five minutes (Continuum proxy)", C["red"], "policy"),
    "pin-ttl-learned":      ("pin-TTL learned from the tool-gap CDF, p90 (Continuum proxy)", C["magenta"], "policy"),
    "pred-reuse-cond":      ("predicted reuse, remaining time from the session's gap history (CacheWise proxy)", C["violet"], "policy"),
    "pred-reuse-ewma":      ("predicted reuse, EWMA (first proxy; superseded: overdue sessions were never evicted)", C["muted"], "superseded"),
    "pred-reuse-known":     ("retention by declared step duration (oracle on the current step)", C["aqua"], "policy"),
    # 2026-10-20: the declared arm with synthetic timing error. The three seeds are plotted as one
    # line (seed mean, min-max band) under the group name; the fixed +-10 % arms are diagnostics only.
    "pred-reuse-declared":  ("declared duration, synthetic timing error (seed mean; band = min-max of 3 seeds)", C["green"], "policy"),
    "pred-reuse-declared-s0": ("declared duration, error seed 0", C["green"], "member"),
    "pred-reuse-declared-s1": ("declared duration, error seed 1", C["green"], "member"),
    "pred-reuse-declared-s2": ("declared duration, error seed 2", C["green"], "member"),
    "pred-reuse-declared-m10": ("declared duration, every declaration 10 % short (diagnostic)", C["muted"], "diag"),
    "pred-reuse-declared-p10": ("declared duration, every declaration 10 % long (diagnostic)", C["muted"], "diag"),
    "trace-profile-return-drop": ("trace-profile return-time estimate (online history)", C["yellow"], "policy"),
    "residual-life-estimator-drop": ("residual-life estimator (warm-started online history)", C["orange"], "policy"),
    "return-aware-leaf(drop)": ("return-aware, drop (Masih; absence score over exact heaps)", C["yellow"], "policy"),
    "return-aware-leaf":    ("return-aware, demote within host (Masih)", C["yellow"], "offload"),
}
GROUPS = {"pred-reuse-declared": ("pred-reuse-declared-s0", "pred-reuse-declared-s1", "pred-reuse-declared-s2")}
MARKER = {"LRU-leaf": "o", "Belady-leaf (offline)": "D", "pin-ttl-2s": "s", "pin-ttl-300s": "s",
          "pin-ttl-learned": "s", "pred-reuse-cond": "^", "pred-reuse-ewma": "^", "pred-reuse-known": "^",
          "pred-reuse-declared": "P",
          "trace-profile-return-drop": "X",
          "residual-life-estimator-drop": "X",
          "return-aware-leaf(drop)": "v", "return-aware-leaf": "v"}
LINESTYLE = {"pin-ttl-2s": (0, (4, 2)), "pin-ttl-learned": (0, (1, 1.5)),      # dashed where a proxy sits on LRU
             "pred-reuse-declared": (0, (5, 1.5, 1, 1.5))}
# Alternative data palette (Gruvbox, light-mode "faded"/"neutral" steps). Blue / yellow / red for
# the three-policy figures is the classic colour-vision-safe triad; the rest stay distinct hues.
# Validator not run (no node on PACE); hues chosen for deuteranope separation by lightness too.
PALETTES = {
    "gruvbox": {
        "no-cache": "#928374", "LRU-leaf-infinite": "#3c3836", "LRU-leaf": "#7c6f64",
        "Belady-leaf (offline)": "#076678", "pin-ttl-2s": "#af3a03", "pin-ttl-300s": "#9d0006",
        "pin-ttl-learned": "#d79921", "pred-reuse-cond": "#9d0006", "pred-reuse-ewma": "#928374", "pred-reuse-known": "#79740e",
        "return-aware-leaf(drop)": "#8f3f71", "return-aware-leaf": "#8f3f71",
        "pred-reuse-declared": "#427b58", "pred-reuse-declared-s0": "#427b58", "pred-reuse-declared-s1": "#427b58",
        "pred-reuse-declared-s2": "#427b58",
        "trace-profile-return-drop": "#b57614",
        "residual-life-estimator-drop": "#af3a03",
    },
}


def apply_palette(name: str) -> None:
    for pol, col in PALETTES[name].items():
        label, _, kind = POLICY[pol]
        POLICY[pol] = (label, col, kind)


def present(pol: str, names) -> bool:
    """Is this policy (or every member of this group) in the row set?"""
    names = set(names)
    return all(m in names for m in GROUPS[pol]) if pol in GROUPS else pol in names


def series(g: pd.DataFrame, pol: str, keys, key_col: str, col: str):
    """(mean, lo, hi) of `col` per key for a policy; for a group, the mean over its members and
    the member min/max (lo == hi == mean for a plain policy)."""
    members = GROUPS.get(pol, (pol,))
    per = np.array([[g[(g[key_col] == k) & (g["policy"] == m)][col].mean() for k in keys] for m in members])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN member columns are expected
        return np.nanmean(per, axis=0), np.nanmin(per, axis=0), np.nanmax(per, axis=0)
T4B_YMAX = 1e4          # seconds; past the knee the open queue explodes, the curve is clipped here


def load_rows(roots) -> pd.DataFrame:
    rows = []
    for root in roots:
        for p in sorted(glob.glob(str(pathlib.Path(root) / "sweep_*seed0*.jsonl*"))):
            with open(p) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("gpu_model", "none") == "none" or r.get("cost_model") != "v2":
                        continue
                    if r.get("topology") != "server_only" or r.get("kv_bytes_scale", 1.0) != 1.0:
                        continue
                    rows.append(r)
    if not rows:
        raise SystemExit(f"no T4 rows under {roots}")
    df = pd.DataFrame(rows)
    # later files win for duplicate cells (a rerun supersedes)
    key = ["device", "regime", "policy", "sessions", "arrival_window_s", "gpu_model", "gpu_calib"]
    return df.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)


def peaks(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (dev, reg, pol), g in df.groupby(["device", "regime", "policy"]):
        g = g.sort_values("sessions")
        pts = list(zip(g["achieved_req_s"], g["ttft_q_p95"]))
        row = {"device": dev, "regime": reg, "policy": pol, "n_points": len(g),
               "sessions_max": int(g["sessions"].max()),
               "capacity_req_s_at_max": float(g["capacity_req_s"].iloc[-1]),
               "hit_rate_at_max": float(g["hit_rate"].iloc[-1]),
               "gpu_util_at_max": float(g["gpu_util"].iloc[-1])}
        for slo in SLOS:
            k = peak_sustainable(pts, slo)
            tag = f"slo{slo:g}s"
            row[f"peak_req_s_{tag}"] = k["peak_req_s"]
            row[f"reached_{tag}"] = k["reached"]
            row[f"upper_req_s_{tag}"] = k.get("upper_req_s")
        # the knee's session count and hit rate (main SLO): last passing point
        ok = g[g["ttft_q_p95"] <= SLO_MAIN]
        row["sessions_at_knee"] = int(ok["sessions"].max()) if len(ok) else None
        row["hit_rate_at_knee"] = float(ok["hit_rate"].iloc[-1]) if len(ok) else None
        out.append(row)
    return pd.DataFrame(out)


WATERMARK = None


def _stamp(fig) -> None:
    """Draft stamp across the figure (e.g. synthetic rows), so a draft can never pass for a result."""
    if WATERMARK:
        fig.text(0.5, 0.45, WATERMARK, ha="center", va="center", fontsize=30, color=C["red"], alpha=0.22,
                 rotation=22, weight="bold", transform=fig.transFigure, zorder=100)


def fig_t4a(pk: pd.DataFrame, df: pd.DataFrame, out: pathlib.Path) -> None:
    regs = [r for r in REGIMES if r in set(pk["regime"])]
    x = np.arange(len(regs))
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    fig.subplots_adjust(top=0.80, bottom=0.23, left=0.09, right=0.98)
    tag = f"slo{SLO_MAIN:g}s"

    def series(pol):
        ys, reached = [], []
        for r in regs:
            q = pk[(pk["regime"] == r) & (pk["policy"] == pol)]
            if q.empty:
                ys.append(np.nan); reached.append(True); continue
            v = q[f"peak_req_s_{tag}"].iloc[0]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                ys.append(np.nan); reached.append(True)       # never met the SLO, even at the smallest load
            else:
                ys.append(v); reached.append(bool(q[f"reached_{tag}"].iloc[0]))
        return np.array(ys, dtype=float), reached

    lo, _ = series("no-cache")
    hi, _ = series("LRU-leaf-infinite")
    pol_vals = [v for pol, (_, _, kind) in POLICY.items() if kind == "policy" and pol in set(pk["policy"])
                for v in series(pol)[0] if np.isfinite(v)]
    ymin = min(pol_vals) / 4 if pol_vals else 1e-3
    floor_missing = not np.isfinite(lo).any()
    if floor_missing:
        lo = np.full(len(regs), ymin)           # the floor never meets the SLO: its peak is zero
    if np.isfinite(hi).any():
        ax.fill_between(x, lo, hi, color=C["grid"], alpha=0.6, lw=0, zorder=0,
                        label="between the floor (no prefix cache) and the ceiling (infinite memory)")
        ax.plot(x, hi, color=C["ink"], lw=1.0, ls=":", zorder=1)
    ax.plot(x, lo, color=C["muted"], lw=1.0, ls=":", zorder=1)
    if floor_missing:
        ax.text(x[0], ymin * 1.15, f"no prefix cache never meets the {SLO_MAIN:g} s SLO at any load: a full prefill alone exceeds it",
                fontsize=6.8, color=C["ink2"], va="bottom")
    ax.set_ylim(ymin * 0.8, None)
    for pol, (label, col, kind) in POLICY.items():
        if kind == "bound" or pol not in set(pk["policy"]):
            continue
        ys, reached = series(pol)
        ax.plot(x, ys, color=col, lw=1.6, zorder=3, label=label, ls=LINESTYLE.get(pol, "-"))
        for xi, yi, rc in zip(x, ys, reached):
            if not np.isfinite(yi):
                continue
            ax.plot([xi], [yi], marker=MARKER.get(pol, "o"), ms=7, color=col, zorder=4,
                    mfc=col if rc else C["surface"], mew=1.6)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([REGIME_LABEL[r] for r in regs], fontsize=8.5)
    ax.set_ylabel(f"peak sustainable load (requests / s)\np95 TTFT incl. GPU queueing ≤ {SLO_MAIN:g} s", fontsize=8.5)
    ax.set_xlabel("tool-call regime (how long the agent waits on its instruments between requests)", fontsize=8.5)
    ax.grid(True, axis="y", color=C["grid"], lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    ax.text(0.0, -0.18, "hollow marker: the knee was not reached within the session ladder, so the value is a lower bound; "
            "a missing marker never met the SLO even at the smallest load",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.8, color=C["ink2"])
    dev = df["device"].iloc[0]
    _frame(fig, "Takeaway 4 — retention policies that misjudge the timescale lose their throughput",
           f"One A100 (64 GB KV), one host, no network link: the same {int(df['n_requests'].max()):,}-request-per-"
           f"{int(df['sessions'].max())}-session AgentX trace with only the tool-call gaps rescaled. The load axis is the "
           f"number of concurrent sessions ({', '.join(str(s) for s in sorted(df['sessions'].unique()))}); the GPU is a FIFO "
           f"queue over each request's prefill work (missed tokens at the measured A100 fit, plus the measured context "
           f"term for cached tokens). Points are the largest achieved request rate at which p95 TTFT stays under "
           f"{SLO_MAIN:g} s. Mechanism proxies, not reimplementations; decode and batching not modelled.", top=0.80)
    _stamp(fig)
    fig.savefig(out / "T4a_peak_throughput_by_regime.png", dpi=160)
    plt.close(fig)


def fig_t4a_capacity(df: pd.DataFrame, out: pathlib.Path, at_sessions: tuple[int, ...],
                     only: tuple[str, ...] | None = None, suffix: str = "", band: bool = True) -> None:
    """Capacity framing: requests per GPU-busy second (the rate at which this policy's service
    demand keeps the GPU 100 % busy) at fixed resident-session counts. No arrival assumption.
    `only` restricts the policy lines (row names); `band` draws the floor/ceiling band."""
    fig, axes = plt.subplots(1, len(at_sessions), figsize=(5.2 * len(at_sessions) + 0.5, 5.6), sharey=True)
    axes = np.atleast_1d(axes)
    declared = bool(only) and "pred-reuse-declared" in only
    fig.subplots_adjust(top=0.80, bottom=0.30 if declared else 0.25, left=0.08, right=0.99, wspace=0.08)
    rows_out = []
    for ax, n in zip(axes, at_sessions):
        g = df[df["sessions"] == n]
        # only regimes that have the baseline at this session count (the sweep lands regime by regime)
        regs = [r for r in REGIMES if not g[(g["regime"] == r) & (g["policy"] == "LRU-leaf")].empty]
        x = np.arange(len(regs))
        def val(pol):
            return series(g, pol, regs, "regime", "capacity_req_s")[0]
        lo, hi = val("no-cache"), val("LRU-leaf-infinite")
        if band and np.isfinite(lo).any() and np.isfinite(hi).any():
            ax.fill_between(x, lo, hi, color=C["grid"], alpha=0.6, lw=0, zorder=0,
                            label="between the floor (no prefix cache) and the ceiling (infinite memory)")
            ax.plot(x, lo, color=C["muted"], lw=1.0, ls=":"); ax.plot(x, hi, color=C["ink"], lw=1.0, ls=":")
        ref = val("Belady-leaf (offline)") if (only and "Belady-leaf (offline)" in only) else None
        for pol, (label, col, kind) in POLICY.items():
            if kind != "policy" or not present(pol, g["policy"]) or (only and pol not in only):
                continue
            ys, ylo, yhi = series(g, pol, regs, "regime", "capacity_req_s")
            if not np.isfinite(ys).any():
                continue
            if pol in GROUPS:
                ax.fill_between(x, ylo, yhi, color=col, alpha=0.18, lw=0, zorder=2)
            ax.plot(x, ys, color=col, lw=1.6, ls=LINESTYLE.get(pol, "-"), marker=MARKER.get(pol, "o"), ms=7, label=label, zorder=3)
            if ref is not None and pol != "Belady-leaf (offline)":
                # shortfall against the oracle, in percent of the oracle's capacity
                for xi, yi, yr in zip(x, ys, ref):
                    if np.isfinite(yi) and np.isfinite(yr) and yr > 0:
                        ax.annotate(f"{100 * (yi / yr - 1):+.0f} %", (xi, yi), xytext=(6, -3), textcoords="offset points",
                                    fontsize=6.8, color=col, va="top", ha="left")
            for r, y, l_, h_ in zip(regs, ys, ylo, yhi):
                rows_out.append({"sessions": n, "regime": r, "policy": pol, "capacity_req_s": y,
                                 "capacity_min": l_, "capacity_max": h_})
        for pol in ("no-cache", "LRU-leaf-infinite"):
            if band:
                for r, y in zip(regs, val(pol)):
                    rows_out.append({"sessions": n, "regime": r, "policy": pol, "capacity_req_s": y})
        if n == at_sessions[0] and len(at_sessions) == 1:
            ax.set_title("")
        ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels([REGIME_LABEL[r] for r in regs], fontsize=8.5)
        ax.set_title(f"{n} resident sessions", fontsize=9.5)
        ax.grid(True, axis="y", color=C["grid"], lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("throughput capacity (requests / s)\n= requests ÷ GPU-busy seconds; the rate at which\nthis policy's prefill work keeps one A100 100 % busy", fontsize=8.5)
    if only and "Belady-leaf (offline)" in only:
        axes[-1].text(1.0, -0.2, "labels: capacity relative to the Belady oracle at that regime and session count",
                      transform=axes[-1].transAxes, ha="right", va="top", fontsize=6.8, color=C["ink2"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.2, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    if declared:
        note = ("Declared duration: the orchestrator declares each lab step's length when it dispatches it; the declaration "
                "carries SYNTHETIC error (95 % of gaps ±10 %, 5 % ±20–50 %, uniform; scale from the Opentrons protocol-timer "
                "validation, shape assumed; three error seeds). Coding declares exactly: no error model exists for coding tool "
                "calls. The arm still knows when a session has ended; it knows nothing about which blocks a session will reuse.")
        fig.text(0.08, 0.145, "\n".join(textwrap.wrap(note, int(fig.get_figwidth() * 15))), ha="left", va="top",
                 fontsize=6.8, color=C["ink2"], linespacing=1.3, transform=fig.transFigure)
    _frame(fig, "Takeaway 4 — retention policies that misjudge the timescale lose their throughput",
           "One A100 (64 GB KV), one host, no network link: the same AgentX requests with only the tool-call gaps rescaled. "
           "GPU time per request = prefill of the tokens the cache missed (measured A100 fit) plus the measured context term "
           "for the cached ones. Capacity needs no arrival assumption: it is how many requests per second the GPU gets "
           "through when it is never idle, given what each policy kept resident at this session count. Mechanism proxies, "
           "not reimplementations; decode and batching not modelled.", top=0.80)
    _stamp(fig)
    fig.savefig(out / f"T4a_capacity_by_regime{suffix}.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows_out).to_csv(out / f"T4a_capacity_by_regime{suffix}.csv", index=False)


def fig_t4b(df: pd.DataFrame, out: pathlib.Path) -> None:
    regs = [r for r in REGIMES if r in set(df["regime"])]
    fig, axes = plt.subplots(1, len(regs), figsize=(3.3 * len(regs) + 1, 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(top=0.72, bottom=0.27, left=0.07, right=0.99, wspace=0.12)
    for ax, reg in zip(axes, regs):
        g = df[df["regime"] == reg]
        for pol, (label, col, kind) in POLICY.items():
            q = g[g["policy"] == pol].sort_values("sessions")
            if q.empty:
                continue
            ls = ":" if kind == "bound" else "-"
            y = np.minimum(q["ttft_q_p95"].to_numpy(dtype=float), T4B_YMAX)
            ax.plot(q["achieved_req_s"], y, color=col, lw=1.4 if kind == "policy" else 1.0, ls=ls,
                    marker=MARKER.get(pol, "."), ms=4, label=label, clip_on=True)
        ax.axhline(SLO_MAIN, color=C["ink"], lw=0.8, ls="--")
        ax.text(ax.get_xlim()[0], SLO_MAIN * 1.15, f"SLO {SLO_MAIN:g} s", fontsize=7, color=C["ink2"])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(top=T4B_YMAX * 1.5)
        ax.set_title(REGIME_LABEL[reg].replace("\n", ", "), fontsize=9)
        ax.grid(True, color=C["grid"], lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("achieved request rate (req/s)", fontsize=8)
    axes[0].set_ylabel(f"p95 TTFT incl. GPU queue wait (s), clipped at {T4B_YMAX:g}", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    _frame(fig, "T4b — the load curves behind Takeaway 4",
           "Each point is one session count; moving right adds concurrent sessions. At the knee the queue stops "
           "draining and p95 TTFT leaves the SLO within one doubling of the load. Same model and hardware as T4a.", top=0.72)
    _stamp(fig)
    fig.savefig(out / "T4b_ttft_vs_offered_load.png", dpi=160)
    plt.close(fig)


def fig_t4d_ttft_bars(df: pd.DataFrame, out: pathlib.Path, only: tuple[str, ...], suffix: str,
                      sessions: tuple[int, ...] | None = None, metric: str = "ttft_p95") -> None:
    """p95 TTFT vs resident sessions, grouped bars per policy, one panel per regime. `metric`
    is the Engine's own p95 TTFT (no GPU queueing; what a request costs on an idle GPU) by
    default; `ttft_q_p95` adds the queue wait and is only meaningful on stationary rows."""
    regs = [r for r in REGIMES if r in set(df["regime"])]
    pols = [p for p in POLICY if p in only and present(p, df["policy"])]
    ns = sorted(set(df[df["policy"].isin(pols)]["sessions"])) if sessions is None else list(sessions)
    ns = [n for n in ns if not df[(df["sessions"] == n) & (df["policy"].isin(pols))].empty]
    fig, axes = plt.subplots(1, len(regs), figsize=(3.6 * len(regs) + 0.8, 5.4), sharey=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(top=0.72, bottom=0.26, left=0.075, right=0.99, wspace=0.08)
    w = 0.8 / max(1, len(pols))
    x = np.arange(len(ns))
    rows_out = []
    ref_pol = "Belady-leaf (offline)" if "Belady-leaf (offline)" in pols else None
    for ax, reg in zip(axes, regs):
        g = df[df["regime"] == reg]
        vals = {}
        for i, pol in enumerate(pols):
            ys = series(g, pol, ns, "sessions", metric)[0]
            vals[pol] = ys
            ax.bar(x + (i - (len(pols) - 1) / 2) * w, ys, width=w * 0.92, color=POLICY[pol][1], label=POLICY[pol][0], zorder=3)
            for n, y in zip(ns, ys):
                rows_out.append({"regime": reg, "sessions": n, "policy": pol, metric: y})
        if ref_pol:
            k = 0
            for i, pol in enumerate(pols):
                if pol == ref_pol:
                    continue
                for xi, (y, yr) in enumerate(zip(vals[pol], vals[ref_pol])):
                    if np.isfinite(y) and np.isfinite(yr) and yr > 0:
                        # stacked offsets so labels of near-equal bars do not overprint
                        ax.annotate(f"{y / yr:.1f}×", (xi + (i - (len(pols) - 1) / 2) * w, y), xytext=(0, 2 + 8 * k),
                                    textcoords="offset points", fontsize=6.3, color=POLICY[pol][1], ha="center", va="bottom")
                k += 1
        ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels([str(n) for n in ns], fontsize=8)
        ax.set_xlabel("resident sessions", fontsize=8.5)
        ax.set_title(REGIME_LABEL[reg].replace("\n", ", "), fontsize=9)
        ax.grid(True, axis="y", color=C["grid"], lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    ylab = "p95 TTFT on an idle GPU (s)\n= prefill of the tokens the cache missed" if metric == "ttft_p95" \
        else "p95 TTFT incl. GPU queue wait (s)"
    axes[0].set_ylabel(ylab, fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.2, loc="lower center", ncol=min(3, len(pols)), frameon=False, bbox_to_anchor=(0.5, 0.0))
    if ref_pol:
        axes[-1].text(1.0, -0.17, "labels: p95 TTFT relative to the Belady oracle in the same group",
                      transform=axes[-1].transAxes, ha="right", va="top", fontsize=6.8, color=C["ink2"])
    _frame(fig, "T4d — what a request costs as resident sessions grow, per retention policy",
           "Same model as T4a_capacity (one A100, 64 GB KV, AgentX with rescaled gaps). p95 of the Engine's per-request "
           "TTFT: the prefill of the tokens the cache no longer holds, with no queueing, so it is the per-request miss "
           "cost each policy imposes, comparable across session counts. Mechanism proxies, not reimplementations.", top=0.72)
    _stamp(fig)
    fig.savefig(out / f"T4d_ttft_p95_vs_sessions{suffix}.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows_out).to_csv(out / f"T4d_ttft_p95_vs_sessions{suffix}.csv", index=False)


def mechanism_table(df: pd.DataFrame, sessions: int) -> pd.DataFrame:
    rows = []
    for _, r in df[df["sessions"] == sessions].iterrows():
        st = r.get("policy_stats") or {}
        if not isinstance(st, dict):
            continue
        base = {"regime": r["regime"], "policy": r["policy"], "sessions": sessions,
                "hit_rate": r["hit_rate"], "blocked_frac": r["blocked"] / max(1, r["n_requests"]),
                "capacity_req_s": r["capacity_req_s"]}
        if "pins" in st:
            tot = st.get("pinned_block_seconds") or 0.0
            base.update({"pins": st["pins"], "pins_expired_frac": st["pins_expired"] / max(1, st["pins"]),
                         "pinned_memory_time_wasted_frac": (st.get("pinned_block_seconds_wasted", 0.0) / tot) if tot else None,
                         "ttl_s_final": st.get("ttl_s_final")})
        if "predictions" in st:
            mean_abs_factor = st.get("mean_abs_factor")
            if mean_abs_factor is None and st.get("mean_abs_log_error") is not None:
                # Online return predictors report mean |log(predicted / actual)|;
                # exponentiating gives the same geometric absolute-factor scale used
                # for predicted_reuse policies in T4c.
                mean_abs_factor = float(np.exp(st["mean_abs_log_error"]))
            base.update({"predictions": st["predictions"],
                         "mean_abs_factor": mean_abs_factor,
                         "mean_abs_log_error": st.get("mean_abs_log_error"),
                         "mean_abs_remaining_error_s": st.get("mean_abs_remaining_error_s")})
            if "over" in st:
                base["over_frac"] = st["over"] / max(1, st["predictions"])
        rows.append(base)
    return pd.DataFrame(rows)


def fig_t4c(mt: pd.DataFrame, out: pathlib.Path, sessions: int) -> None:
    regs = [r for r in REGIMES if r in set(mt["regime"])]
    x = np.arange(len(regs))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    fig.subplots_adjust(top=0.76, bottom=0.34, left=0.12, right=0.98, wspace=0.5)
    ttl = [p for p in ("pin-ttl-2s", "pin-ttl-300s", "pin-ttl-learned") if p in set(mt["policy"])]
    w = 0.8 / max(1, len(ttl))
    for i, pol in enumerate(ttl):
        ys = [mt[(mt["regime"] == r) & (mt["policy"] == pol)]["pinned_memory_time_wasted_frac"].mean() for r in regs]
        ax1.bar(x + (i - (len(ttl) - 1) / 2) * w, ys, width=w * 0.9, color=POLICY[pol][1], label=POLICY[pol][0])
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("share of pinned memory-time that\nexpired before the session returned", fontsize=8)
    ax1.set_xticks(x); ax1.set_xticklabels([REGIME_LABEL[r] for r in regs], fontsize=8)
    ax1.legend(fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    pred = [p for p in ("pred-reuse-cond", "pred-reuse-known",
                        "trace-profile-return-drop", "residual-life-estimator-drop")
            if p in set(mt["policy"])]
    for pol in pred:
        ys = [mt[(mt["regime"] == r) & (mt["policy"] == pol)]["mean_abs_factor"].mean() for r in regs]
        ax2.plot(x, ys, marker=MARKER.get(pol, "^"), ms=7, color=POLICY[pol][1], lw=1.6,
                 label=POLICY[pol][0])
    ax2.set_yscale("log")
    ax2.axhline(1.0, color=C["ink"], lw=0.8, ls=":")
    ax2.set_ylabel("predicted ÷ actual time-to-return\n(geometric mean of the absolute factor)", fontsize=8)
    ax2.set_xticks(x); ax2.set_xticklabels([REGIME_LABEL[r] for r in regs], fontsize=8)
    ax2.legend(fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    for ax in (ax1, ax2):
        ax.grid(True, axis="y", color=C["grid"], lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    _frame(fig, "T4c — what the mechanisms misjudge when the timescale changes",
           f"At {sessions} sessions. Left: a pin that outlives the TTL held memory for nothing; a pin shorter than the "
           "tool call protected nothing. Right: how far the predicted return time is from the real one; 1 = exact. "
           "The oracle arm is exact by construction and marks the line a declared-duration interface would reach.",
           top=0.76)
    _stamp(fig)
    fig.savefig(out / "T4c_mechanism_misjudgement.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", default=[str(REPO / "results" / "t4")])
    ap.add_argument("--out", default=str(REPO / "experiments" / "E2-tier-sweep" / "figures" / "takeaways"))
    ap.add_argument("--mechanism-sessions", type=int, default=120,
                    help="session count at which T4c reads the proxies' own counters")
    ap.add_argument("--watermark", default=None, help="stamp this text across every figure (draft/synthetic rows)")
    ap.add_argument("--capacity-sessions", default="120,393", help="resident-session counts shown in T4a_capacity")
    ap.add_argument("--only-policies", default=None,
                    help="comma-separated row policy names; with it, only T4a_capacity is written, as "
                         "T4a_capacity_by_regime_<suffix>.png, without the floor/ceiling band")
    ap.add_argument("--suffix", default="subset")
    ap.add_argument("--bar-sessions", default=None, help="session counts on T4d's x axis (default: all present)")
    ap.add_argument("--palette", choices=["default"] + list(PALETTES), default="default",
                    help="data colours; 'gruvbox' swaps the series colours, text and grid stay")
    a = ap.parse_args()
    global WATERMARK
    WATERMARK = a.watermark
    if a.palette != "default":
        apply_palette(a.palette)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df_all = load_rows(a.rows)
    df = df_all[df_all["arrival_window_s"] == PRESSURE_WINDOW_S].reset_index(drop=True)
    if a.only_policies:
        only = tuple(a.only_policies.split(","))
        fig_t4a_capacity(df, out, tuple(int(x) for x in a.capacity_sessions.split(",")),
                         only=only, suffix="_" + a.suffix, band=False)
        bar_sessions = tuple(int(x) for x in a.bar_sessions.split(",")) if a.bar_sessions else None
        fig_t4d_ttft_bars(df, out, only, "_" + a.suffix, sessions=bar_sessions)
        print(f"wrote T4a_capacity_by_regime_{a.suffix}.png and T4d_ttft_p95_vs_sessions_{a.suffix}.png")
        return
    st = df_all[df_all["arrival_window_s"] >= STATIONARY_WINDOW_S].reset_index(drop=True)
    cols = ["device", "regime", "policy", "sessions", "n_requests", "hit_rate", "blocked", "evictions", "sim_span_s",
            "gpu_busy_s", "gpu_util", "offered_req_s", "achieved_req_s", "capacity_req_s", "span_stretch",
            "ttft_p95", "ttft_q_p50", "ttft_q_p95", "ttft_q_mean", "queue_wait_p95_s", "late_frac", "wall_s", "git_sha"]
    cols = [c for c in cols if c in df_all.columns] + ["arrival_window_s"]
    df_all[cols].to_csv(out / "T4_rows.csv", index=False)
    fig_t4a_capacity(df, out, tuple(int(x) for x in a.capacity_sessions.split(",")))
    pk = pd.DataFrame()
    if not st.empty:
        st[cols].to_csv(out / "T4b_ttft_vs_offered_load.csv", index=False)
        pk = peaks(st)
        pk.to_csv(out / "T4a_peak_throughput_by_regime.csv", index=False)
        fig_t4a(pk, st, out)
        fig_t4b(st, out)
    else:
        print("no stationary-window rows yet: knee figures (T4a_peak, T4b) skipped")
    mt = mechanism_table(df, a.mechanism_sessions)
    if not mt.empty:
        mt.to_csv(out / "T4c_mechanism_misjudgement.csv", index=False)
        if mt["policy"].isin(list(POLICY)[4:]).any():
            fig_t4c(mt, out, a.mechanism_sessions)
    tag = f"slo{SLO_MAIN:g}s"
    print(f"{len(df)} pressure-window rows, {len(st)} stationary rows -> {out}")
    if not pk.empty:
        piv = pk.pivot(index="policy", columns="regime", values=f"peak_req_s_{tag}")
        print(piv.reindex([p for p in POLICY if p in piv.index]).to_string(float_format=lambda v: f"{v:.3f}"))
    cap = df[df["sessions"].isin([int(x) for x in a.capacity_sessions.split(",")])]
    piv = cap.pivot_table(index="policy", columns=["sessions", "regime"], values="capacity_req_s")
    print(piv.reindex([p for p in POLICY if p in piv.index]).to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
