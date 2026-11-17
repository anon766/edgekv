"""Workload characterisation (2026-11-04): is the request arrival process at the edge GPU bursty?

Describes the trace only (no policy, no cache): the arrival timestamps the sweeps replay.

    extract   the arrival streams of the sweep workload -- `tier_sweep.one_cell`'s own two calls,
              `load_events(sessions, arrival_window_s, seed)` then `retime_events(regime, seed)` --
              written as one .npz with its parameters. Loads AgentX: compute node only.
    table     whole-trace / busy-core measures per stream -> arrival_burstiness_metrics.json
    plot      the four-panel figure from that .npz (small; a few seconds) + a CSV per panel
    plot-e5   arrival raster of an E5 closed-loop case from its saved timelines

    srun -p cpu-small -c 2 --mem=16G -t 20 .venv/bin/python -B -m edgekv.analysis.arrival_burstiness extract --out results/arrivals
    .venv/bin/python -B -m edgekv.analysis.arrival_burstiness plot --npz results/arrivals/arrivals_s120_seed0.npz --out experiments/F3-retimed-gaps/figures

WHAT "ARRIVAL" MEANS HERE. The Engine replays each request at its trace time `t`, so these are the
arrivals the cache sees in every E2/E2b/T4 cell. The GPU-queue post-pass (sim/gpu_queue.py) and the
E5 closed loop only ever move a request LATER than this (a session's next request waits for its
previous answer), so this is the offered load, before any queueing feedback.

BURSTINESS MEASURES (all against a Poisson process of the same mean rate):
  * inter-arrival coefficient of variation (Poisson = 1);
  * index of dispersion for counts, IDC(w) = Var(N_w) / E(N_w) over windows of width w (Poisson = 1
    at every w; a bursty stream rises with w);
  * peak-to-mean ratio of the 1-minute rate.
The whole-trace numbers mix two things -- the session-start ramp (sessions start inside
`arrival_window_s` and then thin out) and bursts inside the busy period -- so every measure is also
reported on the BUSY CORE alone: the interval between the 10th and 90th percentile of arrival times
of the stream, where the session population is roughly steady.

The figure uses the stricter WITHIN-HOUR version: counts are compared with a Poisson process that
has the trace's own hour-by-hour rate (each hour's requests redistributed uniformly inside that
hour), so load drift between hours -- sessions starting and finishing, a heavy session being
active -- is not counted as burstiness. What is left is clustering inside the hour.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time

import numpy as np

REGIMES = ["coding", "lab_fast", "lab_mid", "lab_slow", "lab_mixed"]
IDC_WINDOWS_S = [1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600]


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


# --- extract ------------------------------------------------------------------------------
def extract(a) -> None:
    from ..traces.agentx_bridge import load_events
    from ..traces.retime import retime_events, session_stats

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {"sessions": a.sessions, "seed": a.seed, "windows_s": a.windows, "regimes": REGIMES,
                        "git": _git_sha(), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "streams": {}}
    for w in a.windows:
        base, _bs = load_events(a.sessions, w, a.seed)
        for regime in REGIMES:
            ev = retime_events(base, regime, seed=a.seed) if regime != "coding" else base
            key = f"w{int(w)}_{regime}"
            arrays[f"{key}_t"] = np.array([e[0] for e in ev], dtype=np.float64)
            arrays[f"{key}_sid"] = np.array([e[1] for e in ev], dtype=np.int32)
            arrays[f"{key}_api"] = np.array([e[4] for e in ev], dtype=np.float32)
            arrays[f"{key}_tok"] = np.array([e[3] for e in ev], dtype=np.int32)
            st = session_stats(ev)
            meta["streams"][key] = {"window_s": w, "regime": regime, "n_req": len(ev), **st}
            print(key, len(ev), {k: round(v, 2) for k, v in st.items()}, flush=True)
        del base
    p = out / f"arrivals_s{a.sessions}_seed{a.seed}.npz"
    np.savez_compressed(p, meta=json.dumps(meta), **arrays)
    print("wrote", p)


# --- measures -----------------------------------------------------------------------------
def idc(t: np.ndarray, w: float, lo: float, hi: float) -> float:
    """Var/mean of counts in consecutive windows of width `w` over [lo, hi)."""
    n = int((hi - lo) // w)
    if n < 20:
        return float("nan")
    c = np.histogram(t, bins=n, range=(lo, lo + n * w))[0]
    m = c.mean()
    return float(c.var() / m) if m > 0 else float("nan")


def measures(t: np.ndarray, lo: float, hi: float) -> dict:
    x = t[(t >= lo) & (t < hi)]
    ia = np.diff(x)
    rate_1m = np.histogram(x, bins=max(1, int((hi - lo) // 60)), range=(lo, lo + max(1, int((hi - lo) // 60)) * 60))[0]
    mean_rate = len(x) / (hi - lo)
    return {
        "n": int(len(x)), "span_h": (hi - lo) / 3600.0, "rate_per_min": mean_rate * 60.0,
        "ia_cv": float(ia.std() / ia.mean()) if len(ia) > 1 else float("nan"),
        "ia_p50_s": float(np.median(ia)) if len(ia) else float("nan"),
        "ia_mean_s": float(ia.mean()) if len(ia) else float("nan"),
        "peak_1m": int(rate_1m.max()), "p99_1m": float(np.percentile(rate_1m, 99)),
        "peak_to_mean_1m": float(rate_1m.max() / rate_1m.mean()) if rate_1m.mean() > 0 else float("nan"),
        "empty_1m_frac": float((rate_1m == 0).mean()),
        "idc": {str(w): idc(x, w, lo, hi) for w in IDC_WINDOWS_S},
    }


def busy_core(t: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(t, 10)), float(np.percentile(t, 90))


def poisson_like(t: np.ndarray, lo: float, hi: float, seed: int = 0) -> np.ndarray:
    """A homogeneous Poisson stream with the same count on the same interval (the reference)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.uniform(lo, hi, size=int(((t >= lo) & (t < hi)).sum())))


def load(npz: str):
    z = np.load(npz, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return z, meta


def table(a) -> None:
    z, meta = load(a.npz)
    rows = {}
    for key in meta["streams"]:
        t = z[f"{key}_t"]
        lo, hi = busy_core(t)
        rows[key] = {"whole": measures(t, float(t[0]), float(t[-1]) + 1e-9), "core": measures(t, lo, hi),
                     "core_poisson": measures(poisson_like(t, lo, hi), lo, hi),
                     "core_lo_h": lo / 3600.0, "core_hi_h": hi / 3600.0}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "arrival_burstiness_metrics.json"
    p.write_text(json.dumps({"source": a.npz, "meta": {k: meta[k] for k in ("sessions", "seed", "git", "created")},
                             "idc_windows_s": IDC_WINDOWS_S, "streams": rows}, indent=1))
    hdr = f"{'stream':<22}{'part':<7}{'n':>7}{'span_h':>9}{'req/min':>9}{'ia_cv':>7}{'pk/mean':>8}{'empty1m':>8}" \
          f"{'IDC10s':>8}{'IDC60s':>8}{'IDC600s':>8}"
    print(hdr)
    for key, r in rows.items():
        for part in ("whole", "core", "core_poisson"):
            m = r[part]
            print(f"{key:<22}{part[:6]:<7}{m['n']:>7}{m['span_h']:>9.1f}{m['rate_per_min']:>9.2f}{m['ia_cv']:>7.2f}"
                  f"{m['peak_to_mean_1m']:>8.1f}{m['empty_1m_frac']:>8.2f}{m['idc']['10']:>8.1f}{m['idc']['60']:>8.1f}"
                  f"{m['idc']['600']:>8.1f}")
    print("wrote", p)


# --- within-hour measures (load drift between hours removed) ------------------------------------
PLOT_WINDOWS_S = [1, 2, 5, 10, 30, 60, 120, 300, 600]


def within_hour_idc(t: np.ndarray, w: float, lo: float, hi: float) -> float:
    """Pooled Var/mean of counts in windows of `w` s around each hour's own mean (Poisson = 1)."""
    n, per = int((hi - lo) // 3600), int(3600 // w)
    c = np.histogram(t, bins=n * per, range=(lo, lo + n * 3600))[0].reshape(n, per)
    return float(((c - c.mean(1, keepdims=True)) ** 2).sum() / c.sum())


def hourly_poisson(t: np.ndarray, rng) -> np.ndarray:
    """The reference stream: every request keeps its hour, its position inside the hour is uniform."""
    return np.sort(np.floor(t / 3600.0) * 3600.0 + rng.uniform(0.0, 3600.0, len(t)))


def minute_counts(t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    n = int((hi - lo) // 60)
    return np.histogram(t, bins=n, range=(lo, lo + n * 60))[0]


# --- figure -------------------------------------------------------------------------------------
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a897f", "#e4e3de", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, REF = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a897f"
VIOLET = "#6250d6"   # the one burst session in the zoom; not a regime colour
REGIME_COLOR = {"coding": BLUE, "lab_fast": ORANGE, "lab_mid": AQUA, "lab_slow": YELLOW, "lab_mixed": MAGENTA}
REGIME_LABEL = {"coding": "coding (as collected)", "lab_fast": "lab_fast (30 s - 2 min tools)",
                "lab_mid": "lab_mid (2 - 20 min tools)", "lab_slow": "lab_slow (20 min - 4 h tools)",
                "lab_mixed": "lab_mixed"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": "#c9c8c1", "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
        "legend.frameon": False, "legend.fontsize": 9.5,
    })
    return plt


def _csv(path: pathlib.Path, header: list[str], rows) -> None:
    path.write_text(",".join(header) + "\n" + "\n".join(",".join(str(x) for x in r) for r in rows) + "\n")


def plot(a) -> None:
    """Trace against a Poisson stream of the same hour-by-hour rate, panel for panel on shared axes."""
    from scipy.stats import poisson
    plt = _style()
    z, meta = load(a.npz)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W, regime, hours = int(a.window), a.regime, a.hours
    T = hours * 3600.0
    col = REGIME_COLOR[regime]
    stem = f"arrival_burstiness_w{W}_{regime}"
    t_all, sid_all = z[f"w{W}_{regime}_t"], z[f"w{W}_{regime}_sid"]
    keep = t_all < T
    t, sid = t_all[keep], sid_all[keep]
    rng = np.random.default_rng(0)

    # the trace, and the ceiling a Poisson stream of each hour's rate stays under 99.9 % of minutes
    c = minute_counts(t, 0.0, T)
    hr = c.reshape(hours, 60).sum(1)
    ceil = np.repeat(poisson.ppf(0.999, np.maximum(hr / 60.0, 1e-12)), 60)
    busy = np.repeat(hr > 0, 60)
    kmax = int(c.max())
    ks = np.arange(1, kmax + 1)

    def summary(x: np.ndarray, cx: np.ndarray) -> dict:
        ch = cx.reshape(hours, 60)
        return {"peak": float(cx.max()), "above": float((cx > ceil)[busy].mean()),
                "idc60": float(((ch - ch.mean(1, keepdims=True)) ** 2).sum() / cx.sum()),
                "lt1": float((np.diff(x) < 1.0).mean()),
                "ccdf": np.array([(cx >= k).mean() for k in ks])}

    tr = summary(t, c)
    x0 = hourly_poisson(t, rng)              # the one draw that is drawn
    c0 = minute_counts(x0, 0.0, T)
    acc = [summary(x0, c0)] + [(lambda x: summary(x, minute_counts(x, 0.0, T)))(hourly_poisson(t, rng))
                               for _ in range(a.draws - 1)]
    po = {k: np.mean([d[k] for d in acc], axis=0) for k in acc[0]}

    fig = plt.figure(figsize=(15, 12.2))
    gs = fig.add_gridspec(4, 24, height_ratios=[1.0, 1.0, 1.0, 1.55], hspace=0.62, wspace=1.2,
                          left=0.055, right=0.985, top=0.872, bottom=0.06)

    # -- A: requests per minute, trace above its Poisson twin, one y-axis
    k = int(c.argmax())
    b0, b1 = max(0.0, k * 60.0 - 8 * 60.0), max(0.0, k * 60.0 - 8 * 60.0) + 20 * 60.0
    x = (np.arange(len(c)) + 0.5) / 60.0
    ymax = c.max() * 1.16
    ax_t, ax_p = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    share = 100.0 * keep.mean()
    for ax, cc, colour, title, peak in (
            (ax_t, c, col, f"Trace, {REGIME_LABEL[regime]}: requests per minute, first {hours} h "
                           f"({share:.0f} % of the {len(t_all):,} requests)", tr["peak"]),
            (ax_p, c0, REF, "Poisson stream with the same number of requests in every hour (one draw), same axis",
             float(c0.max()))):
        ax.vlines(x[cc > 0], 0, cc[cc > 0], color=colour, lw=0.7)
        ax.set_xlim(0, hours)
        ax.set_ylim(0, ymax)
        ax.set_xticks(range(0, hours + 1, 6 if hours <= 48 else 12))
        ax.set_ylabel("requests / minute")
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.text(0.995, 0.93, f"busiest minute: {peak:.0f} requests", transform=ax.transAxes, ha="right", va="top",
                fontsize=11, color=INK, fontweight="bold")
        ax.axvspan(b0 / 3600.0, b1 / 3600.0, color=VIOLET, alpha=0.22, lw=0)
    ax_t.annotate("zoom below", xy=(b1 / 3600.0, ymax * 0.93), xytext=(5, 0), textcoords="offset points",
                  fontsize=9.5, color=INK, va="center",
                  bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9))
    ax_p.set_xlabel("hours since the first session started")
    _csv(out / f"{stem}_A_per_minute.csv", ["minute", "trace", "poisson_draw", "poisson_p999_ceiling"],
         [(m, int(c[m]), int(c0[m]), int(ceil[m])) for m in range(len(c))])

    # -- B: the same 20 minutes in both, per 10 s, one y-axis
    bins = np.arange(0, 20 + 1e-9, 10 / 60.0)
    bw = bins[1] - bins[0]
    m = (t >= b0) & (t < b1)
    tw, sw = (t[m] - b0) / 60.0, sid[m]
    u, cnt = np.unique(sw, return_counts=True)
    heavy = int(u[cnt.argmax()])
    n_heavy = int((sw == heavy).sum())
    ch = np.histogram(tw[sw == heavy], bins=bins)[0]
    co = np.histogram(tw[sw != heavy], bins=bins)[0]
    pw = (x0[(x0 >= b0) & (x0 < b1)] - b0) / 60.0
    cp = np.histogram(pw, bins=bins)[0]
    ax1 = fig.add_subplot(gs[2, 0:12])
    ax2 = fig.add_subplot(gs[2, 12:24], sharey=ax1)
    ax1.bar(bins[:-1], co, width=bw * 0.86, align="edge", color=col, lw=0,
            label=f"the other {len(u) - 1} sessions: {len(sw) - n_heavy} requests")
    ax1.bar(bins[:-1], ch, width=bw * 0.86, align="edge", bottom=co, color=VIOLET, lw=0,
            label=f"one session: {n_heavy} requests, issued in parallel")
    ax2.bar(bins[:-1], cp, width=bw * 0.86, align="edge", color=REF, lw=0)
    top = max((co + ch).max(), cp.max())
    ax1.set_ylim(0, top * 1.55)
    ax1.legend(loc="upper left", ncol=1, handlelength=1.0, borderaxespad=0.2, labelspacing=0.25)
    ax1.set_title(f"Trace, 20 min around its busiest minute: {len(sw)} requests")
    ax2.set_title(f"Poisson, the same 20 min: {len(pw)} requests, same axis")
    ax1.set_ylabel("requests / 10 s")
    ax2.tick_params(labelleft=False)
    for ax, cc in ((ax1, co + ch), (ax2, cp)):
        ax.set_xlim(0, 20)
        ax.set_xlabel("minutes")
        ax.grid(axis="x", visible=False)
        ax.text(0.995, 0.93, f"busiest 10 s: {cc.max()} requests", transform=ax.transAxes, ha="right", va="top",
                fontsize=11, color=INK, fontweight="bold")
    _csv(out / f"{stem}_B_zoom.csv", ["bin_start_min", "trace_burst_session", "trace_other_sessions", "poisson_draw"],
         [(round(float(b_), 4), int(h_), int(o_), int(p_)) for b_, h_, o_, p_ in zip(bins[:-1], ch, co, cp)])

    # -- T: the head-to-head numbers
    axt = fig.add_subplot(gs[3, 0:9])
    axt.axis("off")
    axt.set_title(f"Head to head, first {hours} h")
    rows_t = [
        ("Busiest minute", f"{tr['peak']:.0f}", f"{po['peak']:.0f}", "requests"),
        ("Minutes above the level Poisson\nexceeds 0.1 % of the time", f"{100 * tr['above']:.1f} %", f"{100 * po['above']:.2f} %", ""),
        ("Variance / mean of requests\nper minute (inside each hour)", f"{tr['idc60']:.1f}", f"{po['idc60']:.1f}", ""),
        ("Requests arriving less than\n1 s after the one before", f"{100 * tr['lt1']:.0f} %", f"{100 * po['lt1']:.0f} %", ""),
    ]
    xt, xp = 0.74, 1.0
    axt.plot([xt - 0.115], [0.925], marker="s", ms=9, color=col, transform=axt.transAxes, clip_on=False)
    axt.text(xt, 0.925, "trace", transform=axt.transAxes, ha="right", va="center", fontsize=11, color=INK, fontweight="bold")
    axt.plot([xp - 0.155], [0.925], marker="s", ms=9, color=REF, transform=axt.transAxes, clip_on=False)
    axt.text(xp, 0.925, "Poisson", transform=axt.transAxes, ha="right", va="center", fontsize=11, color=INK, fontweight="bold")
    for r, (lab, v1, v2, unit) in enumerate(rows_t):
        yy = 0.74 - r * 0.215
        axt.plot([0, 1], [yy + 0.105, yy + 0.105], color=GRID, lw=0.9, transform=axt.transAxes, clip_on=False)
        axt.text(0.0, yy, lab + (f" ({unit})" if unit else ""), transform=axt.transAxes, ha="left", va="center",
                 fontsize=10.5, color=INK2, linespacing=1.25)
        axt.text(xt, yy, v1, transform=axt.transAxes, ha="right", va="center", fontsize=17, color=INK, fontweight="bold")
        axt.text(xp, yy, v2, transform=axt.transAxes, ha="right", va="center", fontsize=17, color=INK2)
    _csv(out / f"{stem}_T_head_to_head.csv", ["metric", "trace", f"poisson_mean_of_{a.draws}_draws"],
         [("busiest_minute_requests", tr["peak"], round(float(po["peak"]), 2)),
          ("share_minutes_above_p999_ceiling", round(tr["above"], 5), round(float(po["above"]), 5)),
          ("within_hour_variance_over_mean_60s", round(tr["idc60"], 3), round(float(po["idc60"]), 3)),
          ("share_interarrivals_under_1s", round(tr["lt1"], 4), round(float(po["lt1"]), 4))])

    # -- D: how often a minute holds >= k requests
    axd = fig.add_subplot(gs[3, 10:17])
    nz = po["ccdf"] > 0
    axd.step(ks[nz], po["ccdf"][nz], where="mid", color=REF, lw=2.2, label="Poisson")
    axd.step(ks, tr["ccdf"], where="mid", color=col, lw=2.2, label="trace")
    axd.set_yscale("log")
    axd.set_ylim(1.0 / len(c) / 2, 1.0)
    axd.set_xlim(0, kmax + 2)
    axd.set_xlabel("k = requests arriving in one minute")
    axd.set_ylabel("share of minutes with at least k")
    axd.set_title("How often a minute is this busy")
    handles, labels = axd.get_legend_handles_labels()
    axd.legend(handles[::-1], labels[::-1], loc="upper right", handlelength=1.6)
    kq = min(kmax, int(np.ceil(po["peak"])))     # just past the busiest minute a Poisson draw reaches on average
    floor = 1.0 / (a.draws * len(c))
    ref_txt = (f"Poisson: 1 minute in {1 / po['ccdf'][kq - 1]:,.0f}" if po["ccdf"][kq - 1] >= floor
               else f"Poisson: none in {a.draws * len(c):,} minutes")
    axd.text(0.97, 0.78, f"{kq} or more in one minute\ntrace: 1 minute in {1 / tr['ccdf'][kq - 1]:.0f}\n{ref_txt}",
             transform=axd.transAxes, ha="right", va="top", fontsize=9.5, color=INK2)
    print(f"D: {kq}+ per minute | trace 1 in {1 / tr['ccdf'][kq - 1]:.0f} | {ref_txt}")
    _csv(out / f"{stem}_D_minute_ccdf.csv", ["k", "trace_share_minutes_ge_k", "poisson_share_minutes_ge_k"],
         [(int(k_), round(float(x_), 6), round(float(r_), 6)) for k_, x_, r_ in zip(ks, tr["ccdf"], po["ccdf"])])

    # -- C: within-hour variance/mean against the counting window, every regime, same first hours
    axc = fig.add_subplot(gs[3, 18:24])
    vals = {}
    for rg in REGIMES:
        tt = z[f"w{W}_{rg}_t"]
        vals[rg] = [within_hour_idc(tt[tt < T], w, 0.0, T) for w in PLOT_WINDOWS_S]
    rows_c = []
    for rg in sorted(REGIMES, key=lambda r_: -vals[r_][-1]):          # legend in right-end order, top down
        axc.plot(PLOT_WINDOWS_S, vals[rg], color=REGIME_COLOR[rg], lw=2.6 if rg == regime else 1.6, marker="o",
                 ms=5 if rg == regime else 3.5, label=rg, zorder=4 if rg == regime else 3)
        rows_c += [(rg, w, round(x_, 3)) for w, x_ in zip(PLOT_WINDOWS_S, vals[rg])]
    axc.axhline(1.0, color=REF, lw=2.2)
    axc.text(600, 1.08, "Poisson = 1 at every window", fontsize=9.5, color=INK, va="bottom", ha="right")
    axc.set_xscale("log")
    axc.set_yscale("log")
    axc.set_xticks([1, 10, 60, 600])
    axc.set_xticklabels(["1 s", "10 s", "1 min", "10 min"])
    axc.set_yticks([1, 2, 5, 10, 20, 50])
    axc.set_yticklabels(["1", "2", "5", "10", "20", "50"])
    axc.minorticks_off()
    axc.set_ylim(0.8, 100)
    axc.set_xlabel("counting window")
    axc.set_ylabel("variance / mean of requests per window")
    axc.set_title("Every regime, every timescale")
    axc.legend(loc="upper left", handlelength=1.4, labelspacing=0.3)
    _csv(out / f"{stem}_C_idc.csv", ["regime", "window_s", "within_hour_idc"], rows_c)

    fig.suptitle("Requests reach the edge GPU in bursts, not as a steady Poisson stream",
                 x=0.055, y=0.978, ha="left", fontsize=17, fontweight="bold")
    fig.text(0.055, 0.942, f"Sweep workload (E2 / E2b / T4): {meta['sessions']} AgentX sessions, starts spread over "
                           f"{W / 3600:.0f} h, seed {meta['seed']}. Arrival = the trace time the simulator replays, "
                           f"before any queueing.", fontsize=11, color=INK2, ha="left")
    fig.text(0.055, 0.921, "Poisson = the same requests, hour by hour, each placed at a random moment inside its hour: "
                           "identical load, no clustering.", fontsize=11, color=INK2, ha="left")
    p = out / f"{stem}.png"
    fig.savefig(p, dpi=170)
    print("wrote", p, "| burst session", heavy, "| trace", {k_: round(v_, 4) for k_, v_ in tr.items() if k_ != "ccdf"},
          "| poisson", {k_: round(float(v_), 4) for k_, v_ in po.items() if k_ != "ccdf"})


def plot_e5(a) -> None:
    """Arrival raster of one E5 closed-loop case under two launch schedules (saved timelines)."""
    plt = _style()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scheds = [("sim", "simultaneous launch"), ("stagger600", "launches staggered by 10 min")]
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.11, hspace=0.42)
    rows = []
    for ax, (sched, label) in zip(axes, scheds):
        f = pathlib.Path(a.timelines) / (f"agentx_{a.pool}_{a.sessions}_{sched}_{a.regime}_0_{a.device}_{a.link}"
                                         f"_fifo_{a.rule}_{a.policy}.json")
        d = json.loads(f.read_text())
        pr = d["per_request"]
        ta = np.array([r["t_arrive"] for r in pr]) / 60.0
        sid = np.array([r["sid"] for r in pr])
        ax.vlines(ta, sid - 0.36, sid + 0.36, color=BLUE, lw=1.6)
        ax.set_ylim(a.sessions - 0.4, -0.6)
        ax.set_yticks(range(a.sessions))
        ax.set_yticklabels([f"s{i}" for i in range(a.sessions)], fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ia = np.diff(np.sort(ta)) * 60.0
        close = int((ia < 5.0).sum())
        expect = len(ia) * (1.0 - np.exp(-5.0 / ia.mean()))   # a Poisson stream of the same mean rate
        ax.set_xlim(-2, 122)
        ax.set_title(f"{label}: {len(ta)} requests in {ta.max():.0f} min, {close} arrive within 5 s of the one "
                     f"before (Poisson at this rate: {expect:.0f})")
        rows += [(sched, int(s), round(float(x) * 60.0, 2)) for s, x in zip(sid, ta)]
    axes[-1].set_xlabel("minutes since the first launch")
    for ax in axes:
        ax.set_ylabel("session")
        ax.tick_params(labelbottom=True)
    fig.suptitle("E5 closed loop: the launch schedule sets the burst", x=0.075, y=0.965, ha="left", fontsize=15,
                 fontweight="bold")
    fig.text(0.075, 0.905, f"{a.sessions} sessions (pool `{a.pool}`, {a.regime}), {a.device}, {a.link}, {a.rule} + "
                           f"{a.policy}. One tick = one request reaching the GPU.", fontsize=10.5, color=INK2)
    p = out / f"arrival_burstiness_e5_{a.pool}_{a.sessions}_{a.regime}.png"
    fig.savefig(p, dpi=170)
    _csv(p.with_suffix(".csv"), ["schedule", "session", "t_arrive_s"], rows)
    print("wrote", p)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--out", default="results/arrivals")
    e.add_argument("--sessions", type=int, default=120)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--windows", type=lambda s: [float(x) for x in s.split(",")], default=[7200.0, 172800.0],
                   help="session-start windows: 7200 = E2/E2b/T4 default, 172800 = T4 stationary (t4st)")
    e.set_defaults(fn=extract)
    t = sub.add_parser("table")
    t.add_argument("--npz", required=True)
    t.add_argument("--out", default="results/arrivals")
    t.set_defaults(fn=table)
    p = sub.add_parser("plot")
    p.add_argument("--npz", required=True)
    p.add_argument("--out", default="experiments/F3-retimed-gaps/figures")
    p.add_argument("--window", type=float, default=7200.0, help="which session-start window's streams to draw")
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--regime", default="lab_mid", choices=REGIMES, help="the regime drawn against its Poisson twin")
    p.add_argument("--draws", type=int, default=200, help="reference redistributions averaged for panel D")
    p.set_defaults(fn=plot)
    q = sub.add_parser("plot-e5")
    q.add_argument("--timelines", default="results/e5/timelines")
    q.add_argument("--out", default="experiments/E5-offload-timing/figures")
    q.add_argument("--pool", default="similar")
    q.add_argument("--sessions", type=int, default=8)
    q.add_argument("--regime", default="lab_mid")
    q.add_argument("--device", default="rtx3090_24g")
    q.add_argument("--link", default="campus_wan_phoenix")
    q.add_argument("--rule", default="retain")
    q.add_argument("--policy", default="lru_drop")
    q.set_defaults(fn=plot_e5)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
