"""Figures for E5 (analysis/offload_timing.py rows): policy comparison on the two objectives,
congestion-vs-completion frontier, annotated timelines, schedule comparison, oracle table.

    python -m edgekv.analysis.offload_timing_figs --rows results/e5 --out experiments/E5-offload-timing/figures
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Gruvbox, as the T4 figures
C = {"retain/lru_drop": "#7c6f64", "retain/pred_known": "#79740e", "retain/ttl_learned": "#d79921",
     "retain/belady_approx": "#076678", "retain/lru_demote": "#3c3836", "retain/lru_cost_aware": "#665c54",
     "offload_now_60/lru_drop": "#9d0006", "offload_now_300/lru_drop": "#cc241d", "offload_now_300_jit/lru_drop": "#fb4934",
     "offload_amort/lru_drop": "#af3a03", "offload_amort_nopf/lru_drop": "#d65d0e", "offload_idle/lru_drop": "#b57614",
     "pressure_offload/lru_drop": "#427b58", "pressure_cheapest/lru_drop": "#689d6a", "drop_or_offload/lru_drop": "#8f3f71",
     "retain/pred_known_demote": "#458588", "retain/pred_known_costaware": "#83a598", "jit_prefetch/lru_demote": "#504945",
     "jit_prefetch/pred_known_demote": "#076678", "jit_prefetch/pred_known_costaware": "#8ec07c",
     "jit_prefetch_backlog/pred_known_demote": "#b16286", "jit_prefetch_backlog/lru_demote": "#928374"}
LABEL = {"retain/lru_drop": "retain (LRU-leaf)", "retain/pred_known": "retain by known return",
         "retain/ttl_learned": "pin-TTL learned (Continuum proxy)", "retain/belady_approx": "Belady, trace order (approx.)",
         "retain/lru_demote": "write back on eviction (LRU+demote)", "retain/lru_cost_aware": "write back if cheaper (cost-aware)",
         "offload_now_60/lru_drop": "offload at stall ≥60 s, demand fetch",
         "offload_now_300/lru_drop": "offload at stall ≥300 s, demand fetch",
         "offload_now_300_jit/lru_drop": "offload at stall ≥300 s, JIT prefetch",
         "offload_amort/lru_drop": "offload if stall ≥2× round trip, JIT",
         "offload_amort_nopf/lru_drop": "offload if stall ≥2× round trip, demand fetch",
         "offload_idle/lru_drop": "offload when up-link idle, JIT",
         "pressure_offload/lru_drop": "offload only under memory pressure, JIT",
         "pressure_cheapest/lru_drop": "under pressure: drop or offload, whichever is cheaper",
         "drop_or_offload/lru_drop": "every stall: drop or offload, whichever is cheaper",
         "retain/pred_known_demote": "evict by known return, write back lazily",
         "retain/pred_known_costaware": "evict by known return, write back if cheaper",
         "jit_prefetch/lru_demote": "LRU write-back on eviction + JIT prefetch",
         "jit_prefetch/pred_known_demote": "evict by known return, lazy write-back + JIT prefetch",
         "jit_prefetch/pred_known_costaware": "evict by known return, write back if cheaper + JIT prefetch",
         "jit_prefetch_backlog/pred_known_demote": "… + backlog-aware JIT prefetch",
         "jit_prefetch_backlog/lru_demote": "LRU write-back on eviction + backlog-aware JIT prefetch"}
MK = {"fifo": "o", "priority": "^"}
TL_COL = {"fetch": "#458588", "evict": "#cc241d", "gpu": "#d79921", "prefill": "#98971a", "response": "#b8bb26",
          "tool": "#ebdbb2", "offload": "#9d0006", "prefetch": "#076678", "drop": "#8f3f71", "writeback": "#d65d0e"}


def arm(row) -> str:
    return f"{row['rule']}/{row['policy']}"


def load_rows(root) -> pd.DataFrame:
    rows = []
    roots = root if isinstance(root, (list, tuple)) else str(root).split(",")
    for p in sorted(p for r in roots for p in glob.glob(str(pathlib.Path(r) / "rows_*.jsonl*"))):
        opener = gzip.open if p.endswith(".gz") else open
        for line in opener(p, "rt"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "error" in d:
                continue
            d.pop("per_session", None)
            d.pop("rule_stats", None)
            d.pop("policy_stats", None)
            rows.append(d)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if "resp" not in df.columns:
        df["resp"] = "max"
    df["resp"] = df["resp"].fillna("max")        # rows older than the switch were run with max()
    if "slowdown" not in df.columns:
        df["slowdown"] = 1.0
    df["slowdown"] = df["slowdown"].fillna(1.0)
    if "kv_scale" not in df.columns:
        df["kv_scale"] = 1.0
    df["kv_scale"] = df["kv_scale"].fillna(1.0)
    df["arm"] = df.apply(arm, axis=1)
    df["arm_disc"] = df["arm"] + "/" + df["discipline"]
    key = ["workload", "pool", "sessions", "schedule", "regime", "seed", "device", "link", "local_spill",
           "discipline", "rule", "policy", "gpu", "max_req", "slowdown", "resp", "kv_scale"]
    df = df.drop_duplicates(subset=key, keep="last").reset_index(drop=True)
    return df


def _sel(df, **kw):
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        if v is None:
            m &= df[k].isna().values
        elif isinstance(v, (list, tuple, set)):
            m &= df[k].isin(v).values
        else:
            m &= (df[k] == v).values
    return df[m]


def _hours(ax):
    ax.set_ylabel("hours")


# --- E5a: policy comparison vs session count ----------------------------------------------
def fig_arms_vs_sessions(df, out, workload="agentx", pool="similar", schedule="sim", regime="lab_mid",
                         device="rtx3090_24g", link="campus_wan_phoenix", seed=0, local_spill=False,
                         discipline="fifo", gpu="fifo", arms=None, suffix="", slowdown=None, kv_scale=1.0):
    if slowdown is None:
        slowdown = 10.0 if "x10" in suffix else 1.0
    d = _sel(df, workload=workload, pool=pool, schedule=schedule, regime=regime, device=device, link=link,
             seed=seed, local_spill=local_spill, gpu=gpu, slowdown=slowdown, kv_scale=kv_scale)
    d = d[(d["discipline"] == discipline) | (~d["rule"].isin(_bg_rules(df)))]
    if d.empty:
        return None
    arms = arms or [a for a in LABEL if a in set(d["arm"])]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    panels = [("mean_added_delay_s", "mean added delay per session", 1 / 3600.0, "hours"),
              ("makespan_s", "makespan", 1 / 3600.0, "hours"),
              ("down_demand_wait_sum_s", "demand-fetch queueing (down link)", 1 / 3600.0, "hours, summed"),
              ("down_peak_queued_bytes", "peak queued bytes (down link)", 1e-9, "GB")]
    for ax, (col, title, scale, unit) in zip(axes, panels):
        for a in arms:
            s = d[d["arm"] == a].sort_values("sessions")
            if s.empty:
                continue
            ax.plot(s["sessions"], s[col] * scale, marker=MK.get(discipline, "o"), color=C.get(a, "k"),
                    label=LABEL.get(a, a), lw=1.6, ms=4)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("sessions")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, loc="upper left")
    reg = "recorded lab timing" if regime == "recorded" else regime
    fig.suptitle(f"E5a  {workload}/{pool}, launch {schedule}, {reg}, {device} (no local spill), {link}, "
                 f"link {discipline}, GPU {gpu}, seed {seed}", fontsize=10)
    fig.tight_layout()
    name = f"E5a_arms_vs_sessions_{workload}_{pool}_{schedule}_{regime}_{device}_{discipline}{suffix}"
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    cols = ["sessions", "arm", "discipline", "mean_completion_s", "mean_added_delay_s", "max_added_delay_s", "makespan_s",
            "down_demand_wait_sum_s", "up_demand_wait_sum_s", "down_peak_queued_bytes", "up_peak_queued_bytes",
            "down_demand_behind_bg_n", "down_demand_behind_bg_s", "link_bytes", "up_bytes", "down_bytes",
            "recomputed_tokens", "hit_rate", "offload_blocks", "prefetch_blocks", "prefetch_late", "proactive_drop_blocks",
            "evictions", "blocked"]
    d.sort_values(["sessions", "arm"])[[c for c in cols if c in d.columns]].to_csv(out / f"{name}.csv", index=False)
    return name


def _bg_rules(df):
    from .offload_timing import BG_RULES
    return BG_RULES


# --- E5b: frontier ----------------------------------------------------------------------
def fig_frontier(df, out, sessions=8, workload="agentx", pool="similar", schedule="sim", regime="lab_mid",
                 device="rtx3090_24g", link="campus_wan_phoenix", seed=0, gpu="fifo", suffix=""):
    d = _sel(df, workload=workload, pool=pool, schedule=schedule, regime=regime, device=device, link=link,
             seed=seed, local_spill=False, gpu=gpu, sessions=sessions)
    if d.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (obj, otitle) in zip(axes, [("mean_added_delay_s", "mean added delay per session (h)"),
                                        ("makespan_s", "makespan (h)")]):
        x = d["down_demand_wait_sum_s"] / 3600.0 + d["up_demand_wait_sum_s"] / 3600.0
        y = d[obj] / 3600.0
        for (_i, r), xi, yi in zip(d.iterrows(), x, y):
            ax.scatter(xi, yi, color=C.get(r["arm"], "k"), marker=MK[r["discipline"]], s=45,
                       edgecolor="k", linewidth=0.4, zorder=3)
        # Pareto set (minimise both)
        pts = sorted(zip(x, y, d["arm_disc"]))
        best = np.inf
        front = []
        for xi, yi, a in pts:
            if yi < best - 1e-12:
                front.append((xi, yi, a))
                best = yi
        if front:
            ax.plot([p[0] for p in front], [p[1] for p in front], color="k", lw=0.8, ls="--", zorder=2,
                    label="Pareto set")
            for xi, yi, a in front:
                ax.annotate(a.replace("/lru_drop", ""), (xi, yi), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("demand-transfer queueing delay, both directions (h, summed)")
        ax.set_ylabel(otitle)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    handles = [plt.Line2D([], [], color=C[a], marker="o", ls="", label=LABEL[a]) for a in LABEL if a in set(d["arm"])]
    handles += [plt.Line2D([], [], color="gray", marker=MK[k], ls="", label=f"link {k}") for k in MK]
    fig.legend(handles=handles, fontsize=6.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"E5b  congestion vs objective, {sessions} sessions, {workload}/{pool}, {schedule}, {regime}, {device}, {link}", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    name = f"E5b_frontier_s{sessions}_{workload}_{pool}_{schedule}_{regime}_{device}{suffix}"
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    return name


# --- E5c: timelines -----------------------------------------------------------------------
def fig_timeline(tl_path, out, title_extra=""):
    tl = json.load(open(tl_path))
    cell = tl["cell"]
    reqs = tl["per_request"]
    trs = tl["transfers"]
    evs = tl.get("offload_events", [])
    sids = sorted({r["sid"] for r in reqs})
    t_end = max(r["response_end_t"] for r in reqs)
    t0 = min(r["t_arrive"] for r in reqs)
    H = 1 / 3600.0
    fig = plt.figure(figsize=(14, 2.2 + 0.55 * len(sids) + 2.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[len(sids) * 0.55 + 0.6, 1.4, 1.1], hspace=0.35)
    ax = fig.add_subplot(gs[0])
    by = {s: sorted([r for r in reqs if r["sid"] == s], key=lambda r: r["t_arrive"]) for s in sids}
    for yi, s in enumerate(sids):
        rs = by[s]
        for i, r in enumerate(rs):
            a, rd, ps, pe, re_ = r["t_arrive"], r.get("ready_t", r["t_arrive"]), r["prefill_start_t"], r["prefill_end_t"], r["response_end_t"]
            fe = a + r["fetch_wait_s"]
            ee = a + r["evict_wait_s"]
            if r["fetch_wait_s"] > 0:
                ax.barh(yi, (fe - a) * H, left=(a - t0) * H, color=TL_COL["fetch"], height=0.6)
            if r["evict_wait_s"] > 0:
                ax.barh(yi, (ee - a) * H, left=(a - t0) * H, color=TL_COL["evict"], height=0.3)
            if ps > rd:
                ax.barh(yi, (ps - rd) * H, left=(rd - t0) * H, color=TL_COL["gpu"], height=0.6)
            ax.barh(yi, (pe - ps) * H, left=(ps - t0) * H, color=TL_COL["prefill"], height=0.6)
            ax.barh(yi, (re_ - pe) * H, left=(pe - t0) * H, color=TL_COL["response"], height=0.6)
            if i + 1 < len(rs):
                ax.barh(yi, (rs[i + 1]["t_arrive"] - re_) * H, left=(re_ - t0) * H, color=TL_COL["tool"], height=0.25)
        ax.plot([(rs[-1]["response_end_t"] - t0) * H], [yi], marker="|", color="k", ms=14, mew=2)
    for (t, s, n, kind) in evs:
        yi = sids.index(s)
        ax.plot([(t - t0) * H], [yi + 0.42], marker={"offload": "v", "prefetch": "^", "drop": "x"}[kind],
                color=TL_COL[kind], ms=6, mew=1.2, ls="")
    ax.set_yticks(range(len(sids)))
    ax.set_yticklabels([f"session {s}" for s in sids], fontsize=8)
    ax.set_ylim(-0.6, len(sids) - 0.2)
    ax.invert_yaxis()
    ax.set_xlim(0, (t_end - t0) * H * 1.02)
    ax.grid(axis="x", alpha=0.3)
    leg = [plt.Rectangle((0, 0), 1, 1, color=TL_COL[k]) for k in ("fetch", "evict", "gpu", "prefill", "response", "tool")]
    leg += [plt.Line2D([], [], marker=m, color=TL_COL[k], ls="") for k, m in (("offload", "v"), ("prefetch", "^"), ("drop", "x"))]
    ax.legend(leg, ["fetch wait", "write-back wait", "GPU wait", "prefill", "response (LLM latency)", "tool wait",
                    "offload issued", "prefetch issued", "proactive drop"], fontsize=6.5, ncol=5, loc="upper right")
    reg = "recorded lab timing" if cell["regime"] == "recorded" else cell["regime"]
    ax.set_title(f"E5c  {cell['rule']} / {cell['policy']} / link {cell['discipline']}  —  {cell['workload']}/{cell['pool']}, "
                 f"{cell['sessions']} sessions, launch {cell['schedule']}, {reg}, {cell['device']}, {cell['link']}{title_extra}", fontsize=9)
    # link lanes
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    for yi, d in enumerate(("up", "down")):
        for tr in trs:
            if tr["direction"] != d or tr["start_t"] is None:
                continue
            col = TL_COL[tr["purpose"]] if tr["purpose"] in TL_COL else "#928374"
            owner = tr["owner"] if not isinstance(tr["owner"], list) else tr["owner"][0]
            ax2.barh(yi, (tr["link_end_t"] - tr["start_t"]) * H, left=(tr["start_t"] - t0) * H, color=col, height=0.6,
                     edgecolor="k", linewidth=0.3)
            ax2.barh(yi, (tr["start_t"] - tr["submit_t"]) * H, left=(tr["submit_t"] - t0) * H, color=col, alpha=0.25, height=0.3)
            if (tr["link_end_t"] - tr["start_t"]) * H > 0.01 * (t_end - t0) * H:
                ax2.text(((tr["start_t"] + tr["link_end_t"]) / 2 - t0) * H, yi, f"s{owner}", ha="center", va="center", fontsize=6)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["link up\n(edge→server)", "link down\n(server→edge)"], fontsize=8)
    ax2.invert_yaxis()
    ax2.grid(axis="x", alpha=0.3)
    leg2 = [plt.Rectangle((0, 0), 1, 1, color=TL_COL[k]) for k in ("fetch", "writeback", "offload", "prefetch")]
    ax2.legend(leg2, ["demand fetch", "forced write-back", "background offload", "background prefetch  (faint = queued, waiting)"],
               fontsize=6.5, ncol=4, loc="upper right")
    # queued bytes
    ax3 = fig.add_subplot(gs[2], sharex=ax)
    for d, col in (("up", "#9d0006"), ("down", "#076678")):
        ev = []
        for tr in trs:
            if tr["direction"] != d or tr["start_t"] is None:
                continue
            ev.append((tr["submit_t"], tr["nbytes"]))
            ev.append((tr["start_t"], -tr["nbytes"]))
        ev.sort()
        xs, ys, cur = [0.0], [0.0], 0.0
        for t, b in ev:
            xs.append((t - t0) * H); ys.append(cur)
            cur += b
            xs.append((t - t0) * H); ys.append(cur)
        xs.append((t_end - t0) * H); ys.append(cur)
        ax3.plot(xs, np.array(ys) / 1e9, color=col, lw=1.2, label=f"queued bytes, {d}")
    ax3.set_ylabel("GB queued")
    ax3.set_xlabel("hours since first arrival")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=7, loc="upper right")
    name = "E5c_timeline_" + pathlib.Path(tl_path).stem
    fig.savefig(out / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return name


# --- E5e: schedules ---------------------------------------------------------------------------
def fig_schedules(df, out, workload="agentx", pool="similar", regime="lab_mid", device="rtx3090_24g",
                  link="campus_wan_phoenix", seed=0, gpu="fifo", arms=None, sessions=(4, 8), suffix=""):
    d = _sel(df, workload=workload, pool=pool, regime=regime, device=device, link=link, seed=seed,
             local_spill=False, gpu=gpu)
    d = d[(d["discipline"] == "fifo")]
    if d.empty:
        return None
    arms = arms or ["retain/lru_drop", "retain/pred_known", "offload_now_300/lru_drop", "offload_amort/lru_drop",
                    "offload_idle/lru_drop", "pressure_cheapest/lru_drop", "drop_or_offload/lru_drop"]
    scheds = [s for s in ("sim", "stagger60", "groups2x300", "stagger600", "groups4x1800") if s in set(d["schedule"])]
    fig, axes = plt.subplots(len(sessions), 3, figsize=(14, 3.6 * len(sessions)), squeeze=False)
    for row, n in enumerate(sessions):
        dn = d[d["sessions"] == n]
        for ax, (col, title, scale) in zip(axes[row], [("mean_added_delay_s", "mean added delay (h)", 1 / 3600),
                                                       ("makespan_s", "makespan (h)", 1 / 3600),
                                                       ("down_peak_queued_bytes", "peak queued bytes, down (GB)", 1e-9)]):
            w = 0.8 / max(1, len(arms))
            for j, a in enumerate(arms):
                vals = [dn[(dn["arm"] == a) & (dn["schedule"] == s)][col].mean() * scale for s in scheds]
                ax.bar(np.arange(len(scheds)) + j * w, vals, w, color=C.get(a, "k"), label=LABEL.get(a, a))
            ax.set_xticks(np.arange(len(scheds)) + 0.4 - w / 2)
            ax.set_xticklabels(scheds, fontsize=8)
            ax.set_title(f"{n} sessions — {title}", fontsize=9)
            ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=6.5)
    fig.suptitle(f"E5e  launch schedules, {workload}/{pool}, {regime}, {device}, {link}, link fifo", fontsize=10)
    fig.tight_layout()
    name = f"E5e_schedules_{workload}_{pool}_{regime}_{device}{suffix}"
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="results/e5")
    ap.add_argument("--out", default="experiments/E5-offload-timing/figures")
    ap.add_argument("--timelines", default="", help="glob of timeline JSONs to draw (default: a built-in set)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_rows(a.rows)
    made = []
    if not df.empty:
        for pool in ("similar", "hetero"):
            for sch in ("sim", "stagger600", "groups2x300"):
                for disc in ("fifo", "priority"):
                    made.append(fig_arms_vs_sessions(df, out, pool=pool, schedule=sch, discipline=disc))
        for dev in ("rtx3090_24g", "jetson_orin_8g"):
            for sch in ("sim", "stagger600"):
                made.append(fig_arms_vs_sessions(df, out, workload="battery", pool="battery", schedule=sch,
                                                 regime="recorded", device=dev))
        for reg in ("lab_slow", "coding"):
            made.append(fig_arms_vs_sessions(df, out, regime=reg))
        for dev in ("jetson_orin_8g", "jetson_agx_64g"):
            made.append(fig_arms_vs_sessions(df, out, device=dev))
        made.append(fig_arms_vs_sessions(df, out, link="campus_x8"))
        made.append(fig_arms_vs_sessions(df, out, local_spill=True, suffix="_dramspill"))
        made.append(fig_arms_vs_sessions(df, out, gpu="none", suffix="_gpunone"))
        for n in (4, 6, 8):
            for sch in ("sim", "stagger600"):
                made.append(fig_frontier(df, out, sessions=n, schedule=sch))
                made.append(fig_frontier(df, out, sessions=n, schedule=sch, pool="hetero"))
        made.append(fig_frontier(df, out, sessions=8, workload="battery", pool="battery", regime="recorded"))
        made.append(fig_schedules(df, out))
        made.append(fig_schedules(df, out, pool="hetero"))
        for sch in ("sim", "stagger600"):
            for kvs in (1.0, 0.5, 0.25):
                for arm_ in ("pressure_offload/lru_drop", "offload_amort/lru_drop", "offload_now_300_jit/lru_drop", "retain/belady_approx"):
                    made.append(fig_crossover(df, out, arm=arm_, schedule=sch, kv_scale=kvs))
                made.append(fig_crossover(df, out, schedule=sch, kv_scale=kvs, metric="makespan_s"))
                txt = fig_best_arm_map(df, out, schedule=sch, kv_scale=kvs)
                if txt:
                    print(txt)
            for arm_ in ("pressure_offload/lru_drop", "offload_amort/lru_drop", "retain/lru_demote", "retain/belady_approx"):
                made.append(fig_crossover(df, out, arm=arm_, schedule=sch, sessions=(8, 12, 16), links=LIT_ORDER, labels=LIT_LABEL, suffix="_literature"))
            made.append(fig_crossover(df, out, schedule=sch, sessions=(8, 12, 16), links=LIT_ORDER, labels=LIT_LABEL, suffix="_literature", metric="makespan_s"))
            txt = fig_best_arm_map(df, out, schedule=sch, sessions=(8, 12, 16), links=LIT_ORDER, tag="_literature")
            if txt:
                print(txt)
            for dev_ in ("rtx3090_24g", "jetson_orin_8g"):
                made.append(fig_pressure(df, out, device=dev_, schedule=sch))
            made.append(fig_arms_vs_sessions(df, out, schedule=sch, suffix="_ladder"))
            made.append(fig_arms_vs_sessions(df, out, schedule=sch, link="campus_x8", suffix="_ladder_x10_x8"))
            made.append(fig_arms_vs_sessions(df, out, schedule=sch, device="jetson_agx_64g", suffix="_ladder"))
    tls = sorted(glob.glob(a.timelines)) if a.timelines else []
    if not tls:
        root = pathlib.Path(a.rows) / "timelines"
        want = ["retain_lru_drop", "offload_now_300_lru_drop", "offload_amort_lru_drop", "offload_idle_lru_drop",
                "pressure_cheapest_lru_drop", "drop_or_offload_lru_drop"]
        for n in (4, 8):
            for sch in ("sim", "stagger600"):
                for w in want:
                    for disc in ("fifo", "priority"):
                        tls += glob.glob(str(root / f"agentx_similar_{n}_{sch}_lab_mid_0_rtx3090_24g_campus_wan_phoenix_{disc}_{w}.json"))
        for w in ("retain_lru_drop", "offload_amort_lru_drop", "pressure_cheapest_lru_drop"):
            tls += glob.glob(str(root / f"battery_battery_8_sim_recorded_0_rtx3090_24g_campus_wan_phoenix_fifo_{w}.json"))
    for p in tls:
        made.append(fig_timeline(p, out))
    for m in made:
        if m:
            print(m)




# --- E5f: crossover map (where does offloading start to pay?) ----------------------------------
LINK_ORDER = ["campus_wan_phoenix", "campus_x2", "campus_x4", "campus_x8", "campus_x32"]
LINK_LABEL = {"campus_wan_phoenix": "measured\n75/121 Mb/s", "campus_x2": "×2", "campus_x4": "×4", "campus_x8": "×8", "campus_x32": "×32"}
# literature link classes (docs/14-autolab-link-survey.md), by upload speed; label = down / up, RTT
LIT_ORDER = ["cellular_field", "vessel_vsat", "starlink", "broadband_business", "umass_campus",
             "campus_wan_phoenix", "lan_1g", "umass_dmz", "lan_10g"]
LIT_LABEL = {"cellular_field": "field cellular\n30/5 Mb/s, 60 ms", "vessel_vsat": "vessel VSAT\n20/20 Mb/s, 600 ms",
             "starlink": "Starlink\n100/15 Mb/s, 40 ms", "broadband_business": "business line\n300/30 Mb/s, 20 ms",
             "umass_campus": "UMass campus\n96/96 Mb/s, 5 ms", "campus_wan_phoenix": "GT campus VPN\n75/121 Mb/s, 14 ms (measured)",
             "lan_1g": "lab LAN\n1/1 Gb/s, 1 ms", "umass_dmz": "UMass Science DMZ\n9.4/9.4 Gb/s, 3.5 ms", "lan_10g": "lab LAN\n10/10 Gb/s, 0.5 ms"}


def fig_crossover(df, out, arm="pressure_offload/lru_drop", base="retain/lru_drop", schedule="sim", kv_scale=1.0,
                  sessions=(4, 8, 12, 16), metric="mean_added_delay_s", suffix="", links=None, labels=None):
    LINK_ORDER = links or globals()["LINK_ORDER"]
    LINK_LABEL = labels or globals()["LINK_LABEL"]
    d = _sel(df, workload="agentx", pool="similar", regime="lab_mid", device="rtx3090_24g", seed=0, local_spill=False,
             gpu="fifo", discipline="fifo", schedule=schedule, kv_scale=kv_scale)
    d = d[d["link"].isin(LINK_ORDER)]
    if d.empty:
        return None
    slows = sorted(d["slowdown"].unique())
    fig, axes = plt.subplots(1, len(sessions), figsize=((4.2 + 0.45 * len(LINK_ORDER)) * len(sessions) / 1.5, 4.4), squeeze=False)
    vmax = 60.0
    for ax, n in zip(axes[0], sessions):
        m = np.full((len(slows), len(LINK_ORDER)), np.nan)
        for i, sl in enumerate(slows):
            for j, lk in enumerate(LINK_ORDER):
                a = d[(d["sessions"] == n) & (d["slowdown"] == sl) & (d["link"] == lk)]
                va = a[a["arm"] == arm][metric].mean()
                vb = a[a["arm"] == base][metric].mean()
                if np.isfinite(va) and np.isfinite(vb) and vb > 0:
                    m[i, j] = 100.0 * (vb - va) / vb
        im = ax.imshow(m, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto", origin="lower")
        for i in range(len(slows)):
            for j in range(len(LINK_ORDER)):
                if np.isfinite(m[i, j]):
                    ax.text(j, i, f"{m[i, j]:+.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if abs(m[i, j]) > 35 else "black")
        ax.set_xticks(range(len(LINK_ORDER)))
        ax.set_xticklabels([LINK_LABEL[l] for l in LINK_ORDER], fontsize=6.5 if len(LINK_ORDER) > 5 else 8,
                           rotation=45 if len(LINK_ORDER) > 5 else 0, ha="right" if len(LINK_ORDER) > 5 else "center")
        ax.set_yticks(range(len(slows)))
        ax.set_yticklabels([f"×{s:g}" for s in slows])
        ax.set_xlabel("link speed")
        if ax is axes[0][0]:
            ax.set_ylabel("edge prefill slowdown")
        ax.set_title(f"{n} sessions", fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label=f"gain of {LABEL.get(arm, arm)}\nover {LABEL.get(base, base)} (%, {metric})")
    fig.suptitle(f"E5f  where offloading pays: similar pool, lab_mid, 8 GB, launch {schedule}, KV ×{kv_scale:g}; blue = offload arm better", fontsize=10)
    name = f"E5f_crossover_{arm.split('/')[0]}_{schedule}_kv{kv_scale:g}_{metric}{suffix}"
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    rows = []
    for n in sessions:
        for sl in slows:
            for lk in LINK_ORDER:
                a = d[(d["sessions"] == n) & (d["slowdown"] == sl) & (d["link"] == lk)]
                for _i, r in a.iterrows():
                    rows.append({"sessions": n, "slowdown": sl, "link": lk, "arm": r["arm"], metric: r[metric],
                                 "makespan_s": r["makespan_s"], "link_bytes": r["link_bytes"],
                                 "down_demand_wait_sum_s": r["down_demand_wait_sum_s"], "hit_rate": r["hit_rate"]})
    pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    return name


def fig_best_arm_map(df, out, schedule="sim", kv_scale=1.0, sessions=(4, 8, 12, 16), metric="mean_added_delay_s",
                     links=None, tag=""):
    """Which arm is best in each (slowdown, link) cell, and by how much over retain."""
    LINK_ORDER = links or globals()["LINK_ORDER"]
    d = _sel(df, workload="agentx", pool="similar", regime="lab_mid", device="rtx3090_24g", seed=0, local_spill=False,
             gpu="fifo", discipline="fifo", schedule=schedule, kv_scale=kv_scale)
    d = d[d["link"].isin(LINK_ORDER)]
    if d.empty:
        return None
    slows = sorted(d["slowdown"].unique())
    lines = [f"best arm by {metric}, launch {schedule}, KV x{kv_scale:g} (gain over retain LRU-leaf, %)", ""]
    for n in sessions:
        lines.append(f"{n} sessions:")
        lines.append("  slowdown \\ link | " + " | ".join(LINK_ORDER))
        for sl in slows:
            cells = []
            for lk in LINK_ORDER:
                a = d[(d["sessions"] == n) & (d["slowdown"] == sl) & (d["link"] == lk)]
                if a.empty:
                    cells.append("-")
                    continue
                b = a.sort_values(metric).iloc[0]
                vb = a[a["arm"] == "retain/lru_drop"][metric].mean()
                cells.append(f"{b['arm'].split('/')[0]}:{b['policy'] if b['rule']=='retain' else ''} {100*(vb-b[metric])/vb:+.0f}%")
            lines.append(f"  x{sl:g} | " + " | ".join(cells))
        lines.append("")
    (out / f"E5f_best_arm{tag}_{schedule}_kv{kv_scale:g}_{metric}.txt").write_text("\n".join(lines))
    return "\n".join(lines)




# --- E5g: loss above the floor vs session count, when the device cannot hold everything -------------
PRESS_LINKS = ["campus_wan_phoenix", "broadband_business", "lan_1g", "umass_dmz"]
PRESS_LINK_LABEL = {"campus_wan_phoenix": "GT campus VPN, 75/121 Mb/s", "broadband_business": "business line, 300/30 Mb/s",
                    "lan_1g": "lab LAN, 1 Gb/s", "umass_dmz": "Science DMZ, 9.4 Gb/s"}
PRESS_ARMS = ["retain/lru_drop", "retain/pred_known", "retain/belady_approx", "jit_prefetch/pred_known_demote",
              "jit_prefetch/lru_demote", "pressure_offload/lru_drop", "pressure_cheapest/lru_drop", "retain/lru_demote"]


def fig_pressure(df, out, device="rtx3090_24g", schedule="sim", slowdowns=(1.0, 4.0, 10.0), suffix=""):
    d = _sel(df, workload="agentx", pool="similar", regime="lab_mid", seed=0, local_spill=False, gpu="fifo",
             discipline="fifo", kv_scale=1.0, schedule=schedule)
    d = d[d["link"].isin(PRESS_LINKS)]
    if d.empty:
        return None
    fig, axes = plt.subplots(len(slowdowns), len(PRESS_LINKS), figsize=(4.4 * len(PRESS_LINKS), 3.6 * len(slowdowns)), squeeze=False, sharey="row")
    for i, slow in enumerate(slowdowns):
        for j, lk in enumerate(PRESS_LINKS):
            ax = axes[i][j]
            fl = d[(d["device"] == "unbounded_1pb") & (d["slowdown"] == slow) & (d["link"] == lk) & (d["arm"] == "retain/lru_drop")]
            floor = {int(r["sessions"]): r["mean_added_delay_s"] for _k, r in fl.iterrows()}
            sub = d[(d["device"] == device) & (d["slowdown"] == slow) & (d["link"] == lk)]
            for a in PRESS_ARMS:
                s = sub[sub["arm"] == a].sort_values("sessions")
                if s.empty:
                    continue
                xs = [int(n) for n in s["sessions"] if int(n) in floor]
                ys = [max(0.5, v - floor[int(n)]) for n, v in zip(s["sessions"], s["mean_added_delay_s"]) if int(n) in floor]
                ax.plot(xs, ys, marker="o", ms=3.5, lw=1.5, color=C.get(a, "k"), label=LABEL.get(a, a))
            ax.set_yscale("log")
            ax.grid(alpha=0.3, which="both")
            if i == 0:
                ax.set_title(PRESS_LINK_LABEL[lk], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"prefill ×{slow:g}\nloss above floor (s, log)")
            if i == len(slowdowns) - 1:
                ax.set_xlabel("sessions (8 GB device)")
    axes[0][0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle(f"E5g  when the device cannot hold everything: added delay above the no-pressure floor, {device}, launch {schedule}", fontsize=11)
    fig.tight_layout()
    name = f"E5g_pressure_loss_{device}_{schedule}{suffix}"
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
    return name


if __name__ == "__main__":
    main()
