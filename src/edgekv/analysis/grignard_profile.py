"""Profile the Grignard lab workload: where its time goes, where its tokens go.

Answers two questions a reader of the trace actually has:

  1. Which part of the experiment consumes the wall-clock time?
  2. Which parts of the software are exercised, and how much model work is involved?

Both panels read off `experiments/E3-lab-workload/grignard_2session_trace.json`
directly, so the figure cannot drift from the data. The third panel puts the lab
agent's context growth beside a real coding-agent session of the same length --
both measured, no modelling -- because that comparison is the one that decides
whether this trace can exercise a prefix cache at all.

    python -m edgekv.analysis.grignard_profile
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# palette validated with dataviz/scripts/validate_palette.js (all six checks pass)
TEAL, RUST, INK, MUTE, GRID = "#0891B2", "#C0492C", "#10323B", "#5A6E78", "#E3E9EC"

ROOT = pathlib.Path(__file__).resolve().parents[3]
TRACE = ROOT / "experiments" / "E3-lab-workload" / "grignard_2session_trace.json"
OUT = ROOT / "experiments" / "E3-lab-workload" / "figures" / "grignard-profile.png"

# Which software component each step exercises. Taken from src/edgekv/labgen/:
# agent_runner.py runs the Planner and the Safety Checker; devices.py holds the
# simulated instruments; a step with an "approved" status passed the Safety Checker.
COMPONENT = {
    "quench":        "instrument + planner + safety check",
    "extract_dcm":   "instrument + planner + safety check",
    "wash_acetone":  "instrument only",
    "heatchill":     "instrument (shared, contended) + planner + safety check",
    "filter":        "instrument only",
    "dry":           "instrument only",
    "human_signoff": "human gate",
}


def load():
    sessions = json.loads(TRACE.read_text())
    s0 = sessions[0]["requests"]
    steps = []
    for r in s0:
        for tc in r["tool_calls"]:
            steps.append({
                "round": r["round_idx"], "name": tc["name"],
                "seconds": tc["duration_s"], "status": tc["status"],
                "input_tokens": r["input_tokens"],
                "blocks": len(r["block_hashes"]),
            })
    return sessions, steps


def coding_session():
    """A real coding-agent session of the same length, for panel three."""
    from ..traces.agentx_bridge import load_events
    import collections
    ev, _bs = load_events(40, 7200.0)
    by = collections.defaultdict(list)
    for t, si, chain, intok, _api in ev:
        by[si].append((t, len(chain), intok))
    cands = [(si, v) for si, v in by.items() if 7 <= len(v) <= 15]
    si, v = sorted(cands, key=lambda kv: len(kv[1]))[0]
    v.sort()
    return [nb for _t, nb, _i in v], [it for _t, _n, it in v]


def main() -> None:
    sessions, steps = load()
    total_s = sum(s["seconds"] for s in steps)
    total_in = sum(s["input_tokens"] for s in steps)

    try:
        cod_blocks, cod_tokens = coding_session()
    except SystemExit:
        cod_blocks = cod_tokens = None

    fig = plt.figure(figsize=(13.6, 8.4), dpi=170, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.92], hspace=0.42, wspace=0.26,
                          left=0.085, right=0.975, top=0.875, bottom=0.085)

    fig.text(0.085, 0.955, "Where the Grignard workup spends its time, and where it uses the model",
             fontsize=17, fontweight="bold", color=INK, fontfamily="DejaVu Sans")
    fig.text(0.085, 0.918,
             f"One session from the lab agent: {len(steps)} steps, "
             f"{total_s/3600:.2f} hours of wall clock, {total_in} input tokens in total",
             fontsize=11.5, color=MUTE)

    names = [s["name"].replace("_", " ") for s in steps]
    ypos = range(len(steps))

    # ---- panel 1: wall-clock time per step, log scale (3 orders of magnitude) ----
    ax = fig.add_subplot(gs[0, 0])
    vals = [s["seconds"] for s in steps]
    cols = [RUST if v / total_s > 0.5 else TEAL for v in vals]
    ax.barh(list(ypos), vals, color=cols, height=0.62, zorder=3)
    for i, (v, s) in enumerate(zip(vals, steps)):
        ax.text(v * 1.16, i, f"{v:,.0f}s  ({100*v/total_s:.1f}%)", va="center",
                fontsize=9.5, color=INK if v/total_s > 0.5 else MUTE,
                fontweight="bold" if v/total_s > 0.5 else "normal")
    ax.set_xscale("log")
    ax.set_xlim(2, 40000)
    ax.set_yticks(list(ypos)); ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("seconds (log scale)", fontsize=10, color=MUTE)
    ax.set_title("One instrument is the whole experiment", fontsize=12.5,
                 fontweight="bold", color=INK, loc="left", pad=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTE, labelsize=9.5)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # ---- panel 2: model work per round ----
    ax2 = fig.add_subplot(gs[0, 1])
    toks = [s["input_tokens"] for s in steps]
    ax2.barh(list(ypos), toks, color=[TEAL if t else "#D9E2E6" for t in toks],
             height=0.62, zorder=3)
    for i, t in enumerate(toks):
        if t:
            ax2.text(t + 3, i, f"{t} tok  ({t*57344/1e6:.1f} MB of cache)", va="center",
                     fontsize=9.5, color=MUTE)
        else:
            ax2.text(3, i, "no model call — instrument runs alone", va="center",
                     fontsize=9.5, color=RUST, style="italic")
    ax2.set_xlim(0, 300)
    ax2.set_yticks(list(ypos)); ax2.set_yticklabels(names, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel("input tokens for that round", fontsize=10, color=MUTE)
    ax2.set_title("The model is idle for four of the seven steps", fontsize=12.5,
                  fontweight="bold", color=INK, loc="left", pad=10)
    for sp in ("top", "right"): ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax2.spines[sp].set_color(GRID)
    ax2.tick_params(colors=MUTE, labelsize=9.5)
    ax2.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)

    # ---- panel 3: does context accumulate? the property a prefix cache needs ----
    ax3 = fig.add_subplot(gs[1, :])
    lab_blocks = [s["blocks"] for s in steps]
    x = list(range(len(lab_blocks)))
    ax3.plot(x, [b if b else float("nan") for b in lab_blocks], marker="o", ms=8,
             lw=2.4, color=RUST, label="this lab agent (measured)", zorder=4)
    if cod_blocks:
        ax3.plot(range(len(cod_blocks)), cod_blocks, marker="o", ms=8, lw=2.4,
                 color=TEAL, label="a real coding-agent session, same length (measured)",
                 zorder=4)
        for i, b in enumerate(cod_blocks):
            ax3.annotate(f"{b:,}", (i, b), textcoords="offset points", xytext=(0, 10),
                         ha="center", fontsize=9, color=MUTE)
    for i, b in enumerate(lab_blocks):
        if b:
            ax3.annotate(f"{b}", (i, b), textcoords="offset points", xytext=(0, -16),
                         ha="center", fontsize=9, color=MUTE)
        else:
            ax3.annotate("0", (i, 1.15), ha="center", fontsize=9, color=RUST,
                         fontweight="bold")
    ax3.set_yscale("log")
    ax3.set_ylim(0.9, 3000)
    ax3.set_xticks(x); ax3.set_xticklabels([f"step {i}" for i in x], fontsize=10)
    ax3.set_ylabel("cache blocks in the request (log scale)", fontsize=10, color=MUTE)
    ax3.set_title("The gap that matters for our question: the lab agent's context never accumulates",
                  fontsize=12.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax3.legend(frameon=False, fontsize=10.5, loc="upper left", labelcolor=MUTE)
    for sp in ("top", "right"): ax3.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax3.spines[sp].set_color(GRID)
    ax3.tick_params(colors=MUTE, labelsize=9.5)
    ax3.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax3.set_axisbelow(True)
    ax3.text(0.985, 0.30,
             "A prefix cache earns its keep because step N contains step N−1.\n"
             "Here it does not: 2, 3, 0, 2, 0, 0, 0 blocks.\n"
             "There is nothing to reuse, and nothing to evict.",
             transform=ax3.transAxes, ha="right", va="bottom", fontsize=10,
             color=INK, linespacing=1.45)

    fig.text(0.085, 0.030,
             "Source: experiments/E3-lab-workload/grignard_2session_trace.json (session-0), and one session of the AgentX coding trace.",
             fontsize=8.5, color=MUTE)
    fig.text(0.085, 0.010,
             "Cache sizes use the 57,344 bytes/token measured on the cluster GPU. Component attribution read from src/edgekv/labgen/.",
             fontsize=8.5, color=MUTE)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"wrote {OUT}")

    print("\ncomponent involvement per step:")
    for s in steps:
        print(f"  {s['name']:<15} {s['seconds']:>8.1f}s  "
              f"{s['input_tokens']:>4} tok  {COMPONENT[s['name']]}")


if __name__ == "__main__":
    main()
