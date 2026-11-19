#!/usr/bin/env python3
"""Plot the E6 request stream: per-request context vs time, the sum of live contexts against edge memory,
and the fetch-versus-recompute tipping point.  Also counts tier moves under ONE simple policy (LRU-demote).

What the trace is: a stream of lab requests (Grignard, recrystallization, ...) served one model call at a time
by one edge agent. Each request has its own KV cache (its own context), which grows only with its own steps.
A finished request releases its cache (assumption).

Left panel   Context of every request against time. Dashed lines = tipping point per link.
             A request that has been moved to the server and is resumed with a context ABOVE the line is
             cheaper to FETCH back; below the line it is cheaper to RECOMPUTE.
Right panel  Sum of all live contexts (what the edge would need to hold everything) against assumed edge KV budgets.
             Above a budget line, something has to be on the server tier.

LRU-demote (characterization only, not a policy comparison): when the agent serves a request, its cache must be on
the edge. If the edge is full, the cache of the request served LONGEST AGO moves to the server (a "spill"). When a
spilled request is served again it comes back (a "resume"): by fetch or by recompute, whichever is cheaper on each link.
Spill cost (writing to the server) is NOT modelled; resume cost is per transfer, no link queue (Dax's E2b: a queue makes fetch worse).

Fetch    = RTT + tokens * KV_BYTES_PER_TOKEN * 8 / link_bits_per_s     (bytes x 8 -> bits; the units fix)
Recompute= prefill time of the same tokens on the server GPU (L40S, Qwen2.5-7B, calibration/pace_gpu.yaml).
           Primary fit = quadratic (4% max error); the power law the simulator uses (up to 26.6% error) is the other edge of a band.

Usage:  python analyze_e6.py --trace RESULT_DIR --out plot.png [--edge-gib 1,2,4]
"""
import argparse
import json

KV_BYTES_PER_TOKEN = 57344          # calibration/pace_gpu.yaml (measured, Qwen2.5-7B)
POW_A, POW_B = 9.278e-06, 1.259     # calibration/pace_gpu.yaml prefill.server_gpu (L40S, vLLM 0.29.0)
Q0, Q1, Q2 = -0.0004367, 7.156e-05, 1.128e-09

# (label, bits/s, rtt s, provenance)
LINKS = [
    ("Phoenix link, measured (74.66 Mb/s)", 7.46615e7, 0.014449, "measured"),
    ("1 Gb/s (assumed)", 1e9, 0.001, "assumed"),
    ("2.5 Gb/s (assumed)", 2.5e9, 0.001, "assumed"),
    ("3.5 Gb/s (assumed)", 3.5e9, 0.001, "assumed"),
    ("5 Gb/s (assumed)", 5e9, 0.001, "assumed"),
    ("10 Gb/s (assumed)", 1e10, 0.0005, "assumed"),
]
PROC_COLORS = {"grignard_workup": "#1f77b4", "recrystallization": "#17becf", "serial_dilution": "#d62728",
               "two_step_synthesis": "#2ca02c", "electrolyte_foundry": "#9467bd", "electrolyzer_loop": "#ff7f0e"}


def recompute_quad(n):
    return max(1e-3, Q0 + Q1 * n + Q2 * n * n)


def recompute_pow(n):
    return POW_A * n ** POW_B


def fetch(n, bw, rtt):
    return rtt + n * KV_BYTES_PER_TOKEN * 8 / bw


def tipping(bw, rtt, rec, lo=1000, hi=131072):
    """Smallest N in [lo, hi] where fetch(N) <= recompute(N). Returns (N or None, verdict)."""
    d = lambda n: fetch(n, bw, rtt) - rec(n)
    if d(lo) <= 0:
        return None, "fetch always faster"
    if d(hi) > 0:
        return None, "recompute always faster"
    a, b = lo, hi
    for _ in range(60):
        m = (a + b) / 2
        if d(m) > 0:
            a = m
        else:
            b = m
    return b, "crossover"


def gib_to_tokens(g):
    return int(g * 2 ** 30 / KV_BYTES_PER_TOKEN)


def events_of(sessions):
    """Time-ordered list of (t, kind, rid, kv_tokens). kv after a call = its prompt plus its reply."""
    ev = []
    for s in sessions:
        for r in s["requests"]:
            ev.append((r["arrival_time"], 1, r["global_call"], "call", s["session_id"], r["input_tokens"] + r["output_tokens"]))
        if s.get("finish_s") is not None:
            ev.append((s["finish_s"], 0, -1, "finish", s["session_id"], 0))
    ev.sort()
    return [(t, k, rid, kv) for t, _, _, k, rid, kv in ev]


def replay(sessions, cap):
    """LRU-demote accounting. cap=None means infinite edge memory (just the total live demand)."""
    edge, server, last = {}, {}, {}
    spills, resumes, oversize = [], [], 0
    series, peak_edge = [], 0
    for t, kind, rid, kv in events_of(sessions):
        if kind == "finish":
            edge.pop(rid, None)
            server.pop(rid, None)
        else:
            if rid in server:
                resumes.append((t, rid, server.pop(rid)))        # tokens that must come back
            have = edge.pop(rid, 0)
            if cap is not None:
                while sum(edge.values()) + kv > cap and edge:
                    victim = min(edge, key=lambda x: last[x])      # served longest ago
                    server[victim] = edge.pop(victim)
                    spills.append((t, victim, server[victim]))
                if kv > cap:
                    oversize += 1
            edge[rid] = kv
            last[rid] = t
            peak_edge = max(peak_edge, sum(edge.values()))
        series.append((t, sum(edge.values()) + sum(server.values()), sum(edge.values())))
    return dict(spills=spills, resumes=resumes, oversize_calls=oversize, series=series, peak_edge=peak_edge)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, help="results folder with trace.json and trace.meta.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--edge-gib", default="1,2,4", help="ASSUMED edge KV budgets to draw (GiB)")
    ap.add_argument("--title-note", default="")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sessions = json.load(open(f"{a.trace}/trace.json"))
    meta = json.load(open(f"{a.trace}/trace.meta.json"))
    fake = meta.get("fake_model", False)
    caps = [float(x) for x in a.edge_gib.split(",")]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    seen = set()
    maxn = 0
    for s in sessions:
        R = s["requests"]
        ts = [r["arrival_time"] / 3600 for r in R]
        ys = [(r["input_tokens"] + r["output_tokens"]) / 1000 for r in R]
        maxn = max(maxn, max(ys) * 1000)
        c = PROC_COLORS.get(s["process"], "#555555")
        ax.step(ts, ys, where="post", color=c, lw=1.3, label=None if s["process"] in seen else s["process"])
        seen.add(s["process"])
        if s.get("finish_s") is not None:
            ax.plot([s["finish_s"] / 3600], [ys[-1]], marker="x", color=c, ms=5)

    summary = {"links": [], "edge_budgets": []}
    styles = ["--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
    k, notes = 0, []
    for label, bw, rtt, prov in LINKS:
        nq, vq = tipping(bw, rtt, recompute_quad)
        npw, _ = tipping(bw, rtt, recompute_pow)
        summary["links"].append(dict(link=label, provenance=prov, bits_per_s=bw, rtt_s=rtt, verdict=vq,
                                     tipping_tokens_quadratic=nq, tipping_tokens_powerlaw=npw))
        if nq:
            ax.axhline(nq / 1000, color="#555555", ls=styles[k % len(styles)], lw=1)
            if npw:
                ax.axhspan(min(nq, npw) / 1000, max(nq, npw) / 1000, color="#999999", alpha=0.10, lw=0)
            ax.text(0.01, nq / 1000 + 0.4, f"{label}: fetch wins above {nq / 1000:.0f}k tokens", transform=ax.get_yaxis_transform(), fontsize=8, color="#555555")
            k += 1
        else:
            notes.append(f"{label}: {vq}")
    ax.set_xlabel("time since the first request arrived (hours; arrivals and step durations ASSUMED)")
    ax.set_ylabel("context of one request (its own KV cache), thousand tokens")
    ax.set_title("Each request's context grows with its own steps (x = request finished)")
    ax.legend(loc="lower right", fontsize=8)

    base = replay(sessions, None)
    st = [p[0] / 3600 for p in base["series"]]
    ax2.step(st, [p[1] / 1000 for p in base["series"]], where="post", color="black", lw=1.6, label="all live contexts added up")
    cap_colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    for i, g in enumerate(caps):
        cap = gib_to_tokens(g)
        ax2.axhline(cap / 1000, color=cap_colors[i % 3], ls="--", lw=1.2, label=f"edge KV budget {g:g} GiB = {cap / 1000:.0f}k tokens (ASSUMED)")
        rp = replay(sessions, cap)
        row = dict(edge_gib=g, edge_tokens=cap, spills=len(rp["spills"]), spilled_tokens=sum(x[2] for x in rp["spills"]),
                   resumes=len(rp["resumes"]), resumed_tokens=sum(x[2] for x in rp["resumes"]),
                   single_request_larger_than_edge_calls=rp["oversize_calls"], peak_edge_tokens=rp["peak_edge"])
        for label, bw, rtt, prov in LINKS:
            wins = [n for _, _, n in rp["resumes"] if fetch(n, bw, rtt) < recompute_quad(n)]
            row[f"fetch_cheaper_resumes[{label}]"] = len(wins)
            row[f"best_of_fetch_recompute_s[{label}]"] = round(sum(min(fetch(n, bw, rtt), recompute_quad(n)) for _, _, n in rp["resumes"]), 2)
        row["recompute_all_s"] = round(sum(recompute_quad(n) for _, _, n in rp["resumes"]), 2)
        summary["edge_budgets"].append(row)
    peak = max(p[1] for p in base["series"])
    ax2.set_xlabel("time (hours)")
    ax2.set_ylabel("sum of live contexts, thousand tokens")
    ax2.set_title("When the sum passes a budget line, caches must go to the server tier")
    ax2.legend(loc="upper right", fontsize=7)
    top = max(peak / 1000, max(gib_to_tokens(g) for g in caps) / 1000) * 1.08
    ax2.set_ylim(0, top)
    ax.set_ylim(0, max(maxn / 1000 * 1.1, 10))

    lines = []
    for r in summary["edge_budgets"]:
        lines.append(f"{r['edge_gib']:g} GiB: {r['spills']} spills ({r['spilled_tokens'] / 1000:.0f}k tokens), {r['resumes']} resumes")
    foot = ("Below a dashed line, recomputing a resumed cache is faster than fetching it over that link; above it, fetching is faster. "
            "Per-transfer price, no link queue. Prefill: L40S, Qwen2.5-7B, calibration/pace_gpu.yaml (grey band = power-law vs quadratic fit). KV 57,344 B/token (measured).\n"
            "LRU-demote counts, " + "; ".join(lines) + ". Spill write cost not modelled.\n"
            + ("No tipping point in 1k-131k: " + "; ".join(notes) + "\n" if notes else "")
            + ("TEST TRACE FROM A FAKE MODEL AND A STAND-IN TOKENIZER: token counts are NOT real. " if fake else "")
            + "Arrivals, step durations and edge budgets ASSUMED. Readings synthetic (Uni-Lab-OS 0.12.3 virtual-device field names, no hardware). " + a.title_note)
    fig.text(0.01, 0.005, foot, fontsize=6.5, va="bottom", wrap=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.93, bottom=0.2, wspace=0.18)
    fig.savefig(a.out, dpi=150)
    summary["max_request_context_tokens"] = maxn
    summary["peak_total_live_tokens"] = peak
    summary["requests"] = len(sessions)
    summary["fake_model"] = fake
    json.dump(summary, open(a.out.rsplit(".", 1)[0] + "_summary.json", "w"), indent=1)
    print(f"requests {len(sessions)}, largest single context {maxn} tok, peak total live {peak} tok")
    for r in summary["links"]:
        print(f"{r['link']:<40} {r['verdict']:<25} tip(quad)={r['tipping_tokens_quadratic']} tip(pow)={r['tipping_tokens_powerlaw']}")
    for r in summary["edge_budgets"]:
        print(f"edge {r['edge_gib']:g} GiB ({r['edge_tokens']} tok): spills {r['spills']}, resumes {r['resumes']}, oversize calls {r['single_request_larger_than_edge_calls']}")


if __name__ == "__main__":
    main()
