"""F-3: how does retiming to lab timescales move recompute attribution?

This is the cheapest available test of P2 (docs/00-hypothesis.md), and it can refute
it before we build anything. It regenerates upstream's gap-attribution table -- the
one that says <10s gaps cause 33.1% of recompute while >1h gaps cause 5.8% -- under
each retiming regime.

If the distribution barely moves, F2 applies: the result is about bandwidth, not
about the autolab timescale, and the hypothesis must be rewritten BEFORE freezing.

POLICY-INDEPENDENT. LRU-leaf only, exactly as upstream's 03_recompute_by_gap.py,
whose own docstring reads "POLICY-INDEPENDENT: where does recompute actually come
from?". No policy comparison happens here, so it may run pre-freeze.

    .venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 20000
"""
from __future__ import annotations

import argparse
import collections
import json

from ..traces.agentx_bridge import load_events, upstream_cache
from ..traces.retime import (HUMAN_PAUSE_THRESHOLD_S, match_concurrency,
                             retime_events, session_stats)

BUCKETS = [(0, 10, "<10s"), (10, 60, "10-60s"), (60, 300, "1-5min"),
           (300, 1800, "5-30min"), (1800, 3600, "30-60min"), (3600, 1e18, ">1h")]

REGIMES = ["coding", "lab_fast", "lab_mid", "lab_slow", "lab_mixed"]


def attribute(events, block_size: int, cap_blocks: int) -> dict:
    """Bucket each request's recomputed tokens by the tool-call gap preceding it.

    Mirrors third_party/agentic-kv-cache/experiments/03_recompute_by_gap.py so the
    `coding` row is directly comparable to upstream's published table -- that
    comparison is the correctness check on this whole function.
    """
    c = upstream_cache(cap_blocks, block_size)
    last_end: dict = {}
    nreq: collections.Counter = collections.Counter()
    ntok: collections.Counter = collections.Counter()
    total = hit = refs = 0

    for (t, si, chain, _intok, api) in events:
        gap = t - last_end[si] if si in last_end else -1
        k = c.lp(chain)
        hit += k
        refs += len(chain)
        miss = (len(chain) - k) * block_size
        total += miss
        if gap >= 0:
            for lo, hi, nm in BUCKETS:
                if lo <= gap < hi:
                    nreq[nm] += 1
                    ntok[nm] += miss
                    break
        c.touch(chain, k, t)
        c.insert(chain, k, t, si)
        last_end[si] = t + api

    over5 = sum(ntok[nm] for lo, _hi, nm in BUCKETS if lo >= 300)
    return {
        "total_recompute_tok": total,
        "hit_rate": hit / max(1, refs),
        "buckets": [{"name": nm, "requests": nreq[nm], "recompute_tok": ntok[nm],
                     "pct": 100 * ntok[nm] / max(1, total)}
                    for _lo, _hi, nm in BUCKETS],
        "pct_past_5min_ttl": 100 * over5 / max(1, total),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=int, default=120)
    ap.add_argument("--cap", type=int, default=40000, help="cache capacity in blocks")
    ap.add_argument("--window", type=float, default=7200.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--human-pause-threshold", type=float, default=HUMAN_PAUSE_THRESHOLD_S,
                    help="gaps longer than this are human pauses, left un-retimed. "
                         "0 disables the split (retime every gap -- the pre-fix behaviour)")
    ap.add_argument("--match-concurrency", type=float, default=None, metavar="LIVE",
                    help="repack session arrivals so request-weighted concurrency equals "
                         "LIVE in every regime, removing the request-rate confound")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    base, bs = load_events(a.sessions, a.window)
    thr = a.human_pause_threshold if a.human_pause_threshold > 0 else None
    print(f"sessions={a.sessions}  requests={len(base)}  cap={a.cap} blocks "
          f"({a.cap*bs/1e6:.1f}M tokens)  seed={a.seed}")
    print(f"human-pause threshold: "
          f"{'DISABLED (every gap retimed)' if thr is None else f'{thr:.0f}s (longer gaps left as collected)'}")
    print(f"concurrency: "
          f"{'as produced by retiming (CONFOUNDED with request rate)' if a.match_concurrency is None else f'matched to live@req p50 = {a.match_concurrency:.0f}'}\n")

    results = {}
    for regime in a.regimes.split(","):
        ev = retime_events(base, regime, seed=a.seed, human_pause_threshold_s=thr)
        window = None
        if a.match_concurrency is not None:
            ev, window, _live = match_concurrency(ev, a.match_concurrency, seed=a.seed)
        st = session_stats(ev)
        st["arrival_window_s"] = window
        r = attribute(ev, bs, a.cap)
        r["session_stats"] = st
        r["n_requests"] = len(ev)
        results[regime] = r

        print(f"=== {regime} ===")
        print(f"  span p50={st['span_p50_h']:.2f}h p90={st['span_p90_h']:.2f}h  "
              f"wallclock={st['wallclock_h']:.1f}h  "
              f"live@req p50={st['req_weighted_live_p50']} p90={st['req_weighted_live_p90']} "
              f"(wallclock-mean={st['mean_live_sessions']:.1f}, misleading -- see retime.session_stats)")
        print(f"  hit rate {100*r['hit_rate']:.2f}%   "
              f"recompute {r['total_recompute_tok']/1e9:.3f} Gtok")
        print(f"  {'bucket':>10}{'requests':>10}{'recompute Gtok':>16}{'% recompute':>13}")
        for b in r["buckets"]:
            print(f"  {b['name']:>10}{b['requests']:>10}"
                  f"{b['recompute_tok']/1e9:>16.4f}{b['pct']:>12.1f}%")
        print(f"  past a 5-min TTL: {r['pct_past_5min_ttl']:.1f}% of recompute\n", flush=True)

    # The headline comparison: does the mass actually move?
    print("=== P2 TEST: does recompute mass move out of the short buckets? ===")
    print(f"{'regime':>12}{'<10s':>9}{'>1h':>9}{'>5min':>9}{'hit%':>9}{'live@req p50':>14}")
    for regime, r in results.items():
        short = next(b["pct"] for b in r["buckets"] if b["name"] == "<10s")
        long_ = next(b["pct"] for b in r["buckets"] if b["name"] == ">1h")
        print(f"{regime:>12}{short:>8.1f}%{long_:>8.1f}%{r['pct_past_5min_ttl']:>8.1f}%"
              f"{100*r['hit_rate']:>8.2f}%{r['session_stats']['req_weighted_live_p50']:>14}")

    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({"sessions": a.sessions, "cap_blocks": a.cap,
                       "window_s": a.window, "seed": a.seed,
                       "human_pause_threshold_s": thr,
                       "match_concurrency": a.match_concurrency,
                       "block_size": bs, "results": results}, f, indent=2)
        print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
