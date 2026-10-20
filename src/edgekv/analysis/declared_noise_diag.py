"""Why does a wrong declaration change the declared-duration arm's throughput? (2026-10-20)

Runs the two diagnostic cells of the timing-error experiment (server_only, A100 64 GB KV,
lab_slow at 8 and 32 resident sessions) for the exact declaration (`pred_known`), every
declaration 10 % short, every declaration 10 % long, and the mixture (seed 0), each with the
policy's eviction log on, and reports per arm:

  capacity / hit rate / recomputed tokens / evictions (the quantities that feed the capacity),
  the share of victims whose holder was OVERDUE under that arm's declaration,
  the share of evicted blocks that the trace requests again later ("useful KV evicted") and the
  median time from the eviction to that next request (computed from the events, which the policy
  never sees),

and, for each perturbed arm against the exact one, the first eviction where the two disagree
(the cache states are identical up to that point) plus the next few, with both victims'
holders, their keys, and their true return times. Runs on a compute node:

  EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src srun -p cpu-small -c 4 --mem=16G -t 30 \\
      .venv/bin/python -m edgekv.analysis.declared_noise_diag
"""
from __future__ import annotations

import argparse
import bisect
import collections
import json
import pathlib
import statistics

from edgekv.analysis import tier_sweep as ts
from edgekv.sim.policies.predicted_reuse import DeclaredNoise, PredictedReuseDrop
from edgekv.traces.agentx_bridge import load_events
from edgekv.traces.retime import retime_events

REPO = pathlib.Path(__file__).resolve().parents[3]
ARMS = {
    "known": lambda: PredictedReuseDrop("declared", noise=None, tag="exact", log_evictions=True),
    "m10": lambda: PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=-0.10), tag="m10", log_evictions=True),
    "p10": lambda: PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=+0.10), tag="p10", log_evictions=True),
    "s0": lambda: PredictedReuseDrop("declared", noise=DeclaredNoise(0), tag="s0", log_evictions=True),
}


def cell_for(regime: str, sessions: int) -> dict:
    return {"topology": "server_only", "device": "a100_80g", "device_bytes": ts.DEVICES["a100_80g"],
            "link": "none", "regime": regime, "policy": "pred_known", "sessions": sessions, "seed": 0,
            "arrival_window_s": 7200.0, "model": "qwen2.5-7b", "cost_model": "v2",
            "edge_prefill_slowdown": 1.0, "kv_bytes_scale": 1.0, "edge_nvme_bytes": ts.DEFAULT_EDGE_NVME_BYTES,
            "server_hbm_bytes": 64e9, "server_dram_bytes": ts.DEFAULT_SERVER_DRAM_BYTES,
            "data_footprint": "none", "device_kv_budget_from": "spec",
            "gpu_model": "fifo", "gpu_calib": "pace_gpu_a100"}


def block_requests(ev):
    """block id -> sorted request times, and session -> sorted (t, api) for true returns."""
    req = collections.defaultdict(list)
    sess = collections.defaultdict(list)
    for (t, si, chain, _intok, api) in ev:
        for b in chain:
            req[b].append(t)
        sess[si].append(t)
    return req, sess


def analyse(log, req, sess):
    n = len(log)
    if not n:
        return {"evictions": 0}
    overdue = sum(1 for e in log if e[4])
    reused, waits = 0, []
    for (t, b, holders, key, _od) in log:
        ts_ = req.get(b, [])
        i = bisect.bisect_right(ts_, t)
        if i < len(ts_):
            reused += 1
            waits.append(ts_[i] - t)
    return {"evictions": n, "victim_holder_overdue_frac": overdue / n,
            "evicted_block_reused_later_frac": reused / n,
            "median_s_to_next_request_of_evicted": statistics.median(waits) if waits else None,
            "p10_s_to_next_request_of_evicted": sorted(waits)[len(waits) // 10] if waits else None}


def true_return(sess, s, t):
    ts_ = sess.get(s, [])
    i = bisect.bisect_right(ts_, t)
    return ts_[i] if i < len(ts_) else None


def divergences(base, other, sess, k=5):
    out, seen_t = [], set()
    for i, (a, b) in enumerate(zip(base, other)):
        if a[1] != b[1] and a[0] not in seen_t:      # one example per eviction instant (a request evicts many blocks)
            seen_t.add(a[0])
            out.append({"i": i, "t": a[0],
                        "exact_victim_holders": list(a[2]), "exact_key_minus_t": a[3] - a[0],
                        "exact_holder_true_return_in_s": [None if true_return(sess, s, a[0]) is None else true_return(sess, s, a[0]) - a[0] for s in a[2]],
                        "perturbed_victim_holders": list(b[2]), "perturbed_key_minus_t": b[3] - b[0],
                        "perturbed_holder_true_return_in_s": [None if true_return(sess, s, b[0]) is None else true_return(sess, s, b[0]) - b[0] for s in b[2]],
                        "perturbed_holder_overdue": b[4]})
            if len(out) >= k:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="lab_slow")
    ap.add_argument("--sessions", default="8,32")
    ap.add_argument("--out", default=str(REPO / "experiments" / "E2-tier-sweep" / "figures" / "takeaways"))
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, text = [], []
    for n in [int(x) for x in a.sessions.split(",")]:
        cell = cell_for(a.regime, n)
        base, _bs = load_events(n, cell["arrival_window_s"], 0)
        ev = retime_events(base, a.regime, seed=0) if a.regime != "coding" else base
        req, sess = block_requests(ev)
        logs, res = {}, {}
        for arm, mk in ARMS.items():
            pol = mk()
            r = ts.one_cell(cell, _policy=pol)
            logs[arm] = pol.evict_log
            res[arm] = r
            row = {"regime": a.regime, "sessions": n, "arm": arm, "declared_noise": pol.summary().get("declared_noise"),
                   "capacity_req_s": r["capacity_req_s"], "hit_rate": r["hit_rate"],
                   "recomputed_tokens": r.get("recomputed_tokens"), "blocked": r.get("blocked"),
                   "evicted_stalled": pol.summary()["evicted_stalled"], "evicted_active": pol.summary()["evicted_active"],
                   "mean_abs_factor": pol.summary()["mean_abs_factor"], **analyse(pol.evict_log, req, sess)}
            row["capacity_vs_exact"] = row["capacity_req_s"] / res["known"]["capacity_req_s"] - 1
            rows.append(row)
            print(json.dumps(row), flush=True)
        for arm in ("m10", "p10", "s0"):
            d = divergences(logs["known"], logs[arm], sess)
            ndiff = sum(1 for x, y in zip(logs["known"], logs[arm]) if x[1] != y[1])
            text.append(f"== {a.regime} {n} sessions: exact vs {arm}: first differing eviction instants "
                        f"({ndiff} of {min(len(logs['known']), len(logs[arm]))} paired evictions differ in victim; "
                        f"cache states diverge after the first)")
            for x in d:
                text.append(json.dumps(x))
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "T4e_declared_noise_diag.csv", index=False)
    (out / "T4e_declared_noise_diag.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    print(f"wrote {out / 'T4e_declared_noise_diag.csv'}")


if __name__ == "__main__":
    main()
