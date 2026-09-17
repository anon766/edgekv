"""Cut a deterministic TraceLab slice for the APC validation gate (E1, task 4).

Input: the canonical CSV that TraceLab's `artifacts/trace_facts/csv_export/convert.py`
emits from `data/tracelab/syfi_coding_trace.duckdb`
(`id,input_len,output_len,arrival_time,round_idx,tool_wait_after_ms,prefix_len`).

What the slice changes, and why (every change is a modelling choice a reader may
disagree with, so they are listed here and in the emitted `.meta.json`):

* Sessions are sampled (seeded) from those whose largest prompt fits the engine's
  context (`--max-ctx`) and whose round count is moderate, so one job replays the
  whole slice in well under the 8 h `embers` wall limit.
* `tool_wait_after_ms` is set to 0 and `arrival_time` to 0. The gate replays with
  `--max-active-sessions 1`, i.e. strictly one request in flight, so waits and
  arrivals cannot change which blocks are resident when a request arrives; they only
  add wall-clock. Cache behaviour under *concurrent* sessions is E2's question, not
  this gate's.
* Sessions are emitted in sampled order; `session_runner` with one active session
  runs them in file order.

    python -m edgekv.calib.apc_slice --csv <full.csv> --n 16 --seed 0 \
        --out experiments/E1-calibration/apc_slice.csv
"""
from __future__ import annotations

import argparse
import json

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="full canonical CSV from TraceLab csv_export")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-ctx", type=int, default=120_000, help="largest prompt allowed")
    ap.add_argument("--min-ctx", type=int, default=30_000)
    ap.add_argument("--min-rounds", type=int, default=15)
    ap.add_argument("--max-rounds", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    df["ctx"] = df.prefix_len + df.input_len
    g = df.groupby("id").agg(rounds=("round_idx", "size"), maxctx=("ctx", "max"),
                             tot_in=("input_len", "sum"), tot_out=("output_len", "sum"),
                             tot_prefix=("prefix_len", "sum"))
    cand = g[g.maxctx.between(a.min_ctx, a.max_ctx) & g.rounds.between(a.min_rounds, a.max_rounds)]
    pick = cand.sample(n=a.n, random_state=a.seed)
    rows = []
    for new_id, sid in enumerate(pick.index):
        s = df[df.id == sid].sort_values("round_idx").copy()
        s["id"] = new_id
        s["source_session_id"] = sid
        s["arrival_time"] = 0.0
        s["tool_wait_after_ms"] = 0.0
        rows.append(s)
    out = pd.concat(rows)[["id", "input_len", "output_len", "arrival_time", "round_idx",
                           "tool_wait_after_ms", "prefix_len"]]
    out.to_csv(a.out, index=False)
    planned = pick.tot_prefix.sum() / (pick.tot_prefix.sum() + pick.tot_in.sum())
    meta = {
        "source_csv": a.csv, "seed": a.seed, "n_sessions": a.n,
        "filters": {"ctx": [a.min_ctx, a.max_ctx], "rounds": [a.min_rounds, a.max_rounds]},
        "candidates": len(cand), "rounds": len(out),
        "source_session_ids": [int(x) for x in pick.index],
        "max_prompt_len": int(pick.maxctx.max()),
        "total_input_tokens": int(pick.tot_in.sum()), "total_output_len_target": int(pick.tot_out.sum()),
        "total_prefix_tokens": int(pick.tot_prefix.sum()),
        "planned_prefix_hit_rate": float(planned),
        "changes": ["tool_wait_after_ms := 0", "arrival_time := 0", "ids renumbered 0..n-1"],
    }
    with open(a.out.rsplit(".", 1)[0] + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
