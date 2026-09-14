"""Measure real tool-call latency from TraceLab, to set the human-pause threshold.

WHY THIS EXISTS. `edgekv.traces.retime` has to decide which gaps between LLM calls
are tool calls (retime them onto lab timescales) and which are a person thinking
(leave them alone). Compressing a human pause to instrument speed would erase exactly
the idle structure our assumption A2 is about.

CacheWise splits these semantically -- a gap is a human pause if the preceding LLM
call made no tool call. AgentX's released fields carry no tool metadata, so we cannot.
The first version of this project therefore used a threshold read off the AgentX gap
histogram, which is NOT cleanly bimodal; that number was a guess wearing a
measurement's clothes.

This module replaces it with a measurement. TraceLab records 743,819 real tool calls
with per-call latency, so we can ask directly: how long does a real tool call take,
and above what duration is a gap more likely to be a human than an instrument?

THE RIGHT QUANTITY IS PER-ROUND, NOT PER-CALL. A gap between two LLM requests spans
*every* tool call in that round (mean 1.30), so per-round totals are what an AgentX
gap is comparable to. Using per-call latency would set the threshold too low.

    .venv/bin/python -m edgekv.calib.tool_latency --out calibration/tool_latency.yaml
"""
from __future__ import annotations

import argparse
import pathlib
import time

# TraceLab's own effective-latency precedence, from
# third_party/TraceLab/artifacts/tool_calls/tool_latency_distribution:
# tool_internal_latency_ms when present, else tool_wall_latency_ms; positive only.
EFF = "COALESCE(NULLIF(tool_internal_latency_ms,0), tool_wall_latency_ms)"

PER_ROUND = f"""
WITH per_round AS (
  SELECT round_pk, SUM({EFF})/1000.0 AS s, COUNT(*) AS ntools
  FROM tool_calls WHERE {EFF} > 0 GROUP BY round_pk
) SELECT * FROM per_round
"""

QUANTILES = [0.50, 0.90, 0.95, 0.99, 0.995, 0.999]


def main() -> None:
    import duckdb

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="data/tracelab/syfi_coding_trace.duckdb")
    ap.add_argument("--out", default="-")
    ap.add_argument("--threshold-quantile", type=float, default=0.99,
                    help="quantile of per-round tool time to use as the human-pause "
                         "threshold (default 0.99)")
    a = ap.parse_args()

    db = pathlib.Path(a.db)
    if not db.exists():
        raise SystemExit(f"missing {db}\nrun: gh release download v0.0.2 "
                         f"--repo uw-syfi/TraceLab --dir data/tracelab")

    c = duckdb.connect(str(db), read_only=True)
    sel = ", ".join(f"quantile_cont(s,{q})" for q in QUANTILES)
    row = c.execute(f"SELECT count(*), avg(ntools), {sel}, max(s) FROM ({PER_ROUND})").fetchone()
    n_rounds, mean_tools, *qs = row
    qvals, mx = qs[:-1], qs[-1]
    thr = c.execute(
        f"SELECT quantile_cont(s,{a.threshold_quantile}) FROM ({PER_ROUND})").fetchone()[0]
    over = c.execute(
        f"SELECT 100.0*sum(CASE WHEN s>{thr} THEN 1 ELSE 0 END)/count(*) "
        f"FROM ({PER_ROUND})").fetchone()[0]
    n_calls = c.execute(f"SELECT count(*) FROM tool_calls WHERE {EFF} > 0").fetchone()[0]

    lines = [
        "# MEASURED by edgekv.calib.tool_latency from the TraceLab dataset.",
        "# Do not hand-edit; re-run the module.",
        "#",
        "# Per-ROUND total tool time -- the quantity an AgentX inter-request gap is",
        "# comparable to, since one round may contain several tool calls.",
        "meta:",
        "  measured: true",
        f"  measured_on: \"{time.strftime('%Y-%m-%d')}\"",
        "  source: \"uw-syfi/TraceLab release v0.0.2, syfi_coding_trace.duckdb\"",
        "  source_license: \"CC BY 4.0\"",
        f"  tool_calls_with_latency: {n_calls}",
        f"  rounds_with_tools: {n_rounds}",
        f"  mean_tool_calls_per_round: {mean_tools:.4f}",
        "  latency_rule: \"tool_internal_latency_ms if present else tool_wall_latency_ms,"
        " strictly positive (TraceLab's own precedence)\"",
        "",
        "per_round_tool_seconds:",
    ]
    for q, v in zip(QUANTILES, qvals):
        lines.append(f"  p{q*100:g}: {v:.4g}")
    lines.append(f"  max: {mx:.6g}")
    lines += [
        "",
        "human_pause_threshold:",
        f"  seconds: {thr:.4g}",
        f"  derived_as: \"p{a.threshold_quantile*100:g} of per-round tool time\"",
        f"  misclassified_tool_rounds_pct: {over:.4g}   "
        "# real tool rounds wrongly called human pauses",
        "  rationale: >-",
        "    Above this duration a gap is substantially more likely to be a person than",
        "    a single round of tool calls, so retiming it would compress human idle time",
        "    rather than instrument time. Chosen from measured data rather than from the",
        "    AgentX gap histogram, which is not cleanly bimodal and gave no natural",
        "    boundary. Any conclusion that changes when this moves is unsupported --",
        "    edgekv.analysis.retimed_gaps has a sensitivity sweep.",
        "",
    ]
    doc = "\n".join(lines)
    if a.out == "-":
        print(doc, end="")
    else:
        pathlib.Path(a.out).write_text(doc)
        print(f"wrote {a.out}")
    print(f"# threshold = {thr:.1f}s  (misclassifies {over:.2f}% of real tool rounds)")


if __name__ == "__main__":
    main()
