# EdgeKV Ablation and Throughput Evaluation Plan

This plan preserves the agreed experimental design for the vLLM plugin. It is separate from the original vLLM and connector plans.

## Goal

Measure which EdgeKV placement and fetch decisions improve KV reuse and request performance, report throughput alongside TTFT, and make every figure reproducible from saved run data.

## Baselines and workload

- Main factorial baseline: vLLM tiering LRU placement with demand fetch (`tiering_lru`), using the same server tier as the EdgeKV arms.
- Overall reference: plain vLLM GPU prefix-cache LRU (`lru`), without a lower tier.
- E6 trace: AgentX `similar`, 8 sessions, at most 10 requests per session, `sim` launch schedule, matched seeds, same model/GPU calibration/link, and same-node TCP KV server.
- Compare three inter-request tool-gap patterns: `lab_mid`, `lab_fast`, and an explicitly synthetic fixed one-second gap. Label the one-second case as stress, not a measured lab trace.

## Ablations

### Stage 1: Placement × fetch matrix

Run all four combinations:

| Placement | Fetch | Configuration meaning |
|---|---|---|
| Stock | Stock | vLLM tiering LRU + demand fetch |
| EdgeKV | Stock | EdgeKV placement decisions + demand fetch |
| Stock | EdgeKV | vLLM tiering LRU placement + EdgeKV JIT/admission |
| EdgeKV | EdgeKV | Full EdgeKV lazy policy |

Keep plain `lru` as an additional reference. “Placement” covers CPU staging and server tiers; GPU block eviction remains vLLM LRU.

Run the factorial TTFT matrix for all three gap patterns. Use one generated token in TTFT runs to preserve the E6 prefix workload. Use paired seeds for final comparisons; seed 0 is the pilot seed.

### Stage 2: Individual decisions

Start from stock tiering behavior and enable one EdgeKV decision at a time, holding shared plumbing constant. Cover declared-need eviction, stall-start action, pressure-time write-back, proactive offload, JIT timing, and fetch-versus-recompute admission. Begin these solo-rule comparisons under `lab_mid`; expand to other gaps if the factorial results show a gap-dependent effect. Required supporting behavior stays enabled only where needed to exercise that decision.

## Throughput measurements

- Derive workload rates from request records: completed requests/s, prompt tokens/s, uncached prompt tokens/s, output tokens/s, and uncached-prompt-plus-output tokens/s.
- Report rates over both the full run span (including tool waits) and the union of request-in-flight intervals.
- Run throughput workloads with fixed 64-token outputs. Keep these separate from the one-token TTFT/cache-faithful runs.
- Ramp concurrent sessions for the factorial arms under each gap pattern. Record rate versus concurrency, p95 TTFT, errors, and whether throughput saturation was reached.

## Pilot on PACE

The pilot uses the five factorial/reference arms (`lru`, `tiering_lru`, two mixed profiles, full EdgeKV), three gap patterns, seed 0, 6 sessions × up to 6 requests, and both one-token and 64-token modes: 30 array tasks. The pilot catches configuration errors and creates diagnostic graphs; its small workload is not final evidence.

After pilot inspection, run the full 8 × 10 paired-seed factorial experiment and the `lab_mid` solo-rule comparisons. Report any high-concurrency point where throughput continues to rise as a lower bound, not as a measured saturation point.

## Reproducible figures

Generate all figures from saved run directories through a checked-in plotting module. Save PNG and PDF figures plus CSVs containing plotted values. Produce:

- Placement/fetch interaction plots for return TTFT and throughput.
- Paired solo-rule effect plots.
- Throughput and p95-TTFT versus concurrent sessions, with separate panels for the three gap patterns.
- TTFT-versus-throughput trade-off plots.

Use fixed styles, labels, colors, and seed handling. Document one command that regenerates all tables and figures without manual edits.
