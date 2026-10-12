# E2 finding 02 — offload-by-default is link-oblivious, and the cost model was hiding how much

**2026-10-11, from the first analysis of the committed E2 grid. Measured, from
`results/e2/sweep_7495112_seed{0,1,2}.jsonl`, via `edgekv.analysis.e2_report`.**

## What we found

1. `LRU-leaf+demote` — spill evicted KV down the hierarchy and across the link rather
   than drop it — moves **6.3–10.4 TB** across the edge/server link per 120-session run
   on an A100-class edge device, and **the byte count is identical across every link
   profile** (10 Mb/s to 100 Mb/s). The policy never consults the link.
2. At the slowest profile it **loses to plain LRU-leaf in mean TTFT in every seed**, on
   every device and tool-call regime at 120 sessions (1.2–4.5×). At the faster profiles
   it wins by 2–2.5× in the lab regimes. So there is a crossover bandwidth, and the
   phase boundary P5 predicted exists.
3. The simulator priced the link 8× too cheap (bytes ÷ bits/s), charged nothing for
   write-back, and let unlimited transfers share the link. **All of that favours
   offload.** Read with the right units, the "slowest profile" above is ≈ the measured
   campus link (74.7 Mb/s), and the profiles where offload wins are 0.6–0.8 Gb/s.
4. Over the ~52 h simulated span a 75 Mb/s link carries ~1.7 TB. The policy wanted
   4–6× that. Under any model that makes the link a finite resource, an
   offload-by-default policy at the measured bandwidth is not "slower"; it is
   backlogged by hours. E2b measures by how much.

## Why it matters

This is assumption **A1** (the offload target is local, fast, free) failing as a
mechanism, not as a slogan: the decomposition shows fetch time overtaking prefill time
(`figures/fig4_cost_decomp_a100_80g_lab_mid_v1.png`). It is also the clearest
*systems* problem the data has produced: the thing that is wrong with existing
offload-first designs at the edge is that **placement decisions do not see the link**
— not its bandwidth, not its queue, not the asymmetry between upload and download.

## What follows from it

Two cheap candidate rules, both implemented as mechanism proxies in
`src/edgekv/sim/policies/edge_aware.py` and swept in E2b:

- **demote-local**: spill within the host (DRAM, NVMe), never across the link.
- **cost-aware**: spill across the link only when the estimated round trip (write-back
  through the current upload backlog, fetch through the current download backlog) is
  cheaper than re-prefilling the prefix this block belongs to.

And one mechanism proxy for the published designs' core idea — offload a session's KV
when it stalls on a long tool call (`stall-offload(T)`) — to see whether A2 (stalls
amortise the round trip) holds at autolab timescales over a real link.
