# EdgeKV — problem statement with evidence (for the TA)

**Written 2026-10-11/12.** Organised around the three things we were asked to show:
**(1) baseline performance, (2) problems/inefficiencies in the system, (3) approaches to
improve.** Every number below is produced by `python -m edgekv.analysis.e2_report` from
rows in `results/e2/` (old cost model, "v1") or `results/e2b/` (corrected cost model,
"v2"); the figure or table it comes from is named in brackets. Measured results,
model-derived results and hypotheses are labelled as such throughout.

Companion documents: `experiments/E2-tier-sweep/result.md` (full write-up, limitations),
`experiments/E2-tier-sweep/finding-01-infeasibility.md`, `finding-02-link-oblivious-offload.md`,
`docs/00-hypothesis.md` (frozen predictions), `docs/13-progress-2026-10-11.md` (how this
was produced, job IDs).

## 0. The system in one paragraph

An LLM agent drives an autonomous laboratory. Each of its requests carries the whole
conversation so far (median 88,768 tokens in the AgentX trace we replay); serving it
needs that context's KV cache (57,344 bytes per token for Qwen2.5-7B, measured) in GPU
memory, and anything not cached is re-prefilled. Between requests the agent waits on an
instrument: seconds in a coding agent, minutes to hours in a lab. The edge deployment
puts a small GPU next to the instruments and a large one across a link we measured at
74.7 Mb/s down / 121 Mb/s up / 14 ms RTT (campus WAN over the GT VPN). The cache
manager decides, per evicted block of KV, whether to **drop it and re-prefill on reuse**
or **spill it down the memory hierarchy — and across that link — and fetch it back**.
Published agent-aware managers (TokenCake, CacheScout, CacheTTL) spill; they were
designed for a datacenter where the spill target is local DRAM at 27 GB/s.

We measure this in a discrete-event simulator calibrated on PACE (prefill curve, KV
geometry, HBM↔DRAM bandwidth, link), validated against vLLM's prefix cache to 0.03
points of hit rate (E1), replaying 4,751–17,622 real agent requests per run with the
tool-call gaps rescaled to lab timescales (F-3). Policies see the same events through
one interface.

## 1. Baseline performance

**Setting.** Plain LRU-leaf (what vLLM / SGLang / LMCache ship: evict the least recently
used leaf block, recompute on reuse), on four real device capacities, five tool-call
regimes, 40 and 120 concurrent sessions, three seeds. `[fig1_baseline_regime_v1.png,
baseline_v1.csv]`

| device (KV budget) | regime | hit rate | mean TTFT | p95 TTFT | requests that cannot fit |
|---|---|---|---|---|---|
| A100 80 GB (64 GB) | coding | 79 % | 4.3 s | 31 s | 0 % |
| | lab_slow (20 min–4 h tools) | 42 % | 12.9 s | 64 s | 0 % |
| Jetson AGX Orin 64 GB (40 GB) | coding | 68 % | 6.7 s | 45 s | 0 % |
| | lab_slow | 35 % | 14.5 s | 67 s | 0 % |
| RTX 3090 24 GB (8 GB) | any | 19–36 % | 14–18 s | 63–72 s | **24 %** (120 sess) / 31 % (40) |
| Jetson Orin 8 GB (4 GB) | any | 13–22 % | 16–19 s | 65–73 s | **57 %** (120 sess) / 69 % (40) |

(120 sessions, 3-seed means; seed range of hit rate: median 0.7 pt, max 3.5 pt.)

Three baseline facts, all **measured in simulation on real traces**:

- **B1. Tool-call duration alone halves the hit rate and triples latency.** Same
  trace, same capacity, same request count; only the idle gaps were rescaled.
  A100: 79 % → 42 %, 4.3 s → 12.9 s mean TTFT, coding → lab_slow.
- **B2. The two small devices are capacity-bound before any policy acts.** A quarter
  (RTX 3090) to more than half (Jetson Orin 8 GB) of requests have a KV footprint
  larger than the device's whole KV budget. They pay full prefill every time. No
  eviction policy can change that. `[fig5_infeasibility_v1.png]`
- **B3. On the datacenter side, offload works as advertised.** `server_only` with
  spill into local DRAM at 27 GB/s beats LRU-leaf by 7–17× in mean TTFT in every
  regime (0.6–0.75 s vs 4.3–12.9 s on the A100). That is the regime the literature
  measured in, and we reproduce it. `[fig4_cost_decomp_*_v1.png, right panel]`

## 2. Problems and inefficiencies — what, when, how much, and why

### 2.1 Recompute waste grows with the lab timescale, and so does the headroom above LRU

`[fig2_gap_to_oracle_v1.png]` A drop-only offline oracle (Belady over the 256
least-recently-used leaves) shows how much a *perfect* eviction policy could save:

| | coding | lab_fast | lab_mid | lab_slow |
|---|---|---|---|---|
| A100: oracle − LRU hit rate | 8.3 pt | 15.2 pt | 17.9 pt | 18.4 pt |
| A100: LRU TTFT ÷ oracle TTFT | 1.83× | 1.54× | 1.54× | 1.53× |
| Jetson AGX: oracle − LRU hit rate | 11.4 pt | 12.5 pt | 15.6 pt | 15.4 pt |
| small devices: oracle − LRU | ≤ 1.5 pt | ≤ 1.1 pt | ≤ 1.0 pt | ≤ 0.9 pt |

**Why:** LRU evicts by recency; in the lab regime a session that is mid-synthesis has
not touched its KV for an hour and is the first thing evicted, yet it is certain to
return. The oracle keeps it. The headroom (8 → 18 pt) is the size of the prize for an
eviction policy that knows about tool calls. **Condition:** only on devices where the
request fits; on the small devices the oracle gains ≤ 1.5 pt — there is nothing to win
by eviction there (falsification criterion F3 met for that device class).

### 2.2 Offload-by-default is link-oblivious and collapses under the write-back queue

The published mechanisms' common move — spill evicted KV towards the big machine
rather than drop it — was run as `LRU-leaf+demote`. Two findings, one from each cost
model.

**v1 (old model; priced the link 8× too cheap and write-back free — i.e. the model most
generous to offload):** the policy ships **6.3–10.4 TB** per 120-session run across the
link and the byte count is **identical for every link speed** — it never looks at the
link. At the slowest profile it loses to plain LRU-leaf in **every seed, every regime,
both feasible devices**, by 1.2–4.5× in mean TTFT; at ~0.6–0.8 Gb/s it wins by 2–2.5×.
`[fig3_phase_LRU-leaf_demote_edge_gpu_120s_v1.png]` Where the time goes flips from
prefill to fetch. `[fig4_cost_decomp_a100_80g_lab_mid_v1.png]`

**v2 (corrected model: bytes vs bits fixed, link a per-direction FIFO, a request waits for
the write-backs its eviction forced):** `[v2 — filled from results/e2b, see §2.2-v2 below]`

**Why:** a 75 Mb/s link carries ~15 MB/s upstream. The trace's eviction churn is
3–10 TB per run. Any policy that ships evicted KV by default asks the link for more
than it has, and every request then queues behind hours of write-back it did not
cause. The datacenter version of the same policy never meets this because 27 GB/s
local DRAM is 1,800× faster than the link. **Condition:** contention — at 40 sessions on
an A100 (hit rate 93 %, little churn) offload is close to free at any link speed; the
inversion appears with the working set / capacity ratio, not with the link alone.

### 2.3 Offloading *during tool-call stalls* makes it worse, not better, at lab timescales

The idea behind TokenCake's temporal scheduler and CacheTTL's TTL is to use the stall:
push a waiting session's KV out, pull it back when the tool returns. We ran that
mechanism as a proxy (`stall-offload(T)`: offload a session's device-resident KV when
its stall will exceed T, with the *true* stall length given to it — the most favourable
case), and its strongest form (`stall-offload(amortised)`: offload only if the stall is
≥ 2× the round-trip time for those bytes, and prefetch back just in time with oracle
return times).

`[v2 — filled from results/e2b]`

**Why:** longer stalls qualify *more* sessions for offload, so the lab regime makes the
mechanism ship more bytes (10 TB in coding → 104 TB in lab_slow per run for T = 60 s),
and per-session amortisation reasoning ignores that the link is shared. Assumption A2
("stalls amortise the round trip") is a per-session statement; the failure is aggregate.

### 2.4 Capacity, not policy, is the problem on small devices

`[fig5_infeasibility_v1.png]` 57 % / 24 % of requests cannot fit a Jetson Orin 8 GB /
RTX 3090 at the measured fp16 KV geometry. `[fig8_sens_kv_scale_v2.png — filled from
results/e2b]` shows what int8 / int4 KV would buy.

## 3. Approaches worth pursuing, with the evidence so far

| approach | mechanism | evidence | status |
|---|---|---|---|
| **A. Never cross the link by default: spill locally (DRAM → NVMe), drop at the host boundary** | removes the write-back queue entirely; local NVMe at 1.35 GB/s read is still 90× faster than the measured link | `[v2: LRU-leaf+demote-local vs LRU-leaf and vs +demote, all cells]` | implemented (`policies/edge_aware.py`), swept |
| **B. Cost-aware placement: spill across the link only when the estimated round trip (through the live queue) beats re-prefilling the prefix** | the rule M1 implies; degenerates to A on slow links and to offload on fast ones | `[v2: LRU-leaf+cost-aware; where it differs from A]` | implemented, swept |
| **C. Stall-aware eviction (keep, don't spill, the KV of sessions that will return)** | the 8–18 pt oracle headroom in §2.1 is exactly the KV LRU throws away mid-stall | `[fig6_idle_kv_*_v2.png — share of device KV held by stalled sessions by stall length]` | characterised, not yet built |
| **D. Footprint reduction for small devices (KV quantisation, chunking, smaller model)** | infeasible requests become feasible | `[fig8_sens_kv_scale_v2.png]` | sensitivity only |

## 4. The research problem, stated

`[finalised after v2]`

## 5. What is and is not established

**Established (simulation on real traces, calibrated constants, 3 seeds):** B1–B3; §2.1
headroom and its device-class split; §2.2's direction (offload loses at the measured
link; link-oblivious byte counts); §2.4.

**Model-derived, magnitude depends on stated modelling choices:** the size of §2.2/2.3
under v2 (write-back blocks eviction; local tier moves assumed asynchronous; no GPU
queueing). The ablations `[v2_unconstrained, legacy]` bound how much is the queue.

**Not established:** anything about TokenCake / CacheScout / CacheTTL *by name* (no
reimplementation has passed the control gate); the effect of tool-call duration
independent of request rate (arrival window fixed; F-3's confound stands); real
hardware confirmation (E4 not run); a lab trace with real context growth (E3 finding-02).

## 6. Next steps for the week (priority order)

1. **Finish and freeze the E2b analysis** — all seeds in, phase diagrams per policy,
   candidates table; append the hypothesis "Result" section.
2. **Rebuild CacheTTL behind the ABC and pass its control gate** (committed for 7 Oct,
   not done). It is the simplest named system and turns §2.3 from "mechanism proxy" to
   "P1 tested".
3. **F-1, the SOTA matrix** (reading) — needed to *attribute* §2.2/2.3 to A1/A2 by paper.
4. **Make request rate an explicit axis** (vary `--arrival-window` at fixed regime) —
   the one confound that could reverse the regime ordering in §2.2-v2.
5. **Calibrate a Jetson prefill curve** (or at least an L40S-relative factor) — the
   edge prefill slowdown sweep `[fig7]` says how much it matters.
6. **Measure the link on campus off-VPN** (10 minutes) — our measured link is a lower
   bound; if the real path is faster, the crossover moves.
7. **E4 spot check**: one point, LRU-leaf vs demote-local vs demote, real vLLM +
   LMCache over `tc netem` at 75 Mb/s. Ordering only.
8. **labgen with context accumulation** (branch `labgen-stateful-context`) so the trace
   shape is a lab agent's, not a coding agent's.
