# E5 — When should KV offload happen when 3–8 sessions share a congestible link?

**Status: results in §5–§9 (2026-10-28).** Config: `config.yaml`. Rows: `results/e5/` (corrected
response convention) and `results/e5_respmax/` (gpu_queue's convention, kept as a sensitivity).
Figures and tables: `figures/` (`E5_tables.md` is generated and is the source of every number
quoted here).

## 1. Why we ran this

**The project.** We are testing whether KV-cache management systems built for datacenters
(TokenCake, CacheScout, CacheWise, Continuum/"CacheTTL") break when an LLM agent runs an
autonomous laboratory: the agent sits on a small GPU next to the instruments, a big GPU is across
a campus network link, and tool calls last minutes to hours. The KV cache is the model's working
memory for a conversation; it is large (3 GB for a 50k-token context on Qwen2.5-7B), and when a
session waits on an instrument the system must decide whether to keep that memory on the device,
push it across the link to the server ("offload") and fetch it back later, or discard it and
re-prefill ("recompute") when the session returns.

**The question.** With 3–8 sessions sharing one edge device and one congestible link, *when*
should each session's KV be offloaded, if at all? Two objectives, evaluated separately: the mean
session completion latency `mean(finish_i − arrival_i)` and the makespan
`max(finish_i) − min(arrival_i)`; and, for each, lower link congestion measured explicitly
(queueing delay, peak queued bytes, demand transfers held behind background transfers), with bytes
reported beside them rather than folded into a score. The decision it informs: whether Phase II's
link scheduler should coordinate offload *timing* (stagger, wait for idle windows, prefetch
just-in-time, prioritise demand fetches) or whether the right rule is simpler (retain, drop,
offload only under pressure).

**Where it sits.** Phase II design input. E2 (§5b.5, §5b.9, §5b.10) and T2a established, in an
*open-loop* replay, that offloading during tool stalls loses to plain LRU on the measured campus
link because a 5 GB context takes minutes to ship and seconds to re-prefill, and that from five
sessions up most of the waiting is behind other sessions' transfers. Those numbers could not
answer the timing question: in the open loop a request's delay never moves the session's later
requests, so sessions did not interact through time. E5 builds the closed loop and asks the timing
question in it.

## 2. Inputs

**Data**

| Source | What it is | Size | Licence | Integrity |
|---|---|---|---|---|
| `third_party/agentic-kv-cache/data/agentx.pkl` | SemiAnalysis AgentX: 393 real Claude Code sessions, 64-token block hashes, per-request timestamps and LLM-call durations | 393 sessions | Apache-2.0 | `data/manifest.yaml` (fetched by the submodule's `fetch_data.sh`) |
| `results/raw/pace/runner/bat8_k48_14035925/requests.jsonl.gz` | Our battery fast-charging campaign recording (E4, job 14035925): 8 channels, 100 cycles each, real Qwen2.5-7B prompts on an L40S, instrument timing replayed from recorded cycler data | 802 requests | ours | in repo |
| `calibration/pace_gpu.yaml`, `thinkpad_cpu_edge.yaml`, `link_profiles.yaml`, `literature_defaults.yaml` | prefill fit (L40S, quadratic), TTFT context term, tier rates, measured campus link, KV geometry | — | ours | SHAs recorded per row |

AgentX has no short sessions (10th percentile 27 requests and 95k-token peak context), so a
"session" here is a **session prefix**: its first 10 requests (pool `similar`, 81 members with a
20–60k-token peak, 2.1–3.4 GB of KV each), or its first 6 / 16 requests (pool `hetero`, alternating
bottom-quartile 6-request prefixes of 30–55k tokens with top-quartile 16-request prefixes of
90–130k tokens). The first eight `similar` members are AgentX sessions 4, 7, 10, 17, 27, 28, 32, 39.
Tool gaps are retimed onto the lab regimes by `edgekv.traces.retime` (`lab_mid`: 120–1,200 s
log-normal, the main regime; `lab_slow`: 1,200–14,400 s; `coding` = as collected). Gaps above the
188.4 s human-pause threshold are kept as recorded; members were filtered to a largest
as-collected gap ≤ 1 h so a person's pause cannot dominate a 40-minute case. The battery recording
is used on its **last 12 cycles** per channel (prompts grow ~233 tokens per cycle; the last cycles
hold 1.2–1.35 GB of KV per channel, the first ones 0.1 GB) with the recorded physical tool times
(p50 ≈ 2,700 s) and recorded LLM latencies.

**Code**

| Path | Role | Version |
|---|---|---|
| `src/edgekv/sim/closed_loop.py` | the closed-loop engine, `LinkServer`, records | this commit |
| `src/edgekv/sim/policies/timing.py` | timing rules and the explicit-schedule policy | this commit |
| `src/edgekv/sim/radix.py` | `TieredCache` (unchanged except `insert` now unions pins) | this commit |
| `src/edgekv/analysis/offload_timing.py` | workloads, grids, runner, offline search | this commit |
| `src/edgekv/analysis/offload_timing_figs.py`, `offload_timing_report.py` | figures and tables | this commit |
| `tests/test_closed_loop.py` | 15 tests (causality, link disciplines, parity with `Engine`, definitions) | this commit |
| `scripts/remote/pace/e5_offload_timing.sbatch` | the Slurm wrapper | this commit |

**Configuration.** Qwen2.5-7B KV geometry (57,344 B/token; a 64-token block is 3.67 MB).
Topology `edge_gpu` with **no local spill** (edge DRAM and NVMe set to zero: a unified-memory edge
box, so the first demotion crosses the link; E2 §5b.9 showed that with a 1 TB local NVMe nothing
crosses the link below ten sessions and the question is moot). Device KV budgets 8 GB (RTX 3090
class, main), 4 GB (Jetson Orin), 40 GB (Jetson AGX, the no-pressure control). Link
`campus_wan_phoenix` (measured: 74.7 Mb/s down, 121 Mb/s up, 14 ms RTT; main) and `campus_x8`
(8× faster, synthetic). Server tiers 64 GB HBM + 512 GB DRAM, storage only. Prefill = the L40S
quadratic fit × `edge_prefill_slowdown` ∈ {1, 4, 10}; the edge tiers' rates come from
`literature_defaults.yaml`, so **every E5 row is UNCALIBRATED for the edge device**, as E2's edge
rows are. One GPU, FIFO, non-preemptive (`gpu=none` as a sensitivity). Seeds 0, 1, 2 for the retimed
gaps.

## 3. What we did

**A closed-loop engine.** `Engine` (E2/T4) replays every request at its trace timestamp: it records
TTFT but never delays the session's next request, and the stall opens at the trace's `t + api`.
`ClosedLoopEngine` is a discrete-event loop in which request k+1 of a session arrives at
`response_end_k + gap_k` (the trace's tool gap, retimed per regime), so a transfer or GPU delay on
one request moves everything that session does afterwards, and sessions interact through three
shared resources: the device memory (`TieredCache`, unchanged radix cache and eviction policies),
the link (`LinkServer`, below) and one GPU (prefill service `recompute + ctx_floor + b × cached
tokens`, the calibrated TTFT context term, served FIFO). Session completion = last response end −
first arrival. It includes fetch wait, write-back wait, GPU queueing, prefill, the recorded LLM
latency and the tool gaps. **Response end** = `prefill_start + service + api` (fetch and prefill
precede the first token; the recorded call duration `api` is taken as the decode that follows —
AgentX calls mostly hit the upstream prompt cache, so `api` holds little prefill, and whatever it
holds is the same constant for every arm). gpu_queue's convention `prefill_start + max(service,
api)` is run as a sensitivity (`results/e5_respmax/`); it hides a 15 s recompute behind a 20 s
recorded call while a 15 s fetch wait stays visible, which decides retain-vs-offload by
construction, so it is not the default here. **Added delay** = completion − Σ(api + gap) is the part
of completion a policy can change; absolute completion is dominated by the hour-scale gaps and is
reported beside it. Omitted costs: decode as GPU work, batching and chunked prefill, the server's
own compute, link loss, agent overhead.

**The link.** One queue per direction (full duplex, the measured asymmetric rates, one RTT per
transfer), two classes: *demand* = fetches a request is waiting on and write-backs forced by
eviction (the request waits for its freed space to leave, as E2's cost model v2 charges it);
*background* = offloads during stalls and prefetches issued by a timing rule. Discipline `fifo`
(issue order; byte-for-byte `LinkQueue` for demand traffic, tested) or `priority` (a demand
transfer goes ahead of background transfers that have not started; non-preemptive; a background
upload that a request comes to wait on is promoted to demand). Congestion is measured per direction
as queueing delay by class, peak queued bytes, the number and seconds of demand transfers that
waited behind a background transfer, and bytes and busy time separately.

**Timing rules** (over the eviction policy, so the same baselines run under every rule):

| arm | what it does |
|---|---|
| retain / LRU-leaf | nothing proactive; LRU drops under pressure |
| retain / known return | nothing proactive; evicts the session that returns latest (the closed loop hands it the exact return) |
| retain / pin-TTL learned | Continuum proxy: pin for the learned p90 gap, then drop |
| retain / Belady (trace order, approx.) | furthest next use in the nominal order; a check that it is not an oracle here |
| retain / LRU+demote | pressure-triggered write-back across the link (E2's offload baseline) |
| retain / cost-aware | write back only if the loaded reload is cheaper than recompute |
| offload-now(T) | at a stall ≥ T (60 or 300 s), push the session's KV; fetch on demand (`StallOffload`); `+jit` prefetches at return − fetch time |
| offload-amortised | push only if the stall ≥ 2× the unloaded round trip; JIT prefetch (`StallOffloadAmortized`); `nopf` fetches on demand |
| offload-when-idle | as amortised but waits for the up-link to be idle, giving up when the remaining stall no longer covers the round trip |
| pressure-aware (offload) | push only when the KV other sessions will need before this one returns does not fit in free memory; JIT |
| pressure-aware (cheapest) | under that pressure, drop or offload, whichever is cheaper (recompute vs loaded reload) |
| drop-or-offload | every stall ≥ 60 s: drop or offload, whichever is cheaper; JIT |
| schedule | an explicit per-(session, stall) table — the offline search's vehicle |

All stall-aware rules use the true stall length (the declared step duration in its error-free form;
`oracle_stalls=True` in every row). Background-transfer arms run under both link disciplines.

**Scenarios.** Sessions 3–8; launches `sim` (all at t = 0), `stagger600` (one every 600 s),
`groups2x300` (pairs every 300 s), plus `stagger60` and `groups4x1800` in the expansion; the same
workload and schedule under every arm. Core set: 2,016 cells; expansion: 3,768 cells (regimes,
devices, the faster link, local DRAM spill, GPU never busy, edge prefill 4× and 10× slower).

**Offline search.** For small cases, every decision table over the stalls longer than 60 s with
menu {retain, drop, offload+JIT, offload at +50 % of the stall + JIT} is evaluated exhaustively when
≤ 20,000 tables exist (4-request prefixes: 6–8 decided stalls), otherwise coordinate descent with 20
restarts over {retain, drop, offload+JIT} ("best found", scope stated). The search reads the true
future; it is an offline oracle, not a policy. Belady is checked, not assumed.

This is policy evaluation in the edge regime; the hypothesis was frozen on 2026-09-29.

## 4. Metrics

- **Mean session completion (s)** — `mean(finish_i − arrival_i)`; and **added delay (s)** —
  completion minus Σ(api + gap), the part a policy controls. Lower is better; a difference of a few
  seconds against a 40-minute session is real in the model but invisible to a user.
- **Makespan (s)** — `max(finish) − min(arrival)`; the last session's finish, which the average
  can hide.
- **Demand queueing (s, summed over transfers)** — time demand transfers (fetches, forced
  write-backs) spent waiting for the link, per direction; split into waiting behind the same
  session, behind others, and for data to land. Zero means no transfer ever waited.
- **Peak queued bytes (GB)** — the largest backlog of submitted-but-not-started bytes per direction.
- **Demand behind background (n, s)** — demand transfers that waited behind a background offload or
  prefetch: the cost of background traffic to the critical path.
- **Bytes over the link (GB)**, **busy time / utilisation** — reported separately; utilisation alone
  is not congestion.
- **Prefix hit rate**, **recomputed tokens**, **evictions**, **offloaded / prefetched / dropped
  blocks**, **late prefetches** (a prefetch that landed after the session returned).

## 5. Results

Every number below is in `figures/E5_tables.md` (generated) and `figures/E5_all_rows.csv`.
"Added delay" is per session, mean over sessions, in seconds; seed 0 and link `fifo` unless
stated. Rows: 5,784 (core 2,016 + expansion 3,768) plus 14 offline searches.

### 5.1 Headline: on the measured link with a 3090-class GPU, the best time to offload is never

AgentX `similar` pool, simultaneous launch, `lab_mid`, 8 GB device, campus link
(`E5a_arms_vs_sessions_agentx_similar_sim_lab_mid_rtx3090_24g_fifo.png`, `E5b_frontier_s8_…png`):

| arm | added delay, s (3 → 8 sessions) | makespan, s (3 → 8) | bytes over link, GB (8) | demand-fetch queueing, s summed (8) | peak queued down, GB (8) |
|---|---|---|---|---|---|
| retain (LRU-leaf) | 14 → 31 | 3,083 → 3,473 | 0 | 0 | 0 |
| retain by known return | 15 → 28 | 3,083 → 3,470 | 0 | 0 | 0 |
| Belady, trace order (approx.) | 13 → 26 | 3,082 → 3,469 | 0 | 0 | 0 |
| pin-TTL learned (Continuum proxy) | 14 → 32 | 3,083 → 3,473 | 0 | 0 | 0 |
| write back on eviction (LRU+demote) | 245 → 2,753 | 3,392 → 6,389 | 119 | 13,000 | 9.3 |
| offload at stall ≥ 60 s, demand fetch | 1,398 → 3,966 | 4,641 → 8,316 | 149 | 23,850 | 13.1 |
| offload at stall ≥ 300 s, demand fetch | 403 → 861 | 4,047 → 4,548 | 64 | 3,328 | 5.6 |
| offload at stall ≥ 300 s, JIT prefetch | 67 → 490 | 3,194 → 4,267 | 65 | 0 | 7.8 |
| offload if stall ≥ 2× round trip, JIT | 14 → 61 | 3,082 → 3,522 | 26 | 0 | 1.2 |
| offload when up-link idle, JIT | 14 → 61 | 3,082 → 3,522 | 26 | 0 | 1.2 |
| offload only under memory pressure, JIT | 14 → 61 | 3,082 → 3,522 | 26 | 0 | 1.2 |
| under pressure: drop or offload, cheaper | 24 → 41 | 3,091 → 3,473 | 0 | 0 | 0 |
| every stall: drop or offload, cheaper | 34 → 43 | 3,102 → 3,473 | 0 | 0 | 0 |

- **The retain class wins both objectives at every session count, and the differences inside it
  are seconds.** Best arm by mean added delay: the approximate Belady, 1–5 s under LRU-leaf; by
  makespan: Belady, offload-when-idle or known-return, 1–4 s under LRU-leaf. A 3 GB context
  re-prefills in ≈ 15 s on the L40S fit and ships in ≈ 200 s up and ≈ 320 s down; no stall
  schedule beats that ratio, and the rules that choose drop-vs-offload by cost
  (`pressure-cheapest`, `drop-or-offload`) always choose drop and never cross the link.
- **Offloading immediately during every tool wait is the worst rule in the study.** At 8 sessions
  it adds 1.1 h per session and 1.3 h to the makespan, ships 149 GB, and demand fetches spend
  6.6 h (summed) queued behind each other with a 13 GB peak backlog. JIT prefetch removes the
  demand queueing (0 s) but not the delay (490 s): the prefetches collide on the 75 Mb/s down link
  and land late (7 of 28 at 8 sessions).
- **The amortisation rule (stall ≥ 2× round trip) and its two coordinated variants
  (wait-for-idle-link, offload-only-under-pressure) make identical decisions** at every count —
  when the rule fires the up-link is idle and memory is under pressure anyway — tie retain at
  3–4 sessions, and lose by 14–33 s at 5–8 sessions while shipping 26 GB for nothing. The timing
  refinements buy nothing because the base decision is already wrong on this link.
- **Pressure-triggered write-back (LRU+demote, E2's offload baseline) is the second-worst arm:**
  forced write-backs queue on the up link (10⁵ s summed) and every evicting request waits for its
  freed space to leave.
- **Seeds 1 and 2 agree** (`### Seeds`): retain 13–33 s, amortised+JIT 15–91 s, offload-now
  (300 s) 625–1,375 s; the ordering never changes.

### 5.2 Launch schedule

Staggering the launch (one session every 600 s) lowers every arm's added delay — retain 10–12 s,
amortised+JIT 10–28 s, offload-now(300 s)+JIT 49–498 s — and raises the makespan by the offsets
(retain 3,675 → 6,998 s at 3 → 8 sessions). Pairs every 300 s sit in between (retain 12–19 s,
amortised+JIT 11–83 s). The ordering of arms is the same under every schedule, including
`stagger60` and `groups4x1800` (expansion). Staggering lowers the offloading arms' peak queued
bytes at equal bytes (offload-now(60 s): 13.1 GB simultaneous → 9.1 GB staggered at 8 sessions),
but no launch schedule makes an offloading arm beat retention on this link at this GPU speed.
(`E5e_schedules_agentx_similar_lab_mid_rtx3090_24g.png`.)

### 5.3 Heterogeneous sessions

Alternating 6-request/2.5 GB and 16-request/6.5 GB sessions: retain adds 19–82 s at 3–8 sessions
(a 6.5 GB context re-prefills in ≈ 25 s and is evicted every time the device fills);
amortised+JIT ties retain up to 7 sessions and loses by 19 s at 8; offload-now(300 s)+JIT
366–1,445 s; immediate offload 3,795–5,214 s. The makespan is set by the long sessions
(8,533–8,627 s for the retain class). The best makespan arm at 3–5 sessions is
offload-when-idle+JIT, 1–15 s under LRU-leaf — the only place a coordinated-timing arm leads, by
less than one prefill. Staggered: same ordering (retain 15–64 s, amortised+JIT 11–63 s).

### 5.4 The real lab recording (battery campaign: recorded instrument and LLM timing)

Last 12 cycles of the 8-channel battery run, 1.2–1.35 GB of KV per channel, recorded tool times
(p50 ≈ 2,700 s), 8 GB device: up to 6 channels nothing is under pressure and every retain-class
arm adds 5–8 s; at 7–8 channels (9–11 GB of working set) LRU-leaf adds 22–31 s and **retention by
known return 11–15 s** — the 2026-10-16 retention result reproduced in the closed loop on a real
lab trace. Offloading at every stall adds 1,500–2,030 s per channel; amortised+JIT 52–277 s up to
7 channels and 566 s at 8, because the recorded channels return almost together and their
1.3 GB prefetches queue on the down link; pressure-aware offload is harmless until pressure
appears (5–7 s to 5 channels) and then costs 236–466 s; `pressure-cheapest` stays at 31–33 s. On
the 4 GB device the same picture starts at 4 channels (known return 11–25 s vs LRU 22–33 s;
immediate offload 1,490–1,787 s; JIT arms 70–296 s). Staggered launch: identical ordering
(retain 3–22 s, known return 3–7 s, JIT arms 12–226 s). The full 100-cycle run at 8 channels (3.4-day makespan,
`### Battery recording, all 100 cycles`) has the same ordering with the offload arms' cost
compounded over 100 returns: retain 30 s, known return 11 s, `pressure-cheapest` 50 s,
pressure-aware offload+JIT 937 s, amortised+JIT 4,060 s, offload every stall 9,553 s per channel.

### 5.5 Where offloading does win: a slow edge GPU, a fast link, or a staggered launch

Scaling the prefill fit by 10 (a Jetson-class GPU; `edge_prefill_slowdown`, UNCALIBRATED) makes
recompute of a 3 GB context ≈ 150 s, and then the answer depends on the link and the launch:

| case (similar pool, 8 GB, lab_mid); added delay s at 4 / 8 sessions | retain | Belady approx. | amortised+JIT | pressure-aware offload+JIT | offload-now(300 s)+JIT | LRU+demote |
|---|---|---|---|---|---|---|
| ×10 prefill, measured link, simultaneous | 172 / 388 | 155 / 373 | 157 / 430 | 157 / 430 | 351 / 1,036 | 468 / 3,155 |
| ×10 prefill, measured link, stagger 600 s | 93 / 118 | 79 / 82 | 79 / 81 | **79 / 81** | 216 / 412 | 366 / 735 |
| ×10 prefill, link ×8, simultaneous | 172 / 388 | 155 / 373 | 168 / 324 | **159 / 312** | 163 / 321 | 184 / 368 |
| ×10 prefill, link ×8, stagger 600 s | 93 / 118 | 79 / 82 | 88 / 81 | **77 / 75** | 77 / 77 | 111 / 132 |
| ×4 prefill, link ×8, simultaneous | 69 / 139 | 62 / 116 | 70 / 116 | 66 / 112 | **65 / 109** | 94 / 194 |
| ×4 prefill, measured link, simultaneous | 69 / 139 | 62 / 116 | 63 / 180 | 63 / 180 | 212 / 648 | 428 / 2,318 |

- **On the measured link, simultaneous launch:** offloading still loses even at ×10
  (amortised+JIT +42 s at 8 sessions). **Staggered launch:** the same rule wins by 14–37 s
  (12–31 %), and the makespan by 25–54 s: the offloads no longer coincide, each upload has the
  link to itself, and the JIT fetch lands before the return. This is the one case in the study
  where *when the sessions arrive* decides whether offloading pays at all.
- **On the ×8 link** (597/970 Mb/s; a 3 GB context in ≈ 25 s up, ≈ 40 s down) pressure-aware
  offload+JIT beats retain by 39–102 s (16–29 %) at 5–8 sessions simultaneous and by 15–43 s
  (16–36 %) staggered; makespan improves by 39–54 s. The naive `offload-now(300 s)+JIT` is within
  ≤ 12 s of it: with a fast link the *when* refinements (idle window, pressure gate, amortisation)
  barely separate. Even here the approximate Belady — a better eviction order, no transfers —
  gets more than half of the gain (388 → 373 vs 312 at 8 sessions).
- The offline search confirms it (4 sessions, 4 requests each, 3-choice menu, exhaustive over
  6,561 tables): ×10 + measured link, best found 134 s vs all-retain 146 s vs all-offload+JIT
  557 s, achieved by **one drop and one offload** (session 1's second stall dropped, session 3's
  first stall offloaded with JIT), with 24 of 6,561 tables within 1 % of the best; ×10 + ×8 link,
  best found 134 s = all-offload+JIT 134 s, with 158 tables within 1 %. At 6 sessions (9 decided
  stalls, exhaustive over 19,683 tables): measured link, best found 247 s (two offloads + two
  drops) vs all-retain 264 s vs all-offload+JIT 588 s, and the approximate Belady arm reaches
  246 s with no transfers at all; ×8 link, best found 236 s = all-offload+JIT = the pressure-aware
  arm, 408 tables within 1 %. At 8 sessions on the ×8 link (coordinate descent, 2,853
  evaluations): best found 268 s = all-offload+JIT = pressure-aware, vs retain 282 s. On a fast
  link almost any offload schedule is near-optimal; on the slow one almost none is, and a better
  eviction order matches the best schedule found.

### 5.6 The offline oracle on the main cases, and the Belady check

| case (similar, 8 GB, lab_mid, measured link, ×1 prefill) | decided stalls | mode / evaluations | best found (mean added delay; makespan) | all retain | all offload+JIT | all drop |
|---|---|---|---|---|---|---|
| 3 sessions, 4 requests, simultaneous | 6 | exhaustive, 15,625 | **all retain**, 12 s; 1,421 s (both objectives) | 12 s; 1,421 s | 380 s; 2,077 s | 18 s |
| … same, priority link | 6 | exhaustive, 15,625 | all retain, 12 s | 12 s | 242 s; 1,664 s | 18 s |
| 3 sessions, 4 requests, stagger 600 s | 6 | exhaustive, 15,625 | one drop (s1 stall 2), 7 s | 8 s | 282 s | 13 s |
| 4 sessions, 4 requests, simultaneous | 8 | exhaustive, 6,561 | one offload+JIT (s3 stall 1), 13 s; makespan: all retain, 1,421 s | 14 s; 1,421 s | 472 s; 2,193 s | 19 s |
| 4 sessions, 4 requests, stagger 600 s | 8 | exhaustive, 6,561 | one drop, 6 s; makespan: all retain | 7 s | 232 s | 12 s |
| 3 sessions, 10 requests, simultaneous | 16 | coordinate descent, 4,855 | one drop + two offload+JIT, 13 s; 3,082 s | 14 s; 3,083 s | 1,496 s; 4,555 s | 34 s |
| 3 sessions, 10 requests, stagger 600 s | 16 | coordinate descent, 5,465 | two offload+JIT, 10 s; 3,674 s | 10 s; 3,675 s | 1,224 s; 4,588 s | 30 s |
| 4 sessions, 10 requests, simultaneous | 24 | coordinate descent, 11,144 | two drops + three offload+JIT, 14.9 s; makespan: two drops + two offload+JIT + one drop, 3,082 s | 17.1 s; 3,086 s | 2,527 s; 5,957 s | 40 s |

The best schedule found is never more than 1–2 s (≤ 13 %) better than retaining everything, and
it is always "retain almost everything, plus one or two moves". The two objectives disagree only
at the margin: where a single offload shaves 1 s off the mean (4 sessions, 4 requests,
simultaneous) it leaves the makespan unchanged, and the makespan-optimal table is the one with
fewer transfers; in the 24-stall case the mean-optimal table offloads session 3's first stall and
the makespan-optimal one drops it instead (same makespan, 0.5 s worse mean) — the offload helps
the other sessions' hits, the drop keeps the last session off the link. The ×10 searches at 6 and
8 sessions show the same shape more clearly: the mean-optimal tables make four moves (7–13 GB),
the makespan-optimal ones make one (4.8 GB) at the same makespan, 5–16 s worse on the mean. The distribution over all
15,625 tables of the 3-session case — min 12 s, median 176 s, max 613 s — says how asymmetric the
decision is: a wrong offload costs minutes, a right one saves seconds. The marginal tables in
`E5_tables.md` show which single decisions ever help: dropping or offloading a stall whose memory
another session needs before the owner returns (mean effect −5 s, best −68 s), and never the
first stall of a simultaneous launch (+100 to +165 s on average: every session offloads at once).

**Belady.** The trace-order furthest-next-use rule is the best *arm* by mean added delay in most
cells (1–49 s under LRU-leaf), but it is not the bound: the search finds schedules below it
wherever offloading pays (×10 + ×8 link: 155 s vs best found 134 s at 4 sessions), it never
transfers, and its "future" is the nominal order, which the closed loop reorders. Read it as "a
better eviction order is worth more than any offload timing on the measured link", not as an
optimum for either objective.

### 5.7 Link discipline

Giving demand transfers priority over queued background transfers changes nothing for the
amortised, idle-window, pressure-aware and drop-based arms (Δ = 0 in almost every cell: they
rarely have a demand transfer queued behind a background one). It helps the naive
`offload-now(300 s)+JIT` arm by 6–375 s on AgentX (demand fetches jump the queued prefetches) at
the price of more late prefetches, and hurts `offload-now(60 s)` by up to 181 s. Priority is not a
lever for the rules worth running.

### 5.8 Controls and sensitivities

- **No pressure (40 GB device):** every retain-class arm and both pressure-aware arms are
  identical (13–21 s); only the unconditional offload arms differ, and they are worse. The
  pressure gate works, and the mechanism needs pressure to have any effect.
- **4 GB device:** retain 21–41 s, JIT offload arms 20–98 s, offload-now(300 s)+JIT 70–269 s;
  same ordering.
- **Regimes:** `lab_slow` (stalls 20 min–4 h) amortises every round trip and still loses
  (amortised+JIT 36–89 s vs retain 15–31 s): the stall is long enough, the shared link is not;
  `coding` (as-collected gaps) makes the amortised and pressure arms never fire (= retain,
  16–40 s) and offload-now(300 s) fire rarely (72–87 s).
- **Local DRAM spill (desktop 3090):** LRU+demote becomes local spill and matches retain to 6
  sessions (13–20 s), then 58–83 s at 7–8; every link arm unchanged.
- **GPU never busy:** retain 10–18 s instead of 14–31 s (the GPU FIFO costs 4–13 s at these
  counts); ordering unchanged.
- **Response convention** (`results/e5_respmax/`, gpu_queue's `max(service, api)`): retain's
  added delay collapses to 1–3 s because the recompute hides behind the recorded call while the
  offload arms keep their fetch waits; the ordering is unchanged and the retain-vs-offload gap
  larger. The convention decides the *size* of the gap, not its sign.

### 5.9 Timelines

`E5c_timeline_*.png` (24 panels: 4 and 8 sessions, simultaneous and staggered, six arms, both
disciplines) show the mechanism directly. In
`E5c_timeline_agentx_similar_8_sim_…_fifo_offload_amort_lru_drop.png` every session's first
stall triggers an upload at t ≈ 0; the uploads serialise on the up link in 2–3 min blocks, the
JIT prefetches then serialise on the down link in the last third of the run with up to 1.2 GB
queued, and sessions 1, 4 and 6 finish after a fetch wait. In the `offload_now_300` panel the
down link is busy end to end and most returns wait. In the `retain` panel both link lanes are
empty and the only added time is the prefill bars.

### 5.10 Pushing into the interesting regime: more sessions, slower GPU, faster link, smaller KV (added 2026-10-28, evening)

Dax asked whether more sessions or other conditions expose a regime where timing matters. Two
more grids (`grid --set crossover`, 1,792 cells; `grid --set many`, 450 cells; figures
`E5f_crossover_*.png`, `E5f_best_arm_*.txt`, `E5a_*_ladder*.png`):

**Session ladder to 32 on the main setting** (measured link, ×1 prefill, 8 GB, simultaneous):
retain adds 31 → 119 s per session from 8 → 32 sessions (hit rate falls, recompute grows); every
offloading arm gets worse faster (amortised+JIT 61 → 754 s, offload-now(300 s)+JIT 490 → 1,866 s,
LRU+demote 2,753 → 4,068 s); `pressure-cheapest` tracks retain (41 → 122 s). More sessions on the
measured link only strengthen the null result: the link, not the device, is what saturates.

**Session ladder with ×10 prefill on the ×8 link** — the regime where offloading pays, and it
changes shape with the count:

| sessions | retain (LRU-leaf) | known return | Belady approx. | pressure-aware offload+JIT | amortised+JIT | offload-now(300 s)+JIT | **LRU+demote (write back on eviction)** |
|---|---|---|---|---|---|---|---|
| 8 | 388 | 407 | 373 | **312** | 324 | 321 | 368 |
| 12 | 831 | 780 | 853 | **538** | 538 | 625 | 627 |
| 16 | 2,044 | 1,994 | 2,090 | 1,127 | 1,129 | 1,385 | **914** |
| 24 | 4,264 | 4,204 | 4,197 | 3,273 | 3,273 | 3,956 | **1,943** |
| 32 | 6,868 | 6,859 | 6,738 | 5,918 | 5,918 | 6,277 | **4,995** |

(mean added delay, s.) Up to 12 sessions the proactive, pressure-gated, JIT-prefetched offload is
best (−20 % and −35 % vs retain). From 16 sessions the best arm is the *lazy* one: write back
only what eviction forces, fetch on demand (−55 % at 16, −54 % at 24, −27 % at 32). The
proactive arms lose there because every session's JIT prefetch is issued for its whole context
and they collide on the down link (peak queued 2–5 GB; 281 GB shipped at 16 sessions vs 374 GB
for LRU+demote, but the lazy arm's bytes are spread over the run and are mostly on the up
link). With a fast link and a slow GPU the question "when" has a second answer: *as late as
possible* — at eviction — once the session count is high enough that the device turns over
faster than any prefetch schedule can anticipate.

**Crossover map** (`E5f_crossover_pressure_offload_sim_kv1_mean_added_delay_s.png` and the
best-arm maps, `E5f_best_arm_*.txt`): edge prefill ×1/×4/×10/×30 against link ×1 (measured) …
×32, at 4/8/12/16 sessions, simultaneous launch.

- At ×1 and ×4 prefill no offloading arm beats retention on any link up to ×8 for 4–16 sessions;
  at ×32 (2.4 Gb/s) the pressure-aware arm wins from 8 sessions by 20–36 %.
- At ×10 prefill the boundary is at ×2 (8 sessions: amortised+JIT +8 %), ×4 (12 sessions:
  offload-now+JIT +18 %), and the measured link itself at 16 sessions (amortised+JIT +7 %);
  beyond the boundary the gains are 15–56 %.
- At ×30 prefill (recompute of a 3 GB context ≈ 7.5 min) offloading pays on every link from 8
  sessions, and the best arm is almost always LRU+demote (27–65 %): when recompute is that
  expensive, every reload is worth it and the lazy rule ships the fewest bytes.
- Roughly: offloading starts to pay when `prefill_slowdown × link_speedup ≳ 10–20` at 8 sessions
  and `≳ 5–10` at 16, i.e. when the loaded reload falls below about one recompute; the session
  count moves the boundary because it sets how much recompute retention has to pay.
- **Staggered launch** moves every boundary one step towards offloading (8 sessions at ×10
  prefill: the pressure-aware arm wins on the measured link by 31 %; at ×4 prefill it wins from
  the ×8 link): spreading the first stalls removes the upload collision that the simultaneous
  launch forces.
- **Quantised KV** (`kv_scale` 0.5 and 0.25, i.e. int8/int4 against the fp16 geometry): the
  device holds 2–4× more, so with ≤ 16 ten-request sessions there is no pressure at all at
  ×0.25 (every arm identical, 0 % gain) and little at ×0.5 (pressure from 12–16 sessions, where
  the ×10 + ×8 cell again favours offloading by 28–56 %). Cheaper transfers matter less than the
  pressure they remove.

**What makes the regime interesting, then:** memory pressure (working set ≥ 1.5× the device),
reload no slower than about one recompute (a fast link or a slow edge GPU), and arrivals that do
not coincide. On the measured campus link with a 3090-class GPU none of the three can be bought
with session count alone; a Jetson-class prefill (×10–30) with the campus ×8–×32 uplink, or a
staggered lab schedule, puts the system inside it, and there the rule changes with load: proactive
pressure-gated JIT offload below ~12 sessions, lazy write-back-on-eviction above.

### 5.11 The link classes of the survey (added 2026-10-28, night)

Dax asked for the link speeds the literature reports rather than multiples of our VPN
measurement. `grid --set literature` (1,728 cells) runs the crossover on the nine profiles of
`docs/14-autolab-link-survey.md`, ordered by upload speed (the offload direction); figures
`E5f_crossover_*_literature.png`, best-arm maps `E5f_best_arm_literature_*.txt`.

| profile | down / up | RTT | class, source |
|---|---|---|---|
| `cellular_field` | 30 / 5 Mb/s | 60 ms | D, field cellular (UAV connectivity study, Ookla mobile upload median 13 Mb/s) |
| `vessel_vsat` | 20 / 20 Mb/s | 600 ms | E, research vessel on GEO VSAT (2023 UNOLS/ONR trial) |
| `starlink` | 100 / 15 Mb/s | 40 ms | E, LEO (RIPE/arXiv Starlink measurements) |
| `broadband_business` | 300 / 30 Mb/s | 20 ms | D, business fibre/cable |
| `umass_campus` | 96 / 96 Mb/s | 5.4 ms | B, UMass host → MGHPCC over the commodity path (Xu et al., SC17) |
| `campus_wan_phoenix` | 75 / 121 Mb/s | 14 ms | B, **our measurement** over the GT VPN |
| `lan_1g` | 1 / 1 Gb/s | 1 ms | A, lab LAN, the campus desk-port norm |
| `umass_dmz` | 9.4 / 9.4 Gb/s | 3.5 ms | B, UMass Science-DMZ DTN → MGHPCC (Xu et al., SC17) |
| `lan_10g` | 10 / 10 Gb/s | 0.5 ms | A, 10 GbE research-building port |

Gain of pressure-aware offload+JIT over retain (LRU-leaf), mean added delay, simultaneous launch:

| prefill | cellular | VSAT | Starlink | business | UMass campus | GT VPN | lab LAN 1G | UMass DMZ | lab LAN 10G |
|---|---|---|---|---|---|---|---|---|---|
| ×1, 8 sessions | 0 % | 0 % | +2 % | 0 % | **−67 %** | **−96 %** | +2 % | +28 % | +28 % |
| ×1, 16 sessions | −43 % | 0 % | 0 % | −14 % | **−70 %** | **−244 %** | 0 % | +27 % | +27 % |
| ×4, 8 sessions | −2 % | −2 % | 0 % | +4 % | −9 % | −30 % | +23 % | +28 % | +28 % |
| ×10, 8 sessions | +1 % | +1 % | +1 % | +7 % | −2 % | −11 % | +24 % | +23 % | +23 % |
| ×10, 16 sessions | +2 % | 0 % | +2 % | +7 % | +2 % | +7 % | +58 % | +66 % | +66 % |
| ×30, 8 sessions | 0 % | 0 % | +5 % | +14 % | +6 % | +4 % | +53 % | +54 % | +54 % |

- **The slowest links are harmless, not harmful.** On cellular, VSAT and Starlink a 3 GB round
  trip takes 30–90 minutes, so the amortisation test never passes for a `lab_mid` stall, the
  rule degrades to retention, and the gain is 0 ± 2 %. The naive rules do fire there and lose
  as badly as ever (offload-now(300 s)+JIT on the measured link is −1,600 % at 8 sessions).
- **The two commodity campus paths are the worst place in the survey to offload** — the GT VPN
  we measured and the UMass commodity path Xu et al. measured (−67 to −244 % at ×1 prefill,
  still −9 to −30 % at ×4). They are fast enough for a 3 GB reload to look amortised against a
  10-minute stall and too slow for eight of them not to collide. This is exactly where E2's
  open-loop sweep sat, and the closed loop confirms its sign.
- **The lab LAN (1 Gb/s) is the boundary.** At ×1 prefill offloading breaks even there (+2 %,
  0 %, −0 %); at ×4 it gains 23–28 %; at ×10 it gains 24 % (8 sessions) to 58 % (16 sessions).
- **Science-DMZ / 10 GbE paths pay at every prefill speed**: +27–29 % at ×1 (the drop-or-offload
  rule), +39 % at ×4, and at ×10–×30 the lazy write-back-on-eviction rule wins by 44–80 %, as in
  §5.10. Above 1 Gb/s the two LAN/DMZ columns are indistinguishable: the link stops being the
  bottleneck and the 15 ms of RTT difference between them never shows.
- **Staggered launch** (`…_stagger600_…`) moves the GT-VPN and UMass columns to break-even at
  ×10 prefill (+31 / +32 % with the pressure-aware arm, equal to the eviction-order arm) and
  leaves the slow links at 0 % and the LAN/DMZ columns at +30–80 %.

**Reading for the deployment classes of the survey:** a field, vessel or satellite lab (D/E)
should retain and recompute, and nothing is lost by running the pressure-gated rule there; a
campus lab on the commodity path (B) must not offload across it at 3090-class prefill speed and
gains only with a Jetson-class GPU and staggered sessions; a lab with a 1 Gb/s desk port (A) is
at the crossover and the decision depends on the edge GPU; a lab on a Science-DMZ or 10 GbE path
(A/B) should offload, lazily at high session counts.

### 5.12 When the device cannot hold everything: how timing and scheduling cut the loss (added 2026-10-29)

Dax asked the question from the other side: suppose retaining everything is not feasible — the
working set is 22 to 90 GB of KV (8 to 32 ten-request sessions) on an 8 GB device, or 4 GB —
how much of the loss can smart timing recover? Two additions: a **lazy write-back with
just-in-time prefetch** (evict as the device fills, write the victim back across the link
instead of dropping it, prefetch it at the declared return minus the fetch time;
`PredictedReuseDemote` + `PrefetchKnownReturn`, with LRU or latest-declared-return victim
order, and a backlog-aware prefetch lead as a variant) and a **loss floor** (the same case on an
unbounded device; loss = added delay above it). `grid --set pressure`, 2,976 cells; tables
`figures/E5g_pressure_tables.md`, figure `E5g_pressure_loss_*.png`.

**Loss above the floor, seconds per session, 8 GB device, simultaneous launch** (LRU retain →
best arm, with the best arm named; 8 / 16 / 32 sessions):

| prefill | link | LRU retain | eviction order (known return or Belady) | lazy write-back + JIT prefetch | pressure-gated offload + JIT | best |
|---|---|---|---|---|---|---|
| ×1 | GT campus VPN | 10 / 27 / 37 | 6 / 22 / 35 | 4,119 / 6,679 / 6,898 | 40 / 196 / 671 | eviction order, −40 % … −5 % |
| ×1 | business 300/30 | 10 / 27 / 37 | 6 / 22 / 35 | 11,300 / 18,205 / 16,551 | 10 / 37 / 1,122 | eviction order |
| ×1 | lab LAN 1 Gb/s | 10 / 27 / 37 | 6 / 22 / 35 | 30 / 106 / 651 | 10 / 28 / 68 | eviction order |
| ×1 | Science DMZ | 10 / 27 / 37 | 6 / 22 / 35 | 3 / 6 / 9 | 2 / 9 / 8 | lazy write-back + JIT, −70 % … −75 % |
| ×4 | lab LAN 1 Gb/s | 46 / 163 / 585 | 24 / 129 / 565 | 33 / 158 / 615 | 15 / 64 / 361 | pressure-gated JIT offload, −67 % … −38 % |
| ×4 | Science DMZ | 46 / 163 / 585 | 24 / 129 / 565 | 6 / 18 / 167 | 8 / 24 / 196 | lazy write-back + JIT, −87 % … −71 % |
| ×10 | GT campus VPN | 118 / 1,484 / 5,565 | 103 / 1,434 / 5,435 | 3,972 / 7,573 / 5,951 | 159 / 1,350 / 5,375 | eviction order or pressure-gated, −13 % … −3 % |
| ×10 | business 300/30 | 118 / 1,484 / 5,565 | 103 / 1,434 / 5,435 | 11,194 / 22,001 / 17,148 | 90 / 1,334 / 5,170 | pressure-gated JIT offload, −24 % … −7 % |
| ×10 | lab LAN 1 Gb/s | 118 / 1,484 / 5,565 | 103 / 1,434 / 5,435 | 43 / 284 / 3,499 | 24 / 289 / 4,379 | pressure-gated (8–12), lazy write-back (16–32): −80 % … −38 % |
| ×10 | Science DMZ | 118 / 1,484 / 5,565 | 103 / 1,434 / 5,435 | 13 / 112 / 3,397 | 31 / 140 / 3,691 | lazy write-back + JIT, −89 % … −40 % |
| ×10, 4 GB | lab LAN 1 Gb/s | 296 / 1,648 (8 / 16) | 283 / 1,647 | 110 / 444 | 131 / 881 | lazy write-back + JIT, −63 % … −73 % |
| ×10, 4 GB | Science DMZ | 296 / 1,648 | 283 / 1,647 | 50 / 231 | 55 / 340 | lazy write-back + JIT, −83 % … −86 % |

**Staggered launch (one session every 600 s), ×10 prefill, 8 / 16 / 32 sessions:** LRU 44 / 211 /
282; pressure-gated JIT offload on the lab LAN 1 / 36 / 42 (−98 % … −85 %) and even on the
campus VPN 7 / 195 / 286 (−84 % at 8, ≈ 0 at 32); lazy write-back + JIT on the DMZ 3 / 3 / 3.

What the set says:

1. **How much there is to lose is set by the prefill speed, not the memory shortfall.** At
   3090-class prefill a 4× over-committed device loses 10–37 s per 40-minute session under plain
   LRU, and the only lever that helps on every link is the eviction order (latest declared
   return first: −10 % to −40 %). Moving bytes helps only on a DMZ-class link (−70 %), is neutral
   to harmful on a 1 Gb/s LAN at this prefill speed, and is catastrophic on the slow uplinks
   (business 30 Mb/s up, the campus VPN: 10³–10⁴ s). At Jetson-class prefill the same shortfall
   costs 2–90 minutes per session, and there timing recovers most of it.
2. **Lazy beats proactive once the device turns over fast.** Lazy write-back (move only what
   eviction forces, write it back, prefetch at the declared return) is the best or within 10 %
   of the best in every ≥ 1 Gb/s cell at ×4–×10 prefill from 16 sessions up, and recovers 38–89 %
   of LRU's loss. Proactive, pressure-gated offload with JIT prefetch is the best at 8–12
   sessions (−67 % to −80 %) and whenever the launch is staggered (−85 % to −98 %), but at high
   simultaneous load its whole-context prefetches collide: on the 1 Gb/s LAN at ×10 it is 4,379 s
   at 32 sessions against 3,427 s for plain lazy write-back without any prefetch.
3. **The prefetch half matters at low load and stops mattering at high load.** Lazy write-back
   with JIT prefetch vs without (LAN, ×10): 52 vs 71 s at 8 sessions (−27 %), 261 vs 250 at 16,
   3,499 vs 3,427 at 32. A backlog-aware prefetch lead changes nothing (±5 %).
4. **Victim order inside lazy write-back is a second-order effect** (known-return vs LRU: ±10 %),
   unlike under retention where it is the first-order one.
5. **On the slow uplinks the right answer is still drop and recompute.** Business broadband and
   the campus VPN: every write-back arm is 10–200× worse than LRU; the pressure-gated rule is
   the only transfer rule that does not hurt (its amortisation test keeps it from firing), and a
   staggered launch is the only thing that makes it win there.
6. **Spreading the arrivals is worth more than any transfer rule.** The ×10 LAN cell at 16
   sessions: 1,484 s (LRU, simultaneous) → 211 s (LRU, staggered) → 36 s (pressure-gated,
   staggered); the stagger alone removes 86 % of the loss, the rule then removes 83 % of what
   is left.

**Candidate rule, revised (what to do when you cannot retain everything):** always evict by
latest declared return. If the loaded reload is slower than the prefill (slow uplink, fast
GPU): drop, never write back, and stagger launches where the lab schedule allows. If the
reload is faster than the prefill (≥ 1 Gb/s link, or Jetson-class prefill): write back lazily at
eviction and prefetch at the declared return minus the fetch time; below ~12 concurrent
sessions, or with staggered launches, offload proactively under the pressure gate instead; above
~16 simultaneous sessions, keep the write-back and give up the prefetch.

## 6. What this means

**When should offload happen?** On the measured campus link with a 3090-class edge GPU: never —
and not because the rules are badly timed. Every offload has to be paid back by a reload (or a
prefetch) that is 15–20× longer than the recompute it replaces, and with 3–8 sessions sharing the
link those reloads collide. The best feasible policy is retention with a good eviction order
(known return or furthest next use), and the next best is "drop and re-prefill under pressure".
The pre-registered expectation held: with no pressure every rule ties; with pressure the
drop-based rules beat every offloading rule; the amortised rule offloads a minority of stalls and
still loses. The expectation that the makespan oracle would offload *later and less* than the
mean oracle held only at the margin (it prefers a drop to an offload at equal makespan).

**The factors that govern *when*, from the evidence** (§5.10 adds the load axis: once the
device turns over faster than a prefetch can anticipate, the lazy write-back-on-eviction rule
beats every proactive one):

1. **KV size × link speed vs prefill time** — the ratio reload/recompute. Below ≈ 1 (×8 link with
   a ×10 slower GPU) offloading helps and *almost any* schedule is near-optimal; above ≈ 10
   (measured link, 3090-class GPU) no schedule helps. Everything else only matters in between.
2. **Memory pressure from other sessions' upcoming demand.** Offloading is only ever useful when
   the freed memory is used by another session before the owner returns (the single moves the
   oracle picks; the 40 GB control where nothing differs). A gate on that demand (the
   pressure-aware rule) is harmless when wrong and is the first thing a rule should check.
3. **Time until reuse vs the loaded round trip** — the amortisation condition is necessary (short
   stalls lose outright) but not sufficient: `lab_slow` amortises everything and still loses.
4. **Arrival spacing.** Simultaneous launches put every first stall's upload and every prefetch on
   the link at once; a 600 s stagger turns a losing offload rule into a winning one at ×10 prefill
   on the measured link. The first stall after a simultaneous launch should never be offloaded.
5. **Whether the transfer is on a critical path.** Demand fetches queued behind other sessions'
   uploads or prefetches are the whole cost of the naive rules (6.6 h summed at 8 sessions); the
   rules that never put a demand fetch behind a background transfer (JIT with an idle link) have
   zero demand queueing but still pay their own late prefetches.
6. **Available memory** sets whether retention is even an option; with 8 GB and 22 GB of working
   set the retain class still wins because recompute is cheap, not because it retains much (hit
   rate 0.45).

**Why the two objectives differ.** They mostly do not here. A background upload delays the
*last* session only if its reload is on the critical path at the end; the search shows the
makespan-optimal table replacing an offload with a drop at equal makespan — the drop keeps the
last session off the link. The averaging objective tolerates one offload that helps two other
sessions hit; the makespan objective has nothing to gain from it. Where offloading pays (×8
link), both objectives improve together (39–54 s makespan).

**Counterexamples to "offload immediately during every tool wait."** All of §5.1: it is the
worst rule in every cell; its JIT variant is still 16× retain at 8 sessions; the oracle's
marginal table shows the first stall of a simultaneous launch costs +100–165 s whenever it is
offloaded; and on the real battery recording offloading every stall adds 25–34 min per channel.

**Candidate timing rule, from the evidence (implementable; declared durations are the only
oracle input):**

> At a stall of declared length `d` for a session holding `B` bytes on the device:
> (1) if the other sessions' next requests (known from their declared returns and their last
> chains) fit in free memory before this session returns, **retain**;
> (2) else if `B / link_up + B / link_down` (with the current backlog) `< prefill(B)` **and**
> `d ≥ 2 × round trip` **and** the up-link is idle, **offload now and prefetch at return − fetch
> time**; (3) else **drop**.
> Never offload the first stall of a simultaneous launch (the idle-link test enforces this).

In this study rule (1)+(3) is `pressure-cheapest` (within 10 s of the best feasible arm in every
measured-link cell) and (1)+(2) is `pressure-aware offload+JIT` (the best arm in every cell where
offloading pays). The two are one rule with the cost test in the middle.

## 7. Limitations and threats to validity

- **The edge device is uncalibrated.** Prefill is the L40S fit scaled by 1, 4 or 10; the edge
  tiers' rates are literature defaults. The ratio that decides everything (reload/recompute) is
  therefore known only to within the slowdown factor; the ×4/×10 rows show which way it moves.
  A Jetson prefill calibration (handoff item 5) would pin it.
- **The response convention.** `response_end = prefill_start + service + api` puts the whole
  prefill on the critical path and takes the recorded call as decode. It may over-count prefill
  by whatever prefill the recorded call already contained (small for cached calls). gpu_queue's
  convention is the other extreme; both orderings agree.
- **Space is freed at offload issue, not when the bytes have left** (the open-loop model's
  approximation); under `priority` with queued background uploads the fast tier is double-booked
  for the wait (`bg_start_delay_max_s` in the rows). It flatters the offload arms.
- **Full duplex, one RTT per transfer, no link loss, no server compute, no decode on the GPU, no
  batching.** The last two under-charge the GPU for every arm equally.
- **AgentX prefixes are coding sessions with retimed gaps**, not lab sessions; the contexts
  (2–7 GB) are large for a lab agent (LabGen's Grignard session reaches 3.2 GB only when readings
  are kept in context). The battery recording is a real lab trace but a single campaign design
  with near-synchronous channels, which is the worst case for prefetch collisions.
- **The oracle search is restricted**: a per-stall menu of ≤ 5 actions with fixed offload and
  prefetch timings (now, +50 %, return − fetch time), exhaustive only on 4-request prefixes,
  coordinate descent elsewhere; "best found" is not a global optimum. Belady is approximate.
- **Timing rules see the true stall length.** E2 §5b.14 showed ±10 % declaration error costs the
  retention rule ≤ 3.4 % of its gain; the same error on the amortisation and JIT timings here is
  untested (a late declaration makes a JIT prefetch late).
- **Three seeds, seed 0 for the expansion; one battery run.**

## 8. Reproduce

```bash
# on a PACE compute node (never the login node); ~4 min of 24-core time per grid
sbatch --export=ALL,SET=core   scripts/remote/pace/e5_offload_timing.sbatch      # 2,016 cells -> results/e5/rows_e5core-j<id>.jsonl
sbatch --export=ALL,SET=expand scripts/remote/pace/e5_offload_timing.sbatch      # 3,768 cells
sbatch --export=ALL,MODE=search,SEARCH="--sessions 3 --schedule sim --max-req 4 --keep-evals" scripts/remote/pace/e5_offload_timing.sbatch
#   (14 searches run: sessions 3/4 x sim/stagger600 x {--max-req 4, full}; --discipline priority;
#    --slowdown 10 with --link campus_wan_phoenix|campus_x8 at 4/6/8 sessions)
EDGEKV_ROOT=$PWD .venv/bin/python -m edgekv.analysis.offload_timing_report --rows results/e5 --out experiments/E5-offload-timing/figures
EDGEKV_ROOT=$PWD .venv/bin/python -m edgekv.analysis.offload_timing_figs   --rows results/e5 --out experiments/E5-offload-timing/figures
.venv/bin/python -m pytest -q tests/test_closed_loop.py                                # 15 tests, < 1 s
```

Needs `third_party/agentic-kv-cache/data/agentx.pkl` (`./fetch_data.sh` in the submodule) and
the battery recording in `results/raw/pace/runner/bat8_k48_14035925/`. Jobs of 2026-10-28: core
14554572, expand 14554574, searches 14554575–14554590, tables 14554868+; the first run of the
same grids under gpu_queue's response convention is `results/e5_respmax/` (jobs 14554313,
14554347, searches 14554315–14554323).

## 9. Verdict and next step

**Answer to §1:** with 3–8 sessions on the measured campus link and a 3090-class edge GPU, KV
should not be offloaded during tool waits at any time; retention with a return-aware eviction
order and drop-and-recompute under pressure is the best feasible policy, within 1–2 s per
session of the best schedule an offline search can find. Coordinated offload timing (stagger,
idle windows, demand priority) does not rescue offloading there. Offloading becomes worth
scheduling when reload is cheaper than recompute — a ≥ 8× faster link, or a ≈ 10× slower edge GPU
with a staggered launch — and then a pressure-gated, amortised, JIT-prefetched rule is the best
arm, by 12–36 %. **Null result for coordinated timing on the measured link; positive result for
the pressure gate and the cost test.**

**Next:** (1) calibrate Jetson prefill so the reload/recompute ratio is measured, not swept;
(2) add declaration error to the timing rules (the JIT lateness question); (3) fold the
candidate rule into the Phase II link scheduler as "budget, gate on pressure, cost-test, then
schedule" rather than "schedule". Owner: dax; mirror in `docs/04-experiment-log.md`.
