# EdgeKV — problem statement with evidence (for the TA)

**Written 2026-10-11/12.** Organised around the three things we were asked to show:
**(1) baseline performance, (2) problems/inefficiencies in the system, (3) approaches to
improve.** Every number below is produced by `python -m edgekv.analysis.e2_report` from
rows in `results/e2/` (old cost model, "v1") or `results/e2b/` (corrected cost model,
"v2"); the figure or table it comes from is named in brackets. Measured results,
model-derived results and hypotheses are labelled as such throughout.

**What Phase II builds is a system, not an eviction rule.** EdgeKV is meant to be the
KV-context service for an edge-server agent deployment: the layer between the lab's
agent/orchestrator and the serving engines on both hosts that decides where each
session's context lives, when and over which link it moves, where the next prefill
runs, and how much of it to keep. The published agent-aware managers are single-host
eviction policies inside one engine. §3 therefore lists the system's *components* and
the evidence for each; §4 states the problem at that level; §6 lists what the harness
still lacks to evaluate a system rather than a policy. (Until 2026-10-12 this document
and `docs/06-design.md` framed the deliverable as a `Policy` subclass; the evidence
below is what argues against that framing.)

Companion documents: `experiments/E2-tier-sweep/result.md` (full write-up, limitations),
`experiments/E2-tier-sweep/finding-01-infeasibility.md`, `finding-02-link-oblivious-offload.md`,
`docs/00-hypothesis.md` (frozen predictions), `docs/13-progress-2026-10-11.md` (how this
was produced, job IDs).

## 0. The system in one paragraph

![The scenario: hardware placement, software placement, and one session's timeline](figures/edgekv-scenario.svg)

*Figure 0 — the scenario E2 tests. (A) where the agent, its KV cache and the big GPU sit
and what each path costs; (B) which software decides what, and the five components
EdgeKV adds; (C) one agent session over time and what each cache strategy does with its
KV during a tool-call wait. Source: `docs/figures/edgekv-scenario.svg` (PNG alongside).*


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

**What is measured and what is assumed.** Measured: the link (over the VPN), KV bytes per
token, the prefill curve and HBM↔DRAM path (all on a PACE L40S), and edge DRAM/NVMe
bandwidth (on a laptop standing in for the edge). Assumed: every tier *capacity* other
than the device's KV budget — edge DRAM 16 GB, edge NVMe 1 TB, server HBM 64 GB, DRAM
512 GB, NVMe 4 TB — which were literals in the sweep driver until 2026-10-12, when edge
NVMe became a sweep axis (§2.2, §3). No Jetson or RTX 3090 has been measured; those
names denote KV budgets only.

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
return. The oracle keeps it. **This is not an artefact of compressed arrivals:** with
the arrival window widened 16× (`results/e2b/sweep_e2b-aw*`), LRU-leaf's hit rate in
`coding` recovers 78 → 94 % but in `lab_mid` / `lab_slow` stays at 44–50 % / 42–43 %
(`result.md` §5b.7). At lab timescales the loss is intrinsic to tool-call duration. The headroom (8 → 18 pt) is the size of the prize for an
eviction policy that knows about tool calls. **Condition:** only on devices where the
request fits; on the small devices the oracle gains ≤ 1.5 pt — there is nothing to win
by eviction there (falsification criterion F3 met for that device class).

### 2.1b What LRU actually does with a stalled session's KV (`fig6_idle_kv_*_v2.png`, `results/e2b/idle_kv/`)

Measured per session: the device KV a session held when it stalled ("demand") and the
part still there when it returned ("retained"), as a share of the device's KV
byte-seconds. LRU-leaf, 120 sessions, 3 seeds:

| device | retained through any stall | retained through a stall ≥ 5 min | demand (if nothing were evicted) |
|---|---|---|---|
| A100 80 GB | 15–18 % | 11–17 % | 61–69 % |
| Jetson AGX 64 GB | 18–23 % | 14–22 % | 98–111 % |
| RTX 3090 24 GB | 26–53 % | 22–48 % | 230 % |

Two readings. **(a)** The quantity TokenCake-style reclamation targets — KV sitting
idle on the device through a long stall — is 15–20 % of a large edge device's
capacity, not most of it: LRU already evicts roughly three quarters of what stalled
sessions held (demand ≫ retained). That is *why* stall-offload ships so many bytes
(§2.3): it pushes out KV that LRU would have dropped for free. **(b)** Yet the oracle in
§2.1 gains 8–18 points over LRU. Put together: the inefficiency is not idle KV
occupying the device; it is that **recency evicts the wrong sessions** — the ones about
to return — while keeping ones that are not. The lever is *which* KV to keep through a
stall, not *whether* to move it.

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
the write-backs its eviction forced; 3,120 cells, 3 seeds):** at 120 sessions the policy
loses to LRU-leaf **in every seed in 51 of 60 edge cells** and wins only at 1 Gb/s in the
slow regimes `[fig3_phase_LRU-leaf_demote_edge_gpu_120s_v2.png, fig9_headline_campus_wan_phoenix_120s_v2.png]`:

| mean TTFT ÷ LRU-leaf, A100, 120 sessions | 10 Mb/s | **75 Mb/s (measured)** | 500 Mb/s | 1 Gb/s |
|---|---|---|---|---|
| coding | 219,662× | **10,676×** | 1,158× | 262× |
| lab_fast | 94,754× | **4,332×** | 373× | 69× |
| lab_mid | 75,820× | **1,682×** | 8.1× | 0.89× |
| lab_slow | 29,810× | **7.1×** | 1.11× | 0.51× |
| lab_mixed | 145,175× | **2,015×** | 6.4× | 1.18× |

At 40 sessions the same policy *beats* LRU-leaf in 55 of 60 cells. Absolute numbers at
the measured link: LRU-leaf 4.3–12.9 s mean TTFT; offload 91 s (`lab_slow`) to
46,000 s (`coding`) — i.e. unusable.

**What the ablation says the collapse is made of** `[ablation_cost_model_a100_80g_v2.csv,
link_utilisation_a100_80g_v2.csv]` (A100, 120 sessions, `coding`, mean TTFT of
`LRU-leaf+demote`; LRU-leaf is 4.3–4.6 s):

| cost model | 10 Mb/s | 75 Mb/s (measured) | 500 Mb/s | 1 Gb/s |
|---|---|---|---|---|
| legacy (link 8× too cheap, write-back free, chain ping-pong) | 16.1 s | 3.9 s | 3.1 s | 2.1 s |
| v2_unconstrained (correct units, write-back priced, **no queue**) | 10.1 s | **2.1 s** | 1.2 s | 1.1 s |
| v2 (correct units, per-direction FIFO, eviction waits for write-back) | ~10⁶ s | **~10⁴ s** | ~10³ s | ~10² s |

So: **priced transfer by transfer, offload-by-default wins at ≥ 75 Mb/s — exactly what
a per-request amortisation argument predicts.** What it misses is that the policy asks
the link for 3.1–3.5 TB per run (3.1 TB in the coding regime), almost all of it during the hours when 120 sessions are
active (average upstream utilisation over the 154 h simulated span is 34 %; the peak
backlog is tens of hours). The moment the link is a finite shared resource, every
eviction queues behind the write-backs before it. **Why:** a 121 Mb/s upstream carries
15 MB/s; one evicted 64-token block is 3.67 MB; the policy evicts ~0.9 M blocks across
the link per run. The datacenter version never meets this because 27 GB/s local DRAM
is 1,800× faster. **Conditions:** (i) contention — at 40 sessions on an A100 (hit 93 %,
little churn) offload is near-free at every link speed, **because the 40-session working
set (1.08 TB unique KV) fits in the assumed 64 GB + 16 GB + 1 TB of edge storage and
almost nothing crosses the link** (0.6 GB vs 3.1 TB at 120 sessions). **Swept:** with a
128 GB edge drive instead of 1 TB, offload at 40 sessions loses by 165–2,025× at the
measured link and pushes 1–2.5 TB over it; what matters is working set ÷ local storage,
not the session count (`fig10`, `result.md` §5b.8, seed 0); (ii) burstiness — with the same
bytes spread over the longer `lab_slow` span, offload at 1 Gb/s *beats* LRU-leaf
(0.5×) while at `coding` it loses (262×). That second condition is the request-rate
confound F-3 warned about, now visible in a policy ranking — and bounded: with the
arrival window widened 16×, offload at the measured link still loses by 7–30,000×
(`result.md` §5b.7); only at 1 Gb/s does a wider window make it competitive. **How much of the collapse is
real** depends on write-back semantics (a real system with a bounded staging buffer
stalls the evicting request, as modelled, or drops — which is the cost-aware policy);
the ordering offload < drop at the measured link holds under both v2 models at
10 Mb/s and under the FIFO model everywhere below 1 Gb/s.

**Where on the link axis does offloading start to pay?** (`fig12_link_speed_v2.png`,
`result.md` §5b.10, `docs/14-autolab-link-survey.md`, seed 0.) Swept from a field
cellular modem (5 Mb/s up) to 128× the measured campus link (15.5 Gb/s up), with the
survey's deployment classes marked. RTT (1 ms vs 14 ms) changes nothing; bandwidth is
the whole story. Offload-by-default crosses 1.0× LRU between 8× and 16× the measured
link, about 0.6–1.2 Gb/s down and 1–2 Gb/s up, i.e. a wired lab LAN, and reaches the
local-spill value only at a 10 GbE-class path. Stall-offload needs 32–128× the
measured link to break even and never beats LRU by more than 6 % anywhere in the
sweep; its amortised + prefetch form is worst at exactly the campus and business-line
speeds a lab is most likely to have. On cellular, satellite, vessel and business lines
every link-crossing policy loses by 10⁴–10⁵×, while local spill stays at 0.2× because
it never uses the link.

### 2.3 Offloading *during tool-call stalls* makes it worse, not better, at lab timescales

The idea behind TokenCake's temporal scheduler and CacheTTL's TTL is to use the stall:
push a waiting session's KV out, pull it back when the tool returns. We ran that
mechanism as a proxy (`stall-offload(T)`: offload a session's device-resident KV when
its stall will exceed T, with the *true* stall length given to it — the most favourable
case), and its strongest form (`stall-offload(amortised)`: offload only if the stall is
≥ 2× the round-trip time for those bytes, and prefetch back just in time with oracle
return times).

`[fig9_headline_campus_wan_phoenix_120s_v2.png, fig3_phase_stall-offload*_v2.png, candidates_summary_*_v2.csv]`
At 120 sessions in `edge_gpu`, **every variant loses to LRU-leaf in every seed, on every
device, link and regime** (300 s threshold: 60/60 cells; 60 s: 40/40; amortised: 40/40;
amortised + JIT prefetch: 36/40, the 4 "wins" being 1 Gb/s `lab_slow`-type cells). At
the measured link and 120 sessions on the A100, mean TTFT is 484–390,000 s (300 s
threshold) and 15–54,000 s (amortised with oracle prefetch) against LRU-leaf's
4.3–12.9 s; oracle prefetch changes the amortised variant by < 4 %. **The control:** in
`server_only`, where the spill target is local DRAM at 27 GB/s, the *same* policies
beat LRU-leaf in every cell (amortised 0.13×, 300 s threshold 0.83×, 60 s 0.20×). The
mechanism works where it was designed and fails across the link.

**Why:** longer stalls qualify *more* sessions for offload, so the lab regime makes the
mechanism ship more bytes (10 TB in coding → 104 TB in lab_slow per run for T = 60 s),
and per-session amortisation reasoning ignores that the link is shared. Assumption A2
("stalls amortise the round trip") is a per-session statement; the failure is aggregate.

### 2.4 Capacity, not policy, is the problem on small devices — and footprint fixes it

`[fig5_infeasibility_v1.png, fig8_sens_kv_scale_v2.png, results/e2b/sweep_e2b-kv*_seed0.jsonl]`
At the measured fp16 geometry (57,344 B/token), 57 % / 24 % of 120-session requests
cannot fit a Jetson Orin 8 GB / RTX 3090. Scaling KV bytes per token (a sensitivity
axis standing in for KV quantisation; **not a measurement**):

| device, 120 sessions | fp16 (measured) | ×0.5 (≈ int8) | ×0.25 (≈ int4) |
|---|---|---|---|
| RTX 3090: requests that cannot fit | 24 % | **0 %** | 0 % |
| RTX 3090: LRU-leaf hit / mean TTFT | 21 % / 18.3 s | 34 % / 14.6 s | 45 % / 12.2 s |
| Jetson Orin 8 GB: requests that cannot fit | 57 % | 24 % | **0 %** |
| Jetson Orin 8 GB: LRU-leaf hit / mean TTFT | 8 % / 20.7 s | 21 % / 18.3 s | 34 % / 14.6 s |
| Jetson Orin 8 GB: with local DRAM spill, mean TTFT | 19.8 s | 13.8 s | **0.43 s** |

(server_only topology, mean over regimes, seed 0.) **Why:** the request has to fit before
any policy matters; halving the footprint moves a device one class up the table in §1.
The last row is the Phase II target for small devices: footprint reduction *plus* local
spill, not eviction policy.

### 2.5 Few sessions at the edge, many on the cloud (`fig11_low_edge_busy_cloud_v2.png`, `fig13_contention_threshold_v3.png`; `result.md` §5b.9, §5b.11)

The deployment this project targets has one edge node per lab component, so a handful
of agent sessions at the edge, while the cloud GPU serves many other streams. Swept
(seed 0): 1–20 edge sessions; server spill space from an idle cloud (64 + 512 GB for
this lab) down to a nearly full one (2 + 8 GB); edge NVMe 1 TB and 128 GB.

- **The edge is uncontended only for a handful of sessions — fewer than the first grid
  suggested.** On the 1/2/5/10/20 grid, plain LRU-leaf on an A100 held 95–96 % hit rate and
  0.4–0.6 s mean TTFT at 1–10 sessions (90 %, 2.2 s at 20; 79 %, 4.3 s at 120), and we wrote
  "uncontended below ~20". **Model v3** (`result.md` §5b.11, `fig13_contention_threshold_v3.png`,
  17 session counts from 1 to 120, lab regimes, seed 0) puts the knee earlier: the first
  eviction at **4** sessions on the A100 (64 GB KV), **2** on a 40 GB Jetson AGX, **1** on an
  L40S; mean TTFT 1.5× its single-session value by 10 / 4 / 4 sessions; hit rate sustainably
  3 points under its plateau by 15 / 6–10 / 4. Counting the KV budget vLLM actually reports
  (L40S: 27.08 GB profiled, not the 32 GB spec-sheet subtraction) costs a further 3–5 points
  of hits between 4 and 20 sessions. The instrument data's own memory (2.3–6.4 GB of edge
  DRAM from the measured battery stream) does **not** move the GPU edge's line and barely
  moves local spill; it decides everything on a host that serves from ≤ 8 GB of DRAM. Offload
  and local spill are 1.00× LRU up to 4–5 sessions on every device: there is nothing to win.
  With a 128 GB edge drive, offload starts crossing the link at 10 sessions and loses 20–40×
  by 20 sessions (A100 / Jetson AGX); local spill is 0.3–0.7×. These thresholds are for
  coding-agent-sized contexts (5 GB per request); the executed battery agent's contexts are
  ~1 GB per channel at cycle 100, so the same budgets hold ≈ 27 channels on an L40S before
  anything is evicted (the pre-registered E4 prediction).

  ![Where contention starts once the instrument data shares the edge's memory (model v3)](../experiments/E2-tier-sweep/figures/fig13_contention_threshold_v3.png)
- **Shipping KV during tool calls loses even with one session**: 270–1,500× at the
  measured link on the A100, 3–22× on the RTX 3090, and still 10–17× at 1 Gb/s. No queue
  is needed: one 5 GB round trip costs ≈ 15 min against 15 s of recompute (M1).
- **A busy cloud, modelled as less spill space, changes nothing for drop or local spill**
  and makes stall-offload *less* bad (90–116× instead of 270–1,500×), because what cannot
  be parked is dropped, and dropping is the cheaper outcome.
- **What this cannot say**: whether the next prefill should run on the server instead of
  the small edge GPU. The engine always prefills at the edge and has no server compute
  queue (component 5, §3; §6 item 0).

## 3. Approaches to improve — the system's components, and the evidence for each

The approaches tested in E2b were run as policies behind the simulator's `Policy`
interface because that is what the harness could express. Read as a system, each one
is a *proxy for a component* of EdgeKV. The table keeps the letters A–D used elsewhere
in this document.

| component of EdgeKV | what it does | proxy tested, and evidence | status |
|---|---|---|---|
| **1. Edge storage tier manager** — the KV lives on the edge host by default: device → DRAM → NVMe with write-back; the host boundary is where it is *dropped*, not shipped | removes the write-back queue on the link entirely; local NVMe at 1.35 GB/s read is 90× faster than the measured link | **A. local spill** (`LRU-leaf+demote-local`): **beats LRU-leaf in all 120 three-seed edge cells**: mean TTFT 0.21× (0.18–0.88×), p95 6–9 s vs 31–65 s; zero link bytes; implied NVMe write utilisation 2–18 % of the span; ranking unchanged at ×3 / ×10 slower edge prefill `[fig9, candidates_summary_edge_gpu_v2.csv]`. **Swept 128 GB – 1 TB:** still beats LRU-leaf at every size, 0.6× in the worst case (128 GB, 120 sessions) and 0.2× at 1 TB; the RTX 3090 stays at 0.8× because its requests are capacity-bound first `[fig10, result.md §5b.8]` | proxy implemented and swept; the component itself (capacity sizing, write-back, the sequential-vs-random NVMe question) is design work |
| **2. Link transfer scheduler** — the edge↔server link is a *budgeted, shared* resource owned by one component, not a price inside each eviction decision | admits transfers against a bandwidth budget per direction; bounds staging; decides *when* a transfer is worth starting | **B. cost-aware placement** (`LRU-leaf+cost-aware`) is the per-decision version and is the *negative result* that motivates the component: identical to A in every default cell (never crosses the link: a 5.5 GB prefix fetches in 44 s at 1 Gb/s, prefills in 15 s); at ×10 slower prefill it starts to offload at ≥ 500 Mb/s and queues behind its own traffic (16 s vs 5 s for A) — a per-block rule under-prices the backlog it creates `[§3.1]`. §2.2–2.3: every offload mechanism, even with true stall lengths and JIT prefetch, oversubscribes the link because nothing owns it | not built; the simulator's FIFO `LinkQueue` is the resource, not the scheduler |
| **3. Retention driven by protocol signals** — what to *keep* on the device through a stall, using the lab orchestrator's knowledge of the next step and its duration instead of recency | the 8–18 pt oracle headroom in §2.1 is the KV LRU throws away mid-stall; §2.1b shows LRU already frees ¾ of stalled KV, so the lever is *which* to keep. §2.3 says the same signal must drive *retention*, not offload: given the true stall lengths, offloading during stalls still loses | **C. stall-aware retention**: oracle only (Belady-leaf 0.66× LRU-leaf median, beats in 116/130 cells); no online policy yet `[fig2, fig6]` — in throughput (E2 §5b.13, T4): retention by *declared* step duration reaches 1.4× LRU-leaf's capacity in both coding and lab_mid and 79–93 % of Belady; a history-based predictor gets 1.17× LRU in coding but only 1.04× in lab_mid, and a fixed or learned TTL sits at or below LRU `[T4a_capacity]` | characterised, not built; the one component that *is* a policy, and the one that needs an interface to the orchestrator (UniLabOS step plans; TraceLab tool-time distributions as the fallback predictor) |
| **4. Footprint layer** for small devices — quantised KV, chunked or windowed contexts, smaller model | makes infeasible requests feasible before any of the above matters | **D.** int8 → RTX 3090 0 % infeasible; int4 → Jetson Orin 0 %; with local spill, Orin mean TTFT 19.8 → 0.43 s `[fig8, §2.4]` | sensitivity only; needs a measured quantised-KV geometry |
| **5. Prefill placement** — for a request whose context is not on the device, run the prefill on the edge GPU or on the server and ship the result (or the tokens) | the decision a small edge next to a large, shared cloud actually faces; also the only way a busy cloud enters the picture | **none.** The simulator always re-prefills on the edge GPU and models the server as an idle, dedicated spill target with no other tenants | not expressible in the current engine (§6) |

What the table says about priorities: components 1 and 4 have measured, repeatable
evidence; component 2 has a measured negative result that defines its requirement
(budget the link, do not price it per block); component 3 has a measured ceiling and
no implementation; component 5 has nothing, and is the piece that distinguishes an
edge-server *system* from an edge *policy*.

### 3.1 Sensitivity: does a slower edge GPU change the ranking? (`fig7_sens_prefill_jetson_agx_64g_v2.png`, `results/e2b/sweep_e2b-slow{3,10}_seed0.jsonl`)

No Jetson prefill calibration exists, so edge prefill was swept at 1×, 3× and 10× the
L40S fit (**uncalibrated factor**; the Jetson AGX Orin is plausibly 3–6× slower). At
120 sessions, A100 and Jetson AGX, all links and regimes, ratio of mean TTFT to
LRU-leaf *at the same slowdown*:

| policy | ×3: median (min–max) | ×10: median (min–max) |
|---|---|---|
| LRU+demote-local (A) | 0.09 (0.08–0.11) | 0.06 (0.05–0.08) |
| LRU+cost-aware (B) | 0.10 (0.08–0.17) | 0.08 (0.05–0.24) |
| Belady-leaf (oracle, drop) | 0.68 | 0.68 |
| LRU+demote (offload) | 409 (0.27–47,795) | 123 (0.10–14,339) |
| stall-offload(300 s) | 82 (1.01–94,282) | 25 (0.98–28,285) |

The ranking is unchanged; a slower GPU makes recompute dearer and so *widens* the local
spill's lead over LRU-leaf. One negative result for candidate B: at ×10 it begins to
cross the link at ≥ 500 Mb/s (1.2–2.6 TB per run) because fetching a prefix now looks
cheaper than re-prefilling it — and it then queues behind its own traffic (16 s vs
5 s for plain local spill at 500 Mb/s, `coding`). A per-decision cost rule that prices
the *current* backlog under-estimates the backlog it is about to create. The fix is
to budget link bandwidth, not to price each block alone — a concrete Phase II design
point.

## 4. The research problem, stated

**The finding.**

> Agent-aware KV-cache managers treat spilling KV as cheap and recomputing it as the
> loss to avoid. At the edge the costs invert — fetching a median context over the
> measured link takes 9 min against 15 s to re-prefill (M1) — and, more importantly,
> the link is a *shared, finite* resource that per-request offload reasoning never
> sees. Under autolab workloads (120 sessions, contexts of ~5 GB, tool calls of
> minutes to hours) every offload-based mechanism we tested — including one given the
> true stall lengths and just-in-time prefetch — oversubscribes a 75 Mb/s link and
> loses to plain LRU by 10³–10⁴× in mean TTFT, while the identical mechanisms win by
> 2–8× in a datacenter. Meanwhile plain LRU itself leaves 8–18 points of hit rate on
> the table because recency evicts exactly the sessions about to return from an
> instrument, and the two small devices cannot hold a single request at all.

**The system problem.**

> The published managers are *single-host eviction policies inside one serving
> engine*. What an autolab deployment needs is a **KV-context service for a two-host,
> link-limited, protocol-driven agent**: a layer between the lab orchestrator and the
> serving engines on the edge and the server that, for every session's context,
> decides **where it lives** (device, edge DRAM/NVMe, server), **when and over which
> budgeted link it moves**, **where the next prefill runs**, and **how much of it to
> keep**, using a signal no datacenter manager has — the orchestrator's knowledge of
> the next instrument step and how long it will take.
>
> E2 shows that one component already changes the outcome by 4–5× (keep KV on the
> edge host), fixes the requirement on a second by a measured failure (the link must
> be budgeted by one owner, not priced per request), bounds a third at 8–18 points
> (retention by return time), shows the fourth is a precondition on small devices
> (footprint), and cannot yet evaluate the fifth (prefill placement between a small
> edge and a shared cloud) because the harness has no notion of where compute runs or
> of other tenants on the server.

**Why this is a system and not a policy.** A `Policy` in our harness answers one
question — which block to evict and where to put it — inside an engine that has
already decided where the request runs (the edge GPU) and models the server as an
idle, dedicated spill target. Components
1, 2 and 5 are not answers to that question: the tier manager owns capacity and
write-back on a host, the scheduler owns the link, placement owns where the GPU work
happens. Component 3 is the only one a policy can express, and it needs an interface
to the orchestrator that no engine exposes. The acceptance test in `docs/06-design.md`
(beat LRU-leaf and the SOTA policies at the edge, no regression in `server_only`)
still applies, but to the service as a whole on a harness that can run it.

What makes this *defensible* rather than anecdotal: the baseline is a production
policy on real agent traces with calibrated constants and a vLLM-validated cache
model; every comparison is over three seeds with an in-every-seed rule; the
offload-favouring bugs were found and fixed *before* the verdicts were read, and the
legacy arithmetic is pinned by a test; the datacenter control reproduces the
literature's result with the same code; and the one modelling choice that sets the
magnitude (eviction waits for write-back) is isolated by an ablation and stated.

## 5. What is and is not established

**Established (simulation on real traces, calibrated constants, 3 seeds, in every
seed):** B1–B3; §2.1 headroom and its device-class split; §2.1b (LRU frees ¾ of stalled
KV; 15–23 % retained); §2.2 and §2.3 *direction* at the measured link and 120 sessions
(offload and every stall-offload variant lose; the same mechanisms win in
`server_only`); candidates A/B beat LRU-leaf in all 120 edge cells; §2.4's infeasibility
shares at fp16.

**Model-derived, magnitude depends on stated modelling choices:** the *size* of the
§2.2/2.3 losses (eviction waits for write-back; a 2 h arrival burst; local tier moves
assumed asynchronous; no GPU queueing or decode); **everything that depends on the
assumed 1 TB of edge NVMe** — the 40-session "offload is near-free" condition in §2.2
and candidate A's margin both rest on the working set (1.08 TB unique KV at 40
sessions) fitting locally, see §2.2 and §3. The ablation in §2.2 bounds it:
without the queue, offload *wins* at ≥ 75 Mb/s. The KV-scale and prefill-slowdown
results are sensitivities on uncalibrated factors.

**Measured range of the link itself:** `docs/14-autolab-link-survey.md` — no SDL paper
reports its own link; the deployment classes span 5–30 Mb/s upload (cellular,
satellite, business line) to 10–100 Gb/s (Science DMZ), and our measured campus point
is the low end of class B. The sweep now covers that range (§2.2, fig12).

**Not established:** anything about TokenCake / CacheScout / CacheTTL *by name* (no
reimplementation has passed the control gate); the effect of tool-call duration
independent of request rate (arrival window fixed; F-3's confound stands); real
hardware confirmation (E4 not run); a lab trace with real context growth (E3 finding-02);
**anything about prefill placement or a shared cloud** — the engine always prefills on
the edge GPU and the server tiers are an idle, dedicated spill target (§3, component 5).

## 6. Next steps for the week (priority order)

0. **Make the harness able to run a system, not only a policy.** Three engine
   extensions, in this order: (a) per-request *prefill location* (edge GPU or server
   GPU, with the result shipped over the link) so component 5 can be evaluated at all;
   (b) a *server-side load model* — other tenants' occupancy of server HBM/DRAM and a
   prefill queue on the server GPU — so "a busy cloud" is a swept condition rather than
   an assumption of an idle one; (c) the link transfer scheduler as a pluggable
   component separate from the eviction policy, so component 2 can be built against
   the existing `LinkQueue`. Then rewrite `docs/06-design.md` so its acceptance
   criterion applies to the service, and its "structure" section no longer says the
   deliverable is a `Policy` subclass.
1. **Finish and freeze the E2b analysis** — all seeds in, phase diagrams per policy,
   candidates table; append the hypothesis "Result" section.
2. **Rebuild CacheTTL behind the ABC and pass its control gate** (committed for 7 Oct,
   not done). It is the simplest named system and turns §2.3 from "mechanism proxy" to
   "P1 tested".
3. **F-1, the SOTA matrix** (reading) — needed to *attribute* §2.2/2.3 to A1/A2 by paper.
4. **Request rate as a full axis** — done at seed 0 on two devices (§2.1, §2.2);
   extend to three seeds and the RTX 3090 so it enters the phase diagram.
5. **Calibrate a Jetson prefill curve** (or at least an L40S-relative factor) — the
   edge prefill slowdown sweep `[fig7]` says how much it matters.
6. **Measure the link on campus off-VPN** (10 minutes) — our measured link is a lower
   bound; if the real path is faster, the crossover moves.
7. **E4 spot check**: one point, LRU-leaf vs demote-local vs demote, real vLLM +
   LMCache over `tc netem` at 75 Mb/s. Ordering only.
8. **labgen with context accumulation** (branch `labgen-stateful-context`) so the trace
   shape is a lab agent's, not a coding agent's.
