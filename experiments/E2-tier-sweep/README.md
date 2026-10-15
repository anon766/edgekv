# E2 — Tier sweep: what it is, why it exists, how it was run, what it produced

**Status (2026-10-12).** Run twice and analysed. The first grid ("v1", 2026-09-30,
`results/e2/`) ran under a cost model later found to have three defects; the corrected
rerun ("v2" / "E2b", 2026-10-11/12, `results/e2b/`) is the one to cite. The write-up is
`result.md`; the TA-facing synthesis is `docs/12-problem-statement.md`.

This file is the reader's guide. It is written for someone who has not seen the
project before and wants to know, from first principles, **why** this sweep was run,
**what** was simulated and on **what** hardware and software, **what data** came out,
and **why the analysis asks the questions it asks**. Every internal label is expanded
on first use; `docs/09-glossary.md` has the rest.

## Reading order

| # | Read | For |
|---|---|---|
| 1 | this file | orientation |
| 2 | `docs/00-hypothesis.md` §H1, "Predictions", "What would falsify H1", "Result" | the claim this sweep tests, written down before it ran |
| 3 | `docs/01-system-model.md` | the edge-server model and its three topologies |
| 3a | `docs/14-autolab-link-survey.md` | what link a real autonomous lab sits on, by deployment class, and how the sweep's link axis maps onto it |
| 4 | `result.md` §1–§4 | inputs, method, metrics, the "loses to LRU" rule |
| 5 | `result.md` §5b, §6, §7 | the v2 results, what is and is not established, limitations |
| 6 | `docs/12-problem-statement.md` | baseline / inefficiencies / approaches, with every number cited |
| 7 | `results/e2/README.md`, `results/e2b/README.md`, `docs/13-progress-2026-10-11.md` | how the rows were produced, job by job |

---

## 1. Why this sweep exists — from first principles

**The setting.** An LLM agent that runs an autonomous laboratory keeps a long
conversation context (plans, tool calls, instrument readings). Serving each new turn
needs the attention key/value tensors ("KV cache") for the whole context to be in GPU
memory. Any part of the context whose KV is not cached must be recomputed by running
the model over it again ("prefill"), and prefill time is what the user waits for
before the first output token ("time to first token", TTFT). A cache manager decides
which sessions' KV stays on the GPU, which is moved somewhere slower, and which is
thrown away.

**The published systems.** Recent agent-aware cache managers (TokenCake, CacheScout,
CacheTTL; see `docs/02-sota-matrix.md`) are designed for a datacenter. They rest on
three assumptions the hypothesis calls A1–A3: the place KV is offloaded to is local,
fast and effectively free (A1); tool calls last seconds, so offloading KV during a
tool call and fetching it back pays off (A2); there is one cache with uniform access
cost (A3).

**The edge-server regime.** An autonomous lab is more likely to run the agent on a
small GPU next to the instruments, with a large GPU somewhere across a network link,
and its tool calls (liquid handling, chromatography, synthesis) last minutes to hours.
That breaks all three assumptions at once: the offload target is across a
bandwidth-limited link, the stalls are long enough that recomputing may be cheaper
than round-tripping the KV, and where a block lives decides what it costs to use.

**The claim (H1, frozen 2026-09-29).** Over an identifiable region of (link bandwidth ×
RTT × edge capacity × tool-call duration) space, the server-only mechanisms are not
merely less useful but actively **worse than plain LRU-leaf eviction** — the baseline
vLLM, SGLang and LMCache ship. The frozen predictions are P1–P5 and the falsifiers
F1–F5; the ones this sweep can read are:

- **P4**: the gap between LRU-leaf and an offline oracle (Belady) is larger at the
  edge than in the datacenter, i.e. there is headroom for a better policy (F3 is the
  "no headroom" falsifier).
- **P5**: in the edge topologies a policy allowed to discard and recompute beats every
  policy that offloads across the link, at every tool-call duration (F5 is its
  falsifier, with the instruction to check the cost model before believing it).
- **P2**: the ranking flips with tool-call *duration*, not only with bandwidth (F2).
- **P1** (each named SOTA system loses somewhere) **cannot be read** from this sweep,
  because no named system has been reimplemented and passed the control gate (§3).

**Why a simulation.** Two of the three systems have no public code, and the project's
compute is fragmented (PACE clusters, a Jetson, a 3090, a laptop). So policies are
implemented behind one `Policy` interface in a tiered discrete-event simulator, the
simulator is calibrated and checked against a real engine (E1: it matches vLLM's
prefix cache to 0.03 points of hit rate), and real hardware is used to calibrate and
spot-check rather than to run the grid.

**What the result decides.** Phase II builds one of: an eviction/placement policy (if
there is headroom and offload is the wrong default), a footprint fix (if the small
devices cannot hold the workload at all), or nothing in this direction (if LRU is
already near-optimal).

**The specific question this sweep answers.** In which part of (device capacity × link
bandwidth × tool-call duration × concurrency) space does an *offload* policy lose to
*discard-and-recompute*, and how much headroom is there above LRU-leaf for any policy
at all?

## 2. What is simulated

**The engine** (`src/edgekv/sim/engine.py`) replays a trace of agent requests in time
order. For each request: (a) the longest already-cached prefix of its context is
found; any of those blocks not in the fast tier are fetched up and charged their move
time; (b) the uncached suffix is charged the measured prefill curve; (c) the new blocks
are inserted, evicting through the policy's `select_victim` / `place` decisions; TTFT
= (a) + (b) (+ in v2, any time the request waits for a forced write-back to leave the
device). Between requests the simulator advances wall-clock time, so tool-call stalls
are first-class events a policy can act on. There is no GPU queueing, batching or
decode: TTFT is a **lower bound** on real latency, and the quantity H1 is about.

**Topologies** (`docs/01-system-model.md`; `src/edgekv/sim/tiers.py`):

| name | tiers, fastest first | role |
|---|---|---|
| `server_only` | server HBM → server DRAM → server NVMe | **control**: the datacenter the SOTA systems were designed for |
| `edge_gpu` | edge HBM → edge DRAM → edge NVMe → **link** → server HBM → server DRAM | the autolab case: small GPU at the bench, big GPU across the network |
| `edge_cpu` | edge DRAM → edge NVMe → link → server HBM → server DRAM | CPU-only edge; swept in v1 only, semantics unsettled (`result.md` §5.4) |

**Tiers** are sized in bytes (not blocks, because KV bytes per token differ 2.3×
between comparable 7–8B models). The *fast* tier's capacity is the sweep axis
"device". The others are **assumptions, not measurements**: edge DRAM 16 GB (in
`edge_cpu` it *is* the device), edge NVMe 1 TB, server HBM 64 GB, server DRAM 512 GB,
server NVMe 4 TB, all literals in `tier_sweep.one_cell()`. The 1 TB edge NVMe turned out
to be load-bearing (the 40-session working set is 1.08 TB of unique KV, so at 40
sessions everything fits locally and offload never crosses the link); it became a sweep
axis, `--edge-nvme-bytes`, on 2026-10-12 (§5.2). The server tiers are also an idealised,
otherwise-idle spill target with no other tenants.

**Cost model** (`src/edgekv/sim/cost.py`, `tiers.py`). Every constant comes from a
`calibration/*.yaml`; a literal number in the code is a bug by rule. Prefill time is a
quadratic fit measured on an L40S (E1). Tier bandwidths come from measurements on the
laptop (edge DRAM/NVMe) and PACE (HBM↔DRAM path). Three tiers — server HBM, server
NVMe, edge HBM — have **no measurement** and use `literature_defaults.yaml`; every row
is therefore stamped `UNCALIBRATED` on those tiers. The link is a first-class resource
with its own bandwidth per direction and RTT.

**Two versions of the cost model.** The v1 grid was run under a model that, on
analysis, had three defects. The first two made offloading look cheaper than it is;
the third made it dearer:

1. link transfers divided **bytes by bits/s** (8× too cheap);
2. write-back was free and the link had no capacity — unlimited transfers shared it
   at full rate, so one policy moved 6–10 TB per run across a 75 Mb/s link whose
   capacity over the simulated span is ~1.7 TB;
3. RTT was charged per block on fetch rather than once per transfer, and per-block
   promotion ping-ponged the chain being served between tiers.

v2 fixes these (correct units, a per-direction FIFO link queue, eviction waits for its
write-back, one pipelined fetch per request, chain pinned during fetch, requests whose
KV cannot fit the device charged full prefill and counted as `blocked`). The old
arithmetic survives as `--cost-model legacy`, which regenerates the v1 rows to 1e-9
and is pinned by `tests/test_cost_model_v2.py`. `--cost-model v2_unconstrained` keeps
the corrected prices but prices each transfer alone, as an ablation of the queue.
`result.md` §3 has the full account.

**Policies** (`src/edgekv/sim/policies/`). All evict leaf-first on the radix tree of
cached prefixes (a block with cached children is never evicted; the chain being served
is pinned).

| name in rows | runner key | what it does | class |
|---|---|---|---|
| `LRU-leaf` | `lru_drop` | evict the least-recently-used leaf and **discard** it; recompute on reuse | **baseline** (what vLLM / SGLang / LMCache ship) |
| `LRU-leaf+demote` | `lru_demote` | same victim choice, but **move** it to the next tier down, crossing the link when the local tiers are full; fetch back on reuse | offload-by-default |
| `Belady-leaf (offline)` | `belady` | discard the leaf whose next use is furthest away, chosen among the 256 LRU-most leaves | drop-only **oracle**; bounds headroom |
| `LRU-leaf+demote-local` | `lru_demote_local` | demote within the edge host only (HBM → DRAM → NVMe); drop at the host boundary | candidate improvement (v2 only) |
| `LRU-leaf+cost-aware` | `lru_cost_aware` | cross the link only if the expected fetch (incl. current queue backlog) beats recomputing the prefix | candidate improvement (v2 only) |
| `stall-offload(60s)`, `(300s)` | `stall_offload_60/300` | when a session's tool call is known to exceed T, offload its device-resident KV across the link; fetch on return | offload-during-stalls mechanism, **oracle** stall lengths (v2 only) |
| `stall-offload(amortised×2[,JIT-prefetch])` | `stall_offload_amort[_nopf]` | fire only if the stall ≥ 2× the unloaded round trip; optionally prefetch just in time for the return | the most favourable form of the same mechanism (v2 only) |

The last four are **mechanism proxies**: they isolate the mechanism class each named
SOTA system depends on (offload-by-default; offload-during-stalls with and without
amortisation and prefetch). They are *not* TokenCake, CacheScout or CacheTTL, and no
result here may be attributed to a named system (§3).

## 3. Entry requirements — what was required, and what was actually met

1. **The freeze.** `docs/00-hypothesis.md` was frozen on 2026-09-29 with predictions
   written before any policy comparison ran. **Met.** The v1 grid ran 2026-09-30.
2. **The control gate.** A reimplemented SOTA policy may enter the edge sweep only
   after reproducing its paper's headline number in `server_only`
   (`docs/02-sota-matrix.md`, status column). **Not met**: every named system is still
   `todo`. Consequence: P1 and P3 are untested, and everything below is about
   mechanism classes, not named systems. The `server_only` cells still serve as the
   control for the *mechanisms* (they win there and lose at the edge).

## 4. Inputs

**Trace.** AgentX (`third_party/agentic-kv-cache/data/agentx.pkl`, 434 MB): 68,266
requests across 393 Claude Code sessions, prefix-hashed in 64-token blocks, no
cross-session sharing. A cell samples `sessions` ∈ {40, 120} sessions (4,751 / 17,622
requests) and lays their start times uniformly over an **arrival window** (7,200 s by
default; a sweep axis in §5.2). The context *shape* is a coding agent's (median input
88,768 tokens); only the timing is made autolab-like.

**Tool-call regimes** (`src/edgekv/traces/retime.py`). The tool-call duration is the
gap between one response ending and the next request arriving. Gaps above a measured
threshold (188.4 s, the p99 of per-round tool time in TraceLab) are treated as human
pauses and left alone; the rest are redrawn from a log-normal whose 10th/90th
percentiles come from the autolab literature:

| regime | p10 – p90 | source |
|---|---|---|
| `coding` | as traced (control) | — |
| `lab_fast` | 30 – 120 s | liquid handling / plate transfer (UniLabOS, LIRA) |
| `lab_mid` | 2 – 20 min | characterisation, imaging, chromatography |
| `lab_slow` | 20 min – 4 h | synthesis / reaction / overnight run |
| `lab_mixed` | 55 / 35 / 10 % of the three | — |

**Devices** are KV budgets after model weights, for Qwen2.5-7B's measured 57,344
B/token (one 64-token block = 3.67 MB):

| device | fast-tier bytes | blocks |
|---|---|---|
| `jetson_orin_8g` | 4 GB | 1,089 |
| `rtx3090_24g` | 8 GB | 2,179 |
| `jetson_agx_64g` | 40 GB | 10,899 |
| `a100_80g` | 64 GB | 17,438 |

AgentX's median chain is 1,387 blocks over the whole trace (88,768 tokens ÷ 64; the 40-session
sample in finding-01 has p50 1,552), so on the two small devices many requests
cannot fit even into an empty cache (`finding-01-infeasibility.md`).

**Links** (`calibration/link_profiles.yaml`; down = server → edge, the KV-fetch
direction):

| profile | down / up Mb/s | RTT | measured? |
|---|---|---|---|
| `constrained_10m` | 10 / 10 | 100 ms | no (field lab / cellular backhaul) |
| `campus_wan_phoenix` | 74.7 / 121.2 | 14.4 ms | **yes**, 2026-09-22, home → PACE Phoenix **over the GT VPN**; a lower bound |
| `campus_wan_ice` | 78.6 / 143.7 | 17.4 ms | **yes**, same day, → PACE ICE (v1 only) |
| `constrained_100m` | 100 / 100 | 20 ms | no (v1 only) |
| `cloud_wan` | 500 / 500 | 30 ms | no (v2 only) |
| `lan_1g` | 1,000 / 1,000 | 1 ms | no (v2 only) |
| `campus_x2` … `campus_x128` | 2–128 × the measured campus link, same asymmetry | 14.4 ms | no; faster-than-measured sweep points (2026-10-12) |
| `campus_rtt1ms` | 74.7 / 121.2 | 1 ms | no; isolates RTT from bandwidth |
| `cellular_field`, `starlink`, `broadband_business`, `vessel_vsat` | 30/5, 100/15, 300/30, 20/20 | 60, 40, 20, 600 ms | no; deployment classes from `docs/14-autolab-link-survey.md` |

**Where the hardware numbers come from.** Each row records the SHA of every file it
used (`provenance`).

| quantity | source | status |
|---|---|---|
| edge DRAM / NVMe bandwidth and latency | `calibration/thinkpad_cpu_edge.yaml`: dax's laptop (TigerLake, 15 GB, ext4 NVMe, O_DIRECT), 2026-09-14 | measured, on a laptop standing in for the edge. The NVMe rate used is the *sequential* 1.35 GB/s; the file also measured 63 MB/s for 4 KiB random reads and the choice between them was never made |
| KV bytes/token, prefill curve, HBM↔DRAM path | `calibration/pace_gpu.yaml`: PACE L40S, vLLM 0.29, 2026-09-16/17 | measured, on an L40S standing in for every GPU including the Jetsons |
| link bandwidth / RTT | `calibration/link_profiles.yaml` | two profiles measured (over the VPN), the rest placeholders |
| server HBM, server NVMe, edge HBM rates | `calibration/literature_defaults.yaml` | vendor specs; every row stamped UNCALIBRATED |
| Jetson Orin, RTX 3090 | `calibration/jetson_orin.yaml`, `rtx3090.yaml` | empty templates, nothing measured; the device names in results denote KV budgets only |
| tier capacities other than the device's | literals in `src/edgekv/analysis/tier_sweep.py` | assumed (see §2); edge NVMe swept since 2026-10-12 |

## 5. The grids that were actually run

### 5.1 v1 — 2026-09-30, `results/e2/sweep_7495112_seed{0,1,2}.jsonl`

| axis | values |
|---|---|
| topology | `server_only`, `edge_gpu`, `edge_cpu` |
| device | all four |
| link (edge topologies) | `constrained_10m`, `campus_wan_phoenix`, `campus_wan_ice`, `constrained_100m` |
| regime | all five |
| policy | `lru_drop`, `lru_demote`, `belady` |
| sessions | 40, 120 (arrival window 7,200 s) |
| seed | 0, 1, 2 (session sample and retiming draws) |

1,080 cells per seed, 3,240 rows, every cell present. Cost model v1. `results/e2/README.md`
describes the preemptions and how the pieces were merged.

### 5.2 v2 / E2b — 2026-10-11/12, `results/e2b/`

Topology `edge_cpu` was dropped (semantics unsettled) and the link set was re-spaced
to 10 / 75 / 500 / 1,000 Mb/s so the measured link sits between unmeasured brackets.
Every file below is one Slurm job; cells are unique on the full key (topology, device,
link, regime, policy, sessions, seed, cost model, prefill slowdown, KV scale, arrival
window), 4,460 in all.

| file(s) | cells | what | job(s) |
|---|---|---|---|
| `sweep_e2b-j<JOB>_seed{0,1,2}.jsonl` (9 files) | 2,700 | **main grid**: `edge_gpu` + `server_only`; `rtx3090_24g`, `jetson_agx_64g`, `a100_80g`; 4 links; 5 regimes; 6 policies (`lru_drop`, `lru_demote`, `belady`, `lru_demote_local`, `lru_cost_aware`, `stall_offload_300`); 40 + 120 sessions; 3 seeds | 13967655–63 |
| `sweep_e2b-so60_seed0.jsonl` | 100 | `stall_offload_60`, A100 + AGX, seed 0 | 13967074 |
| `sweep_e2b-amort_seed0.jsonl` | 200 | `stall_offload_amort` ± prefetch, A100 + AGX, seed 0 | 13967323 |
| `sweep_e2b-kv{1.0,0.5,0.25}_seed0.jsonl` | 160 each | `--kv-bytes-scale` (fp16 / int8 / int4 proxy), `jetson_orin_8g` + `rtx3090_24g`, measured link, 4 policies | 13967319–21 |
| `sweep_e2b-slow{3,10}_seed0.jsonl` | 240 each | `--edge-prefill-slowdown 3 / 10`, `edge_gpu`, AGX + A100, 120 sessions (an **uncalibrated** factor: no Jetson prefill measurement exists) | 13967069–70 |
| `sweep_e2b-v2unc_seed0.jsonl` | 120 | `--cost-model v2_unconstrained`, A100, `edge_gpu`, 120 sessions | 13967357 |
| `sweep_e2b-legacy_seed0.jsonl` | 60 (of 120 planned) | `--cost-model legacy`, same slice; **job crashed**, see §9 | 13967075 |
| `sweep_e2b-aw{28800,115200}-j*_seed0.jsonl` | 180 each | arrival window ×4 and ×16 at fixed regime, A100 + AGX, 120 sessions, measured link + `lan_1g` | 13968239–40 |
| `idle_kv/sweep_e2b-idle_seed{0,1,2}.jsonl` | 80 each | `lru_drop` only, all four devices, measured link, with the idle-KV columns | 13967600–02 |
| `sweep_e2b-lowedge-nvme{1000,128}-s{full,busy,tiny}-j*_seed0.jsonl` | 600 each | few edge sessions (1 / 2 / 5 / 10 / 20) × cloud spill space (`--server-hbm-bytes`/`--server-dram-bytes` 64+512 / 8+64 / 2+8 GB) × edge NVMe (1 TB / 128 GB); A100 + AGX + RTX 3090, measured link + `lan_1g`, 5 regimes, `lru_drop` + `lru_demote` + `lru_demote_local` + `stall_offload_300` | 13986440–45 |
| `sweep_e2b-fastlink-s{40,120a,120b}-j*_seed0.jsonl` | 420 + 240 + 180 | link faster than measured: `campus_x{2,4,8,16,32,128}` + `campus_rtt1ms`; A100 + AGX, 5 regimes, `lru_drop` + `lru_demote` + `lru_demote_local` + `lru_cost_aware` + `stall_offload_300` + `stall_offload_amort`, 40 + 120 sessions | 13988400–02 |
| `sweep_e2b-lowlink-j*_seed0.jsonl` | 480 | link slower than measured, survey classes: `cellular_field`, `starlink`, `broadband_business`, `vessel_vsat`; same devices, regimes, policies, sessions | 13988509 |
| `sweep_lowlink-lowedge-j14072788_seed0.jsonl` | 600 | few edge sessions (1 / 2 / 5 / 10 / 20) on the four survey-class links (`cellular_field`, `starlink`, `broadband_business`, `vessel_vsat`), A100 + AGX, `edge_gpu`, 5 regimes, `lru_drop` + `lru_demote` + `stall_offload_300`; for the per-link T2a takeaway figures | 14072788 |
| `sweep_umass-j14073011_seed0.jsonl` | 420 | the two literature-measured UMass→MGHPCC paths (`umass_campus` 95.6 Mb/s, `umass_dmz` 9.4 Gb/s; Xu et al. SC17), sessions 1–120, A100 + AGX, `edge_gpu`, 5 regimes, `lru_drop` + `lru_demote` + `stall_offload_300` | 14073011 |
| `sweep_e2b-cachescout-j{14041390,14041392,14041394}_seed0.jsonl` | 100 each | **CacheScout mechanism proxy** (`survival_drop`, `survival_local_pf`, `survival_local_nopf`, `survival_demote_pf`, + `lru_drop`), 40 sessions, A100 + AGX + RTX 3090, `edge_gpu` + `server_only`, 4 links, 5 regimes; §5b.12 | 14041390 / 92 / 94 |
| `sweep_e2b-cachescout-j{14041391,14041393,14041395}_seed0.jsonl` | 33 / 12 / 64 of 100 | same at 120 sessions; **preempted at 2 h**; resumed as 14062472–74 (2026-10-15) | 14041391 / 93 / 95 |
| `sweep_e2b-nvme{128,256,512}-j*_seed0.jsonl` | 180 each | `--edge-nvme-bytes` 128 / 256 / 512 GB (1 TB is the main grid), `edge_gpu`, A100 + AGX + RTX 3090, measured link + `lan_1g`, 5 regimes, `lru_drop` + `lru_demote` + `lru_demote_local`, 40 + 120 sessions | 13984821–23 |
| `results/e2c/sweep_e2c-v3-{none,battery_measured,battery_rich}-{spec,vllm}-j*_seed0.jsonl` | 136 each (16 files) | **model v3**: sessions 1–120 (17 values), `edge_gpu` + `edge_cpu`, `lab_mid` + `lab_slow`, measured link, `lru_drop` + `lru_demote_local`; 5 devices × 3 data footprints (+ L40S with the vLLM-profiled budget). First footprint pass superseded (`results/e2c/superseded/`) | 14031997–14032012, 14032825–37 |

The server tiers' capacity for this edge's spill is also an axis since 2026-10-12
(`--server-hbm-bytes`, `--server-dram-bytes`, defaults 64 GB / 512 GB); the server is
otherwise an idle, dedicated target. The 3,120 "default-parameter" cells quoted in `result.md` are the 2,700 main-grid cells
plus the seed-0 stall-offload variants (300) and the `jetson_orin_8g` LRU-leaf /
KV-scale-1.0 cells (120). Seeds 1–2 exist for the six main-grid policies only. Because
the runner resumes across every file in the directory, 80 of the RTX 3090 seed-0
main-grid cells live in `sweep_e2b-kv1.0_seed0.jsonl` (which ran first) rather than in
the `-j13967657` file; `e2_report` reads the directory as one set.

**Axes designed but never swept** (they appeared in earlier drafts of this file):
edge DRAM contention from the tool executor, and link availability / outages. The
`availability` and `outage_mean_s` fields of a link profile are loaded but not
modelled, so `intermittent_100m` would behave like `constrained_100m`. Request rate
was swept only at seed 0 on two devices.

## 6. Hardware and software used to run it

- **Cluster:** PACE Phoenix (Georgia Tech), Slurm, account `gts-ag117`, QOS `embers`
  (free, preemptible, 8 h cap). Jobs request one node, 24 CPUs, 120 GB, `--requeue`.
  All E2b jobs landed on `cpu-small` nodes: 24-core Intel Xeon Gold 6226 (Cascade Lake,
  2.7 GHz), 385 GB RAM. **No GPU is involved** — the sweep is pure discrete-event
  simulation; GPUs were used only earlier, for calibration (E1, L40S).
- **Software:** the repo's `.venv` (built by `scripts/bootstrap.sh`), CPython 3.11.11;
  numpy 2.4.6, pandas 3.0.6, matplotlib 3.11.2, PyYAML 6.0.3 at the time of the run
  (`pyproject.toml` pins only lower bounds). Simulator at git `7495112` for v1
  (byte-identical back to `ca50692`) and the `e2-analysis-cost-model` branch for v2;
  each row records its own `git_sha`.
- **Job scripts:** `scripts/remote/pace/e2_sweep.sbatch` (v1, one seed per job, no
  resume) and `e2b_sweep.sbatch` (v2, one device × seed slice per job, **resume mode**:
  append and skip cells already present, one output file per job). Parallelism is a
  process pool of 23 workers over cells.
- **Cost:** v1 ≈ 348 core-hours (demote cells took 246 s / 2,100 s at 40 / 120
  sessions). v2 ≈ 290 core-hours over 32 jobs, each 5–45 min of wall time; the
  corrected engine is ~3.5× faster per demote cell than v1.

## 7. What was collected — the row schema

One JSON row per cell, written by `src/edgekv/analysis/tier_sweep.py`. Identity
fields: `topology, device, device_bytes, device_blocks, block_size, kv_bytes_per_token,
link, regime, policy, sessions, seed, model, cost_model, edge_prefill_slowdown,
kv_bytes_scale, arrival_window_s, oracle_stalls, git_sha, wall_s, provenance`
(calibration files + SHAs + UNCALIBRATED tiers). Metrics from `engine.py`:

| field | meaning |
|---|---|
| `n_requests`, `hit_rate` | referenced blocks found in *any* tier ÷ referenced blocks. Comparable only among drop-only policies: for offload policies a "hit" in server DRAM still has to be fetched |
| `ttft_mean`, `ttft_p50`, `ttft_p95`, `ttft_p99` | per-request fetch + prefill (+ evict wait), seconds |
| `blocked` | requests whose chain cannot fit the fast tier at all (charged full prefill) |
| `recompute_seconds`, `recomputed_tokens` | prefill cost of misses |
| `transfer_seconds`, `promotions`, `promoted_bytes` | cost of fetching resident-but-slow blocks |
| `evict_wait_seconds`, `demote_seconds`, `link_demote_seconds`, `demotions`, `evictions` | write-back cost and counts (v2) |
| `link_bytes`, `link_up_bytes`, `link_down_bytes`, `link_busy_up_s`, `link_busy_down_s`, `link_queue_wait_seconds`, `link_backlog_max_s` | link traffic, occupancy, queueing (v2) |
| `stall_held_bs_<bucket>`, `stall_demand_bs_<bucket>` | KV byte-seconds held through / demanded during tool stalls, bucketed <10 s, 10 s–5 min, 5 min–1 h, >1 h (idle-KV characterisation) |
| `sim_span_s`, `fast_capacity_bytes` | simulated wall-clock span; device capacity |
| `idle_hbm_byte_seconds` | in v1 rows **mis-defined** (whole fast tier × LLM-call time) — do not use; in v2 rows it is the sum of `stall_held_bs_*` |

## 8. Why the analysis asks what it asks

`src/edgekv/analysis/e2_report.py` produces every table and figure in `figures/` from
the rows; nothing in `result.md` is typed by hand. Every figure carries a plain-English
title, a subtitle stating what is plotted, under which conditions and in which units, a
legend naming each series, and labelled axes, so it can be read without its caption.
The scenario itself is drawn in `docs/figures/edgekv-scenario.svg`. Reproduce:

```bash
python -m edgekv.analysis.e2_report --rows results/e2 --out experiments/E2-tier-sweep/figures --tag v1
python -m edgekv.analysis.e2_report --rows results/e2b results/e2b/idle_kv \
    --out experiments/E2-tier-sweep/figures --tag v2 --cost-model v2
```

Each analysis maps to one of the TA's three questions or to a frozen prediction:

| question | analysis | outputs |
|---|---|---|
| What does the baseline deliver? | LRU-leaf hit rate and TTFT per device × regime × sessions, with seed range | `baseline_v*.csv`, `fig1_baseline_regime_*` |
| Is there headroom (P4 / F3)? | Belady-leaf minus LRU-leaf hit rate, per device and regime | `fig2_gap_to_oracle_*` |
| Where does offload lose (P5 / F5, P2 / F2)? | the **phase diagram**: per policy, each (link × regime × device) cell classed *loses* / *same* / *beats* LRU-leaf by mean TTFT. A policy *loses* only if its TTFT exceeds LRU-leaf's **in every seed** (policy min > LRU max), *beats* only if below in every seed | `verdicts_v*.csv`, `verdict_counts_v*.csv`, `fig3_phase_<policy>_<topology>_<sessions>_*` |
| Where does the time go? | TTFT decomposed into recompute / transfer / evict-wait seconds | `fig4_cost_decomp_<regime>_*` |
| Is it capacity, not policy (F4)? | blocked fraction per device; KV-scale sensitivity | `fig5_infeasibility_*`, `fig8_sens_kv_scale_v2` |
| What resource do stall-aware policies target? | KV byte-seconds held through stalls, by stall-length bucket, LRU-leaf only | `fig6_idle_kv_<topology>_v2` |
| Do the candidates recover the best of both? | every policy at one link, all devices and regimes; candidate summaries per topology | `fig9_headline_<link>_<sessions>_v2`, `candidates_*_v2.csv` |
| How much of the result is the model fix? | the same slice under `legacy`, `v2_unconstrained`, `v2` | `ablation_cost_model_a100_80g_v2.csv` |
| Is the edge GPU's speed decisive? | ranking under ×3 / ×10 slower edge prefill | `fig7_sens_prefill_jetson_agx_64g_v2` |
| Is it tool-call duration or request rate (F-3's confound)? | LRU-leaf and offload at 4× / 16× wider arrival windows | `result.md` §5b.7 |
| Where on the link axis does offloading start to pay, and where do real labs sit? | every link-crossing policy vs LRU-leaf against upload bandwidth from 5 Mb/s to 15.5 Gb/s, deployment classes marked | `fig12_link_speed_v2`, `link_speed_v2.csv`, `result.md` §5b.10, `docs/14-autolab-link-survey.md` |
| What happens with few edge sessions and a busy cloud? | baseline, offload, local spill and stall-offload vs 1–120 sessions; cloud modelled as spill space | `fig11_low_edge_busy_cloud_v2`, `low_edge_v2.csv`, `result.md` §5b.9 |
| Where does contention really start, once the instrument data and the real vLLM budget are counted? | LRU hit rate / TTFT vs sessions 1–120 per device, footprint and KV-budget source; local spill ratio; thresholds | `contention_threshold.py` | `fig13_contention_threshold_v3.png`, `contention_threshold_v3.csv`, `contention_curves_v3.csv` (§5b.11) |
| Does the assumed edge storage decide the result? | offload and local spill vs LRU-leaf at 128 GB – 1 TB of edge NVMe; link bytes | `fig10_sens_edge_nvme_v2`, `nvme_sensitivity_v2.csv`, `result.md` §5b.8 |
| link accounting | bytes and utilisation per link | `link_bytes_by_link_v*.csv`, `link_utilisation_a100_80g_v2.csv` |

Hit rate is reported but never used to rank policies across classes, for the reason in
§7. Every comparison between policies uses the all-seeds rule, because the measured
seed spread (median 0.67 pt, max 2.4 pt of hit rate) is far above the simulator's
0.03-pt fidelity floor.

## 9. Known failures and data-quality notes

- **Shared-append corruption (2026-10-11).** The first E2b main-grid attempt had three
  jobs appending to one file per seed on `/storage/project`. Appends from different
  nodes are not atomic there: dozens of unparseable lines and some spliced rows that
  still parse. Quarantined in `results/e2b/corrupt-shared-append/` (README inside);
  the main grid was rerun with one file per job. Jobs 13967060–68 are that attempt.
- **Infeasible-request rule added mid-run.** Six small-device jobs (RTX 3090 main grid
  and the KV-scale set) were cancelled and resubmitted after the engine was changed to
  charge requests that cannot fit the device at full prefill (commit `cb0f4a2`); the
  partial rows were deleted.
- **Legacy ablation job crashed** (13967075, `results/raw/pace/slurm-13967075.out`):
  a worker raised `KeyError` in `radix.touch` and the process pool aborted after 60 of
  120 cells. The log does not say which cell failed. The rows that exist are
  `LRU-leaf+demote`, `+demote-local` and `+cost-aware` (20 each, all four links, five
  regimes, 120 sessions); **no `lru_drop`, `belady` or `stall_offload_300` rows exist
  under `legacy` in `results/e2b/`**. The ablation table uses only the `LRU-leaf+demote`
  legacy rows, which are complete, and the legacy reproduction of `lru_drop` /
  `lru_demote` at 40 sessions is covered by the pinned test instead. Running the v2-only
  policies in legacy mode was never a supported combination. (Recorded on 2026-10-12;
  the progress log lists the job but not the failure.)
- **v1 preemptions.** Four preemptions on 2026-09-30; nothing lost; `results/e2/README.md`.
- **v1 `blocked` > 0 on devices that should never block** was a `_make_room` budget
  bug, fixed in v2.
- **`edge_cpu`** rows (v1) are reported but not interpreted (`result.md` §5.4).
- **UNCALIBRATED tiers** on every row (server HBM, server NVMe, edge HBM). The link and
  prefill dominate the costs here, but the stamp is deliberate.

## 10. Limitations that bound every claim

`result.md` §7 is the full list. The ones a reader must carry:

- the trace is a coding agent's in shape; only the timing is autolab;
- no named SOTA system is implemented, so nothing here is about TokenCake, CacheScout
  or CacheTTL by name;
- the *magnitude* of offload's collapse under v2 depends on eviction waiting for
  write-back and on the 2 h arrival burst; the *direction* at ≤ 10 Mb/s holds under
  every cost model, and at the measured link it holds whenever the link is treated as a
  shared resource;
- links were measured over a VPN (a lower bound on bandwidth); edge prefill uses an
  L40S fit (no Jetson calibration); edge DRAM/NVMe rates are a laptop's; TTFT has no
  queueing or decode;
- every tier capacity except the device's is assumed, and the assumed 1 TB of edge NVMe
  decides whether the 40-session working set (1.08 TB) crosses the link at all;
- three seeds, and request rate swept at one seed on two devices.

## 11. Rerunning or extending it

```bash
# smoke test, local (~1 min)
python -m edgekv.analysis.tier_sweep --dry-run
python -m edgekv.analysis.tier_sweep --out /tmp/smoke --out-tag smoke --jobs 1 \
    --topologies edge_gpu --devices a100_80g --links campus_wan_phoenix --regimes coding \
    --policies lru_drop,lru_demote --sessions 40

# one E2b slice on PACE (one device and one session list per job; '+' joins list values)
sbatch --export=ALL,SEED=0,DEVICES=a100_80g,SESSIONS=40+120 scripts/remote/pace/e2b_sweep.sbatch
```

Rules that bite: the runner **resumes** by globbing `sweep_*_seed<N>*.jsonl` in `--out`,
so never let two jobs write one file and never leave corrupt files in the directory;
`sbatch --export` splits on commas, hence the `+`; `pkill -f <pattern>` matches the
shell that runs it. Any new policy must be added to `POLICIES` in `tier_sweep.py`, and
any new parameter that changes the simulated system must be added to `CELL_KEY` or
resume will skip cells it should run.

---

## 12. Design notes from before the run (retained)

These are the considerations that shaped the axes. They are kept because a reader
should be able to see what was decided and why, not only what was run.

**Capacity is a ratio, not a number (F-2's requirement).** F-2 measured the miss-ratio
curve and found the knee moves with concurrency: ~20,000 blocks at 40 sessions,
~30,000 at 120. "Contended" is `working_set / capacity`, and the working set grows
with live sessions. An edge node serving one laboratory has fewer concurrent sessions
than a multi-tenant server but far less memory; which effect dominates is the
question, so capacity and session count are swept **jointly**. Capacities are stated
as real devices and always name the model: E1 measured Qwen2.5-7B at 57,344 B/token
against Llama-3.1-8B's config-derived 131,072, a 2.3× spread between two comparable
7–8B models. Under either model the small edge devices sit well below F-2's knee.

**Request rate must be an explicit axis (F-3's requirement).** Retiming changes the
system-wide request rate as a side effect of holding request count fixed while
stretching wall-clock, and concurrency matching only partly controls it: a session
inside a four-hour gap is live without competing for cache. Until request rate is a
first-class axis, no conclusion may be stated over "tool-call duration as such". This
was done in E2b (§5.2, arrival-window sweep) and is what allowed Result entry 2 in the
hypothesis file.

**What E0 implied for the design.** Upstream's own `server_only` results on the coding
trace (`experiments/E0-replication`): LRU-leaf hits 93.9 % at 20k blocks and 95.8 % at
50k, and every agentic variant is at or below it (best alternative −4.5 % at 20k). So
the sweep had to run at capacities where something is actually contended, picked from
the measured working set rather than round numbers. Also from E0: gaps under 10 s
account for 33.1 % of recompute and gaps over an hour for 5.8 %, on the coding trace;
the retiming moves the bulk of tool calls from the first bucket into the last, so
regenerating that table per regime is the cleanest single test of P2's workload half
(done as F-3 / M2 before the sweep).

**Axes planned and not run** — edge DRAM contention (tool executor taking 0–80 % of
edge DRAM, an A1 test) and link availability (an axis no system in the SOTA matrix
handles) — remain open; see §5.2.
