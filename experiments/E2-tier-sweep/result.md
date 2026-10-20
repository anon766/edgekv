# E2 — Tier sweep: baseline, inefficiencies, and the cost-model correction

**Status (2026-10-12): analysis of the committed 2026-09-30 grid (3,240 rows, "v1") is
§5; the corrected cost model ("v2") rerun ("E2b", 3,120 default cells + sensitivities)
is §5b. Read §6 for what is established and what is not.**

Written for someone who joined this morning. Vocabulary: `docs/09-glossary.md`.

## 1. Why we ran this

**The project.** An "agent" (a language model that plans, calls tools, and reads the
results) running an autonomous chemistry lab keeps a long conversation context. Serving
it needs that context's key/value (KV) cache in GPU memory; every token not cached must
be re-computed ("prefill"). Published agent-aware cache managers (TokenCake, CacheScout,
CacheTTL) assume a datacenter: a big GPU, fast local memory to spill into, and tool calls
that last seconds. We are testing whether those assumptions break at the edge — a small
GPU next to the instruments, a big GPU across a bandwidth-limited link, and tool calls
that last minutes to hours — and what to build instead.

**The specific question.** In which part of (device capacity × link bandwidth × tool-call
duration) space does an *offload* policy (spill evicted KV down the memory hierarchy and
across the link, fetch it back on use) lose to the plain *discard-and-recompute*
baseline (LRU-leaf, which is what vLLM, SGLang, LMCache ship)? And how much headroom is
there above LRU-leaf for any smarter policy at all? The decision this informs is what
Phase II builds: an eviction/placement policy (if there is headroom and offload is the
wrong default), a capacity fix (if the small devices cannot hold the workload at all), or
nothing (if LRU is already near-optimal).

**Where it sits.** This is Phase I's deliverable experiment. The hypothesis was frozen
on 2026-09-29 (`docs/00-hypothesis.md`); this experiment reads P4 and P5 off the grid and
**cannot read P1**, because no named SOTA system is reimplemented yet (the control gate in
`docs/02-sota-matrix.md` is unmet). That limitation is stated again in §6.

## 2. Inputs

**Data**

| Source | What it is | Size | License | Integrity |
|---|---|---|---|---|
| AgentX (`third_party/agentic-kv-cache/data/agentx.pkl`) | 68,266 requests / 393 Claude Code sessions, block hashes at 64 tokens, session-local hashing (no cross-session sharing) | 434 MB | upstream MIT (code); trace per upstream | `data/manifest.yaml` |
| `calibration/pace_gpu.yaml` | Measured on an L40S, 2026-09-16/17: Qwen2.5-7B KV = 57,344 B/token; prefill quadratic fit; HBM↔DRAM 27 GB/s | — | ours | sha in each row's `provenance` |
| `calibration/thinkpad_cpu_edge.yaml` | Measured laptop DRAM/NVMe rates (edge tiers) | — | ours | ditto |
| `calibration/link_profiles.yaml` | `campus_wan_phoenix` 74.7 Mb/s down / 121 Mb/s up / 14.4 ms RTT and `campus_wan_ice` 78.6 / 144 / 17.4 ms, **measured over the GT VPN** (lower bound); `constrained_10m`, `constrained_100m`, `cloud_wan`, `lan_1g` are **unmeasured sweep points** | — | ours | ditto |
| `calibration/literature_defaults.yaml` | server HBM, server NVMe and edge HBM tier rates — **not measured**; every row is therefore marked `UNCALIBRATED: server_hbm[,…]` | — | — | — |

AgentX is a *coding-agent* trace. The "lab" regimes are produced by rescaling its
tool-call gaps (`edgekv.traces.retime`, F-3), so the context *shape* is a coding agent's
(median input 88,768 tokens); only the timing is autolab-like. `labgen`'s own trace
(E3) builds no context and cannot be used yet.

**Code**

| Path | Role | Version |
|---|---|---|
| `src/edgekv/sim/{tiers,cost,radix,engine}.py` | tiered discrete-event simulator | v1 rows: `7495112` (simulator byte-identical back to `ca50692`); v2: this branch |
| `src/edgekv/sim/policies/{lru_leaf,belady,edge_aware}.py` | policies | ditto |
| `src/edgekv/analysis/tier_sweep.py` | the sweep driver; one JSON row per cell | ditto |
| `src/edgekv/analysis/e2_report.py` | **every table and figure in this file** | this branch |
| `scripts/remote/pace/e2_sweep.sbatch`, `e2b_sweep.sbatch` | PACE job scripts (v1, v2) | ditto |

**Configuration (v1 grid, `results/e2/sweep_7495112_seed{0,1,2}.jsonl`)**

| Axis | Values |
|---|---|
| topology | `server_only` (control), `edge_gpu`, `edge_cpu` |
| device (KV budget after weights, Qwen2.5-7B) | Jetson Orin 8 GB (4 GB → 1,089 blocks), RTX 3090 (8 GB → 2,179), Jetson AGX Orin 64 GB (40 GB → 10,899), A100 80 GB (64 GB → 17,438) |
| link (edge topologies only) | `constrained_10m`, `campus_wan_phoenix`, `campus_wan_ice`, `constrained_100m` |
| tool-call regime | `coding` (as traced), `lab_fast` (30–120 s), `lab_mid` (2–20 min), `lab_slow` (20 min–4 h), `lab_mixed` (55/35/10 % mix) |
| policy | `LRU-leaf` (drop), `LRU-leaf+demote` (spill down the hierarchy, across the link when local tiers are full), `Belady-leaf (offline)` (drop-only oracle over the 256 LRU-most leaves) |
| sessions | 40 (4,751 requests), 120 (17,622 requests); arrival window 7,200 s |
| seeds | 0, 1, 2 (session sample + retiming draws) |
| other tiers (fixed) | edge DRAM 16 GB, edge NVMe 1 TB, server HBM 64 GB, server DRAM 512 GB, server NVMe 4 TB — **assumed**: literals in `tier_sweep.one_cell()`, not calibration constants and not measured on any edge device. Edge NVMe became a sweep axis on 2026-10-12 (§5b.8) |

Cells: 1,080 per seed, 3,240 total. Each row records all of the above plus the
calibration SHAs (`provenance`), so a number can always be traced to its inputs.

## 3. What we did

**v1 (2026-09-30, rows committed; analysed here for the first time).** Replayed the
events through `Engine` under each policy. Per request: (a) the resident prefix is
found; blocks not in the fast tier are promoted and charged `move_time`; (b) the
missing suffix is charged the measured prefill curve; (c) the new blocks are inserted,
evicting through the policy's `select_victim`/`place` decisions; TTFT = (a)+(b). This
is **policy evaluation** and ran after the freeze.

**What the v1 analysis found about the model itself (2026-10-11), before any verdict:**

1. `Link.transfer_time` divided **bytes** by a **bits/s** bandwidth, so every link
   transfer was priced **8× too cheap**. The `constrained_10m` cells therefore model a
   link of ~80 Mb/s — i.e. roughly the *measured* campus link — and the three
   "75–100 Mb/s" columns model ~600–800 Mb/s.
2. `radix._make_room` discarded the time `demote()` returned: **write-back was free**,
   and nothing tracked when the link was busy, so an unbounded number of transfers
   shared it at full rate. `LRU-leaf+demote` moved **6.3–10.4 TB** per 120-session run
   across a link whose total upstream capacity over the 154 h simulated span (120
   sessions, `coding`; 53–55 h at 40 sessions) is ~8 TB at the measured 121 Mb/s — and
   the v1 arithmetic priced each byte 8× too cheaply. (Corrected 2026-10-13: an earlier
   version of this line said "~52 h" and "~1.7 TB", the 40-session span under the
   8×-cheap units.)
3. RTT was charged per 3.67 MB block on fetch (pessimistic), and per-block promotion
   called `_make_room` after each block, which ping-ponged the chain being served
   between tiers (4.6 M demotions and 2.2 M promotions in a 40-session cell where the
   corrected engine does 1.0 M and 0.26 M). `bandwidth_up_bps` was loaded but unused.
4. `idle_hbm_byte_seconds` multiplied the *whole* fast tier by the *LLM call* time; it
   measured neither of the things its name promises.
5. Edge prefill used the L40S fit even for a Jetson (no Jetson calibration exists).

Items 1 and 2 bias **in favour of offload**; item 3 biases against it. §5 is read with
that in mind and §5b replaces it. **v2** fixes 1–4 (`docs/13-progress-2026-10-11.md`
lists the changes; `--cost-model legacy` reproduces the v1 rows to 1e-9 and is pinned as
`tests/test_cost_model_v2.py::test_legacy_mode_reproduces_the_committed_e2_grid`) and
makes 5 a sensitivity axis (`--edge-prefill-slowdown`).

**The rule for "loses to LRU"** (the definition `docs/11-handoff-e2-sweep.md` asked us to
fix before drawing anything): a policy *loses* in a cell if its mean TTFT exceeds
LRU-leaf's **in every seed** (policy min > LRU max), *beats* if it is lower in every
seed, otherwise *same*. Hit rate is reported but never ranked across policies, because
a "hit" in server DRAM still has to be fetched.

## 4. Metrics

- **Block hit rate** — referenced blocks found resident in *any* tier ÷ referenced
  blocks. Comparable only among drop-only policies (LRU-leaf, Belady-leaf). For
  `+demote` it is ~96 % everywhere because its bottom tier is 512 GB–4 TB.
- **Mean / p95 TTFT (s)** — per request: fetch time for the resident prefix + prefill
  time for the rest (+ in v2, time waiting for forced write-backs to leave). No queueing
  for the GPU, no decode: a *lower bound* on real latency, and the quantity the
  hypothesis is about.
- **blocked fraction** — requests whose KV cannot fit the device even when empty
  (finding-01). Such requests pay full prefill every time and are not a policy question.
- **recompute / transfer / evict-wait seconds** — the TTFT decomposition, summed over
  requests. Where the time goes is the diagnosis.
- **link bytes** — bytes crossing the edge/server boundary. The quantity the server-only
  literature never has to report.
- **Gap to Belady** — Belady-leaf (offline, drop-only, 256-candidate sample) minus
  LRU-leaf. It bounds what any *drop-only* policy with perfect foresight could gain and
  is the headroom criterion F3 in the hypothesis turns on.

## 5. Results — v1 grid (old cost model)

Reproduce: `python -m edgekv.analysis.e2_report --rows results/e2 --out experiments/E2-tier-sweep/figures --tag v1`.
Tables: `figures/{baseline,cells,verdicts,verdict_counts,link_bytes_by_link}_v1.csv`.

### 5.1 Baseline: what plain LRU-leaf delivers (`fig1_baseline_regime_v1.png`, `baseline_v1.csv`)

`server_only`, 120 sessions, mean over 3 seeds:

| device | metric | coding | lab_fast | lab_mid | lab_slow | lab_mixed |
|---|---|---|---|---|---|---|
| A100 80 GB | hit rate | 79.1 % | 52.3 % | 44.3 % | 41.8 % | 69.0 % |
| | mean TTFT | 4.3 s | 10.3 s | 12.4 s | 12.9 s | 6.5 s |
| | p95 TTFT | 31 s | 58 s | 63 s | 64 s | 44 s |
| Jetson AGX Orin 64 GB | hit rate | 68.3 % | 46.6 % | 36.3 % | 35.2 % | 57.8 % |
| | mean TTFT | 6.7 s | 11.7 s | 14.3 s | 14.5 s | 9.1 s |
| RTX 3090 24 GB | hit rate | 35.7 % | 23.0 % | 19.1 % | 19.6 % | 27.1 % |
| | mean TTFT | 13.7 s | 16.9 s | 18.1 s | 18.0 s | 16.0 s |
| | blocked | 23.8 % | 23.8 % | 23.8 % | 23.8 % | 23.8 % |
| Jetson Orin 8 GB | hit rate | 22.3 % | 14.6 % | 12.9 % | 13.4 % | 17.4 % |
| | mean TTFT | 16.4 s | 18.5 s | 19.1 s | 19.1 s | 17.9 s |
| | blocked | 56.6 % | 56.6 % | 56.6 % | 56.6 % | 56.6 % |

Two baseline facts. **(i) Tool-call duration alone halves the hit rate** on the large
devices (79 → 42 % on the A100, coding → lab_slow) and **triples mean TTFT** (4.3 →
12.9 s). The trace, the capacity and the request count are identical across those
columns; only the gaps between a response and the next request were rescaled. **(ii) The
two small devices are capacity-bound before any policy acts**: 24 % (RTX 3090) and 57 %
(Jetson Orin 8 GB) of requests at 120 sessions do not fit the device at all
(`fig5_infeasibility_v1.png`; 31 % and 69 % at 40 sessions — the share depends on which
sessions were sampled, not on the policy). Their hit rate barely responds to the regime
because most of their traffic is infeasible rather than evicted.

Seed spread (feasible devices, all cells): hit-rate range over 3 seeds median 0.69 pt,
p90 2.1 pt, max 3.5 pt; mean-TTFT relative range median 7 %, p90 18 %. Both are far above
the 0.1-pt simulator floor (M4), so **every comparison below uses the all-seeds rule**.

### 5.2 Inefficiency A — recompute grows with tool-call duration, and so does the headroom (`fig2_gap_to_oracle_v1.png`)

`server_only`, 120 sessions:

| device | | coding | lab_fast | lab_mid | lab_slow | lab_mixed |
|---|---|---|---|---|---|---|
| A100 | Belady − LRU hit rate (pt) | 8.3 | 15.2 | 17.9 | 18.4 | 11.5 |
| | LRU TTFT ÷ Belady TTFT | 1.83 | 1.54 | 1.54 | 1.53 | 1.69 |
| Jetson AGX | Belady − LRU hit rate (pt) | 11.4 | 12.5 | 15.6 | 15.4 | 14.0 |
| | LRU TTFT ÷ Belady TTFT | 1.66 | 1.35 | 1.37 | 1.36 | 1.57 |
| RTX 3090 / Orin 8 GB | Belady − LRU (pt) | 1.5 / 0.2 | 1.1 / 0.2 | 1.0 / 0.2 | 0.9 / 0.2 | 1.4 / 0.2 |

On the feasible devices LRU-leaf leaves **8–18 points of hit rate** and **35–83 % of
TTFT** on the table relative to a drop-only oracle, and the hit-rate gap **widens with
tool-call duration** (A100: 8.3 pt at coding → 18.4 pt at lab_slow). On the infeasible
devices the gap is ≤ 1.5 pt: there is nothing for an eviction policy to win there.
This is prediction **P4** read directionally: headroom is larger in the autolab regime
than in the coding regime, on devices where the request fits. Falsification criterion
**F3** (gap < ~1 pt → redirect Phase II away from eviction) is **met on the two small
devices and not met on the two large ones** — the two device classes need different
Phase II answers. Caveat: Belady-leaf samples 256 LRU-most leaves, so it is a lower
bound on the true oracle; the headroom is at least this large.

### 5.3 Inefficiency B — offload is link-oblivious, and it inverts at the slow link (`fig3_phase_LRU-leaf_demote_edge_gpu_120s_v1.png`, `fig4_cost_decomp_*_v1.png`)

Three observations from the `LRU-leaf+demote` rows, all `edge_gpu`:

1. **The policy ships the same bytes regardless of the link.** Link bytes per
   120-session run on the A100 are 7.13 TB (coding), 6.34 (lab_fast), 7.53 (lab_mid),
   7.28 (lab_slow), 10.42 (lab_mixed) — **identical to the byte across all four link
   profiles** (`link_bytes_by_link_v1.csv`). Nothing in the policy consults the link; it
   only shows up in the bill.
2. **At the slowest link it loses to plain LRU-leaf in every seed, on every device and
   regime at 120 sessions** (mean-TTFT ratio, `verdicts_v1.csv`):

   | device | coding | lab_fast | lab_mid | lab_slow | lab_mixed |
   |---|---|---|---|---|---|
   | A100 80 GB | 3.92× ▼ | 1.43× ▼ | 1.56× ▼ | 1.44× ▼ | 4.48× ▼ |
   | Jetson AGX 64 GB | 2.37× ▼ | 1.38× ▼ | 1.30× ▼ | 1.20× = | 3.45× ▼ |

   At the three faster profiles it *beats* LRU-leaf by 2–2.5× in the lab regimes and is
   within noise (0.85–1.04×) in `coding` and `lab_mixed` on the A100. In `server_only`
   (offload into local DRAM at 27 GB/s) it beats LRU-leaf by 7–17× everywhere — the
   datacenter assumption working as the literature says it does. Verdict counts, edge
   topologies, all cells: beats 131, loses 19, same 10 — **the losing region is
   non-empty and is the slow-link column**.
3. **Where the time goes flips** (`fig4_cost_decomp_a100_80g_lab_mid_v1.png`, 120
   sessions): LRU-leaf's 12.4 s is all prefill; `+demote` at the "75 Mb/s" profile is
   0.5 s prefill + 5.0 s fetch; at the "10 Mb/s" profile it is 0.5 s prefill + 18.8 s
   fetch. Fetching the prefix back costs more than recomputing it once the link is slow
   enough — M1's 40× gap, showing up as latency.

**Remember the units bug when reading the columns**: the "10 Mb/s" column is the one
that actually models a ~80 Mb/s link, i.e. the *measured* campus path. Read correctly,
v1 says: *at the measured link, offload-by-default loses to discard-and-recompute by
1.2–4.5× in mean TTFT at 120 sessions*, and the "beats" columns describe links we do not
have (0.6–0.8 Gb/s). That is prediction **P5** holding where it was predicted to, with
the magnitude awaiting v2.

At 40 sessions the ratios are 0.28–1.20× in every column: the A100 then holds nearly the
whole working set (hit 93 %), few blocks reach the link, and offload is nearly free. The
inversion is a **contention** phenomenon, not a link-only one — consistent with F-2's
"capacity is a ratio" finding.

### 5.4 `edge_cpu` rows

Reported but not interpreted: in this topology the edge has no GPU, yet recompute is
priced on the server GPU and the edge DRAM is the fast tier, so what "prefill at the
edge" means is undefined. Its demote verdicts are numerically identical to `edge_gpu`'s
(same 131/19/10 split), which says the result is driven by the link and the capacity,
not by the tier names. Settle the topology's semantics before using it.

## 5b. Results — v2 grid (corrected cost model, E2b)

Reproduce: `python -m edgekv.analysis.e2_report --rows results/e2b results/e2b/idle_kv --out experiments/E2-tier-sweep/figures --tag v2 --cost-model v2`.
Rows: `results/e2b/sweep_e2b-j<JOBID>_seed<N>.jsonl` (main grid: `edge_gpu` +
`server_only`, devices RTX 3090 / Jetson AGX / A100, links 10 Mb/s / 75 Mb/s measured /
500 Mb/s / 1 Gb/s, 5 regimes, 6 policies, 40 + 120 sessions, 3 seeds — 3,120 default
cells, every expected cell present, 0 unparseable rows) plus single-seed sensitivity
files (`-slow3`, `-slow10`, `-kv*`, `-so60`, `-amort`, `-legacy`, `-v2unc`) and
`idle_kv/` (LRU-leaf, 3 seeds, retained-idle-KV metric). Seed spread is smaller than
v1's: hit-rate range median 0.0 pt, p90 1.8 pt; mean-TTFT relative range median 2 %.

**Operational note.** The first main-grid run wrote three jobs into one file per seed;
appends from different nodes are not atomic on `/storage/project` and the files were
corrupted (quarantined with a README in `results/e2b/corrupt-shared-append/`). The
grid was rerun with one file per job. Nothing from the corrupted files is used.

### 5b.1 Headline: every policy at the measured link (`fig9_headline_campus_wan_phoenix_120s_v2.png`)

Mean TTFT (s), 120 sessions, `edge_gpu`, 75 Mb/s measured link, 3-seed means
(the four stall-offload variants: fixed 300 s / 60 s threshold; "amortised" = fire only
if the oracle stall ≥ 2× the unloaded round trip; "+JIT" = oracle just-in-time prefetch):

| policy | A100: coding | lab_fast | lab_mid | lab_slow | lab_mixed | Jetson AGX: coding | lab_slow |
|---|---|---|---|---|---|---|---|
| LRU-leaf (drop + recompute) | 4.3 | 10.3 | 12.4 | 12.9 | 6.5 | 6.7 | 14.5 |
| Belady-leaf (offline, drop) | 2.4 | 6.7 | 8.0 | 8.5 | 3.9 | 4.0 | 10.7 |
| **LRU + demote-local** | **1.0** | **2.1** | **2.4** | **2.5** | **1.4** | **1.3** | **2.7** |
| **LRU + cost-aware** | **1.0** | **2.1** | **2.4** | **2.5** | **1.4** | **1.3** | **2.7** |
| LRU + demote (offload) | 45,925 | 44,790 | 20,779 | 91 | 13,106 | 47,139 | 94 |
| stall-offload(300 s) | 484 | 597 | 351,743 | 389,638 | 77,881 | 500 | 375,966 |
| stall-offload(60 s) | 9,534 | 351,301 | 1,114,443 | 424,743 | 712,178 | 10,407 | 398,280 |
| stall-offload(amortised) | 15.7 | 19.5 | 569 | 54,217 | 1,206 | 16.6 | 33,567 |
| stall-offload(amortised, JIT prefetch) | 15.2 | 19.1 | 566 | 54,190 | 1,202 | 16.0 | 33,543 |

p95 TTFT tells the same story (`cells_v2.csv`): LRU-leaf 31–65 s; demote-local /
cost-aware **6–9 s**; offload 569–112,909 s; amortised stall-offload 32–572,000 s.

### 5b.2 Verdicts over the whole edge grid (`verdict_counts_v2.csv`, `candidates_summary_edge_gpu_v2.csv`)

`edge_gpu`, 3-seed cells, all devices × links × regimes; ratio = policy mean TTFT ÷
LRU-leaf mean TTFT; "loses"/"beats" = in every seed:

| policy | sessions | beats | same | loses | ratio median (min–max) |
|---|---|---|---|---|---|
| LRU + demote-local | 40 / 120 | 60 / 60 | 0 / 0 | 0 / 0 | 0.21 (0.18–0.88) |
| LRU + cost-aware | 40 / 120 | 60 / 60 | 0 / 0 | 0 / 0 | 0.23 (0.18–0.99) |
| Belady-leaf (offline) | 40 / 120 | 56 / 60 | 4 / 0 | 0 / 0 | 0.66 (0.44–1.00) |
| LRU + demote (offload) | 40 / 120 | 55 / **4** | 0 / 5 | 5 / **51** | 0.98 (0.18–219,662) |
| stall-offload(300 s) | 40 / 120 | 0 / 0 | 4 / 0 | 56 / 60 | 83 (1.01–900,730) |
| stall-offload(60 s) (seed 0) | both | 0 | 0 | 80 | 6,232 (1.75–1.35 M) |
| stall-offload(amortised) (seed 0) | both | 0 | 0 | 80 | 4.5 (1.3–4,204) |
| stall-offload(amortised, JIT) (seed 0) | both | 8 | 1 | 71 | 3.4 (0.69–4,202) |

The two candidates beat LRU-leaf in **all 120 three-seed cells**, by 4–5× on the
feasible devices and 1.2× on the RTX 3090 (where 24 % of requests are infeasible and
untouched by any policy). They are identical in every default cell: cost-aware never
crosses the link, because at these prefill speeds re-prefilling a prefix is cheaper
than fetching it even at 1 Gb/s (a 5.5 GB prefix: 44 s to fetch, 15 s to prefill).

### 5b.3 The offload phase diagram (`fig3_phase_LRU-leaf_demote_edge_gpu_120s_v2.png`)

Offload ÷ LRU-leaf mean TTFT, 120 sessions:

| device | regime | 10 Mb/s | 75 Mb/s (measured) | 500 Mb/s | 1 Gb/s |
|---|---|---|---|---|---|
| A100 | coding | 219,662 ▼ | 10,676 ▼ | 1,158 ▼ | 262 ▼ |
| | lab_fast | 94,754 ▼ | 4,332 ▼ | 373 ▼ | 69 ▼ |
| | lab_mid | 75,820 ▼ | 1,682 ▼ | 8.1 ▼ | 0.89 ▲ |
| | lab_slow | 29,810 ▼ | 7.1 ▼ | 1.11 ▼ | 0.51 ▲ |
| | lab_mixed | 145,175 ▼ | 2,015 ▼ | 6.4 ▼ | 1.18 = |
| Jetson AGX | coding … lab_slow | 143,020 … 27,660 ▼ | 7,009 … 6.5 ▼ | 768 … 1.02 ▼ | 176 … 0.47 ▲ |

At 40 sessions the same policy beats LRU-leaf in 55 of 60 cells (little churn, the link
keeps up). The boundary is therefore in (sessions × link × regime) space, and the
regime enters through *request rate*: `lab_slow` spreads the same bytes over a longer
span (upstream utilisation 1 % vs 34 % in `coding`, `link_utilisation_a100_80g_v2.csv`),
so the queue never builds. That is the opposite direction from what P2 predicted for
offload, and it is the F-3 request-rate confound made visible.

### 5b.4 What the collapse is made of — ablation (`ablation_cost_model_a100_80g_v2.csv`)

A100, 120 sessions, `coding`, `LRU+demote` mean TTFT; LRU-leaf is 4.3–4.6 s:

| cost model | 10 Mb/s | 75 Mb/s | 500 Mb/s | 1 Gb/s |
|---|---|---|---|---|
| legacy (v1) | 16.1 | 3.9 | 3.1 | 2.1 |
| v2_unconstrained (correct units, write-back priced, no queue) | 10.1 | 2.1 | 1.2 | 1.1 |
| v2 (FIFO link, eviction waits for write-back) | 945,000 | 45,925 | 4,983 | 1,129 |

Priced transfer by transfer, offload wins at ≥ 75 Mb/s. The collapse is entirely the
queue: 3.1–3.5 TB per run (`link_bytes_by_link_v2.csv`; identical across links) pushed
through a 15 MB/s upstream while 120 sessions are active, peak backlog 1.3 days.
Average upstream utilisation over the 154 h span is only 34 %, so this is a burst
phenomenon; its magnitude depends on the modelling choice that an eviction cannot
complete until its write-back has left. The *ordering* offload < drop holds at
10 Mb/s under every model and everywhere below 1 Gb/s under the queue model.

### 5b.5 Stall-offload: the mechanism, its strongest form, and the control

- Every stall-offload variant loses to LRU-leaf in `edge_gpu` at 120 sessions on every
  device, link and regime (threshold 300 s: 60/60 cells; 60 s: 40/40; amortised and
  amortised + JIT prefetch: 40/40 and 36/40, seed 0). Link bytes grow with stall
  length — 300 s threshold: 3.2 TB (coding) → 98 TB (lab_slow); amortised: 0.9 → 53 TB
  — because longer stalls qualify more sessions; upstream utilisation reaches 177 %.
- Oracle just-in-time prefetch changes the amortised variant's TTFT by < 4 %: the
  fetch is not the problem, the shared link is.
- **Control:** in `server_only` (spill into local DRAM at 27 GB/s) the *same* policies
  beat LRU-leaf in every cell — stall-offload(300 s) 0.83×, (60 s) 0.20×, amortised
  0.13–0.14×, offload 0.55×, demote-local 0.08× (`candidates_summary_server_only_v2.csv`).
  The mechanism is fine where it was designed; the edge link is what breaks it.

### 5b.6 Idle KV, infeasibility, sensitivities

See `docs/12-problem-statement.md` §2.1b (retained idle KV: 15–23 % of a large device's
KV byte-seconds survive a whole stall; LRU already evicts ~¾ of what stalled sessions
held), §2.4 (KV scale: int8 makes the RTX 3090 fully feasible, int4 both small
devices), §3.1 (edge prefill ×3/×10 leaves the ranking unchanged and exposes the
cost-aware rule's blind spot to its own induced backlog).

### 5b.7 Request rate as an explicit axis (`results/e2b/sweep_e2b-aw{28800,115200}-j*_seed0.jsonl`)

Same 120 sessions, same regimes, arrival window 7,200 s (default) → 28,800 s (4×) →
115,200 s (16×); A100 and Jetson AGX, measured link and 1 Gb/s, seed 0. This is the
F-3 confound run as a control: if "tool-call duration" effects were really
"compressed arrivals" effects, a 16× longer window would remove them.

| LRU-leaf, A100 | coding | lab_fast | lab_mid | lab_slow |
|---|---|---|---|---|
| hit rate, window 7.2 k / 28.8 k / 115 k s | 0.78 / 0.90 / **0.94** | 0.52 / 0.57 / 0.85 | 0.44 / 0.45 / **0.50** | 0.42 / 0.42 / **0.43** |
| mean TTFT (s) | 4.6 / 1.9 / 0.8 | 10.4 / 9.3 / 2.8 | 12.3 / 12.2 / 11.1 | 12.8 / 12.7 / 12.8 |

In `coding` and `lab_fast` the baseline's loss is mostly arrival contention and
disappears with a wider window. In `lab_mid` and `lab_slow` it does not move: with
stalls of 2 min–4 h, a session's KV is evicted during its own stall whatever the
arrival rate. **Inefficiency A at lab timescales is a tool-call-duration effect at
fixed request rate** — the open question left by F-3 is closed for the baseline.

Policies, ratio to LRU-leaf at the same window (A100 + AGX mean):

| | coding 7.2 k / 115 k | lab_mid 7.2 k / 115 k | lab_slow 7.2 k / 115 k |
|---|---|---|---|
| LRU + demote-local | 0.21 / 0.49 | 0.19 / 0.18 | 0.19 / 0.19 |
| LRU + demote, 75 Mb/s | 8,831 / 30,351 | 1,655 / 1,087 | 6.3 / 7.1 |
| LRU + demote, 1 Gb/s | 280 / 28 | 0.79 / 0.65 | 0.49 / 0.49 |
| stall-offload(300 s), 75 Mb/s | 84 / 101 | 24,787 / 24,838 | 27,589 / 27,654 |
| stall-offload(amortised, JIT), 75 Mb/s | 2.8 / 1.08 | 45 / 9.1 | 3,266 / 4,041 |

Offload at the measured link loses at every window: the sessions' own churn, not the
2 h arrival burst, overloads the link. At 1 Gb/s a 16× wider window makes offload
competitive in `coding` (28×, still losing) and winning in the lab regimes; the
amortised stall-offload with oracle prefetch approaches LRU-leaf only in `coding` at
the widest window (1.08×) and loses by 9–4,000× in the lab regimes. Local spill is
the only policy that beats LRU-leaf at every window and regime.

### 5b.8 Edge local storage as an axis (`fig10_sens_edge_nvme_v2.png`, `nvme_sensitivity_v2.csv`, `results/e2b/sweep_e2b-nvme{128,256,512}-j*_seed0.jsonl`)

Every other cell in this document assumes 1 TB of NVMe behind the edge device. That
number was a literal in the sweep driver, and the unique KV of the 40-session sample is
1.08 TB, so at 40 sessions the whole working set fit locally and "offload never crosses
the link" was the constant, not the regime (§5b.3's "beats in 55/60 cells at 40
sessions"). Jobs 13984821–23 swept edge NVMe at 128 / 256 / 512 GB (seed 0, `edge_gpu`,
A100 + Jetson AGX + RTX 3090, measured link + 1 Gb/s, five regimes, 40 + 120 sessions,
`lru_drop` / `lru_demote` / `lru_demote_local`).

Offload ÷ LRU-leaf mean TTFT, median over the five regimes, measured link:

| sessions | device | 128 GB | 256 GB | 512 GB | 1 TB |
|---|---|---|---|---|---|
| 40 | A100 | 2,025× | 99× | 8.7× | 0.20× |
| 40 | Jetson AGX | 1,625× | 131× | 5.9× | 0.30× |
| 40 | RTX 3090 | 165× | 6.3× | 1.5× | 0.83× |
| 120 | A100 | 69,055× | 28,900× | 10,150× | 2,015× |
| 120 | Jetson AGX | 71,638× | 26,279× | 8,302× | 1,600× |
| 120 | RTX 3090 | 8,765× | 3,068× | 1,601× | 319× |

Bytes offload pushes across the link (TB per run, A100): 40 sessions 2.0 / 1.1 / 0.5 /
0.0; 120 sessions 37.9 / 20.6 / 6.7 / 3.3. At 1 Gb/s and 40 sessions the same policy
is 2.3× / 1.3× / 0.4× / 0.2× (A100), i.e. it only wins once most of the set fits locally.

Local spill (`LRU-leaf+demote-local`) degrades gracefully instead: A100 0.29 → 0.20× at
40 sessions and 0.60 → 0.20× at 120 as NVMe grows from 128 GB to 1 TB; RTX 3090 stays at
0.80–0.85× at every size because its requests are capacity-bound before storage matters.

**Reading.** The "offload is near-free at 40 sessions" condition in §5b.3 is an artefact
of the assumed 1 TB: with a 128 GB edge drive, offload at 40 sessions loses by three
orders of magnitude at the measured link, exactly as at 120 sessions with 1 TB. What
decides whether the link is touched is *working set ÷ local storage*, not the session
count as such. Candidate A's margin depends on the same quantity, but its worst case
(128 GB, 120 sessions) is still 0.6× LRU-leaf, while offload's best case below 1 TB is
1.5× (RTX 3090, 40 sessions, 512 GB). Seed 0 only; not a three-seed verdict.

### 5b.9 Few sessions at the edge, many on the cloud (`fig11_low_edge_busy_cloud_v2.png`, `low_edge_v2.csv`, `results/e2b/sweep_e2b-lowedge-*_seed0.jsonl`)

An edge node runs one lab component and serves a handful of agent sessions; the cloud
GPU serves many streams. The engine cannot model the cloud's compute queue, but it can
model what a busy cloud does to this lab's *spill space*: the server HBM/DRAM left for
the edge's KV. Jobs 13986440–45 (commit `68d47f3`): edge sessions 1 / 2 / 5 / 10 / 20;
server spill space 64 + 512 GB ("idle cloud"), 8 + 64 GB ("busy"), 2 + 8 GB ("nearly
full"); edge NVMe 1 TB and 128 GB; A100, Jetson AGX, RTX 3090; measured link and 1 Gb/s;
five regimes; `lru_drop`, `lru_demote`, `lru_demote_local`, `stall_offload_300`; seed 0.
3,600 cells.

**The baseline is uncontended below ~20 sessions.** LRU-leaf on an A100 at the measured
link, median over regimes: hit rate 96 / 96 / 95 / 95 / 90 % and mean TTFT 0.44 / 0.44 /
0.54 / 0.61 / 2.2 s at 1 / 2 / 5 / 10 / 20 sessions (vs 79 % and 4.3 s at 120). With few
sessions the device holds everything that is live, and no eviction policy has anything
to win: offload and local spill are both 1.00× LRU at ≤ 5 sessions on every device and
at every server size, and offload crosses the link only from 10 sessions up.

**Offload vs local spill, ratio to LRU-leaf (median over regimes), measured link:**

| edge NVMe | policy | device | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|---|
| 128 GB | offload | A100 | 1.00 | 1.00 | 0.99 | 29.5 | 41.5 |
| 128 GB | offload | Jetson AGX | 1.00 | 1.00 | 0.71 | 20.7 | 31.1 |
| 128 GB | offload | RTX 3090 | 1.00 | 0.98 | 0.92 | 2.0 | 3.3 |
| 128 GB | local spill | A100 | 1.00 | 1.00 | 0.99 | 0.69 | 0.28 |
| 1 TB | offload = local spill | A100 | 1.00 | 1.00 | 0.99 | 0.69 | 0.25 |

Offload's link traffic at 128 GB: 0 TB up to 5 sessions, 0.08 TB at 10, 0.4–0.7 TB at
20. **Server spill space makes no difference to either policy** (the three server
columns are identical to two decimals): at these session counts the link, not the
server's capacity, is what the edge's KV meets first.

**Shipping KV during tool calls loses even for a single session.** `stall-offload(300 s)`
÷ LRU-leaf at the measured link, idle cloud: 273 / 308 / 631 / 869 / 1,484× on the A100
at 1 / 2 / 5 / 10 / 20 sessions; 3.5–22× on the RTX 3090. There is no queue to blame at
one session: one 5 GB context costs ≈ 6 min to ship and ≈ 9 min to fetch back against
15 s to recompute (M1), so the mechanism loses on the per-transfer price alone. At
1 Gb/s it still loses 10–17× (A100) and 1.1–1.5× (RTX 3090). **A busier cloud makes it
less bad, not better**: with 2 + 8 GB of spill space the A100 ratios fall to 90–116×,
because less KV can be parked, what cannot be parked is dropped, and dropping is the
cheaper outcome.

**Reading.** For the deployment this project is about — one edge node per lab
component, few sessions — the edge is uncontended until roughly 20 sessions and plain
LRU is already at 95 % hit rate; the only way to lose is to ship KV across the link,
which the stall-offload mechanism does by design and pays for at every session count.
Cloud-side *capacity* contention does not enter the result. What remains unmodelled is
cloud-side *compute*: whether a request should be prefilled on the server rather than
on the small edge GPU (component 5). Seed 0 only.

### 5b.10 The link axis end to end: from a field cellular modem to a 10 GbE path (`fig12_link_speed_v2.png`, `link_speed_v2.csv`)

`docs/14-autolab-link-survey.md` collected where real autonomous-lab deployments sit on
the link axis. Two things followed: the sweep had never gone *below* the measured link on
the upload side (the offload direction), where cellular, satellite and business lines
live at 5–30 Mb/s; and it had never gone far *above* it. Jobs 13988400–02 added
multiples of the measured campus link (×2 … ×128, same down/up asymmetry and 14 ms RTT,
plus the measured bandwidth at 1 ms RTT) and job 13988509 added four survey-class
profiles (cellular 30/5 Mb/s 60 ms; LEO satellite 100/15 Mb/s 40 ms; research-vessel
VSAT 20/20 Mb/s 600 ms; business line 300/30 Mb/s 20 ms). Edge GPU + server, A100 and
Jetson AGX, five regimes, six policies, 40 and 120 sessions, 1 TB edge NVMe, idle
server, seed 0; 1,320 cells. Ratios below are policy ÷ LRU-leaf mean TTFT, median over
the five regimes.

**RTT does not matter.** The 1 ms RTT profile reproduces the 14 ms profile to two
decimals for every policy, device and session count: one RTT is paid per pipelined
transfer, and serialisation dominates. Everything below is about bandwidth.

**Offload-by-default** (`LRU-leaf+demote`), 120 sessions, A100:

| cellular 5 up | 10 Mb/s | LEO 15 | VSAT 20 | business 30 | **measured 121** | ×2 | ×4 | ×8 (970 up / 597 down) | ×16 | ×32 | ×128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 200,407× | 97,392× | 63,048× | 45,881× | 28,709× | **1,746×** | 252× | 7.9× | 1.3× | 0.50× | 0.30× | 0.21× |

It crosses 1.0 between ×8 and ×16 of the measured link (roughly 0.6–1.2 Gb/s down,
1–2 Gb/s up), lab regimes first (`lab_mid` 0.88×, `lab_slow` 0.53× at ×8) and `coding`
last (1.65× at ×32), and converges to the local-spill value (0.20×) at ×128. Link bytes
are 3.1–3.5 TB per run (regime-dependent, 3.1 TB in `coding`) at every speed: the policy does not adapt, the pipe does. At 40
sessions on the A100 it never touches the link at any speed (0.20–0.26×); on the Jetson
AGX it loses below the measured link (7.5× cellular → 0.8× business line) and wins from
the measured link up.

**Stall-offload** (`stall-offload(300 s)`): 45,000–400,000× on the low-end profiles;
7,000–11,000× at the measured link; 1.0× only at ×32 (120 sessions) and ×128 (40
sessions); best case 0.93–0.96× at 9.6 Gb/s down. Link bytes 14 TB per run, speed-
independent. **The amortised + just-in-time-prefetch variant is non-monotonic**: on the
slowest links its own rule (ship only if the stall exceeds twice the round trip) almost
never fires, so it behaves as LRU (0.99–1.06× at 40 sessions on cellular / 10 Mb/s /
VSAT); it is worst where the rule *does* fire but the link is still too slow (28–34× on
the business line, 18–46× at the measured link, 105–144× at ×2 and 120 sessions); and it
only reaches 0.94–0.95× at ×128. At no link speed in the sweep does it beat LRU by more
than 6 %.

**Local spill** and **cost-aware** sit at 0.19–0.20× at every link speed; cost-aware
begins to cross the link only at ×32 and above (0.25× vs 0.23×), where crossing is
cheap enough not to hurt.

**Mapped onto the survey classes.** On a wired lab LAN (class A, ≥ 1 Gb/s symmetric,
i.e. ×8–×16 here) offload-by-default is at or slightly past break-even and local spill
is still 4–5× better; stall-offload still loses until a 10 GbE-class path. On a campus
WAN as we measured it (class B, lower half) everything that crosses the link loses by
10³–10⁴×. On cellular, satellite, vessel and commodity-broadband links (classes D–E)
it loses by 10⁴–10⁵×, and the local-spill result is unchanged because it never uses the
link. Seed 0; the ×8–×16 crossover is a one-seed estimate.

### 5b.11 Model v3 — the instrument data shares the edge's memory; where contention really starts (`fig13_contention_threshold_v3.png`, `contention_threshold_v3.csv`, `contention_curves_v3.csv`, `results/e2c/`)

§5b.9 read "uncontended below ~20 sessions" off a 1/2/5/10/20-session grid with every tier
given to KV. Two things were missing: the instrument streams, feature stores and analysis that
share a lab host's memory, and the fact that a GPU's KV budget is what vLLM reports after
weights, activations and CUDA graphs, not the spec sheet minus weights. Jobs 14031997–14032012
and 14032825–37 (2026-10-13/14, commit `7658edf`): `edge_gpu` (and `edge_cpu`, see below),
sessions 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 80, 120 at the fixed 7,200 s
arrival window, `lab_mid` + `lab_slow`, measured link, `lru_drop` + `lru_demote_local`, seed 0,
three footprints and — for the L40S, the GPU the executed runs use — two KV budgets.

**Footprints** (`calibration/footprints/`, generated from the measured MATR stream statistics,
`results/e4/battery_stream_stats.json`): one simulated session = one cycler channel;
`battery_measured` = 38 KB raw per cycle per channel kept two cycles + a 24 KB/cycle feature
store and 2 KB/cycle observations kept for the current cell's 100 cycles + an assumed 2 GB
analysis working set, all in edge DRAM, raw archive on NVMe; `battery_rich` = ten cycles of
raw, 6 KB observations, 6 GB working set. At 120 channels: 2.3 GB / 6.4 GB of DRAM.

**Budgets**: `spec` = the DEVICES table (HBM − weights; L40S 32 GB); `vllm` = what vLLM 0.29
profiled on the L40S at 0.9 utilisation with the 131k context (**27.08 GB**, run 14032055,
`calibration/vllm_kv_budget.yaml`).

**Where the plain LRU baseline becomes contended (GPU edge, median of the two lab regimes):**

| device, KV budget | first eviction | mean TTFT 1.5× its 1–3-session value | hit rate ≥ 3 pt under its plateau, sustained | plateau (1–3 sessions) |
|---|---|---|---|---|
| A100, 64 GB spec | 4 sessions | 10 | 15 | 95.6 % |
| Jetson AGX, 40 GB spec | 2 | 4 | 6–10 | 95.6 % |
| **L40S, 32 GB spec** | 1 | 4 | 4–6 | 95.6 % |
| **L40S, 27.08 GB vLLM-profiled** | 1 | 4 | 4 | 95.6 % |
| RTX 3090, 8 GB spec | 1 | — | 10–12 | 40 % (60 % of requests infeasible) |
| Jetson Orin, 4 GB spec | 1 | — | 8 | 17 % |

So the honest number is **not ~20**: on the A100 the first eviction comes at 4 sessions, TTFT
has risen 50 % by 10 and the hit rate is sustainably down by 15; on a 40 GB device by 2 / 4 /
6–10; on the L40S by 1 / 4 / 4. The 5-point grid and the all-regime median in §5b.9 hid the
knee. Between 4 and 20 sessions the L40S at its profiled budget serves 3–5 points fewer hits
than the spec-sheet budget predicts (86.9 vs 90.3 % at 4 sessions, 81.8 vs 86.4 % at 10) and
its mean TTFT is 20–50 % higher (2.4 vs 1.6 s at 4; 3.1 vs 2.2 s at 10); the threshold itself
moves from 4–6 to 4. **Device KV budgets should be the profiled number** — the executed runs
record it (`KV=auto`) and `--device-kv-budget-from vllm` uses it.

**What the data footprint does and does not change.** On the GPU edge, nothing for the LRU
line (the footprint lives in DRAM and NVMe, the KV in HBM) and ≤ 0.02 in the local-spill ratio
(2–6 GB out of 16 GB of DRAM, with a 1 TB NVMe behind it): local spill still beats LRU by 4–5×
from ~15 sessions on the A100, ~10 on the AGX, ~6 on the L40S; still 0.8× on the 3090 and
0.97× on the Orin. On a host that serves from DRAM (`edge_cpu` rows, kept in the CSVs with the
same byte sizes as the GPU table, so "A100" there means a 64 GB DRAM host — the CPU prefill
is not calibrated, so only the capacity effect is meaningful): 64 GB: 15 → 12 sessions (rich);
40 GB: 6–10 → 4–6; **8 GB: 10–12 → 3–6 with the measured footprint, and nothing fits with the
rich one** (6.4 GB reserved of 8); 4 GB: 8 → everything infeasible. The footprint matters
exactly where the memory is small and shared, which is the Jetson/CPU-host class.

**Transfer to the battery workload.** These thresholds are for the AgentX contexts (median
88,768 tokens = 5.1 GB per request). The executed battery agent grows ~165 tokens per cycle
from a 430-token start (run 14032055), i.e. ≈ 17k tokens ≈ 1.0 GB per channel at cycle 100.
Dividing the profiled L40S budget by that gives ≈ 27 fully-grown channels before anything has
to be evicted, which is the prediction written into `experiments/E4-real-system/README.md`
before M1/M3 ran: 8 channels uncontended throughout; 48 channels contended from roughly cycle
55. The AgentX-based "4 sessions" is a statement about coding-agent contexts, not about the
lab agent — which is precisely why the executed trace exists.

*Labels:* SR, seed 0, one arrival window; the footprint byte counts are MEAS (stream) +
assumption (working set, retention); the L40S budget is SM.

### 5b.12 CacheScout as a mechanism proxy: the learned survival score is recency by another name (`fig14_cachescout_proxy_v2.png`, `cachescout_proxy_v2.csv`, `cachescout_proxy_summary_v2.csv`, `results/e2b/sweep_e2b-cachescout-j*_seed0.jsonl`)

CacheScout (2608.14624) has no public code. `src/edgekv/sim/policies/cachescout_proxy.py`
is a **mechanism proxy, not CacheScout**: it learns the per-session and global tool-gap
distribution online, scores resident KV by survival × recency × size (survival = probability
the session returns within the current median gap, given how long it has been away), evicts
the lowest-scoring of the 64 least-recently-used leaves, and, in the tiered variants, predicts
each stalled session's return at *t* + learned median gap and issues the fetch of its demoted
blocks just in time (learned, never oracle; the engine's `expected_duration` is ignored).
Four variants, each compared **with the LRU variant that has the same tiers**, so the
difference isolates the score and the prefetch: `survival-score` vs LRU-leaf;
`+local` and `+local+learned-prefetch` vs LRU-leaf+demote-local; `+demote+learned-prefetch`
vs LRU-leaf+demote. What the paper's mechanism cannot express on this trace is stated in the
module docstring: there is one agent per session, so the learned "transition graph" collapses
to one self-edge per session and the "next agent's anchor" prefetch becomes a prefetch of the
session's own context.

Runs: jobs 14041390 / 14041392 / 14041394 (40 sessions; A100, AGX, RTX 3090; `edge_gpu` +
`server_only`; `constrained_10m`, campus, `cloud_wan`, `lan_1g`; five regimes; 100 cells each,
all complete) and 14041391 / 14041393 / 14041395 (120 sessions, same slices; **preempted at
2 h with 33 / 12 / 64 of 100 cells**; resubmitted 2026-10-15 as 14062472–74 with resume).
Seed 0, cost model v2, defaults (1 TB edge NVMe, full server).

**At 40 sessions (300 paired cells):**

| variant (vs matched LRU) | device | hit-rate Δ, median [min, max] pt | mean-TTFT ratio, median [min, max] | cells faster / slower (±2 %) |
|---|---|---|---|---|
| score only (vs LRU-leaf) | A100 64 GB | −1.19 [−1.71, +1.02] | 1.068 [1.017, 1.292] | 0 / 16 of 20 |
| | AGX 40 GB | −0.65 [−2.39, +3.05] | 1.035 [0.961, 1.225] | 4 / 16 |
| | RTX 3090 8 GB | +0.04 [−0.10, +0.13] | 1.000 [0.999, 1.000] | 0 / 0 |
| score + local spill (vs LRU+demote-local) | A100 | 0.00 | 1.053 [1.040, 1.140] | 0 / 20 |
| | AGX | 0.00 | 1.025 [0.943, 1.166] | 4 / 12 |
| | 3090 | 0.00 | 1.001 | 0 / 0 |
| score + local spill + learned prefetch | all three | identical to the row above in 98 of 99 cells | | |
| score + offload across the link + learned prefetch (vs LRU+demote) | A100 | 0.00 | 1.053 [1.037, 1.140] | 0 / 20 |
| | AGX | 0.00 | 1.009 [0.945, 1.146] | 3 / 8 |
| | 3090 | 0.00 | 1.001 | 0 / 0 |

- **The score is recency, slightly worse.** With no lower tier the learned score keeps
  0.6–1.2 pt *fewer* hits than LRU-leaf on the two large devices and is 3–7 % slower in
  mean TTFT (16 of 20 cells slower on each); on the 8 GB device, where almost every
  request is infeasible or evicted anyway, the two are indistinguishable. A gap
  distribution learned per session carries no more information than "most recently
  returned" when every session's next event is its own return after a gap drawn from the
  same regime.
- **With tiers, the hit rate is identical to the matched LRU variant** in every cell (Δ =
  0.00): which block is demoted first does not change what is eventually served from the
  lower tier. The 2–5 % TTFT penalty is the score choosing slightly worse victims.
- **Learned prefetch is inert.** Adding it to local spill changes mean TTFT in 1 of 99
  cells (and by 0.4 %). The prefetch is issued at (predicted return − unloaded fetch time);
  with 40 sessions and a 1 TB NVMe the fetch is already short, and a median-gap prediction
  is wrong for every gap in the tail. This matches §5b.5's oracle-prefetch result (< 4 %):
  the fetch was never the cost.
- **Across the link at 40 sessions the proxy never reaches the link** (0.00–0.02 TB vs
  LRU+demote's 0.5 TB on campus / LAN), because it fills edge DRAM and NVMe first. Its
  2–50× lower TTFT than LRU+demote on those links (seen in the raw rows, not in the table)
  is the local-spill effect of §5b.8, not the score. At 120 sessions the partial rows show
  the same 3.1 TB over the link and the same 10⁵–10⁶ s mean TTFT as LRU+demote (within
  1 %): the survival score does not rescue offload once the working set exceeds local
  storage.

**Control gate (`server_only`, score only vs LRU-leaf, 15 cells):** hit-rate Δ median
−0.23 pt [−2.39, +3.05], mean-TTFT ratio 1.03 [0.96, 1.29]. The paper's headline (+10–18 pt
hit rate, −18–45 % TTFT) is **not reproduced**, and the gate is recorded as **not
applicable rather than failed**: the headline comes from multi-agent handoffs (AutoGen,
0.3 s inter-turn gaps) whose transition structure this single-agent-per-session trace does
not contain. The proxy therefore stays labelled *approximation* in every figure and does not
enter F-5 as a CacheScout result; what it does establish is the narrower claim that a
survival-type score learned from gaps alone adds nothing to recency in the edge regimes.

*Labels:* SR, seed 0, 40 sessions complete, 120 sessions partial (to be refreshed when
14062472–74 land); approximation of an unreleased system.

### 5b.13 Throughput: retention policies that misjudge the timescale lose it (`T4a_capacity_by_regime.png`, `T4c_mechanism_misjudgement.png`, `results/t4/sweep_t4inf-*_seed0.jsonl`)

**Question.** Insight C (the T3 figures) says short retention timers and step counts misjudge how long an
experiment step takes. Does that cost *throughput*, the metric CacheScout, Continuum and CacheWise report
their gains in, and does it cost it only once the timescale changes? (2026-10-16; branch `t4-throughput`;
T4 jobs listed in `docs/04-experiment-log.md`.)

**Model.** The Engine prices each request on an idle GPU, so E2 has no throughput number. `sim/gpu_queue.py`
layers a GPU on the Engine's per-request records after the run: GPU time per request = prefill of the tokens
the cache missed (A100 fit, `calibration/pace_gpu_a100.yaml`) + the measured TTFT context term for the cached
tokens (23.6 ms + 1.84 µs per cached token, job 14044507). Decode and batching are not modelled; the cache
state is the Engine's, evaluated at trace time. Two quantities come out of it:

* **throughput capacity** = requests ÷ GPU-busy seconds: the request rate at which this policy's prefill work
  keeps one A100 100 % busy. It needs no arrival assumption and is the headline (T4a_capacity).
* **peak sustainable load** = the largest achieved request rate at which p95 TTFT including queue wait stays
  under an SLO, from a queue simulation with per-session closed-loop arrivals. It needs a stationary load.
  E2's 7,200 s session-start window is not one: at 120 coding sessions the GPU is 100 % busy for the first
  12–24 h (hour 1: 829 requests, 4,023 GPU-s, p50 queue wait 301 s) and idle for the following days, so
  whole-span utilisation reads 14 % while the knee measures the start burst. The knee is re-run with a 48 h
  window (`sweep_t4st-*`, embers, overnight) and reported in T4a_peak/T4b when it lands; the SLO (10 s; 2 s
  and 30 s as sensitivity) is an assumption, not a sourced number.

**Setup.** `server_only`, A100 (64 GB KV), cost model v2, seed 0, `--gpu-model fifo --gpu-calib pace_gpu_a100`;
regimes coding and lab_mid (lab_fast and lab_slow landing from embers); 30–393 resident sessions (tiled above
393); policies: no-cache (zero-byte fast tier; floor), LRU-leaf, Belady (offline), infinite memory (ceiling),
and the T4 mechanism proxies (`sim/policies/cachettl.py`, `predicted_reuse.py`): pin-TTL 2 s (the
vllm-continuum fork's threshold), pin-TTL 300 s (assumption A2's five minutes), pin-TTL learned (p90 of the
gaps seen so far), predicted-reuse (the CacheWise proxy: remaining time to return = median of the gaps observed
so far that are longer than the session's elapsed wait, minus that wait, from the session's own history once it
has three gaps and from everyone's before; re-evaluated at every eviction. AgentX has no tool names to cluster
on, so this is weaker than CacheWise's metadata model. **Corrected 2026-10-19**: the first version, a per-session
EWMA keyed on the predicted return *time*, never evicted a session once its prediction had passed, which at
lab timescales is most of them; its rows stay in `results/t4` as `pred-reuse-ewma`, superseded; log entry of
2026-10-19) and predicted-reuse *known* (the true duration of the current step, what a lab orchestrator can
declare: the headroom arm).

**Result (capacity, req/s, at 120 resident sessions; 393 in parentheses):**

| policy | coding | lab_mid | coding → lab_mid |
|---|---|---|---|
| no prefix cache (floor) | 0.046 (0.042) | 0.046 (0.042) | 1.0× |
| LRU-leaf | 0.212 (0.083) | 0.081 (0.060) | 2.6× (1.4×) |
| pin-TTL 2 s | 0.193 (0.090) | 0.081 (0.060) | 2.4× |
| pin-TTL 300 s | 0.133 (0.073) | 0.083 (0.058) | 1.6× |
| pin-TTL learned | 0.193 (0.092) | 0.079 (0.056) | 2.4× |
| predicted reuse from gap history (CacheWise proxy) | 0.249 (0.105) | 0.084 (0.061) | 3.0× (1.7×) |
| predicted reuse, declared duration | 0.294 (0.118) | 0.116 (0.074) | 2.5× |
| Belady (offline) | 0.374 (0.131) | 0.125 (0.078) | 3.0× |
| infinite memory (ceiling) | 1.78 (1.68) | 1.78 (1.68) | 1.0× |

Same requests, same GPU, same 64 GB; only the tool-call gaps differ. The floor and the ceiling do not move, so
everything between them is the retention policy's doing. Reading it:

1. **Timescale alone costs LRU 2.6× of its throughput** at 120 resident sessions (0.21 → 0.08 req/s), and
   every retention rule tested rides it down: at lab_mid the proxies span 0.079–0.084 req/s, within 6 % of
   LRU and 1.8× above the no-cache floor, against a spread of 0.13–0.25 req/s (0.6–1.2× LRU) in coding. The cache still matters at lab timescales (LRU is 1.8× the floor), but *which* retention rule
   runs no longer does — unless it knows the durations (next point).
2. **Pinning for a fixed time is the wrong shape in both regimes.** The 300 s pin costs 37 % of LRU's
   capacity in coding (hit 0.64 vs 0.78; 34 % of inserts blocked on pinned memory) and buys nothing in
   lab_mid (0.083 vs 0.081; 30 % of inserts blocked; 42 % of pins expire before the session returns). The
   2 s pin is LRU with 12 % blocked inserts in coding and exactly LRU in lab_mid, where 69 % of its pins
   expire unused (T4c: 100 % of its pinned memory-time is wasted there). The learned TTL (15 s in coding,
   1,047 s in lab_mid) is no better: it protects the right sessions for the right time and in doing so
   blocks 15 % / 41 % of inserts. A single TTL cannot be both short enough to free memory and long enough
   to cover a step whose duration spans three decades.
3. **Predicting the return from a session's own history beats recency, but the edge shrinks with the
   timescale; knowing the duration keeps it.** The CacheWise proxy reaches 0.249 req/s in coding (1.17× LRU,
   above the learned-TTL proxy's 0.193) and 0.084 in lab_mid (1.04× LRU). Its predictions are off by a
   geometric-mean factor of 3.0 in coding and 1.7–2.4 in the lab regimes, yet the ordering they give is
   enough to keep 18 % more of the GPU in coding, where a mistake costs a few seconds of recompute and
   the right session comes back within the prediction window. In the lab regimes the same ordering is
   worth 3–12 %: the sessions it protects are away for an hour, and by then the memory they hold has been
   needed by someone else. Given the true duration of the current step the same eviction rule reaches
   0.29 / 0.12 req/s: 1.4× LRU in both regimes and 79 % / 93 % of the offline Belady bound. That is
   component C of docs/12 (retention by declared step duration) measured in throughput: a history
   predictor recovers a third of the oracle's margin over LRU in coding and a tenth in lab_mid; the
   declared duration recovers most of it in both. (The first proxy put this line at 0.09 req/s, below
   LRU everywhere; that was the overdue bug, not CacheWise's mechanism.)

4. **The floor never meets a 10 s TTFT.** A full prefill of a median AgentX prompt (p50 80k tokens) takes
   about 12 s on the A100 fit (the quadratic term dominates above ~50k tokens) and the no-cache arm's p95
   TTFT without any queueing is 76 s, so it has zero sustainable load under any SLO below that; the knee
   figure shows it on the axis floor.

**Capacity across all four regimes (22:30 update, embers rows; req/s at 120 / 393 / 786 resident sessions):**

| policy | coding | lab_fast | lab_mid | lab_slow |
|---|---|---|---|---|
| LRU-leaf | 0.212 / 0.083 / 0.069 | 0.095 / 0.064 / 0.055 | 0.081 / 0.060 / 0.054 | 0.078 / 0.060 / 0.054 |
| pin-TTL 300 s | 0.133 / 0.073 / 0.064 | **0.106** / 0.064 / 0.055 | 0.083 / 0.058 / 0.051 | 0.078 / – / 0.053 |
| pin-TTL learned | 0.193 / 0.092 / 0.075 | 0.105 / 0.066 / 0.056 | 0.079 / 0.056 / 0.050 | 0.072 / – / 0.050 |
| predicted reuse (CacheWise proxy) | 0.249 / 0.105 / – | 0.106 / 0.070 / – | 0.084 / 0.061 / – | 0.080 / 0.061 / – |
| declared duration | 0.294 / 0.118 / 0.090 | 0.132 / 0.079 / 0.066 | 0.116 / 0.074 / 0.064 | 0.112 / – / – |
| Belady | 0.374 / 0.131 / 0.098 | 0.145 / 0.084 / 0.069 | 0.125 / 0.078 / 0.066 | 0.119 / 0.078 / 0.067 |

Two things the full regime axis adds. **The drop happens at the first step**: coding → lab_fast (gaps of
30 s–2 min) takes LRU from 0.21 to 0.095 req/s at 120 sessions; lab_mid and lab_slow sit within 20 % of
lab_fast. Once a gap outlasts the few seconds the cache can afford to hold an 80k-token context against the
other sessions' demand, it does not matter whether the step takes two minutes or four hours. And **a timer
works exactly where it matches the timescale**: the 300 s pin is the only proxy above LRU anywhere, at
lab_fast (0.106 vs 0.095), where most gaps fit inside its five minutes; one regime to either side it is at or
below LRU. That is insight C stated positively: the timer is not wrong, it is a timescale, and a lab has several.

**Peak sustainable load (the queue knee), stationary 48 h session-start window** (`sweep_t4st-*`, rows at
120–1,572 sessions = 2.5–33 session starts per hour; SLO = p95 TTFT incl. queue ≤ 10 s; CSV also carries 2 s
and 30 s):

| regime | infinite memory | Belady | LRU-leaf | declared duration | pin-TTL 2 s / learned / 300 s | predicted reuse |
|---|---|---|---|---|---|---|
| coding | 0.184 | 0.047 | 0.036 | 0.034 | 0.034 / 0.033 / none (0.032 at 30 s) | not run (stationary rows pending) |
| lab_fast | 0.135 | 0.023 | none | – | – | – |
| lab_mid | 0.120 | none | none | none | none | none |
| lab_slow | ≥ 0.020 (not reached) | none | none | – | – | – |

"None" means the policy misses the SLO at the lightest load tested. The unloaded p95 TTFT in the lab regimes
is already 37–75 s for every finite-memory policy (a miss recomputes an 80k-token context: ~12 s at the median
prompt, 76 s at p95), so under any datacenter-style TTFT bound the lab regimes sustain *no* load with any
retention rule and 0.12–0.14 req/s with infinite memory. The knee therefore separates regimes, not policies;
the policy ranking is the capacity table. One real inversion inside the coding column: retention by declared
duration has 1.4× LRU's capacity but a slightly lower knee (0.034 vs 0.036 req/s): it evicts the sessions that
are away longest, so its misses are fewer but whole-context, and its tail latency at a given load is worse
while its GPU time is lower. A throughput policy and a tail-latency policy are not the same policy.

**Real-GPU anchor** (`t4_capacity.sbatch`, M1b battery prompts, p50 11.6k tokens, vLLM 0.29, arrivals
compressed until the server saturates): measured all-hit ceiling 15.4 req/s on an A100-SXM4 (job 14108752),
14.7 on an A100-PCIe (14119041); measured no-cache floor 1.09 req/s (SXM, 14108753), 0.93 (PCIe, 14119042),
0.87 on the L40S (14108751). The post-pass model for the same prompt mix gives ceiling 22.3 / floor 1.11 req/s
(A100) and 19.2 / 0.97 (L40S): the **floor agrees to 2 % (SXM) and 16–19 % (PCIe, L40S)**, i.e. the prefill
fit is the right GPU-time model for a miss; the **ceiling is 1.45× optimistic**, the context term from the
unloaded probe does not include the per-request scheduling cost that dominates at 15 req/s. Both bounds in
the T4 figures are therefore to be read with that bias; the policy comparison sits in between, where misses
dominate and the model is close. Unexplained: the first L40S ceiling run (14108748, node 002-2) saturated at
8.6 req/s with 484 ms p95 TTFT at the lightest load, against 15.4 on the A100 and the second L40S's 72 ms;
not used. The "warm pass" was unnecessary: the battery trace already hits 99.9 % in its first pass because
each channel's transcript is a growing prefix.

**Status and limits.** Mechanism proxies, not reimplementations (control gate not claimed); AgentX has no
tool metadata, so the CacheWise proxy predicts from a session's own gap history and is a lower bound on
CacheWise, not a stand-in; prefill-only GPU, no decode or
batching (the anchor puts the resulting optimism at 2–19 % on misses and ~45 % on all-hit requests); cache
state evaluated at trace time; A100 fit and seed 0 only; the 10 s SLO is an assumption (the trace's own p95
recorded LLM latency is 34 s, which changes none of the lab-regime "none" entries). Twelve embers slices
(1,572 sessions; mechanisms at 393–786) were preempted at ~2 h and resubmitted with resume at 22:45.

### 5b.14 Declared step duration with synthetic timing error: the retention rule survives ±10 % declarations (`T4a_capacity_by_regime_belady_continuum_cachewise_declared_s8-32_gruvbox.png`, `T4a_capacity_by_regime_declared_vs_known_s8-32_gruvbox.png`, `T4e_declared_noise_diag.{csv,txt}`, `results/t4/sweep_t4decl-j1422163{7,8}_seed0.jsonl`)

**Question (dax, 2026-10-20).** The "retention by declared step duration" arm (`pred_known`) reads the true
length of each tool call from the trace (engine `oracle_stalls`), so it is an oracle on the current step. A
lab orchestrator that dispatches the step can *declare* its length, but a declaration is not exact. How much of
the arm's throughput survives realistic declaration error, and why?

**What the arm is and is not.** It is not Belady. Belady knows every block's next use. The declared arm knows
(a) when each stalled session returns and (b) that a session's last request is its last (engine gap `None`
→ never returns), and among the 256 least-recently-used leaves it evicts the block whose earliest-returning
holder returns last; active sessions are keyed "now"; a session whose declared return has passed is keyed
`t + max(declared, elapsed)`, i.e. furthest away (the 2026-10-19 overdue rule). This experiment perturbs (a)
only. (b) remains: a workflow knows when it has ended, so it is implementable, but it is unmeasured oracle
knowledge here. Nothing is known about which of a returning session's blocks it will reuse (14.7 % are not).

**The error model** (`DeclaredNoise`, `sim/policies/predicted_reuse.py`; registry keys `pred_declared_s{0,1,2}`,
`pred_declared_m10`, `pred_declared_p10`). At each tool-call start the orchestrator declares
`d_hat = d × (1 + e)`, drawn once per (session, stall ordinal) and never redrawn: the policy stores only
`d_hat` and derives remaining time from it and the clock exactly as the exact arm does from `d`. Mixture:
95 % of gaps `e ~ U(−0.10, +0.10)`; 5 % of gaps a sign chosen equiprobably and `|e| ~ U(0.20, 0.50)`;
negative `e` declares an earlier return. The ±10 % scale follows the Opentrons OT-2R protocol-timer validation
(user manual §11.12: five whole-protocol estimate/actual pairs with signed errors −3.3, −7.1, +9.5, −2.2,
−9.8 %); the tail is motivated by planned/actual workflow durations in the Digital Discovery 2025
multi-robot scheduling paper (Table 2, e.g. 324 vs 252 min; 10.1039/D4DD00313F). **The uniform shape, the 5 %
outlier rate and the 20–50 % tail are assumptions, not a fit**: both sources are whole-protocol or
workflow-schedule discrepancies, not per-step ETA samples, and three seeds do not characterise a rare tail.
The same model is applied to the three lab regimes. **Coding receives no error** (no literature error model
exists for coding tool calls): `one_cell` disables the noise there, and the coding cells of all three seeds are
field-for-field identical to `pred_known`'s (checked on capacity, hit rate, evictions, recomputed tokens at 8,
16 and 32 sessions). Draws are keyed on `(seed, session, ordinal)`, so the same gap gets the same error at every
session count; the realised statistics per lab cell are mean `e` within ±0.004, 50–52 % negative, 4.5–5.4 %
outliers, geometric-mean |declared/actual| 1.065–1.072.

**Pre-registered expectation (written before the rows existed, plan file 2026-10-20).** Under a −10 %
declaration every session becomes overdue during the last tenth of its real stall and is re-keyed as furthest
away exactly when it is about to return, so −10 % should cost most of the arm's gain over LRU under pressure
(16, 32 sessions), +10 % should be nearly harmless, and the mixture should land between. **The rows disagree
on magnitude**: the mechanism exists and is measurable, but it is small.

**Result** — throughput capacity (req/s, one A100, 64 GB KV, server_only, A100 fit; Belady and LRU from
§5b.13's rows; declared-noisy = mean of three error seeds, min–max in brackets; "retained" = share of the exact
arm's gain over LRU that the noisy arm keeps):

| sessions | regime | Belady | exact declaration | declared, synthetic error | Δ vs exact | retained | LRU-leaf |
|---|---|---|---|---|---|---|---|
| 8 | coding | 1.778 | 1.722 | 1.722 (anchor, unperturbed) | 0 | — | 1.746 |
| 8 | lab_fast | 1.778 | 1.554 | 1.546 [1.533, 1.570] | −0.6 % | n/a (exact < LRU) | 1.645 |
| 8 | lab_mid | 1.764 | 1.471 | 1.437 [1.414, 1.470] | −2.3 % | 3 % | 1.436 |
| 8 | lab_slow | 1.744 | 1.435 | 1.426 [1.402, 1.447] | −0.7 % | 55 % | 1.414 |
| 16 | coding | 1.496 | 1.136 | 1.136 (anchor) | 0 | — | 1.181 |
| 16 | lab_fast | 1.185 | 0.849 | 0.834 [0.813, 0.850] | −1.8 % | 63 % | 0.808 |
| 16 | lab_mid | 0.763 | 0.562 | 0.558 [0.554, 0.561] | −0.7 % | 97 % | 0.445 |
| 16 | lab_slow | 0.778 | 0.541 | 0.532 [0.522, 0.542] | −1.7 % | 90 % | 0.445 |
| 32 | coding | 1.132 | 0.840 | 0.840 (anchor) | 0 | — | 0.803 |
| 32 | lab_fast | 0.368 | 0.295 | 0.288 [0.281, 0.294] | −2.4 % | 94 % | 0.170 |
| 32 | lab_mid | 0.300 | 0.258 | 0.253 [0.251, 0.256] | −2.1 % | 95 % | 0.162 |
| 32 | lab_slow | 0.318 | 0.259 | 0.256 [0.254, 0.256] | −1.3 % | 96 % | 0.173 |

Where the exact arm has a gain to lose (16 and 32 sessions, all three lab regimes) the noisy arm keeps
90–97 % of it, at a cost of 0.7–2.4 % of capacity; hit rate moves by 0.03–0.3 points. At 8 sessions the exact
arm itself is within 3 % of LRU (and below LRU in coding and lab_fast, where it evicts whole far-away contexts
that LRU would have kept partially), so there is little to retain and the seed spread (±1–2 %) is as large as
the effect. The new line therefore sits on the exact arm's line in the figure, and the relative-to-Belady
labels of the two are within 1–2 points of each other everywhere.

**Why (two cells, lab_slow at 8 and 32 sessions; `declared_noise_diag.py`, eviction log on, every victim's
later fate read from the trace):**

| sessions | arm | capacity | Δ vs exact | hit rate | evictions | victims whose holder was overdue | evicted blocks requested again later | p10 of time to that request |
|---|---|---|---|---|---|---|---|---|
| 8 | exact | 1.435 | — | 0.9514 | 71,796 | 0 % | 23.1 % | 8,639 s |
| 8 | −10 % | 1.436 | +0.1 % | 0.9514 | 71,725 | 2.7 % | 23.0 % | 8,140 s |
| 8 | +10 % | 1.441 | +0.4 % | 0.9513 | 71,916 | 0 % | 23.2 % | 8,314 s |
| 8 | mixture s0 | 1.403 | −2.3 % | 0.9507 | 73,035 | 0.2 % | 24.4 % | 13,722 s |
| 32 | exact | 0.259 | — | 0.8284 | 1,241,745 | 0 % | 80.8 % | 4,305 s |
| 32 | −10 % | 0.250 | −3.4 % | 0.8213 | 1,293,884 | 8.8 % | 81.6 % | 2,664 s |
| 32 | +10 % | 0.262 | +1.1 % | 0.8302 | 1,228,678 | 0 % | 80.6 % | 4,418 s |
| 32 | mixture s0 | 0.256 | −1.1 % | 0.8255 | 1,262,879 | 3.7 % | 81.1 % | 3,839 s |

The predicted mechanism is real and visible only in the −10 % arm: 8.8 % of its victims at 32 sessions belong
to a session already past its declared return (0 % for the exact arm), the first differing decision is exactly
that case (at t = 7,833 s the exact arm evicts a block of session 17, back in 3,585 s; the −10 % arm evicts a
block of session 5, overdue, back in 472 s), and the earliest tenth of evicted blocks is needed in 2,664 s
instead of 4,305 s: useful KV is evicted and recomputed on return (recomputed tokens +4.1 %, evictions +4.2 %).
But the damage is bounded by construction: a session is overdue only during the last 10 % of its stall, so
only that slice of each stall is exposed, and each exposure costs one recompute of that session's context.
At 32 sessions that is 3.4 % of capacity, at 8 sessions nothing (there is almost no eviction while a session
is in its final tenth). The +10 % arm never triggers the overdue rule and only swaps the order of sessions
whose returns are within 10 % of each other; it is 1.1 % *above* the exact arm at 32 sessions. The exact
declaration is not an optimum under this metric: it ranks sessions by return time, but the cost of an eviction
is the recompute of the blocks the session actually reuses, which is unknown to both arms (80.8 % of the exact
arm's victims are requested again later), so a small re-ordering can gain as easily as lose. The mixture arm's
loss (1.1–2.3 %) is the −10 %-type exposure diluted to the half of gaps declared short, plus the occasional
20–50 % outlier.

**Design implication (one).** The declared-duration rule is robust to declaration error of the size the
instrument literature suggests; what it is sensitive to is the *overdue* transition, a step function at the
declared return. A declaration should be consumed as an interval (declared ± its stated tolerance) with the
"furthest away" re-keying applied only past the interval's upper end; that removes the −10 % exposure at the
cost of keying a session "imminent" for up to 10 % longer, which the +10 % arm shows to be free. Not
implemented in this pass.

**Limitations.** Synthetic error (scale literature-motivated, shape assumed); three seeds, no claim about the
tail; one trace seed; A100 fit; prefill-only GPU; the arm still knows when a session has ended; block reuse
unknown to every arm; the coding anchor is unperturbed by construction and says nothing about coding
declaration quality; 8/16/32 sessions only (the 120-session cells of §5b.13 were not rerun).

**Regenerate.** Rows: `sbatch --export=ALL,REGIMES=coding+lab_fast+lab_mid+lab_slow,SESSIONS=8+16+32,POLICIES=pred_declared_s0+pred_declared_s1+pred_declared_s2,TAG=t4decl,JOBS=7 -c 8 --mem=32G -t 01:00:00 scripts/remote/pace/t4_sweep.sbatch`
(job 14221637, 36 cells, 95 s) and `…REGIMES=lab_slow,SESSIONS=8+32,POLICIES=pred_declared_m10+pred_declared_p10…`
(14221638, 4 cells, 49 s). Figures: `srun -p cpu-small -c 2 --mem=12G -t 20 bash scripts/remote/pace/t4_figs.sh`.
Diagnostic: `EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src srun -p cpu-small -c 4 --mem=24G -t 40 .venv/bin/python -m edgekv.analysis.declared_noise_diag`.

## 6. What this means

**Established (v1, robust to the cost-model bugs because they push the other way):**

- A baseline exists and is quantified: LRU-leaf hit rate and TTFT per device × regime ×
  session count (§5.1), with seed ranges.
- **Inefficiency A** (recompute burden) is real and is caused by tool-call duration
  alone: same trace, same capacity, hit rate 79 → 42 % and TTFT 4.3 → 12.9 s on an A100.
  The headroom above LRU grows with it (8 → 18 pt). P4 directionally supported on
  feasible devices.
- **Inefficiency C** (infeasibility) is real: on a Jetson Orin 8 GB / RTX 3090 the
  majority / a quarter of requests cannot fit at all; no eviction policy applies; F3
  met there. Phase II for those devices is a footprint problem (quantisation, chunking,
  smaller model), not a policy problem.
- **Inefficiency B** (link-oblivious offload) is real in direction: an offload-by-default
  policy moves 6–10 TB per run regardless of the link and loses to discard-and-recompute
  at the measured bandwidth. The *mechanism* is visible in the decomposition (fetch >
  prefill).

**Established by v2 (3 seeds, every cell):**

- At the measured link and 120 sessions, offload-by-default and every form of
  offload-during-stalls — including the most favourable one, with oracle stall lengths
  and just-in-time prefetch — lose to plain LRU-leaf in every seed; the same policies
  beat LRU-leaf in `server_only`. **P5 holds** at the measured link; the mechanism's
  failure is aggregate link capacity, not per-request amortisation (§5b.4–5b.5).
- Spilling locally and never crossing the link by default (demote-local; cost-aware
  behaves identically here) beats LRU-leaf in all 120 cells by 4–5× on feasible
  devices, with zero link traffic and feasible NVMe write load. This is the first
  positive Phase II evidence.
- The boundary where offload stops losing is in (session count × link × request
  rate) space, not in tool-call duration alone (§5b.3); P2 as written is not
  supported for the offload mechanism — longer stalls *help* offload by thinning
  the request rate.
- **At fixed request rate** (§5b.7; seed 0, A100 + AGX, two links — a sensitivity
  read-out, not a 3-seed verdict) the baseline's hit-rate loss in `lab_mid` /
  `lab_slow` is unchanged by a 16× wider arrival window, so Inefficiency A is a
  tool-call-duration effect in its own right; the offload failure at the measured
  link also persists at every window.

**Not established:** the *magnitude* of the collapse under v2 (it depends on eviction
waiting for write-back and on the 2 h arrival burst; the unconstrained model says
offload wins at ≥ 75 Mb/s); any claim about TokenCake/CacheScout/CacheTTL by name (P1
untestable: control gate unmet); anything over "tool-call duration as such"
independent of request rate (the arrival window was fixed; F-3's 21-pt confound
stands and now visibly drives a ranking); real-hardware confirmation (E4 not run).

## 7. Limitations

- **Cost model v1 is wrong in three known ways** (§3). v2 fixes them; the rerun is E2b.
- **Trace shape is a coding agent's.** Only timing is autolab. A real lab trace with
  context growth does not exist yet (E3 finding-02).
- **No named SOTA policy is implemented**, so P1 is untested; what is tested is the
  *mechanism class* each depends on.
- **Server HBM / NVMe and edge HBM rates are literature defaults**: every row is
  UNCALIBRATED on those tiers. They matter little here (the link and prefill dominate),
  but a Jetson prefill calibration is missing entirely and is swept as a factor in E2b.
- **TTFT has no queueing, batching or decode**; it is a lower bound.
- **Belady-leaf is a sampled oracle** (256 candidates), so the headroom is a lower bound.
- **Links were measured over the GT VPN** and are a lower bound on bandwidth; an
  on-campus off-VPN measurement is still owed.
- **Request rate** was swept only at seed 0 on two devices (§5b.7); the main grid is at 7,200 s.
- **Tier capacities other than the device's are assumptions.** Edge DRAM 16 GB, edge NVMe
  1 TB, server HBM 64 GB / DRAM 512 GB / NVMe 4 TB were literals in the sweep driver, not
  measured on any edge device. The 1 TB edge NVMe is load-bearing: the 40-session sample's
  unique KV is 1.08 TB, so at 40 sessions the whole working set fits locally and offload
  never crosses the link (§5b.3's "beats in 55/60 cells" is this, not a property of low
  concurrency). Edge NVMe is now a sweep axis (§5b.8); edge DRAM and the server tiers are not.
- **Edge tier rates are a laptop's, GPU rates an L40S's.** `thinkpad_cpu_edge.yaml` (TigerLake,
  ext4 NVMe) supplies edge DRAM/NVMe bandwidth; `pace_gpu.yaml` (L40S) supplies prefill, KV
  geometry and HBM↔DRAM for every device. `jetson_orin.yaml` and `rtx3090.yaml` are empty
  templates. The NVMe rate used is the measured *sequential* 1.35 GB/s; the same file
  measured 63 MB/s for 4 KiB random reads and flagged that the tier model must choose. It
  never did; sequential is defensible for 3.67 MB blocks only if they are stored contiguously.
- **Cloud-side load is modelled only as spill capacity** (§5b.9): the server GPU's compute
  queue and other tenants' traffic are absent, so "a busy cloud" here means less space
  for this lab's parked KV, nothing more.
- Three seeds is thin given the measured spread.
