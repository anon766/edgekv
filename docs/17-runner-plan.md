# 17 — Runner plan: labgen → executed autonomous-lab workload runner (approved 2026-10-13)

> This is the plan dax approved on 2026-10-13 (plan-mode session), copied into the repo verbatim so the
> E4 README's references resolve. Status lives in `docs/04-experiment-log.md` and `experiments/E4-real-system/`;
> this file is not updated as milestones complete. Code: `src/edgekv/runner/`, `src/edgekv/analysis/{footprint,
> contention_threshold,runner_compare}.py`; jobs: `scripts/remote/pace/{runner_smoke,e2c_v3_sweep}.sbatch`.

# Plan — labgen → executed autonomous-lab workload runner (UniLabOS-compatible, battery closed-loop campaign)

Written 2026-10-13 from a read-only inspection of the repo (branch `e2-analysis-cost-model`,
`origin/labgen-stateful-context`, `third_party/Uni-Lab-OS` @ b7b5258 / v0.11.3), the E2/E2b
results, and web research on datasets, baselines and network measurements. Decisions taken
with dax on 2026-10-13: **battery fast-charging CLO is the primary executed workload; UniLabOS
is a hard requirement but integration is scoped to what the first proof of concept needs; PACE
GPUs now, real Jetson AGX / 3090 later; TokenCake and Continuum as forks, all four baselines
as labelled approximations.**

## Context

E2/E2b (analytical model, 3 seeds + sensitivities) established the baseline, three
inefficiencies and a strong local-spill candidate, but every result replays a *coding-agent*
trace (AgentX) with rescaled gaps, prices prefill on an edge GPU only, treats the server as
idle, and has no queueing, decode or closed-loop effects. The TA story needs the complementary
half: a credible embodied-lab workload, **executed** with a real model on real GPUs and real
processing of recorded instrument streams, then compared with the model's predictions on
matched configurations. E3's `labgen` is the seed (lab-shaped timing, real contention, schema-
conformant traces) but its only trace has 266 tokens of context in two hours and cannot
exercise a cache. This plan turns `labgen` into that runner without enacting the analytical
model's assumptions.

Two premises changed during inspection and are built into the plan:

1. **UniLabOS (vendored 0.11.3) has no offline mode.** `--addr local` only redirects to a copy
   of the Bohrium cloud that is not in the repo; every Resource-typed chemistry action
   (HeatChill, Filter, Separate, …) resolves vessels through the cloud API; ROS 2 Humble
   (RoboStack conda) is mandatory; its virtual devices cap or compress durations (HeatChill
   ≤ 100 s, separator ≤ 15 s, rotavap ÷10); `unilabos/devices/` (all virtual devices and the
   Neware battery driver) is under a **proprietary academic-only licence**, not GPL. The host's
   own REST API (`:8002`, `POST /api/v1/job/add`, `GET /api/v1/job/{id}/status`) does work
   locally for plain-argument actions. There is no LLM, MCP or battery-cycler simulator in it.
2. **No public trace of an LLM agent driving a physical lab exists** (`docs/15-autolab-
   workload-options.md`). The closest real artefacts are: the Attia 2020 closed-loop battery
   campaign (design + Severson/Attia per-cycle data), and the A-Lab GPSS agentic campaign
   (released prompts/schemas + CC-BY data).

Consequence: UniLabOS contributes its **interface and vocabulary** (device-graph JSON, registry
action schema, host job semantics, 26 protocol names, the Neware 720-channel driver's action
set); **timing and observations come from recorded data and literature**; the real UniLabOS
host is driven over `:8002` where that adds evidence (interface fidelity, later real
execution), with its licence boundary respected (we never copy or redistribute `devices/`).

---

## 1. Evidence inventory (to be written as `docs/16-evidence-inventory.md`, living)

Source of every row: `experiments/E2-tier-sweep/result.md` §5–§7, `docs/12-problem-statement.md`,
`docs/00-hypothesis.md` Result entries 1–2, E0/E1/F2/F3 results, E3 finding-02. Labels:
**AP** analytical prediction (simulator), **SR** synthetic/replay observation (simulator on a
real trace), **SM** actual serving measurement (vLLM), **MEAS** hardware measurement. Nothing
below is promoted beyond its label.

### 1.1 Baseline-mechanism shortcomings observed so far (all SR unless noted)

| Baseline | Mechanism / assumption (from its paper, verified 2026-10-13) | What we observed | Status | Artifact |
|---|---|---|---|---|
| **TokenCake** (2510.18586; vLLM v0.22 fork, Apache-2) | Offload idle KV to CPU DRAM at `call_start` if predicted stall > round-trip transfer and GPU pressure > 0.6; EWMA per-tool duration (α=0.5); gradual predictive upload before predicted return; tool latencies in its eval 0.1–30 s; ~24 GB/s PCIe implied | Mechanism proxies (`stall-offload(T)`, amortised, amortised+JIT prefetch with *oracle* durations) lose to LRU-leaf in every edge cell at 120 sessions on the measured link (300 s: 60/60, 3 seeds; others seed 0); same proxies win in `server_only` (0.13–0.83×). Break-even needs 32–128× the measured link. Amortised rule is non-monotonic in link speed; never beats LRU by >6 % anywhere swept | 300 s variant established (3 seeds); others seed 0; **all are proxies, not TokenCake** | fig3_phase_stall-offload*, fig9, fig12, §5b.5, §5b.10 |
| **Continuum / "CacheTTL"** (2511.02230; `vllm-continuum` fork "without the estimation") | Pin finished request's KV in GPU for a TTL = argmax over empirical per-tool duration CDF of benefit − memory-time cost; tool-call means 0.9–1.9 s (SWE-Bench/BFCL); evict on expiry; LMCache DRAM/SSD offload optional | **Not tested.** E0 showed TTL-300 identical to LRU on the coding trace; F-3/M2 showed 65–93 % of recompute falls past a 5-min TTL at lab timescales (mass movement only). E2 idle-KV: LRU already frees ¾ of stalled KV; 15–23 % of device byte-seconds retained through stalls | SR (E0, F-3), characterisation only | E0 result, F3 result, fig6 |
| **CacheWise** (2606.16824; code not released despite paper claim; traces repo only, no LICENSE) | Belady-approximating eviction using predicted time-to-next-reuse from tool metadata (TF-IDF+KMeans clusters of tool name/args, per-cluster duration distributions); prefix-aware SJF scheduling; GPU-only in main results, CPU offload variant 1.19× | **Not tested.** Its ceiling is bounded: offline Belady (sampled) gains 8–18 pt hit rate / 35–83 % TTFT over LRU on feasible devices, ≤1.5 pt on infeasible ones | SR, 3 seeds | fig2, §5.2 |
| **CacheScout** (2608.14624; not released) | Online-learned agent-transition graph → survival×recency×size eviction score; prefetch next agent's anchor with a 1-token request; CPU tier via LMCache; AutoGen inter-turn 0.3 s | **Not tested.** Nothing in E2 isolates learned-transition prefetch; stall-offload JIT prefetch changed TTFT <4 % | — | §5b.5 |
| **LRU-leaf** (vLLM/SGLang default) | recency | Hit 79→42 %, TTFT 4.3→12.9 s coding→lab_slow on A100 (3 seeds); unchanged at 16× wider arrival window in lab regimes (seed 0); 24–57 % of requests infeasible on 8/4 GB devices | established / seed 0 | fig1, fig5, §5b.7 |

### 1.2 Problem-characterisation insights and supporting artifacts

| # | Insight | Label | Artifact / config |
|---|---|---|---|
| I1 | Tool-call duration alone halves hit rate and triples TTFT (same trace, same capacity) | SR, 3 seeds; duration-at-fixed-rate part seed 0 | fig1_baseline_regime_v2, baseline_v2.csv; §5b.7 aw sweep |
| I2 | Headroom above LRU grows 8→18 pt with lab timescale on feasible devices; ≤1.5 pt on infeasible devices | SR, 3 seeds | fig2, verdicts_v2.csv |
| I3 | Offload-by-default is link-oblivious (3.1–3.5 TB/run at every link) and collapses under a FIFO link at 120 sessions (10³–10⁴×); magnitude depends on eviction waiting for write-back | SR direction 3 seeds; magnitude MD | fig3_phase_LRU-leaf_demote_edge_gpu_120s_v2, ablation_cost_model_a100_80g_v2.csv |
| I4 | Local spill never crossing the link beats LRU 4–5× in all 120 edge cells; worst 0.6× at 128 GB NVMe | SR 3 seeds; NVMe axis seed 0 | fig9, fig10, candidates_summary_edge_gpu_v2.csv |
| I5 | Whether offload touches the link is working-set ÷ local storage, not session count (40-session set = 1.08 TB) | SR seed 0 | fig10, §5b.8 |
| I6 | Below ~20 edge sessions the device is uncontended (LRU 95–96 %); shipping KV during stalls loses even with one session on per-transfer price alone | SR seed 0 | fig11, §5b.9 |
| I7 | RTT irrelevant (1 vs 14 ms identical); offload break-even at 8–16× measured link; link-crossing policies lose 10⁴–10⁵× on cellular/satellite/business lines | SR seed 0 | fig12, link_speed_v2.csv, docs/14 |
| I8 | Simulator tracks vLLM prefix cache to 0.002 pt (1 session) / 0.03 pt (4 sessions) | **SM** | results/e2/apc_rounds, E1 |
| I9 | Measured constants: 57,344 B/token (Qwen2.5-7B); L40S prefill quadratic (4 % residual); HBM↔DRAM 27 GB/s; campus link 74.7/121 Mb/s 14 ms over VPN; TraceLab p99 tool round 188 s | MEAS | calibration/*.yaml |

### 1.3 Mechanistic explanations still tentative

- The offload collapse magnitude (eviction waits for write-back; 2 h arrival burst; local moves asynchronous and free; no GPU queueing). Ablation bounds it, serving measurement does not exist.
- "Recency evicts exactly the sessions about to return" (I2's interpretation): inferred from Belady headroom, not from an online policy.
- Idle-KV retained through stalls (15–23 %) as the resource stall-aware policies target: byte-second accounting in the simulator only.
- Whether lab agents accumulate context like coding agents (E3 finding-02: artifact vs real) — unresolved; the runner's first job is to measure it.
- Cloud-side load modelled only as spill capacity; prefill placement not expressible.

### 1.4 Negative results and conditions where the baselines' mechanisms work

- `server_only` (27 GB/s local DRAM): offload 0.55×, stall-offload 0.83/0.20/0.13×, demote-local 0.08× vs LRU — the mechanisms are fine where designed.
- Link ≥ 1 Gb/s symmetric (class A wired LAN): offload-by-default at/near break-even; local spill still 4–5× better.
- ≤ 5 edge sessions: nothing to win for any policy (LRU 95–96 %).
- 1 TB edge NVMe at 40 sessions: offload never touches the link (= local spill).
- Amortised stall-offload on cellular/VSAT links: ≈ LRU (its own rule rarely fires).
- Cost-aware per-block pricing: identical to local spill by default; queues behind itself at ×10 prefill — a negative result that defines component 2's requirement.

### 1.5 Inconsistencies to fix in the inventory pass (found 2026-10-13)

Duration-at-fixed-rate stated as both established and not; upstream utilisation 36 % vs ~40 %; offload bytes 3.1–3.5 / 3.2 / 3.3 TB; simulated span "~52 h" (v1) vs "154 h" (v2); stall-offload bytes 10→104 TB (60 s) vs 3.2→98 TB (300 s); median chain 1,552 blocks (finding-01) vs 1,387 (`tier_sweep` docstring) vs 88,768 tokens (M1). The experiment log lacks entries for the §5b.7–§5b.10 runs.

### 1.6 Insight → mechanism → lab behaviour → runner experiment

| Insight | Baseline mechanism/assumption | Plausible lab behaviour | Confirming / falsifying runner experiment |
|---|---|---|---|
| I3, I7 | TokenCake A1: offload target local & cheap | KV of a cycling channel parked on a server across a campus/lab link | **R1** (lead-time test): TokenCake fork with real stall-event durations at 8 and 48 channels; measured TTFT vs LRU at emulated 75 Mb/s and 1 Gb/s |
| I1, I2 | Continuum A2: TTL from seconds-scale tool CDF | Tool CDF has a ~50-min mode (cycle) and 10-min mode (charge step) | **R2**: Continuum fork learns the real per-tool CDF; does its TTL pin through a cycle? measure pinned-KV residency and preemptions under the 8 GB class |
| I2, 1.3 | CacheWise/CacheScout: predicted next reuse from metadata | Next reuse is *known* from the protocol (cycle length, step boundaries) | **R3**: oracle-return-time retention (our approximation) vs recency in simulator replay of the recorded trace; measured upper bound via scripted prefetch in vLLM |
| I6, I5 | A3 single global cache | 48 channels × growing contexts exceed 8/40 GB classes | **R4**: residency/preemption/recompute vs KV budget class with real vLLM |
| E3 finding-02 | all: context accumulates | Per-cycle observation growth tens vs hundreds of tokens | **R5**: measured tokens/round, prefix-reuse depth, context growth vs TraceLab/AgentX statistics (structural check finally run) |
| I3 magnitude | FIFO write-back on critical path | Many channels finishing cycles together (round starts) | **R6**: closed-loop burst: do serving delays shift later arrivals; open- vs closed-loop difference |
| 1.3 | analysis competes with serving | per-cycle feature extraction and early-prediction fit on the edge host | **R7**: TTFT with/without co-located processing |
| I8 | model fidelity | — | **R8**: simulator replay of the recorded trace vs measured TTFT/hit per request, policy ranking, crossover location |

---

## 2. The experiment: battery fast-charging closed-loop optimisation (Attia 2020 design)

**Why this one.** It is a published closed-loop autolab (Attia et al., Nature 2020): a
48-channel Arbin cycler at 30 °C, 224 six-step 10-minute fast-charging protocols, each cell
cycled 100 cycles (~4 days, ~50–60 min per cycle: 9–13 min charge to 80 % SOC + 1C CC-CV to
100 % + 4C CC-CV discharge + rests, with an internal-resistance pulse test at 80 % SOC), early
prediction of cycle life from cycles 10 and 100 (ΔQ(V) features, Severson 2019), Bayesian
optimisation choosing the next round of 48 protocols; 16 days for the campaign. Its data
(Severson 2019: 124 cells, 3 batches, 72 protocols; Attia 2020: ~45 cells, 224-protocol
space) are public per-cycle time series with recorded time. UniLabOS ships a Neware battery
test system driver (720 channels, plate model, `submit_from_csv`, `query_plate_action`,
`export_status_json`), so the runner's device layer has a real UniLabOS counterpart.

**What naturally stresses the cache (justified by the lab design, not injected):**

| Stress | Where it comes from | Ordinary condition | Challenging but plausible condition |
|---|---|---|---|
| Variable physical waits | charge step 9–13 min; full cycle 50–60 min; IR test; rests of 1 s–5 min by batch | observation once per cycle (~1 h) | observation after the charge step **and** after discharge (two per cycle, 10–45 min apart: the protocol already has an 80 % SOC checkpoint) |
| Concurrent experiments | 48 channels per cycler; Neware supports 720 | 8 channels | 48 channels; 2 cyclers (96) |
| Bursty requests | all channels start a round together; cycles end within minutes of each other early in a round, drift later | — | round boundaries; BO round = 48 fresh contexts within minutes |
| Delayed context reuse | each channel session returns after a whole cycle; the campaign agent returns when a channel frees (hours) | — | lab_slow boundary exactly |
| Context growth | per-cycle observation appended to the channel transcript; 100 cycles per cell | compact JSON summary (~150 tokens/cycle → ~15k tokens at cycle 100) | summary + dQ/dV peak table + anomaly narrative (~400 tokens/cycle → ~40k) |
| Context replacement | campaign agent's "all results so far" JSON is rebuilt per BO round (GPSS style) | appended in cycle order (prefix stable) | re-sorted by predicted life (prefix churn) |
| Conditional branches | early termination when predicted life < threshold or anomaly (temperature excursion, capacity drop, IR jump); BO picks next protocol; safety flag on anomaly | rare | frequent in the exploratory round |
| Serving/analysis contention | feature extraction (spline fit, Qdlin 1,000-pt interpolation, ΔQ features, elastic-net prediction) on the edge host | off-host | co-located with the edge vLLM |

**Lead-time question (R1), stated up front.** At cycle 100 a channel transcript is ~15–40k
tokens → 0.9–2.3 GB KV (57,344 B/token). Over the measured link (121 Mb/s up / 75 Mb/s down)
that is 1–2.5 min up and 1.6–4 min down per channel; one channel's cycle gap (~50 min) covers
it, **48 channels' worth does not** (48 × 2.3 GB = 110 GB ≈ 2 h upstream). Whether keeping
idle contexts resident wastes scarce memory is the R4 measurement (residency × gap at the
8/40/64 GB classes). Both are left open for the runner to answer.

**Regime mapping.** Per-cycle cadence (~1 h) sits at the `lab_mid`/`lab_slow` boundary; the
two-observation variant adds a 10-min gap (`lab_mid`); BO rounds add hour-to-day gaps
(`lab_slow`). No gap is invented; all come from the protocol.

**Secondary experiment (after M3):** A-Lab GPSS halide-spinel campaign (CederGroupHub/
`alab_gpss_public`: OpenAI-Agents-SDK agents with Pydantic outputs; inputs = JSON rows
`{composition, synthesis_temperature, xrd_analysis_result{weight_fractions, rwp, missing_peaks,
extra_peaks}, ionic_conductivity}` in Ward clusters of ≤80 compositions (~30k tokens); heating
21 h/cycle, 2 furnaces × 6 crucibles, XRD 8 min, EIS; data CC-BY 4.0 Zenodo 19396297, 87 MB).
It supplies the large-shared-prefix, 21-hour-gap, structured-JSON condition.

---

## 3. Public instrument data: modality, dataset, pipeline

**Modality:** battery cycler time series (voltage, current, temperature, charge/discharge
capacity vs time) — the actual observation stream of the Attia campaign.

**Primary dataset:** Severson 2019 + Attia 2020 at `https://data.matr.io/1` (`.mat`/`.pkl`;
per cell: policy, cycle_life, barcode, channel; per cycle summary: cycle, QD, QC, IR, Tmax/
Tavg/Tmin, chargetime; within cycle: t, Qc, I, V, T, Qd, dQdV, Qdlin (1,000 pts 3.5→2.0 V),
Tdlin). **Licence not stated anywhere found** (Nature Energy "available at data.matr.io");
**M0 verifies on the record page** and otherwise falls back to CC-BY 4.0 sets (Zenodo
16538328: 9 NMC cells, raw 5.5 GB, various charging protocols; BatteryArchive CC-BY sets;
ISU-ILCC 251 cells, licence to check). Pacing (cycle structure, durations) comes from the
papers either way and is labelled **literature-derived**; recorded `t` within a cycle is
preserved where the primary dataset is used.

**Stream description to document in M1 (measured from the files, not assumed):** samples per
cycle and sampling interval (Arbin logs on time/ΔV triggers; expected ~10³ points per cycle),
bytes per cycle raw (CSV/float64 ~ tens–hundreds of KB), order (cycle-major, step-major),
scan boundaries (charge step ends at 80 % SOC → IR pulses → CC-CV → rest → discharge → rest),
burst structure (48 channels phase-locked at round start), feedback cadence (per step / per
cycle / per round).

**Processing pipeline (executed software, numpy/scipy):** per cycle → capacity, IR,
temperature stats, Qdlin, ΔQ(V) vs cycle 10 (variance, min, skew/kurtosis — Severson's
features), dQ/dV peak positions, anomaly rules (T > 35 °C, capacity drop > x %, IR jump) →
JSON observation (**this is what enters the prompt**); at cycle 100 (or early stop) → elastic-
net early prediction; per round → BO acquisition over the 224-protocol space restricted to
protocols with recorded data (static-replay limit, below). The analysis **affects** (i) what
the agent sees, (ii) when it is called (after each step/cycle; immediately on anomaly), (iii)
what happens next (stop/continue/flag; which protocol the freed channel runs).

**Keep distinct (table in `docs/16`):** raw instrument bytes per cycle → processed observation
bytes → prompt tokens added per cycle → reusable prefix tokens → KV bytes (tokens × 57,344).
Large raw volume (tens of MB per channel per campaign) does **not** become context.

**Limits of static replay:** a channel can only run a protocol that exists in the dataset
(Severson: 72 protocols on 124 cells; Attia: subset of 224), so BO choices are restricted to
the covered set and the restriction is logged; repeated choice of one protocol replays
another cell with that protocol or, when exhausted, a cell with the nearest protocol
(labelled). New measurement actions (e.g. an extra IR pulse) cannot be answered; the action
vocabulary is restricted to what the recorded stream supports.

---

## 4. UniLabOS integration (scoped to the proof of concept)

**Pinned version:** `third_party/Uni-Lab-OS` @ `b7b5258` (v0.11.3, 2026-09-04). Paper
2512.21766 for the architecture (edge intranet / cloud extranet, ROS 2/DDS, host node).

| Layer | labgen today (stateful branch) | UniLabOS contributes | We add |
|---|---|---|---|
| Device/resource model | `Device` with asyncio lock + log-normal durations; no state, no readings | graph JSON `{nodes[{id,type,class,parent,config,data}], links}`; registry action schema (goal/feedback/result); Neware driver action set (`submit_from_csv`, `query_plate_action`, `get_plate_status`, `export_status_json`, 720 channels, plates) | `runner/unilab_graph.py`: load/validate UniLabOS graph JSON; `runner/devices/cycler.py`: a **replay-backed cycler** implementing the Neware action names with per-channel state, async actions, feedback, errors (original code; interface-compatible) |
| Protocol / action graph | 7-node Grignard DAG | 26 protocol names, workstation semantics, job status codes 0–6 | battery CLO protocol graph (charge-step → IR → CC-CV → discharge → observe → decide → next cycle / BO) in the same node schema |
| Execution interface | in-process | host REST `:8002` `job/add` + `job/{id}/status` | `runner/host.py`: same REST surface served by labgen (so an agent/tool layer talks to either); `runner/unilab_adapter.py`: forwards plain-argument actions to a real UniLabOS host when `--unilab-host` is set |
| Agent | planner/safety on llama-server completions | — (no LLM in UniLabOS) | OpenAI-compatible chat client to vLLM, structured outputs, transcripts per session |
| Timing | log-normal regimes | **not usable** (capped virtual durations) | recorded timestamps from the dataset; literature cadence where absent |

**Real-host spike (M0b, 2–3 h, not on the critical path):** RoboStack Humble env on a PACE
compute node; `unilab -g unilabos/test/experiments/virtual_bench.json --ak x --sk x --addr
http://127.0.0.1:<stub>/api/v1 --app_bridges none --skip_env_check --disable_browser`; a
10-line stub returning 404; drive `workbench_1 auto-*` actions over `:8002`; record job
latencies. Outcome decides whether later milestones route the cycler's *status/submit* actions
through the real host (fidelity claim: "executed through UniLabOS's host") or stay interface-
compatible only. **Licence boundary:** we run UniLabOS as an external process; nothing from
`unilabos/devices/` is copied; results derived from running its device code are reported as
"executed under DP Technology academic licence", which is acceptable for coursework but must
be flagged for any publication.

**Component labels (used in every figure/table):** *executed software* (vLLM, agents,
processing pipeline, recorder, labgen host), *simulation/replay* (cycler from recorded data;
simulator policies), *literature-derived* (cycle structure/durations where not recorded; link
profiles other than the measured one), *explicit assumption* (KV budgets per device class,
compression factor, tier capacities).

---

## 5. Connecting the runner to E2 without circular validation

### 5.1 Analytical-model variables → measured trace fields

| Model input (tier_sweep / Engine) | Measured in the runner | Notes |
|---|---|---|
| events `(t, session, chain, in_tokens, api)` | recorder: request submit time, session id, prompt token ids → 64-token chained hashes (from `/tokenize`), prompt tokens, measured LLM latency (api := `total_duration`), tool start/end | converter `schema→events` (new); 16-token vLLM blocks aggregated to 64 (hash parity test) |
| tool-call gap (regime) | recorded step/cycle durations | no retiming; `retime.py` unused here |
| `kv_bytes_per_token` | model config (measured 57,344) | unchanged |
| `recompute_time(n)` | **calibration run** on the actual GPU used (prefill_bench) | separate from validation runs |
| fast-tier capacity | `--kv-cache-memory-bytes` of the edge vLLM | exact |
| link bandwidth/RTT/queue | proxy settings + proxy self-test (achieved throughput) | achieved, not nominal |
| local tiers | LMCache CPU tier size (`max_local_cpu_size`) | edge DRAM; NVMe tier only if LMCache local disk is enabled |
| policy | vLLM default (LRU-leaf proxy), LMCache offload (offload proxy), forks (TokenCake, Continuum), scripted prefetch | map each to simulator policy; note vLLM's prefix cache is 16-token-block LRU with tail-first free (see `calib/apc_sim.VllmPrefixCache`) |
| outputs: hit rate, TTFT, recompute, transfer, link bytes, evictions | `prompt_tokens_details.cached_tokens`, `first_token_ms`, `/metrics` prefix_cache_hits/queries, num_preemptions, gpu_cache_usage_perc, LMCache stats, proxy byte counters | per request and per run |

### 5.2 Calibration vs validation (never fit on the validated outcome)

- **Calibration runs** (per GPU model used): `prefill_bench` on that GPU (recompute curve);
  `hbm_bench` (HBM↔DRAM); LMCache CPU offload round-trip microbench; proxy throughput/RTT
  self-test at each profile; vLLM block-size/prefix-cache behaviour via the existing APC gate
  (already matches to 0.03 pt). These produce `calibration/pace_<gpu>.yaml` entries.
- **Validation workloads:** the recorded CLO traces at configurations not used for
  calibration (channel counts, KV classes, link profiles, policies). Parameters are frozen
  before validation runs; the comparison script refuses rows whose calibration SHA postdates
  the validation run.

### 5.3 Comparisons on matched configurations

1. Predicted vs observed per-request TTFT and cached-token fraction (trace-conditioned
   prediction: simulator replays the *recorded* arrivals).
2. Policy ranking correctness (Kendall τ over {vLLM-LRU, LMCache-offload, local-spill
   approximation, TokenCake fork, Continuum fork}) per configuration.
3. Crossover location: link speed and channel count where offload stops losing (model: 8–16×
   measured link at 120 sessions; runner: measured at the emulated profiles).
4. Causal agreement: does the measured loss decompose the same way (fetch vs recompute vs
   write-back wait) — from LMCache/proxy counters vs simulator decomposition.
5. Discrepancies attributable to omitted effects: queueing/batching (max_num_seqs), decode,
   chunked prefill, 16- vs 64-token blocks, prefill on server, closed-loop arrival shifts.

Uncertainty: ≥3 repeats per executed configuration (different seeds for channel-to-cell
assignment); report ranges; the simulator's seed spread (median 0.7 pt) as the floor.
**Open-loop vs closed-loop:** every executed run is closed-loop (serving delays shift later
arrivals); the simulator replays the recorded (closed-loop) arrivals open-loop; a second
simulator pass with arrivals from the *ordinary* run predicts the *challenging* run to test
"predicting a future execution", reported separately.

### 5.3b Analytical model v3: the data streams occupy memory too

E2's model gives every tier to KV: device KV budget = HBM − weights (spec sheet), edge DRAM
16 GB and NVMe 1 TB are KV spill only, and the server is idle. In a real lab host the same
memory holds the instrument streams and the analysis that produces the observations. v3 makes
that explicit so the "minimum sessions for contention" number (E2 §5b.9: uncontended below
~20 sessions, LRU 95–96 % at ≤ 10) is derived from the right capacity.

**Footprint components (per host, time-varying), all read from the manifest/recorder or
literature, never tuned to the validated outcome:**

| Component | Lives in | Parametrisation | Source |
|---|---|---|---|
| Raw acquisition buffer | edge DRAM (then NVMe archive) | `bytes_raw_per_cycle × channels × retention_cycles` | measured in M0/M1 from the dataset (samples × fields × 8 B; Arbin ~10³ points/cycle expected) |
| Processed observations + per-cell feature store (Qdlin 1,000 × float64 per cycle, ΔQ features, summaries) | edge DRAM | `bytes_obs_per_cycle × channels × cycles_done(t)` | measured from `features.observation` outputs |
| Analysis working set | edge DRAM (CPU) or HBM if GPU-accelerated | peak RSS of the pipeline per concurrent analysis × concurrency | measured (`processing.cpu_s`, RSS) |
| Serving stack non-KV memory | HBM | weights + activation workspace + CUDA graphs = HBM − `kv_cache_size` reported by vLLM | measured from `server.log` ("GPU KV cache size: N tokens") per GPU class |
| LMCache / offload staging buffers | pinned edge DRAM | `max_local_cpu_size` + pinned staging | config |
| Server-side spill space | server HBM/DRAM | existing `--server-hbm-bytes/--server-dram-bytes` axes | assumption / sweep |

**Engine change (small):** `TierStack` tiers gain `reserved_bytes: Callable[[t], float]`
(default 0); `TieredCache._make_room` and the infeasibility check use
`cap − reserved(t)`. `tier_sweep` gains `--data-footprint <yaml>` naming the per-component
parameters and a growth model (`per_cycle × channels × cycles(t)`, with cycle time from the
regime or the recorded cadence), plus `--device-kv-budget-from vllm|spec` so the device budget
can be the number vLLM actually reports for that GPU instead of the spec-sheet subtraction.
Resume keys extended (`data_footprint` id). Legacy and v2 rows keep identity (reserved = 0).

**Outputs:** (i) `fig13_contention_threshold_v3.png`: LRU-leaf hit rate and first-eviction
session count vs sessions (1…120) for footprint = none / measured / rich-observation, per device
class; the **minimum-sessions-for-contention** is read off as the first session count where
hit rate drops below 95 % or the first eviction occurs, and reported with and without data
footprint; (ii) the same for the fixed-capacity local tiers (edge DRAM 16 GB with and without
buffers), which decides whether local spill's 4–5× survives the data's presence; (iii) a
`contention_threshold_v3.csv` consumed by the runner plan to pick the M3 channel counts (the
executed 8/48 points should bracket the predicted threshold).

**Validation against the runner (not circular):** v3's threshold is a prediction; M1/M3's
measured `gpu_cache_usage_perc`, preemptions and cached-token fraction at 8 and 48 channels
test it. The footprint parameters come from byte counts, not from the hit rate.

### 5.4 What each side can say

- Both: ranking of local spill vs offload vs LRU at the measured-link class; infeasibility on
  8 GB class; idle-KV residency share.
- Runner only: closed-loop burst effects, queueing/decode, analysis–serving contention,
  real context growth of a lab agent, real tool-duration CDF a TTL/EWMA learner sees.
- Analytical sweeps only: 3-seed verdicts across 12 link profiles × devices × regimes, request-
  rate and NVMe axes, 120-session scale that the executed runs will not reach.

---

## 6. Source-backed parameters (sensitivity sweeps marked ⟂)

| Quantity | Value | Source | Status |
|---|---|---|---|
| Cycle structure | charge 0→80 % SOC 9–13.3 min (72–224 protocols), IR pulses at 80 % SOC, 1C CC-CV to 3.6 V, 4C CC-CV discharge to 2.0 V, rests 1 s–5 min | Severson 2019 Methods; Attia 2020 Methods | literature |
| Cycles per cell / campaign | 100 cycles ≈ 4 days; 48 parallel; 16 days; 224 protocols | Attia 2020 | literature |
| Early prediction | features from cycles 10 and 100 (ΔQ100−10(V) variance etc.); elastic net | Severson 2019; Attia 2020 | literature, re-implemented |
| Per-cycle data | Qdlin 1,000 points 3.5→2.0 V; raw t/V/I/T/Qc/Qd | data.matr.io record | measured in M1 |
| KV per token | 57,344 B (Qwen2.5-7B fp16) | calibration/pace_gpu.yaml | MEAS |
| Device KV classes ⟂ | 64 GB (A100), 40 GB (AGX), 8 GB (3090), 4 GB (Orin) | tier_sweep DEVICES | assumption (spec-sheet) |
| Campus→cloud RTT | 15 ms GT→us-east-1 / LLM APIs; 71 ms → us-west-2; 2 ms → GCP edge | measured 2026-10-12 (docs/14 §2) | MEAS |
| Campus link, achieved | 74.7 ↓ / 121 ↑ Mb/s, 14.4 ms (VPN) | calibration/link_profiles.yaml | MEAS, lower bound |
| Campus vs Science DMZ, achieved | campus host ~50 Mbps untuned, DMZ host ~1 Gbps on 10 Gbps links; p95 RTT 35–55 ms external, ~10 ms campus–DMZ, ~8 ms attributable to inline firewall/ACLs; campus loss 1–2 % | Mutter & Shannigrahi 2407.01822 | literature (capacity ≠ achieved) |
| UMass–MGHPCC | iperf 95.6 Mbps (campus, 4 streams) vs 9.40 Gbps (DMZ); FDT 10 GB disk-to-disk 91.6 Mbps vs 6.68 Gbps (1 stream) / 9.19 Gbps (4); RTT 5.42 ms Internet vs 3.48 ms DMZ (−35 %) | Xu et al. SC17/FGCS | literature |
| Low-end classes ⟂ | cellular 30/5 Mb/s 60 ms; Starlink 100/15 40 ms; vessel VSAT 20/20 600 ms; business 300/30 20 ms | docs/14 survey | literature-derived profiles |
| GPU↔CPU KV path | 27 GB/s pinned (L40S PCIe); TokenCake implies ~24 GB/s | calibration; TokenCake paper | MEAS / literature — **not** a campus number |
| In-lab wireless ⟂ | Wi-Fi 6 / private 5G 62–67 ms e2e for a robot stream | CMC lab study (docs/14) | literature |

Separate throughout: bandwidth capacity vs achieved throughput (use achieved); RTT vs one-way
delay (model pays one RTT per pipelined transfer; proxy injects RTT/2 each way); network delay
vs inference/queueing (recorder separates `first_token_ms` from transfer counters); device-data
transfers (cycler → edge host, raw bytes, local LAN or in-process replay) vs prompt transfers
(client → vLLM, tokens) vs KV transfers (edge ↔ server tiers via LMCache, bytes, through the
proxy).

---

## 7. Instrumentation and fair comparison

**Correlated event log (JSONL, one schema):** `request` {run_id, session_id, agent_role,
round_idx, submit_ts, first_token_ts, done_ts, prompt_tokens, cached_prompt_tokens,
output_tokens, block_hashes64, prompt_sha, model, kv_budget_bytes, policy}; `tool` {session_id,
name, action_args_sha, start_ts, end_ts, status, device_id, channel}; `acquisition` {channel,
cycle, step, bytes_raw, samples, t_start_phys, t_end_phys}; `processing` {channel, cycle,
bytes_in, bytes_out, cpu_s, host}; `cache` (scraped every 5 s) {prefix_cache_queries, hits,
num_preemptions, gpu_cache_usage_perc, lmcache_{hits,misses,bytes_in,bytes_out}, proxy_{bytes_up,
bytes_down,queue_depth}}; `decision` {session_id, kind ∈ continue/stop/flag/bo_pick, args}.
Physical clock and compressed wall clock both recorded (§4 of the architecture).

**Metrics:** TTFT (p50/p95/mean), per-turn latency, per-channel cycle completion time and
campaign completion time, recomputed tokens (prompt − cached), preemptions, KV residency and
idle residency (byte-seconds, from `gpu_cache_usage_perc` and per-session block ownership),
useful / late / unused prefetches (forks: from their own counters or from cached-token deltas
after a prefetch), bytes moved per tier and over the link, analysis interference (processing
cpu_s and TTFT with/without co-location).

**Baselines under one harness:** same model (Qwen2.5-7B-Instruct fp16, YaRN to 131k), same KV
budget bytes, same `max_num_seqs`, same trace (recorded arrivals replayed closed-loop by the
runner), same tiers (CPU tier size; remote tier via proxy). Per baseline: TokenCake (**fork**,
vLLM v0.22 env; stall events from the runner's tool start/end with its own duration estimate,
not ours), Continuum (**fork**; `--scheduling-policy continuum`; its TTL learner fed by real
tool gaps; note "preview without the estimation"), CacheWise (**approximation**: simulator
policy with predicted-next-reuse from per-tool duration clusters; plus an upper-bound scripted-
prefetch run in vLLM), CacheScout (**approximation**: simulator policy with learned session-
transition graph; prefetch of next agent's anchor). Faithful vs approximation labelled in every
figure; forks run on their own vLLM versions, so **cross-fork TTFT is compared as ratio to
that fork's own LRU baseline**, never absolute across forks.

---

## 8. Architecture and milestones

Verified during design (vLLM 0.29 source in `edgekv-vllm`): chat and completions accept
`return_token_ids`; `/tokenize` accepts `messages` + `add_generation_prompt`;
`--enable-prompt-tokens-details` yields `usage.prompt_tokens_details.cached_tokens`;
`LMCacheConnectorV1` exists but the `lmcache` package is **not installed**; native
`OffloadingConnector` (CPU tier) is present. Severson/Attia `.mat` are v7.3 (HDF5 → `h5py`).
`Engine.run()` exposes only aggregates (`RunResult.ttfts` list); a per-request record is a
small addition. The labgen branch's `block_hashes()` lifts into `traces/hashing.py`.

### 8.1 Layout (new package `src/edgekv/runner/`; labgen reused by import, not forked)

```
src/edgekv/traces/hashing.py     block_hashes(ids, tok_per_block) (from labgen branch), common_prefix_blocks()
src/edgekv/traces/io.py          dump_trace()/load_trace() for schema.py; tolerant of new/absent fields
src/edgekv/traces/schema.py      + optional fields: Request.llm_latency_s, ttft_s, wall_time, role, prompt_sha,
                                   request_id, preempted; ToolCall.wall_duration_s, device_id;
                                   TraceMeta.time_compression, clock, run_manifest   (all defaulted)
src/edgekv/runner/
  manifest.py        RunManifest (git sha, calib SHAs, vLLM flags, KV bytes, dataset sha+licence, K, link, engine)
  clock.py           CampaignClock(K): phys = K·(wall−t0); sleep_physical(d) sleeps d/K; startup guard K·ttft_p95 < 5 % median gap
  datasets/battery.py   ingest_mat(.mat→npz per cell, index.json with sha256+licence), load_cells(), protocol_table(), licence_check()
  datasets/alab_gpss.py (secondary experiment; same CycleStream interface)
  instruments/stream.py   CycleStream: yields recorded cycles at recorded (compressed) times
  instruments/cycler.py   ArbinCycler(n_channels, cells, protocols, clock): start_protocol(ch, proto)→cell (round-robin over tested cells, nearest-protocol substitution logged), read_cycle(ch) (shared DAQ asyncio.Lock, labgen Device pattern), stop(ch, reason)
  instruments/features.py observation(cycles, k, ref=10) → {cycle, qd, qd_fade_pct, ir, t_max, t_avg, charge_time_min, dq_var, dq_min, dq_mean, dq_skew, dq_kurt, dq_at_2v, anomalies[]} (≤ ~400 tokens JSON)
  protocol/graph.py       LabGraph.load/dump of UniLabOS-shape JSON; GraphNode{id,type,class,parent,config,data}; GraphLink{source,target,type,port}
  protocol/actions.py     ActionSpec{name, goal, feedback, result, resource_typed}; registry-style YAML data/runner/registry_battery.yaml
                           (actions: start_protocol, read_cycle, stop_channel, flag_channel, plan_round, manual_confirm)
  protocol/executor.py    Executor ABC → EmulatedExecutor; UniLabOSHostAdapter (POST :8002/api/v1/job/add, poll job/{id}/status; refuses resource_typed)
  agents/llm.py           ChatClient (httpx, stream + include_usage, return_token_ids, response_format=json_schema, warmup rows), ServerTokenizer (/tokenize messages)
  agents/transcript.py    ChatTranscript: append-only messages; tool results enter as `user` turns (byte-stable prefix under Qwen2.5 template)
  agents/channel_agent.py decide(obs) → {action: continue|stop|flag, reason, confidence}
  agents/campaign_agent.py checkpoint(summary) at cycles 10/50/100; plan_round(results, candidates) → 48 protocol ids (schema-enforced); bo.py numeric early-prediction (elastic net fit on *other* batches) + Thompson helper given as a tool result
  recorder.py             RequestRecorder.start/finish → requests.jsonl (superset of session_runner's record so calib.apc_sim.replay_concurrent runs unchanged) + prompts/<sha>.json; MetricsScraper (/metrics every 10 s → metrics.jsonl)
  campaign.py             run_campaign(cfg): per-channel loop (read_cycle → decide → stop/continue), campaign loop (round complete → plan_round → assign), checkpoint.json per cycle, --resume (embers preemption)
  to_schema.py            recorder JSONL → schema Sessions + TraceMeta (16- or 64-token hashes; physical or wall clock)
  convert.py              events_from_sessions(sessions, namespace=global|session, clock, api_from=llm_latency_s) → (t, session_idx, chain, in_tokens, api)
  replay.py               replay_open_loop(trace, engine=vllm|tokencake|continuum): token-id prompts at fixed arrivals, ignore_eos, max_tokens = recorded output; replay_closed_loop = run_campaign same seed
  linkproxy.py            LinkProxy(listen, target, down: Shaper, up: Shaper): one store-and-forward drainer per direction over a shared queue (one link, as tiers.LinkQueue models), token bucket + one-way delay; counters.json; --selftest --profile <name> (loads rates via sim.cost.load_link)
  engines/tokencake.py, engines/continuum.py   fork adapters (M5)
src/edgekv/sim/engine.py          Engine(..., record_requests=False) → RunResult.per_request [{i,t,session,n_blocks,hit_blocks,transfer_s,recompute_s,evict_wait_s,ttft_s,infeasible}] (legacy regression test must still pass)
src/edgekv/analysis/runner_compare.py   recorder vs /metrics deltas; apc_sim.replay_concurrent per round; Engine server_only per-request vs measured; contended/uncontended split from metrics.jsonl; refuses if calibration SHAs changed since the recording
src/edgekv/analysis/runner_report.py    figures/tables (M6; dataviz skill first)
scripts/remote/pace/runner_{smoke,campaign,replay,link}.sbatch   (template: apc_gate.sbatch: serve() with --kv-cache-memory-bytes, metrics(), owner.job guard, run.json, --requeue)
data/runner/registry_battery.yaml, data/runner/graph_battery_48ch.json
experiments/E4-real-system/{README.md (pre-registered acceptance thresholds), result.md, figures/}
```

Recorder row (per LLM request): `session_id, round_idx, request_id, role, submit/post/first_token/
complete timestamps (wall), first_token_ms, total_duration_ms, phys_arrival_s, prompt_len,
prefix_len (full-block common prefix with the session's previous prompt+output ids), input_len,
output_len_actual, finish_reason, server_{prompt,completion,cached_prompt}_tokens, prompt_sha,
prompt_token_ids, output_token_ids, block_hashes_16, tool_calls[{name, device_id, phys_start_s,
phys_duration_s, wall_duration_s, status}], kv_cache_memory_bytes, max_num_seqs, warmup`.

### 8.2 Time compression, link emulation, calibration rules

- **One global K** (`CampaignClock`): instrument waits sleep d/K; LLM calls, grammar compile and
  HTTP run at real speed; both clocks recorded per request and per tool call. Order-dependent
  cache behaviour is preserved while K·latency ≪ gap (guard enforces; recorder reports
  `max(K·ttft)/median_gap`). **Invalidated by K>1 and labelled:** time-thresholded policies
  (TTL, TokenCake's estimated stall, Continuum) must receive compressed estimates
  (`estimated_duration_s/K`); link runs use K=1 by default (7-h embers window ≈ 7–8 cycles per
  channel) or scale the proxy (`rate·K`, `owd/K`, valid while `owd/K` > ~0.1 ms node RTT) and are
  tagged `link_scaled_by_K`; TTFT is always reported in wall seconds. A 4-day round at K=48 is
  ~1.7 h wall (one embers job per round, resume on preemption).
- **Link emulation:** edge vLLM → `LinkProxy` (127.0.0.1:P) → `lmcache_server` (same node with
  `--mem=200G` as the "server DRAM" tier; one two-node check via `sbatch --nodes=2` + `srun -w`).
  Edge flags: `--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'`,
  `LMCACHE_CONFIG_FILE` with `remote_url: lm://127.0.0.1:P`, `remote_serde: naive`; arms: no
  connector (= `lru_drop`), `local_cpu: true` (= demote-local), remote via proxy (= demote across
  link). Self-test must hit the profile's rates ±5 % and handshake RTT ±1 ms; results enter
  `calibration/link_profiles.yaml` only through the self-test (`measured: true, method:
  "linkproxy selftest"`). Limits stated: no loss/jitter dynamics; asyncio ceiling ~1–3 Gb/s
  (≥ ×16 profiles out of range); RTT quantised by chunk size (use 2 KiB chunks at 10 Mb/s);
  LMCache 256-token chunks (16 vLLM blocks) coarser than simulator blocks → compare bytes;
  LMCache stores on completion, not at tool-call start.
- **Calibration before validation:** `calib_gpu.sbatch` on the GPU class actually used
  (`calibration/pace_gpu_a100.yaml`, …) for prefill/HBM/KV; new `calib/ttft_floor_bench.py`
  (TTFT at full hit for 1k/8k/32k/64k prompts); proxy self-test; grammar-compile warmup rows
  excluded. Acceptance thresholds for M2 are written into `experiments/E4-real-system/README.md`
  **before** M1's job is submitted. `runner_compare` refuses runs whose current calibration SHAs
  differ from the manifest. Pre-registered gap: the Engine has no GPU queueing, so contended
  TTFT (48 channels returning within a compressed minute) is expected to be under-predicted and
  is reported as a finding.

### 8.3 Milestones (embers QOS, `source scripts/remote/pace/env.sh`, `$PY` = vllm env)

**Timing basis.** Estimates are in *my* working time (autonomous session hours of coding,
debugging and analysis, as in the 2026-10-11 session: the whole E2b programme was ~12 h of
work plus job wall-clock), separated from **job wall-clock** (Slurm runs, which overlap with
my work and each other) and **queue/external waits** (embers queue, downloads, package builds)
and **dax-gated** items. One autonomous session ≈ 10–12 h of my work; everything below fits in
about four such sessions excluding the forks' CUDA toolchain risk and M7.

**M0 — data, licence, UniLabOS spike, 1-hour smoke.** *Me: ~3 h (ingest + smoke harness) +
~2 h for M0b. Wall: downloads (GBs) + one 1-h GPU job; embers queue typically minutes–1 h.*
Download Severson 2019 + Attia 2020 `.mat` to `$SCR/edgekv_data/battery/raw/` (untrusted-download
dir); record source URLs, sha256 and the licence text actually shown into `data/manifest.yaml`
and `index.json`; if no explicit licence, switch to a CC-BY Zenodo set and log the decision.
`.venv/bin/python -m edgekv.runner.datasets.battery ingest --mat … --out $SCR/edgekv_data/battery/npz`.
Measure and document the stream (samples/cycle, bytes/cycle, step boundaries, cycle durations).
**M0b (parallel, ≤3 h):** RoboStack Humble env on a compute node; `unilab -g unilabos/test/
experiments/virtual_bench.json --ak x --sk x --addr http://127.0.0.1:<stub>/api/v1 --app_bridges
none --skip_env_check --disable_browser`; 10-line 404 stub; drive `workbench_1 auto-*` over
`:8002`; record whether it runs and the job latencies → decides whether later cycler
status/submit actions route through the real host. Smoke:
`sbatch --time=01:00:00 scripts/remote/pace/runner_smoke.sbatch` → `$PY -m edgekv.runner.campaign
--channels 2 --cycles 5 --K 600 --run-dir results/raw/pace/runner/smoke_$SLURM_JOB_ID`.
*Accept:* every row has `prompt_token_ids`, `server_cached_prompt_tokens`, `first_token_ms`;
`/tokenize(messages)` ids == `prompt_token_ids` on all rows; per session `prefix_len(i+1) ≥
prompt_len(i) − 16`; structured outputs parse 100 %; `return_token_ids` works under streaming
(else `/tokenize` fallback, noted).

**M1 — one complete traced experiment.** *Me: ~6 h (cycler, features, agents, recorder,
campaign loop, sbatch, README with pre-registered thresholds) + ~1 h debugging after the first
job. Wall: one 4-h GPU job (≈ 1.7 h compute at K=48), rerun once if the first exposes a bug.*
`sbatch --time=04:00:00 --partition=gpu-a100 --export=ALL,CHANNELS=8,CYCLES=100,K=48,KV=$((64<<30))
scripts/remote/pace/runner_campaign.sbatch` → `results/raw/pace/runner/bat8_kv64g_k48/{manifest.json,
requests.jsonl.gz, prompts/, metrics.jsonl, server.log, campaign.log, checkpoint.json}`;
`to_schema` → `trace_16.json`, `trace_64.json`. Write `experiments/E4-real-system/README.md`
(design, pre-registered M2 thresholds) **before submitting**.
*Accept:* ≥ 800 channel requests + ≥ 1 `plan_round` + checkpoints; zero `error`; per-session
`prompt_len` monotone; contexts ≥ 25k tokens by cycle 100 (or the measured growth reported as
the E3-finding-02 answer if lower); recorder vs `/metrics` deltas within 1 %; wall ≤ 2.5 h.
Deliverable figure F1 (workload portrait) + F2 (tool-duration CDF).

**M2 — instrumentation validation.** *Me: ~3 h (converter, Engine per-request record,
runner_compare, tests). Wall: CPU only, minutes.*
`python -m edgekv.analysis.runner_compare --run results/raw/pace/runner/bat8_kv64g_k48`.
*Accept (pre-registered):* `apc_sim.replay_concurrent` within one 16-token block on ≥ 95 % of
rounds; Engine `server_only` (16-token blocks, global namespace) hit rate within 1 pt of the
server and per-request hit blocks within one block on ≥ 95 %; uncontended predicted TTFT within
±10 % of measured after subtracting the TTFT floor; contended rows reported separately as a
ratio. Also run `trace_64` with session namespacing to show what the E2 conventions cost on this
trace (reported, not gated).

**M2b — analytical model v3 (data-stream memory footprint; §5.3b).** *Me: ~4 h (reserved-
bytes schedule in `tiers`/`radix`, `--data-footprint` and `--device-kv-budget-from` in
`tier_sweep`, footprint YAML from M0/M1 byte counts, fig13 + CSV, tests, write-up §5b.11).
Wall: one embers CPU job per device class, sessions 1…120 at seed 0 (~1 h each, parallel);
3-seed repeat later (~3 h wall, parallel).* Can start with literature footprints before M1 and
is re-run with measured bytes once M1 lands. *Accept:* legacy/v2 reproduction tests unchanged
with reserved = 0; `contention_threshold_v3.csv` lists, per device class and footprint variant,
the first session count with an eviction and the first below 95 % hit; M3's channel counts are
chosen to bracket the predicted threshold and the prediction is written into the E4 README
before M3 is submitted.

**M3 — configuration variation.** *Me: ~2 h (config matrix, replay sbatch) + ~2 h analysis.
Wall: ~8 jobs of 1–4 h, several in parallel on embers → ~1 day elapsed.* Axes from the M1 point, one at a
time: KV {64, 40, 8} GiB; channels {8, 48}; K {48, 12}; `--max-num-seqs` {8, 48}; two-observation
cadence; rich observations. 48 channels at 8 GiB is the pressure point. Open-loop replay of the
M1 trace at each KV budget (`runner_replay.sbatch`) beside the closed-loop run.
*Accept:* `compare.json` per run; hit-rate vs KV monotone; replay vs closed-loop request counts
within 5 % (the difference is F6's content). Figures F3, F6.

**M4 — link emulation.** *Me: ~5 h (proxy + self-test + LMCache config + sbatch) and an
unknown amount if LMCache will not build against torch 2.13/cu13 (cap at 2 h before taking the
fallback). Wall: 2–3 jobs of 7 h (K=1 runs), run in parallel → ~1 day elapsed.*
`uv pip install lmcache` into a copy of the vllm
env (torch 2.13/cu13 risk); `python -m edgekv.runner.linkproxy --selftest --profile
campus_wan_phoenix`; `sbatch --time=07:00:00 --mem=200G --export=ALL,LINK=campus_wan_phoenix,
K=1,ARM={none|local_cpu|remote} scripts/remote/pace/runner_link.sbatch` replaying the M1 trace
over a 6-h physical window; one `K=4 --scale 4` run; one two-node check.
*Accept:* self-test ±5 %; proxy byte counters vs Engine `link_up/down_bytes` reported; ordering
of the three arms' TTFT p50/p95 vs Engine `lru_drop`/`lru_demote_local`/`lru_demote` (the E4
question). Fallback if LMCache will not install: measure proxy transfer time for the Engine's
per-arm byte volumes ("link cost measured, not integrated") and use `OffloadingConnector` as the
demote-local arm. Figure F5.

**M5 — baseline forks.** *Me: ~8 h (two envs, two adapters, replay runs, per-engine
compare) with the CUDA toolchain as the open risk (TokenCake's vLLM v0.22 needs an older
torch/CUDA; cap each env at 3 h before reporting it blocked). Wall: builds 1–2 h each; replay
jobs ~2 h each; 1–2 days elapsed.* Envs `$SCR/uv_envs/tokencake` (pku-lemonade/TokenCake,
vLLM v0.22, older torch/CUDA via PACE module) and `$SCR/uv_envs/continuum`; same model, same
`--kv-cache-memory-bytes`, same trace via `replay.py --engine tokencake|continuum`. TokenCake:
`/v1/tokencake/events` stall_started/finished with the recorded tool duration (÷K if K>1,
labelled), `vllm_xargs.tokencake.lifecycle_id = session_id`, `--kv-offloading-size` = local CPU
tier. Continuum: `--scheduling-policy continuum` (+ LMCache arm). CacheWise and CacheScout as
Engine policies behind the control gate, labelled approximations.
*Accept:* both forks serve token-id prompts with `prompt_tokens_details`; per-engine
`compare.json`; every cross-fork figure is ratio-to-own-LRU.

**M6 — analysis, figures, write-up.** *Me: ~5 h (report script, figures F3–F7 + fig13,
result.md, evidence inventory update, hypothesis Result entry 3); GPSS loader +3 h if taken.
Wall: minutes.* `python -m edgekv.analysis.runner_report
--runs results/raw/pace/runner --out experiments/E4-real-system/figures`; `result.md` per
TEMPLATE; F4 (predicted vs observed, ranking τ, crossover), F7 (requirements table); evidence
inventory `docs/16` updated with SM rows; hypothesis Result entry 3 appended. A-Lab GPSS loader
(`datasets/alab_gpss.py`, 21-h "cycles", XRD/EIS observations, 30k-token structured prompts) if
time allows.

**M7 — real edge hardware (dax-gated: device access and setup).** *Me: ~4 h once a shell
on the device exists; wall: one M1-length run per device.* Repeat the M1 configuration on the
Jetson AGX Orin (vLLM or llama.cpp; KV budget as measured) and the 3090 with the same recorder;
fills `calibration/jetson_orin.yaml` / `rtx3090.yaml` (prefill curve, KV geometry) and gives one
real-hardware point for F3/F4.

### 8.4 Tests to add

`test_hashing.py` (prefix property, partial block excluded, 16→64 regrouping); `test_runner_
vllm_parity.py` (fixture from M0: our 16-token hashes through `calib.apc_sim.VllmPrefixCache`
reproduce `server_cached_prompt_tokens` on ≥ 95 % rows); `test_runner_convert.py` (sorted events,
`api == llm_latency_s`, namespacing, clock choice, stall-gap identity, round-trip through Engine
with big cap = recorder prefix sum); `test_schema_compat.py` (loads the pre-extension Grignard
trace); `test_clock.py`; `test_linkproxy.py` (rate ±10 %, per-direction asymmetry, shared bucket
across connections, RTT ≈ 2·owd); `test_recorder_schema.py` (session_runner keys present,
prompt_sha ↔ prompts store, warmup excluded); `test_features.py` (dQ features absent before
ref cycle; anomaly fires on injected 5 % drop; ≤ 600-token JSON); `test_lab_graph.py` (round-trip;
loads UniLabOS `virtual_bench.json` read-only; adapter refuses resource-typed actions);
`test_engine_per_request.py` (count and sum identity; legacy test unchanged);
`test_reserved_bytes.py` (v3: reserved = 0 reproduces v2 rows byte-for-byte; a growing reserve
lowers the first-eviction session count monotonically; infeasibility uses `cap − reserved(t)`).

### 8.5 Risks (explicit)

Dataset licence (M0 gate); untested protocols in the 224-space (substitution logged, or
published CLO estimate flagged synthetic); LMCache vs torch 2.13/cu13; `return_token_ids` with
`stream`+`json_schema` together; Qwen2.5 template re-rendering the last assistant block (one
block per turn, measured not assumed); no GPU queueing in the Engine (pre-registered gap);
embers 8-h cap (checkpoint/resume); UniLabOS adapter limited to non-Resource actions and
RoboStack on RHEL9 unverified; fork CUDA toolchains on PACE unverified; two-node heterogeneous
jobs unverified (single-node proxy design makes them optional).

### 8.6 What the first proof of concept is (per dax: nothing extra before it)

M0 + M1 + M2 + M2b on PACE only, UniLabOS used as the device-graph/action/host-job vocabulary
(and the M0b spike), no link proxy, no forks: one 8-channel, 100-cycle traced campaign on an
A100 with vLLM, the workload portrait, the first model-vs-measurement comparison, and the v3
contention threshold with measured data footprints. About two autonomous sessions of my work
plus one day of job wall-clock. Everything from M3 on is decided on that evidence.

---

## 9. Figures that substantiate the story, and what stays unsupported

| Figure | Claim it carries | Source |
|---|---|---|
| F1 Workload portrait: per-channel timeline (acquire / process / infer / wait), request-arrival histogram, tokens-per-round and context growth vs cycle, raw bytes vs tokens vs KV bytes | "a credible embodied-lab workload"; answers E3 finding-02 | runner M1 |
| F2 Tool-duration CDF per tool as a TTL/EWMA learner sees it, vs CacheWise/Continuum eval CDFs (0.1–30 s) | A2 mismatch is quantitative | runner M1 + papers |
| F3 Measured TTFT and cached-token fraction vs KV class (64/40/8 GB) and channel count (8/48) for vLLM-LRU, LMCache offload, forks | executed inefficiency; residency waste | M3, M5 |
| F4 Predicted vs observed per-request TTFT / hit (scatter + CDF), ranking τ, crossover location | model validity, discrepancies | M2, M6 |
| F5 Lead-time map: context KV bytes vs gap vs link profile with measured transfer times through the proxy, overlaid with the model's isolines | R1 | M4 |
| F6 Open- vs closed-loop arrival shift under burst | what the model omits | M3 |
| F7 Requirements table for an embodied-agent-aware serving/KV system, each row tied to a figure | the insight story | M6 |
| F8 (= fig13) Contention threshold vs sessions per device class, with and without the data-stream footprint; measured 8/48-channel points overlaid | "minimum sessions for contention" is derived from the right capacity; the executed runs bracket it | M2b + M3 |

**Unsupported until executed (and possibly after):** anything about CacheWise or CacheScout
beyond approximation; absolute TTFT across forks; real edge hardware (until the Jetson/3090
milestone); link behaviour beyond the proxy's fidelity; the GPSS condition until it is run;
generalisation beyond the 48-channel, one-cycler scale; any claim that the model "validates"
— the runner can only agree or disagree on matched points.

---

## 10. Verification

End-to-end checks are the acceptance criteria per milestone (§8.3). Repo-level: `./scripts/
check.sh` PASS; new unit tests (converter, hash parity with vLLM 16-token blocks, proxy
throttle, recorder schema, replay-cycler timing); every result file records its parameters
(Rule 3); experiment-log entries for every run including failures; figures regenerable by one
command.
