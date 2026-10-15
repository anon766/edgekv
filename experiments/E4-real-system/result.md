# E4 — Executed autonomous-lab workload: a battery closed-loop campaign on real vLLM (M0–M3, 2026-10-14)

> Status 2026-10-14 08:30: smoke5, the truncated M1 and the complete M1b (job 14035925, 802
> requests) are in, with the A100 prefill calibration (job 14035926). Pre-registered thresholds:
> `README.md` in this directory. Runs: `results/raw/pace/runner/{smoke5_14033797, bat8_k48_14033798,
> bat8_k48_14035925}`.

## 1. Why we ran this

**The project.** We are testing whether KV-cache management systems designed for datacenter
LLM agents (TokenCake, CacheScout, CacheWise, Continuum/"CacheTTL") hold up when the agent runs
next to laboratory instruments on small hardware, with a big GPU across a network link and
tool calls that take minutes to hours. The KV cache is the per-token working memory a
transformer keeps for a conversation; keeping it saves re-reading the conversation (prefill),
and moving or dropping it is what these systems decide.

**The question.** Everything in E2 replays a *coding-agent* trace through an analytical model.
Does an embodied-lab agent — executed with a real model on a real GPU, driven by recorded
instrument data at recorded timing — look like what that model assumes, and does the model
predict what the serving engine then does? The decision it informs: whether the E2 problem
statement can be carried to the lab workload as is, and which of the model's omissions (no GPU
queueing, no decode, session-namespaced cache, spec-sheet KV budgets, no instrument-data
footprint) matter.

**Where it sits.** Phase II groundwork (plan `docs/17-runner-plan.md`, milestones M0–M2b of the
proof of concept). It unblocks the configuration variation (M3), link emulation (M4) and the
baseline forks (M5); it is also the first measurement of E3 finding-02's open question
(does a lab agent's context accumulate like a coding agent's — yes, see §5).

## 2. Inputs

**Data**

| Source | What it is | Size | License | Integrity |
|---|---|---|---|---|
| MATR batches 2017-05-12, 2017-06-30, 2018-04-12, 2019-01-24 (Severson 2019, Attia 2020) | per-cycle cycler records of 185 A123 LFP cells under 81 fast-charging protocols, 154,411 cycles | 10.9 GB raw, npz in scratch | **unstated** on data.matr.io; used for coursework only, raw files never redistributed (log 2026-10-13) | sha256 in `data/manifest.yaml` and `index.json` |
| AgentX coding trace | E2's trace, used only by the v3 analytical sweep | — | see E2 | see E2 |

The replayed cells come from the 2019-01-24 (Attia's closed-loop batch) and 2018-04-12
batches; the early-prediction model is fitted on 2017-05-12 and 2017-06-30, so it never sees
a replayed cell. Known limitation: a channel can only run protocols the dataset recorded.

**Code** (branch `runner-battery-clo`; this file's commit is the version)

| Path | Role |
|---|---|
| `src/edgekv/runner/` | campaign orchestrator, replay cycler, feature pipeline, channel/campaign agents, recorder, converters |
| `src/edgekv/analysis/runner_compare.py` | the pre-registered gates (M0–M2c) |
| `src/edgekv/analysis/runner_report.py` | figures F1, F2 and `workload_<tag>.json` |
| `src/edgekv/analysis/{footprint,contention_threshold}.py`, `sim/radix.py::cap_at` | analytical model v3 |
| `scripts/remote/pace/runner_smoke.sbatch` | one GPU, vLLM 0.29.0, Qwen2.5-7B-Instruct fp16, prefix caching, prompt-token details, `--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'`, `KV=auto` |
| `third_party/Uni-Lab-OS` @ b7b5258 | the host driven in M0b (not in the campaign path yet) |

**Configuration.** Model Qwen/Qwen2.5-7B-Instruct, YaRN ×4 to 131,072 tokens, block size 16,
`max_num_seqs` 8, GPU memory utilisation 0.9, KV budget profiled by vLLM (L40S 27.08 GB,
A100 80 GB PCIe 58.80 GB; `calibration/vllm_kv_budget.yaml`, measured). Time compression K =
300 (smokes) and 48 (M1); observation mode `summary`, cadence one observation per cycle,
20 s acquisition hold; anomaly rules T > 43 °C (p99 of the data), capacity drop > 3 %, IR jump
> 10 %. Prefill fit for TTFT prediction: `calibration/pace_gpu.yaml` (**L40S, measured**);
the A100 fit is pending — A100 TTFT comparisons are UNCALIBRATED until it lands.

## 3. What we did

A closed-loop fast-charging campaign in Attia et al. 2020's design: N cycler channels each run
a cell under a protocol; after every recorded charge–discharge cycle (median 46 min) the
acquisition host turns the cycle's raw stream (≈ 36 KB) into a ≈ 350-byte JSON observation
(capacity, state of health, internal resistance, temperatures, charge time, and from cycle 11
Severson's ΔQ(V) features against cycle 10, plus rule-based anomaly flags); a per-channel
agent (Qwen2.5-7B on vLLM, JSON-schema-constrained) decides continue / stop / flag with its
whole transcript as context; a campaign agent is called at checkpoints. A flag with no
configured rule behind it goes to a human-review gate (M1b onward; see §5). Instrument waits
run at physical speed ÷ K; model calls at real speed; both clocks are recorded.

Every request is recorded with its prompt token ids, 16-token block hashes, the server's
cached-token count, first-token and completion times, and the tool call that preceded it;
`/metrics` is scraped every 10 s. The comparison script then (a) checks the recorder against
the engine's own counters, (b) replays the rows through the vLLM cache model of E1
(`calib.apc_sim`, now with content-hashed keys) and through the project's Engine in
`server_only` with the profiled budget, and (c) predicts uncontended TTFT from the prefill
calibration. This is **characterisation + model validation**, not policy comparison: only
vLLM's own LRU runs.

Model v3 (`result.md` of E2, §5b.11) is the analytical side of M2b: per-tier memory
reservations from the measured stream statistics, and the profiled KV budget as a device
axis, swept over 1–120 sessions to find where contention starts.

## 4. Metrics

- **Server cached-token fraction / prefix-cache hit rate** — tokens vLLM found already
  computed ÷ prompt tokens, from `prompt_tokens_details.cached_tokens` and
  `vllm:prefix_cache_hits/queries`. A miss costs a prefill of the missing suffix.
- **TTFT** — ms from request post to first streamed token (wall clock). Its uncontended part
  is the engine's prefill of the uncached tokens plus a fixed floor.
- **Prefix property** — per session, the next prompt's common prefix with the previous
  prompt+output, in tokens; context "accumulates" if it is ≥ the previous prompt − 16.
- **Gate outcomes** — the pre-registered thresholds in `README.md`.
- **Workload portrait** — tokens added per cycle, KV bytes per channel, tool-call duration
  distribution, arrivals per physical hour (`workload_<tag>.json`).

## 5. Results

**Gates (M2 script).**

| gate | smoke5 14033797 (L40S, 4 ch × 12) | M1 14033798 (A100, truncated) | **M1b 14035925 (A100, 8 ch × 100)** |
|---|---|---|---|
| M0 recorder integrity | pass (49/49 parsed, prefix 44/44) | pass (200/200, 191/191) | **pass** (802/802 parsed, prefix 793/793) |
| M1 completeness (≥ 800 requests, no errors, ≤ 2.5 h) | n/a | **fail**: 200 requests — every channel flagged by the agent at cycles 13–43 with no rule firing | **pass**: 802 requests, 0 errors, all channels to cycle 100, 103 min wall (58 ungrounded flags caught by the review gate) |
| M1 counters vs `/metrics` | pass (exact) | pass (exact) | **pass** (9,301,913 / 9,134,096 tokens, exact; 0 preemptions) |
| M2a vLLM cache model (content keys) | 94 % within a block (first-round batch ambiguity) | pass: 198/200 exact | **pass**: 800/802 exact, 99.75 % |
| M2b Engine server_only | pass (87.6 vs 87.7 %, 49/49) | pass (94.32 vs 94.35 %, 200/200) | **pass** (98.20 vs 98.20 %, 802/802; no evictions, as pre-registered) |
| M2c uncontended TTFT ±10 % | **pass** (81 %, median ratio 1.07, L40S fit) | fail: 1.31 on the L40S fit | **fail** on the A100 fit: median 2.11 — TTFT rises 33 → 85 ms with context length (< 5k → 20–24k tokens) at a constant ≈ 216 uncached tokens, ≈ 2.6 ms per 1k cached tokens; the model prices uncached tokens only |

**Re-stated with the serving-path TTFT floor (2026-10-15, probe job 14044507 → `calibration/pace_gpu_a100.yaml`
`ttft_server`: floor 23.6 ms, +1.84 ms per 1k tokens of cached context; `compare_a100floor.json` in each A100 run):**

| run | uncontended rows | within ±10 % | median measured ÷ predicted | contended measured ÷ predicted by in-flight count |
|---|---|---|---|---|
| M1b `bat8_k48_14035925` | 786 | 37 % | 0.85 | 0.98 (1), 0.82 (2) |
| M1 `bat8_k48_14033798` | 198 | 0.5 % | 0.67 | — |
| `bat48_a100_14041112` (60 GB) | 4,367 | 45 % | 0.93 | 1.1 (1) … 9.7 (2), 4.8 (3), 0.94 (4) |
| `bat48_kv40g_14041113` (40 GiB) | 3,477 | 23 % | 0.80 | 1.1 (1), 2.3 (2), 2.5 (3) … 7.7 (10), 13.0 (14) |

With the floor measured through HTTP/SSE and the context term from the same probe, the model now
**over**-predicts uncontended TTFT by 7–33 % (it under-predicted by 10–110 % with the in-process
floor): the probe's floor includes a per-request cost the campaign's pipelined requests do not all
pay. The gate still fails, now on the other side, and the remaining spread is within what a
single-point floor can resolve. The contended column is the pre-registered gap made quantitative:
measured TTFT grows almost linearly with the number of requests in flight (≈ 0.9 × per extra
request on the 40 GiB run), which is GPU queueing the Engine does not model.

**And on the L40S (probe job 14044505 → `calibration/pace_gpu.yaml` `ttft_server`: floor 31.5 ms, +1.78 ms per 1k cached
tokens; `compare_l40sfloor.json` in each L40S run):**

| run | uncontended rows | within ±10 % | median measured ÷ predicted | contended measured ÷ predicted by in-flight count |
|---|---|---|---|---|
| `bat48_k48_14041115` (27 GB, 48 ch) | 1,312 | 58 % | 0.92 | 1.4 (1), 1.6 (2), 1.9 (4), 3.0 (6), 4.7 (8), 7.4 (10), 9.6 (12), 12.1 (14) |
| `bat48_kv8g_14041116` (8 GiB, 48 ch) | 880 | 65 % | 0.94 | 1.4, 1.4, 2.0 (4), 2.8 (6), 4.4 (8), 7.0 (10), 9.7 (12), 12.1 (14) |
| `bat48_seqs48_14041119` (max_num_seqs 48) | 1,285 | 68 % | 0.93 | 1.4, 1.6, 1.9 (4), 2.8 (6), 4.6 (8), 7.3 (10), 9.9 (12), 11.9 (14) |
| `bat8_kv8g_14041117` | 742 | 68 % | 1.01 | 1.4 (1), 29 (2), 19 (3) |
| `bat8_rich_14041120` | 555 | 31 % | 1.07 | 1.3 (1), 23 (2), 15 (3), 1.4 (4) |
| `bat8_step_14041281` (two observations per cycle) | 1,346 | 34 % | 1.15 | 1.5 (1), 1.6 (2), 79 (3–7) |
| `bat8_k12_14041118` (partial) | 343 | 61 % | 0.91 | — |
| `replay_bat8_kv8g_14041159` / `replay_bat8_l40s_14041160` (open-loop) | 728 / 737 | 5 % / 0.3 % | 0.78 / 0.79 | 1.15 / 1.16 (1) |
| `smoke5_14033797` / `smoke4_14032055` | 42 / 34 | 55 % / 41 % | 0.91 / 0.90 | — |

Two things are now clear that the in-process floor hid. (i) The uncontended prediction is within
±10 % on 58–68 % of rows for the closed-loop campaigns on the L40S, median ratios 0.92–1.01, so the
remaining miss is a per-request constant (the probe's single-request floor vs the campaign's
pipelined requests; the open-loop replays, which pipeline hardest, sit at 0.78), not a shape error.
The gate as written (≥ 80 %) still fails on every run. (ii) The contended ratio rises by ≈ 0.9 per
additional request in flight on both GPUs (L40S: 1.4 → 12 over 1 → 14; A100 40 GiB: 1.1 → 13), the
same slope at 27 GB, 8 GiB and max_num_seqs 48. That is GPU queueing, and it is now a measured
constant the Engine can be given rather than a pre-registered omission. The `bat8_step` run's 79×
at 3–7 in flight is the two-observations-per-cycle cadence stacking requests behind one long
prefill; it is the executed form of the closed-loop burst in §5.


**Workload (M1b, `workload_m1b_14035925.json`, F1/F2).** Context grows **+233 tokens per
cycle** (226–236), 426 → 22,855–23,892 tokens at cycle 100 = **1.3–1.37 GB of KV per
channel**, linearly; 8 channels hold 10.9 GB, peak live KV 1.27 GB (2.1 % of the 60.7 GB
budget). Per cycle the cycler streams 36 KB, the observation is 355 B, the prompt gains 233
tokens = **13.3 MB of KV** — the cache grows ~370× faster than the instrument data. Tool
calls are 43 / 45 / 49 min (p10/p50/p90), two to three orders of magnitude above the ranges
the datacenter systems were evaluated on (0.1–30 s). Requests arrive 8–13 per physical hour
for 75 hours, then taper as channels finish. TTFT p50/p95 57/87 ms, server hit rate 98.2 %, no
preemptions, at most one request running at any scrape; compression guard
K·p95(TTFT)/median gap = 0.0015. The pre-registered prediction (uncontended at 8 channels,
≈ 1.0–1.2 GB per channel) holds, with growth 15–40 % above the assumed 165–200 tokens/cycle.

**The agent's behaviour is a finding of its own.** Two of four first-round outputs in smoke4
degenerated into a tab run under the grammar (fixed server-side); in M1 the model flagged
every channel on ΔQ(V) feature values that are normal ageing ("high skew and kurtosis"),
which a lab's rule engine would never raise. The runner now routes such flags to a human-review
gate; the count of reviewed flags is recorded.

**v3 contention threshold (analytical, E2 §5b.11).** For AgentX-sized contexts: first
eviction at 4 sessions on a 64 GB device, 2 at 40 GB, 1 on the L40S; the profiled budget costs
3–5 points of hits at 4–20 sessions; the instrument-data footprint does not move a GPU edge.
For this workload's 1.2 GB channels, the pre-registered prediction is 27 channels on an L40S
and ≈ 48 on the A100 before anything is evicted; M1 at 8 channels was uncontended, as predicted.

**M0b.** The vendored UniLabOS host runs offline on PACE and executed all four workbench
actions over its REST API (job 14033242), 0.5–2 s overhead per action.

**M3 — configuration variation (F3, F6; log 2026-10-14 "M3 results").** Pre-registered
first-eviction cycles vs executed: 48 channels on 27 GB **42 → 43**, on 8 GiB **13 → 16**, on
40 GiB **66 → 68**, 8 channels on 8 GiB **79 → 77**, 60 GB never; K = 12 vs 48 leaves the per-cycle
cached fraction identical to 0.3 points (partial run, 46 cycles). Past the first eviction the executed system
falls off a cliff the analytical model only half-describes: the cached fraction goes from 97 %
to 2 % within ~13 cycles (LRU evicts every channel's prefix before it returns), every request
re-prefills 10–23k tokens, up to 21 requests queue, and median TTFT rises from 70 ms to tens of
seconds. The cache models reproduce what is cached through the cliff (within one block on
99.2–100 % of 4,652 rounds; hit rate to 0.03 pt); the TTFT is the queueing the Engine does not
model. `max_num_seqs` 48 vs 8 changes neither. Rich observations double context growth
(≈ 420 tokens/cycle, 41.9k tokens at cycle 100) and make the agent flag 321 times and stop
half the channels; two observations per cycle give 31k-token contexts and 99 % hits. The
open-loop replay keeps the recorded schedule to 2.6 ms and reproduces the 8 GiB eviction.

## 6. What this means

- **The recorder is a measurement of the engine**: counters agree exactly and the cache
  model reproduces the server's cached tokens on 198/200 requests once keys are content-hashed.
  E2's "no cross-session sharing" convention is wrong for this workload (shared system prompt).
- **The Engine's server_only replay predicts this workload's hit rate exactly** at 8
  channels (98.20 vs 98.20 %, 802/802 within a block). **Its TTFT term is incomplete:** right
  to ±10 % while contexts are short (smoke5), but on 23k-token contexts measured TTFT is 2.1×
  the prediction because the first decode step attends over the whole cached prefix (≈ 2.6 ms
  per 1k cached tokens on the A100); `recompute_time()` prices only the uncached tokens. The
  fix is a context-length term in the cost model, calibrated per GPU — a pre-registered-style
  discrepancy the executed runs were meant to find.
- **A lab agent's context accumulates like a coding agent's** (E3 finding-02, reading 1),
  only slower: +200 tokens per cycle, 1.2 GB per 100-cycle channel. The datacenter systems'
  tool-duration assumptions (seconds) are off by 10²–10³× here.
- **Contention, executed (M3):** the first-eviction cycle is predicted to within 1–3 cycles
  on three budgets; beyond it the executed system cliffs (97 → 2 % hits, TTFT 70 ms → 10–40 s)
  because of queueing the Engine does not model. The lab-scale number is now measured: on a
  27 GB edge GPU, ≈ 20 channels of 100-cycle contexts, or 48 channels for ≈ 42 cycles.
- **Not established**: anything about the named baselines (M5 in progress); link effects (M4
  in progress); TTFT to ±10 % (the serving-path floor probe landed 2026-10-15; see the re-statement under M2c above).

## 7. Limitations and threats to validity

Seed 0, one GPU per run, truncated M1; the campaign's "stop" and "flag" logic is our design,
not Attia's; static replay restricts protocols to recorded cells; summary observations only;
K > 1 compresses the waits the server sees (reported both ways in F2); TTFT gate not evaluable
on the A100 until its prefill fit exists; the human-review gate is an assumption about lab
practice that must be stated whenever M1b's completeness is cited.

## 8. Reproduce

```bash
sbatch --export=ALL,NAME=smoke5,CHANNELS=4,CYCLES=12,K=300,KV=auto scripts/remote/pace/runner_smoke.sbatch
sbatch --time=04:00:00 --partition=gpu-a100 --constraint=A100 --export=ALL,NAME=bat8_k48,CHANNELS=8,CYCLES=100,K=48,KV=auto scripts/remote/pace/runner_smoke.sbatch
.venv/bin/python -m edgekv.analysis.runner_compare --run results/raw/pace/runner/<name>_<job>
.venv/bin/python -m edgekv.analysis.runner_report  --run results/raw/pace/runner/<name>_<job>
```

## 9. Verdict and next step

**Verdict:** M0–M2 of the proof of concept are complete. The executed workload is credible and
measurable — recorder, counters and both cache models agree with the engine to the block; the
lab agent's context accumulates (+233 tokens per cycle, 1.35 GB per 100-cycle channel); the
tool-call timescale is 10²–10³× the baselines' evaluation regime. Of the five pre-registered
gates, four pass on the complete M1b run; the TTFT gate fails for a measured, nameable reason
(no context-length term in the prefill cost). The completeness gate failed once for an
agent-design reason (ungrounded flags), now behind a human-review gate that is itself an
assumption to state.

**Next step:** M3 — 48 channels on the L40S budget, where v3 predicts contention from cycle
≈ 55 (with 1.35 GB per channel: 27.08 GB ÷ 1.35 GB ≈ 20 channels at cycle 100, i.e. contention
from cycle ≈ 42 at 48 channels — the revised number, written before M3 runs); add the
context-length term to `recompute_time()` and calibrate it on both GPUs; then M4 (link) and M5
(forks).
