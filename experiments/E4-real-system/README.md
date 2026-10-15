# E4 — Executed autonomous-lab workload (battery closed-loop campaign on real vLLM)

**Written 2026-10-13, before the first campaign job was submitted.** This file fixes the
design and the acceptance thresholds of the first executed runs so that nothing in the
comparison with the analytical model is tuned after the measurement. Plan:
`docs/17-runner-plan.md` (copy of the approved plan). Code: `src/edgekv/runner/`.

## Question

Does an embodied-lab agent workload, executed with a real model on a real GPU against
instruments emulated from recorded data with recorded timing, behave the way the analytical
model (E2/E2b) predicts on matched configurations — and where it does not, which omitted
effect explains the difference?

## The workload (one sentence per component, with its label)

- **Campaign** (literature-derived design): Attia et al. 2020 closed-loop fast-charging
  optimisation — N cycler channels, 100 cycles per cell (≈ 50–60 min per cycle), early
  prediction from cycles 10/100, Bayesian-optimisation-assisted protocol choice per round.
- **Instruments** (simulation/replay): channels replay recorded cells from the Severson 2019 /
  Attia 2020 MATR batches; per-cycle durations and measurements are recorded, cycles are
  assumed back-to-back; a shared acquisition host holds each cycle for 20 s (assumption).
- **Analysis** (executed software): per-cycle features (capacity, IR, temperature, ΔQ(V)
  features vs cycle 10, anomaly rules) → a JSON observation; early prediction (Severson
  variance model fitted on batches 2017-05-12 and 2017-06-30; replay uses 2019-01-24 and
  2018-04-12 so the predictor never sees the replayed cells).
- **Agents** (executed software, real model): one channel agent per channel (continue / stop /
  flag, structured output), one campaign agent (round planning, checkpoints); transcripts
  carried forward; Qwen2.5-7B-Instruct fp16 on vLLM 0.29 with prefix caching.
- **Time** (explicit assumption): one global compression factor K; LLM calls run at real
  speed; both clocks recorded; the guard K·p95(latency) < 5 % median gap is checked.

## Pre-registered acceptance thresholds (M0 → M2)

| Gate | Threshold | Why |
|---|---|---|
| M0 recorder integrity | every row has prompt token ids, `server_cached_prompt_tokens`, `first_token_ms`; `/tokenize(messages)` ids equal the recorded prompt ids on all rows; structured outputs parse ≥ 99 % | the recording is a measurement of the engine, not of our bookkeeping |
| M0 prefix property | per session, `prefix_len(i+1) ≥ prompt_len(i) − 16` on ≥ 95 % of consecutive pairs | the agent's context accumulates and the chat template keeps the prefix byte-stable |
| M1 completeness | 8 channels × 100 cycles: ≥ 800 channel requests, ≥ 1 checkpoint request, zero `error` rows, wall ≤ 2.5 h at K = 48 | one complete traced experiment |
| M1 counters | recorder sums of prompt tokens and cached tokens within 1 % of the `/metrics` prefix-cache queries/hits deltas (in 16-token blocks) | the recorder and the engine agree |
| M2 cache model | `calib.apc_sim.replay_concurrent` reproduces the server's cached tokens within one 16-token block on ≥ 95 % of rounds (E1 standard) | the simulator's vLLM model holds on this workload |
| M2 engine hit rate | `Engine` (`server_only`, 16-token blocks, global namespace, capacity = `--kv-cache-memory-bytes`) within 1 pt of the server's hit rate; per-request hit blocks within one block on ≥ 95 % | trace-conditioned prediction of what was cached |
| M2 uncontended TTFT | for requests with `num_requests_running ≤ 1` at submit: predicted TTFT (prefill fit for the GPU used + measured TTFT floor) within ±10 % of measured on ≥ 80 % of such rows | the cost model's prefill term |
| M2 contended TTFT | reported as the ratio measured/predicted per concurrency level; **no threshold** — the Engine has no GPU queueing, so under-prediction here is the expected, pre-registered discrepancy | honesty about the model's scope |

Thresholds that fail are reported as failures with their numbers; the comparison script
refuses to run if any calibration file changed after the recording (manifest SHA check).

## What this experiment cannot show

Anything about TokenCake / CacheScout / CacheWise / Continuum by name until the fork runs
(M5) and the approximations (behind the control gate) exist; link effects until M4; real
edge hardware until M7; the GPSS condition until it is run.

## Status log (append-only; details in `docs/04-experiment-log.md`)

- **2026-10-13** M0 smoke jobs 14031184 / 14031185 failed: degraded scratch storage made vLLM
  take 19 min to start, then a mid-flight source edit crashed the campaign. Measured along
  the way: L40S model load 14.32 GiB, 24.1 GB KV = 421,088 tokens. Resubmitted as 14032055
  with the env on project storage, unbuffered logs, `KV=auto` (profiled budget), 4 channels ×
  12 cycles, K = 300. **M2b** v3 sweep submitted: jobs 14031997–14032012 (4 devices × 3
  footprints, sessions 1–120, `results/e2c/`); analysis `edgekv.analysis.contention_threshold`
  → `fig13_contention_threshold_v3.png` + `contention_threshold_v3.csv`. The threshold
  prediction will be written here **before** M3 is submitted (plan §8.3).
- **2026-10-13** M1 submitted as job 14032335 with `--dependency=afterok:14032055` (runs only if the
  smoke completes cleanly): 8 channels × 100 cycles, K = 48, A100/H100/H200, `KV=auto`. The plan's
  "KV 64 GiB" was a spec-sheet number (80 GB − weights); vLLM at 0.9 utilisation leaves ≈ 50–54 GiB
  on an 80 GB card after 14.3 GiB of weights and the activation workspace, so M1 records the
  budget vLLM actually reports and the comparison uses that. The M1 acceptance thresholds above
  are unchanged.
- **2026-10-13** Smoke 14032055 **completed** (38 requests, 4 channels, 121 s wall = 17.3 h physical).
  Gates: recorder fail on parse rate only (94.7 %); counters pass; cache model fail (92 % within one
  block: `apc_sim` has no cross-session sharing and the channels share a 304-token system prompt);
  Engine server_only **pass** (86.47 % = 86.47 %, 38/38 within one block); TTFT fail as written
  (floor definition + 40 ms scale). Profiled L40S budget 27.08 GB recorded. Two agent bugs found
  and fixed (whitespace-run structured outputs imitated as "unparsed"; 36 °C rule fires on 72 % of
  real cycles → 43 °C = p99). M1 14032335 cancelled unstarted; resubmitted with the fixes as job 14033798; smoke5 = job 14033797 re-runs the 4 × 12 configuration with them.
  Details: `docs/04-experiment-log.md`.
- **2026-10-14** M0b: the vendored UniLabOS host (ROS 2 Humble, offline behind a 404 stub) runs on a PACE
  CPU node and executes plain-argument workbench actions over its REST API; all four spike actions
  SUCCEEDED (job 14033242; 0.5–2 s overhead per action). Cycler submit/status can route through it.

## Pre-registered v3 prediction for M1 / M3 (written 2026-10-14, before M1 ran)

From `experiments/E2-tier-sweep/result.md` §5b.11 and the smoke run 14032055: the channel
agent's context grows ≈ 165 tokens per cycle from ≈ 430 tokens, so a channel holds ≈ 17k
tokens ≈ 1.0 GB of KV at cycle 100 (57,344 B/token). With the L40S's profiled budget of
27.08 GB (472,192 tokens):

| configuration | prediction |
|---|---|
| M1: 8 channels × 100 cycles, L40S or larger | **uncontended throughout**: peak live KV ≈ 8 GB < budget; `num_preemptions` = 0; cached-token fraction ≥ 85 % after cycle 2; the Engine's server_only replay matches the server within one block on ≥ 95 % of requests |
| M3: 48 channels × 100 cycles, L40S budget | contended from ≈ cycle 55 (48 × 0.56 GB ≈ 27 GB): evictions begin there, hit rate falls for the oldest channels, preemptions possible at round starts |
| M3: 48 channels, 80 GB-class GPU (profiled budget to be recorded by M1) | uncontended if the profiled budget exceeds ≈ 48 GB |

If the measured growth differs from 165 tokens/cycle (e.g. richer observations), the
thresholds scale inversely with it; that scaling, not a new number, is the allowed revision.
- **2026-10-14** smoke5 (14033797) **passed every gate** (M2c 81 % within ±10 % on the L40S fit). M1
  (14033798, A100 80 GB PCIe, profiled budget 58.80 GB) completed in 44 min but **fails the completeness
  gate**: all eight channels were flagged by the agent at cycles 13–43 with no configured rule firing
  (200 requests, not ≥ 800). Recorder/counters/cache-model/Engine gates all pass at that scale (198/200
  exact; 94.3 % hit rate; 0 preemptions). Context grows 174–221 tokens/cycle (prediction used 165), so
  the uncontended prediction stands. TTFT ratio 1.31 on the L40S fit → A100 prefill calibration
  submitted (job 14035926, `calibration/pace_gpu_a100.yaml`). Fix: ungrounded flags go to a human-review
  gate; M1b = job 14035925.
- **2026-10-14** **M1b 14035925 complete**: 802 requests, all 8 channels to cycle 100, 103 min wall; gates M0, M1
  completeness, M1 counters, M2a (800/802 exact), M2b (98.20 % = 98.20 %) **pass**; M2c **fails** for a measured
  reason (TTFT grows 33 → 85 ms with 5k → 24k tokens of cached context; the model prices uncached tokens only).
  Context +233 tokens/cycle → 1.35 GB per channel at cycle 100; uncontended as pre-registered. A100 prefill
  calibrated (job 14035926). **Revised M3 prediction (before M3 runs):** at 1.35 GB per channel the L40S's
  27.08 GB holds ≈ 20 fully-grown channels; 48 channels contend from cycle ≈ 42.

## M3 pre-registration (written 2026-10-14 before any M3 job was submitted)

One axis at a time from the M1b point (8 channels × 100 cycles, K = 48, summary observations,
one per cycle, `max_num_seqs` 8, profiled KV budget). Predictions use the measured growth
(+233 tokens/cycle → 1.35 GB per channel at cycle 100; KV per channel at cycle c ≈ 0.0135·c GB)
and assume every channel's whole context stays resident until the budget is full; "contention
from cycle c*" means the first eviction, c* = budget ÷ (channels × 0.0135 GB).

| run | axis | prediction (before the run) |
|---|---|---|
| `bat48_k48` L40S, KV auto ≈ 27.1 GB | channels 8 → 48 | contention from cycle ≈ 42; hit rate falls below 95 % after it; `num_preemptions` may be > 0 at round starts; Engine replay should still track hits within a block |
| `bat48_kv8g` L40S, KV 8 GiB | KV budget | contention from cycle ≈ 13; the most-stale channel's context is evicted every round; hit rate well under 90 % |
| `bat48_a100` A100, KV auto ≈ 60 GB | channels, large budget | contention only from cycle ≈ 92 (48 × 1.35 = 65 GB > 60 GB) |
| `bat48_kv40g` A100, KV 40 GiB | KV budget | contention from cycle ≈ 66 |
| `bat8_kv8g` L40S, KV 8 GiB | KV budget at 8 channels | contention from cycle ≈ 79 (8 × 1.35 = 10.8 GB > 8.6 GB) |
| `bat8_k12` L40S, K = 12 | time compression | identical cache behaviour to M1b (same order of events; wall 4× longer); TTFT unchanged — a check that K does not change the cache story |
| `bat48_seqs48` L40S, `max_num_seqs` 48 | batching | same cache behaviour as `bat48_k48`; contended-round TTFT lower (no FCFS wait), per-request TTFT higher inside a batch |
| `bat8_rich` L40S, rich observations | context growth | growth ≈ 2–3× (≈ 500–700 tokens/cycle); still uncontended at 8 channels on 27 GB |
| `bat8_step` L40S, two observations per cycle (after the charge step and after discharge) | cadence | twice the requests, half the gaps (10–35 min); growth per *cycle* ≈ 2×; uncontended |

Each closed-loop run is paired with an open-loop replay of the M1b trace at the same budget
(`runner/replay.py`, to be written): the difference in request timing is the closed-loop effect
(F6). Analysis: `runner_compare` per run, `contention_executed.py` for the hit-rate-vs-cycle
curves, both against the thresholds above. The TTFT gate uses the GPU's own calibration and,
once calibrated, the context-length term; until then TTFT rows are reported, not gated.
- **2026-10-14** M3 submitted: bat48_a100 14041112, bat48_kv40g 14041113, bat48_k48 14041115, bat48_kv8g 14041116, bat8_kv8g 14041117,
  bat8_k12 14041118, bat48_seqs48 14041119, bat8_rich 14041120, bat8_step 14041281; open-loop replays of the M1b trace at 8 GiB
  (14041159) and the L40S budget (14041160); TTFT-vs-context calibration on the A100 (14041135) and L40S (14041136).
  Runner jobs now import a source snapshot taken at job start.
- **2026-10-14** M3: 8 of 9 closed-loop runs and both replays done. First-eviction predictions 42 / 13 / 79 →
  executed **43 / 16 / 77**; beyond it the hit rate cliffs to 2 % and TTFT to tens of seconds (queueing, the
  pre-registered gap). Cache-model and Engine gates pass on every run; TTFT gate pending the serving-path floor
  probe (14044505/07). Figures F3/F6, tables `executed_runs_m3.csv`. bat48_kv40g and bat8_k12 still running.
- **2026-10-14** M3 complete: bat48_kv40g eviction at cycle 68 (predicted 66); bat8_k12 preempted at cycle 46 but
  identical to K = 48 cycle by cycle (0.3 pt), not rerun. All five first-eviction predictions executed within 1–3 cycles.
- **2026-10-15** A100 serving-path TTFT floor probe (14044507) landed; M2c re-run on the four A100 runs with it: the model now over-predicts uncontended TTFT (median ratios 0.67–0.93, 0.5–45 % within ±10 %), still a fail; contended ratios rise ≈ linearly with in-flight requests (to 13× at 14). L40S probe 14044505 still pending. CacheScout proxy swept (E2 §5b.12). M4/M5 arms still pending.
- **2026-10-15** L40S serving-path TTFT floor probe (14044505) landed; M2c re-run on all 11 L40S runs: closed-loop campaigns 58–68 % within ±10 % (median 0.92–1.01), replays 0.78; gate still fails as written. Contended ratio grows ≈ 0.9 per in-flight request on both GPUs (table in result.md). Remaining queue: M4/M5 arms, resumed CacheScout 120-session slices.
