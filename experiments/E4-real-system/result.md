# E4 — Executed autonomous-lab workload: a battery closed-loop campaign on real vLLM (DRAFT, M1b pending)

> Status 2026-10-14 05:30: smoke runs and one truncated M1 are in; M1b (job 14035925) and the
> A100 prefill calibration (job 14035926) are queued. Numbers below are from
> `results/raw/pace/runner/{smoke5_14033797, bat8_k48_14033798}` and will be replaced by M1b's
> where they differ. Pre-registered thresholds: `README.md` in this directory.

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

| gate | smoke5 14033797 (L40S, 4 ch × 12) | M1 14033798 (A100, 8 ch × 100 planned) |
|---|---|---|
| M0 recorder integrity | pass (49/49 parsed, prefix 44/44) | pass (200/200 parsed, prefix 191/191) |
| M1 completeness (≥ 800 requests, no errors) | n/a | **fail**: 200 requests — all eight channels flagged by the agent at cycles 13–43 with no rule firing |
| M1 counters vs `/metrics` | pass (exact) | pass (exact: 656,651 / 619,376 tokens, 0 preemptions) |
| M2a vLLM cache model (content keys) | 94 % within a block (first-round batch ambiguity) | **pass**: 198/200 exact, 99 % |
| M2b Engine server_only | pass (87.6 vs 87.7 %, 49/49) | **pass** (94.32 vs 94.35 %, 200/200) |
| M2c uncontended TTFT ±10 % | **pass** (81 %, median ratio 1.07, L40S fit) | fail as written: median 1.31 on the L40S fit — awaiting the A100 fit |

**Workload (M1, `workload_m1_14033798.json`, F1/F2).** Context grows **+200 tokens per cycle**
(174–221), 426 → 9,701 tokens by cycle 43 = 0.27 GB of KV per channel, linearly; a full
100-cycle channel would hold ≈ 1.2 GB. Per cycle the cycler streams 36 KB, the observation is
352 B, the prompt gains 200 tokens = **11.5 MB of KV** — the cache grows 300× faster than the
instrument data. Tool calls are 44 / 46 / 49 min (p10/p50/p90), two orders of magnitude above
the ranges the datacenter systems were evaluated on (0.1–30 s). Requests arrive 16/h at the
start and 2–4/h after 20 physical hours as cycle lengths drift apart. TTFT p50/p95 33/49 ms,
server hit rate 94.3 %, no preemptions; the compression guard K·p95(TTFT)/median gap = 0.0009.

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

## 6. What this means

- **The recorder is a measurement of the engine**: counters agree exactly and the cache
  model reproduces the server's cached tokens on 198/200 requests once keys are content-hashed.
  E2's "no cross-session sharing" convention is wrong for this workload (shared system prompt).
- **The Engine's server_only replay predicts this workload's hit rate exactly** at 8
  channels; its TTFT term is right to ±10 % on the GPU it was calibrated on and 31 % low on an
  uncalibrated one — calibration per GPU class is not optional.
- **A lab agent's context accumulates like a coding agent's** (E3 finding-02, reading 1),
  only slower: +200 tokens per cycle, 1.2 GB per 100-cycle channel. The datacenter systems'
  tool-duration assumptions (seconds) are off by 10²–10³× here.
- **Not established**: anything about the named baselines; contended behaviour (8 channels
  never contended the A100); link effects; the 48-channel point.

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

**Verdict (draft):** the executed workload is credible and measurable — recorder, counters
and both cache models agree with the engine; the lab agent's context accumulates; the
tool-call timescale is 10²–10³× the baselines' evaluation regime. The pre-registered
completeness gate failed once for an agent-design reason (ungrounded flags), now gated.

**Next step:** M1b (job 14035925) with the review gate; A100 prefill calibration (job
14035926) to make M2c evaluable; then M3 (48 channels on the L40S budget, where v3 predicts
contention from cycle ≈ 55) — the first executed contended point.
