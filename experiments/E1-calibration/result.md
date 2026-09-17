# E1 — Calibration: the GPU-side constants, and does the simulator match vLLM?

**Run:** 2026-09-16/17 · Claude Code session on PACE Phoenix, for dax · `embers` QOS
**Verdict:** PASS. Tasks 1–3 measured (§5.1–5.3); the APC gate (§5.4) passes on every run, including four sessions in flight. Task 2 exposes a shape error in the cost model — see §6 and §9.
**Status:** complete.

New to the project? Read `docs/09-glossary.md` first — it defines every term used
here. Unexplained shorthand in this file is a bug; please fix it or file it.

---

## 1. Why we ran this

**The project.** When an AI agent drives a large language model (LLM), the serving
system keeps a "KV cache" — the model's working memory of the conversation — so each
turn does not reprocess everything before it. Several recent research systems
(TokenCake, CacheScout, CacheWise, CacheTTL) manage that cache *agent-aware*: they use
knowledge of what the agent is doing to cache better than plain least-recently-used
(LRU). All were designed for a datacenter. We are testing whether they break in an
autonomous-lab setting: a small computer next to the instruments, a big GPU across a
network, and tool calls that last minutes to hours.

**The specific question.** Our test is a simulation, and a simulation is only as good
as its constants. Four numbers in the simulator's cost model
(`src/edgekv/sim/cost.py`) were, until this experiment, copied from papers and spec
sheets (`calibration/literature_defaults.yaml`, which the code watermarks
UNCALIBRATED). This experiment replaces each with a measurement on a real GPU, and —
the part that matters most — checks whether a block-level cache model reproduces the
prefix-cache hit rate that real vLLM reports on the same request sequence. If it does
not, every later result would be decorative, and the decision this informs is "fix
the simulator before running E2, or trust it".

**Where it sits.** Phase I, week 2. It does not touch policies and so is not blocked
by the freeze rule in `docs/00-hypothesis.md`. It unblocks E2 (the tier sweep), whose
byte axis is scaled by the KV bytes/token measured here, and it sets the error bar
every E2 number inherits.

## 2. Inputs

**Data**

| Source | What it is | Size | License | Integrity |
|---|---|---|---|---|
| `data/tracelab/syfi_coding_trace.duckdb` | TraceLab v0.0.2 coding-agent trace (665,453 rounds, 8,058 sessions) | 160 MB | CC-BY-4.0 | `a7bab286…` in `data/manifest.yaml`, verified on PACE 2026-09-16 |
| `experiments/E1-calibration/apc_slice.csv` | 16 sessions / 373 rounds cut from the above by `edgekv.calib.apc_slice` (seed 0); provenance in `apc_slice.meta.json` | 30 KB | CC-BY-4.0 | committed |
| `third_party/TraceLab/replay/examples/multi_session_large.csv` | TraceLab's own ground-truth fixture: 48 sessions / 303 rounds whose planned hit rate is exactly achievable | — | TraceLab (Apache-2.0) | submodule pin `11b8b14` |
| enwik9 | first 10^9 bytes of English Wikipedia; the replay runner needs a large text only for its *token shape* | 1 GB | CC-BY-SA (not redistributed; scratch only) | — |
| `Qwen/Qwen2.5-7B-Instruct` | the served model (see §3 for why not Llama-3.1-8B) | 15 GB | Apache-2.0 | HF snapshot in `$HF_HOME` |

**Code**

| Path | Role | Version |
|---|---|---|
| `src/edgekv/calib/kv_bench.py` | KV bytes/token from vLLM's `KVCacheSpec` | this repo, see §8 |
| `src/edgekv/calib/prefill_bench.py` | prefill time vs. length, power-law fit | this repo |
| `src/edgekv/calib/hbm_bench.py` | HBM↔DRAM copy bandwidth | this repo |
| `src/edgekv/calib/apc_slice.py`, `apc_sim.py` | slice cutter; block-level model of vLLM V1's prefix cache | this repo; rules unit-tested in `tests/test_apc_sim.py` |
| `scripts/remote/pace/{calib_gpu,apc_gate}.sbatch` | the Slurm jobs | this repo |
| `third_party/TraceLab/replay` (`session_runner`) | closed-loop replay client | submodule `11b8b14`, built with rustup stable |
| vLLM | the serving engine | **0.29.0**, torch 2.13.0, CUDA 13 wheel |

**Configuration** — every measured value carries its own provenance block in
`calibration/pace_gpu.yaml` (`meta.runs.<benchmark>`: GPU, node, Slurm job, versions,
date). The gate runs record theirs in `results/raw/pace/apc/<run>/run.json`.

## 3. What we did

This is **characterization**, not policy evaluation: nothing here compares cache
policies, so it may run before the hypothesis is frozen.

**Model choice.** The handoff asked for Llama-3.1-8B-Instruct, which is gated on
HuggingFace. This account has no HF token and accepting Meta's licence is dax's
decision, so we used the documented fallback, Qwen2.5-7B-Instruct (already cached on
PACE). Consequence: F-2's byte table, which assumed Llama's 128 KB/token, must be
re-derived for whichever model E2 finally uses. Qwen2.5-7B has 4 KV heads × 28
layers against Llama's 8 × 32, so its config-derived figure is 57,344 B/token, 2.29×
smaller. §5.1 reports what the engine actually reserves.

**Task 1 — KV bytes/token (`kv_bench`).** Load the model in vLLM in-process, read
each attention layer's `KVCacheSpec.page_size_bytes` and `block_size`, and sum over
layers. Cross-check against the engine's own capacity report (bytes it set aside ÷
tokens it says fit). Compare with the config arithmetic
`2 × layers × kv_heads × head_dim × dtype_bytes`.

**Task 2 — prefill cost (`prefill_bench`).** One request of *n* uniformly random
token ids, `max_tokens=1`, prefix caching **off**, for n ∈ {1k, 2k, 4k, 8k, 16k, 32k,
64k, 128k, 200k}; five repetitions with fresh ids each, median reported. Prompts past
Qwen's 32k native window use YaRN rope scaling (`hf_overrides`) so the engine accepts
them — prefill FLOPs are identical under any rope scaling, so the *timing* is valid
even though the generated token is meaningless. The wall-clock includes one decode
step and the engine's scheduling overhead, as a real recompute does; a 16-token
prompt estimates that constant and both fits (raw, and minus the constant) are
reported so the modelling choice is visible.

**Task 3 — HBM↔DRAM (`hbm_bench`).** `torch.Tensor.copy_` of a 1 GiB buffer in both
directions with a pinned (page-locked) and a pageable host buffer, best of 7,
bracketed by `torch.cuda.synchronize()`. 64 MiB and 256 MiB rows kept alongside.

**Task 4 — the APC gate.** `vllm serve` with `--enable-prefix-caching
--enable-prompt-tokens-details --block-size 16 --max-model-len 131072` and an
explicit `--kv-cache-memory-bytes`, replayed by `session_runner` with
`--max-active-sessions 1` (exactly one request in flight, so the request order is
deterministic and the simulator can replay the same sequence). Four runs: the
TraceLab fixture at 32 GiB of KV (no pressure; the server must reproduce the planned
rate), and our slice at 32, 8 and 4 GiB (no → heavy eviction pressure). The server's
per-round `cached_tokens` and its Prometheus `prefix_cache_{queries,hits}` counters
are the measurement. The same per-round log is then pushed through
`edgekv.calib.apc_sim`, a model of vLLM V1's prefix cache, and compared per round.

*Why a purpose-built model and not `edgekv.sim.engine`:* the tiered engine is still a
stub on the laptop side. `apc_sim` is the narrowest model that can be checked
against the server (block hashing, the "at least one token computed" cap, tail-first
LRU freeing). When the tiered engine exists it should reproduce these numbers in
`server_only` with one tier; that is a regression test, not a new experiment.

*Slice construction* (`apc_slice.py`): sessions sampled with seed 0 from those whose
largest prompt is 30k–120k tokens and which have 15–60 rounds; `tool_wait_after_ms`
and `arrival_time` set to 0. With one active session, waits and arrivals cannot
change which blocks are resident when a request arrives — they only add wall-clock —
so zeroing them is exact for this gate and would not be for a concurrency study.

## 4. Metrics — what we measured and what it means here

**KV bytes/token** (bytes). What the engine reserves per cached token. *Why it
matters:* `cost.kv_bytes()` converts every block count in F-2 and E2 into device
memory; an integer-factor error here moves every "does this device sit in the
contended region" claim. *A change would mean* re-deriving F-2 §5's device table.

**Prefill time t(n)** (seconds) and its fit `t = a·nᵇ`. Cost of recomputing an
*n*-token context from scratch after a cache miss. *Why it matters:* it is the price
of `drop` in the tier model; `b > 1` is what makes long-context misses
disproportionately expensive, the effect E2 looks for. *A change would mean*
`recompute_time()` moves for every policy equally; b is the number to watch.

**HBM↔DRAM bandwidth** (bytes/s). Cost of moving a block between GPU memory and host
memory — the `server_dram` tier. *Why it matters:* it is the price of `demote` in
the server-only regime, where SOTA's offload-first instinct is right precisely
because this number is large. *A change would mean* the demote/drop crossover moves.

**Prefix-cache hit rate** (fraction of prompt tokens served from cache, token-
weighted: Σ cached ÷ Σ prompt tokens over rounds that reported usage). This is the
runner's `server_prefix_hit_rate` and TraceLab's definition. **Planned** rate is
`prefix_len ÷ (prefix_len + input_len)` from the trace — the ceiling if nothing is
ever evicted. **Simulated** rate is `apc_sim`'s. *Why it matters:* the gate. *A miss*
costs a recompute of the uncached tokens. **Per-round exact matches** (simulated
cached tokens == server cached tokens) is the stricter statistic and the one to
trust: an aggregate can agree by accident.

## 5. Results

### 5.1 Task 1 — KV bytes/token

| model | engine (vLLM `KVCacheSpec`) | config arithmetic | ratio | capacity cross-check |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct, bf16 KV | **57,344 B/token** | 57,344 | 1.0000 | 57,344.2 |

Block size 16 tokens → 917,504 B per block per request. 28 `FullAttentionSpec` layers,
32,768 B per layer-block, no padding, `kv_cache_dtype: auto` (= bf16). The engine does
exactly what the textbook formula says for this model; the factor the handoff feared
(quantisation or padding) is 1.0. Llama-3.1-8B was not measurable (gated, no token); by
the same mechanism its config figure of 131,072 is likely exact, but that is inference,
not measurement — F-2's table should be re-derived for whichever model E2 uses.

### 5.2 Task 2 — prefill vs. context length (NVIDIA L40S)

| n (tokens) | 1k | 2k | 4k | 8k | 16k | 32k | 64k | 128k | 200k |
|---|---|---|---|---|---|---|---|---|---|
| median t (s) | 0.076 | 0.145 | 0.306 | 0.664 | 1.52 | 3.62 | 9.57 | 28.6 | 61.2 |
| k tok/s | 13.5 | 14.1 | 13.4 | 12.3 | 10.8 | 9.0 | 6.8 | 4.6 | 3.3 |
| power-law residual | −25% | −6% | +7% | +18% | +24% | +24% | +12% | −10% | −26% |
| quadratic residual | −2% | +4% | +2% | 0% | −3% | −2% | 0% | 0% | +1% |

Five repetitions each; spread within a size is under 3%, so the residuals above are
model error, not noise.

- **Power law** (the shape `cost.recompute_time()` consumes): `t = 9.28e-6 · n^1.259`,
  r² 0.993 in log-log — and still off by a quarter at both ends, because the true curve
  has two regimes and a power law has one.
- **Linear + quadratic:** `t = −4.4e-4 + 7.16e-5·n + 1.13e-9·n²`. Every point within 4%.
  Read physically: 13,970 tok/s while the per-token work (MLP, KV write) dominates, and
  attention's n² term equal to it at **~63k tokens**, dominant above. AgentX's p90 input
  is 204k, squarely in the quadratic regime.
- The constant engine overhead (16-token prompt) is 22 ms; it matters only below 2k.

The literature default (`a=2.5e-6, b=1.15`, "A100 class") predicts 1.9 s at 128k tokens.
The L40S measures 28.6 s. Part of that is the GPU (an L40S has roughly a third of an
A100's bandwidth and no HBM), part is that the default was a guess.

### 5.3 Task 3 — HBM↔DRAM bandwidth (NVIDIA L40S, PCIe 4 x16)

| direction | pinned | pageable |
|---|---|---|
| host → device (`server_dram.read_bw`) | **27.0 GB/s** | 10.8 GB/s |
| device → host (`server_dram.write_bw`) | **26.4 GB/s** | 13.8 GB/s |

Flat across 64 MiB, 256 MiB and 1 GiB buffers (all within 1%), so launch latency is not
in these numbers. The literature default was 20 GB/s. Pinned is what every real offload
stack uses and is what the tier takes; the pageable rows show what an unpinned path would
cost (2–2.5× slower). At 57,344 B/token, demoting a 100k-token context to DRAM costs
0.22 s pinned — against 20+ s to recompute it (§5.2). In the server-only regime the
demote/recompute ratio is ~100:1, which is why the SOTA offloads without thinking.

### 5.4 Task 4 — the APC gate

All runs: vLLM 0.29.0, Qwen2.5-7B-Instruct, `--enable-prefix-caching`, 16-token blocks,
`--max-model-len 131072` (YaRN ×4), one request in flight, NVIDIA L40S. "Server" is
what vLLM reported per request (`prompt_tokens_details.cached_tokens`); "sim" is
`edgekv.calib.apc_sim` on the same log with the capacity the server logged.

| run | trace | KV capacity (tokens) | rounds | planned | **server** | **sim** | Δ sim−server | rounds exact | ≤1 block | evictions (sim) |
|---|---|---|---|---|---|---|---|---|---|---|
| `fixture_kv22g` | TraceLab fixture, 48 sessions | 421,088 | 303 | 81.66% | **81.47%** | **81.47%** | **0.000 pt** | **303 / 303** | 303 | 0 |
| `slice_kv8g` | our slice, 16 sessions | 149,792 | 373 | 93.06% | **92.35%** | **92.35%** | **−0.002 pt** | **365 / 373** | 370 | 91,511 |
| `slice_kv6.5g` (H100) | our slice, 114,688-token window | 121,696 | 373 | 93.06% | **92.35%** | **92.35%** | **−0.002 pt** | **365 / 373** | 370 | 93,267 |
| `slice_kv22g` | our slice | 421,088 | 373 | 93.06% | **92.35%** | **92.35%** | **−0.002 pt** | **365 / 373** | 370 | 74,555 |
| `slice_kv8g_c4` (A100) | our slice, **4 sessions in flight** | 149,792 | 373 | 93.06% | **16.82%** | **16.78%** | **−0.03 pt** | **260 / 373** | 267 | 982k (3 vLLM preemptions) |
| `slice_kv6.5g_c4` (A100) | our slice, 4 in flight, 114,688 window | 121,696 | 373 | 93.06% | **16.31%** | **16.31%** | **+0.004 pt** | **340 / 373** | 348 | 989k (1 vLLM preemption) |

A 4 GiB run was refused by vLLM: the cache must hold one request at the context
window (7 GiB at 131k). 6.5 GiB with a 114,688-token window is the tightest setting
the slice's 100,492-token largest prompt allows.

**The 22, 8 and 6.5 GiB runs have identical totals** (17,399,680 cached of 18,841,446),
though their sessions ran in different orders (all arrive at t=0; the runner's task
scheduling picks). That is not a coincidence, and it is the important caveat on the
single-session runs: with one session in flight and each session's whole footprint
(final context plus the dead tails its truncations leave) below 121k tokens, LRU
never has to evict anything a later request will ask for. These runs validate
hashing, hit rules and the final-token rule under real slot recycling (93k
recycles), **not eviction order**. The `_c4` runs (four sessions competing for the
same cache) are what test that.

**Four sessions in flight: the cache thrashes, and the model follows it.** With four
100k-context sessions sharing 150k tokens of cache, vLLM's hit rate collapses from
92.35% to **16.82%**, TTFT p50 goes from 0.4 s to **20.8 s** (p90 41 s, max 186 s),
and the whole slice takes 3.8 GPU-hours instead of 1.3 — TraceLab-shaped agent
sessions at the concurrency of a small lab are already far past the knee of an
8 GiB cache. At 6.5 GiB the same four sessions hit 16.31% (TTFT p50 25 s) and the
model is within +0.004 points, exact on 340 of 373 rounds. The timestamp-replayed model tracks it to **−0.03 points**, exact on
260 of 373 rounds (267 within a block), once one thing is right: *when* the hit is
computed. A request's hit is
evaluated when vLLM schedules it, and the server log shows requests waiting for the
chunked-prefill token budget ("Running 1, Waiting 3, KV usage 23%"), not for blocks.
Computing hits at arrival over-predicted by 10 points; at the first-token time
(the runner logs it) the error is a hundredth of a point. A physically motivated
"first token minus prefill time at 7k tok/s" was worse (+0.36 pt at 203 rounds).
The remaining inexact rounds are timing jitter in the reconstruction (the model
preempted 56 times where vLLM preempted 3: when it admits a request a little early
it runs out of blocks that vLLM had not yet allocated) plus the corpus artefact.
This is the number the tiered simulator's *scheduler* has to hit, not just its
cache; E2 runs sessions concurrently.

Prometheus agrees with the per-request sums: over the 8 GiB run
`vllm:prefix_cache_hits_total` = 17,400,176 blocks·16 vs Σ`cached_tokens` = 17,399,680;
the 496-token difference is the runner's two-request preflight probe.

**The fixture is exact.** 303 of 303 rounds, cached token for cached token. Planned
81.66% vs measured 81.47% is TraceLab's documented block-alignment gap (a prefix that
is not a multiple of 16 loses its last partial block), which the model reproduces.

**The 8 GiB run — 91k evictions — is exact on 365 of 373 rounds**, and every one of
the 8 disagreements has the same shape: the *server* hit blocks **beyond** `prefix_len`
(by 16 tokens in five rounds, by 80–128 in three), never fewer than the model
predicted. A block past the prefix can only hit if the "fresh" tokens the runner
appended are identical to what was there before. They are, sometimes: the text pool is
enwik9 (Wikipedia), the model was trained on Wikipedia, and at temperature 0 it emits
the corpus's own continuation — so the previous round's *output* equals the next
round's *input* for a few tokens (one block) or, in session 9, for 128+ tokens. The
output previews confirm it (XML dump structure, `<username>Timwi</username>`, a
plausible-but-wrong page id for "Atlas Shrugged"). This is an artefact of the replay
harness (memorised corpus × greedy decoding), not of cache mechanics; it is worth
0.002 points here and can only ever make the server look slightly *better* than the
model. A pool the model has not memorised, or `--temperature 1`, removes it.

**What the model had to get right, and the two rules it got wrong first.** Block
hashing, the longest-prefix hit, the "at least one token computed" cap, and
tail-first LRU freeing were pinned in unit tests before the run. Two rules were only
learnt from the server: (1) *the final sampled token is never computed* — a request
ending exactly on a block boundary leaves its last block unhashed (12 of 208 fixture
rounds disagreed until this was modelled; 0 after); (2) `session_runner` reports
status `SUCCESS`, not `ok`. Both are in `apc_sim.py` and `tests/test_apc_sim.py`.

## 6. What this means

**Established (tasks 1–3).** The three constants are now measured, on one GPU, and replace
their literature placeholders. KV bytes/token is exactly the config figure, so F-2's
*method* is sound and only its model assumption (Llama vs Qwen) needs a decision.
HBM↔DRAM is faster than the guess; prefill is far slower than the guess and, more
importantly, **not a power law**.

**The finding that changes code.** `recompute_time()` in `src/edgekv/sim/cost.py` takes
`t = a·nᵇ`. On this GPU that form under-charges a 200k-token recompute by 26% and
over-charges a 32k one by 24%. Those are not equal errors for every policy: a policy
that lets long contexts go cold and recomputes them (the "drop beats demote" mechanism
H1 predicts in the edge regime) is charged a quarter too little for exactly the thing
E2 is looking for. The quadratic fit is in the YAML next to the power law with both
residual tables; switching the cost model to it is a three-line change and dax's call.

**Established (task 4).** A block-level model of vLLM's prefix cache reproduces the
server's per-request cached-token counts exactly on a designed fixture (303/303) and
to within 0.002 points on a real TraceLab slice at three capacities; with four
sessions competing it reproduces a collapse from 92% to 17% hit rate to within
0.03 points (260/373 rounds exact). The gate asked for 5 points. The one thing the
model needed beyond cache rules was the *admission time* of each request, which
vLLM's scheduler sets and the runner logs. For the tiered simulator this splits the
error budget cleanly: the cache half can be made exact, the scheduler half is where
error will come from, and E2 runs sessions concurrently.

**Measured, and new to the project.** At a concurrency of four, TraceLab-shaped
sessions on an 8 GiB cache hit 17% of the time and wait 21 s (p50) for a first
token. That is the server-only regime, on a datacenter GPU, with no network in the
loop. It is the first number on this project's own workload shape that shows the
cache is the bottleneck before any edge link is added.

**Suggestive.** The 100:1 demote-vs-recompute ratio in §5.3 is the server-only world in
one number. Over a 100 Mb/s link the same 100k-token demote takes ~460 s, worse than
recomputing it on this GPU (~20 s); over a 1 Gb/s link, ~46 s, still worse. That
inversion is the hypothesis, and these constants make it quantitative — but it is a
back-of-envelope on measured constants, not an E2 result.

## 7. Limitations and threats to validity

- **One GPU model, one LLM.** Every number is for the GPU the embers queue handed us
  and for Qwen2.5-7B; the YAML records both. Llama-3.1-8B numbers need a token.
- **Prefill timing includes engine overhead** (one decode step, scheduling). Both
  fits are reported; the constant is ~tens of ms and matters only at n ≤ 2k.
- **YaRN beyond 32k.** Timing-valid, output-invalid; stated in the YAML.
- **The gate replays one request at a time.** It validates cache *mechanics*
  (hashing, hit rules, eviction order) and not scheduler interaction under
  concurrency, which E2 needs and which this gate does not cover. A concurrent
  variant is the natural follow-up once the tiered engine exists.
- **`apc_sim` is not `edgekv.sim.engine`.** See §3. The measured vLLM numbers stand
  on their own; the simulated ones are a model of vLLM, not of our tier stack.
- **Slice size.** 16 sessions is what fits one preemptible job. The slice's planned
  rate (93.1%) is close to the full trace's (95.6%), but it is a sample.
- **Synthetic text.** Prompts are Wikipedia token ids, not code. Hit rates depend on
  token *counts*, not content, so this does not affect the gate; it would affect any
  quality metric, which we do not report.

## 8. Reproduce

```bash
# on PACE Phoenix, from the repo root; see scripts/remote/pace.md for the environment
sbatch scripts/remote/pace/calib_gpu.sbatch     # tasks 1-3 -> calibration/pace_gpu.yaml
sbatch scripts/remote/pace/apc_gate.sbatch      # task 4 server side -> results/raw/pace/apc/
scripts/remote/pace/apc_gate_sim.sh             # task 4 simulator side (login node, seconds)
# the slice itself:
.venv/bin/python third_party/TraceLab/artifacts/trace_facts/csv_export/convert.py \
    --db data/tracelab/syfi_coding_trace.duckdb -o /scratch/tracelab_coding_trace_full.csv
.venv/bin/python -m edgekv.calib.apc_slice --csv /scratch/tracelab_coding_trace_full.csv \
    --n 16 --seed 0 --out experiments/E1-calibration/apc_slice.csv
```

## 9. Verdict and next step

**PASS.** The four constants are measured (L40S; A100 and H100 for parts of the
gate), the literature placeholders they replace are deleted, and the simulator-side
model of vLLM's cache is within 0.03 points of the server on every run, including
under contention. Every E2 number can cite `calibration/pace_gpu.yaml` and this gate.

Next steps, with owners:
1. **dax — decide the prefill cost-model shape.** `recompute_time()` takes a power law;
   the measurement says linear-plus-quadratic (§5.2). Three-line change in `cost.py`;
   both fits are in the YAML.
2. **dax — re-derive F-2's byte table** for Qwen2.5-7B (57,344 B/token), or supply an
   HF token and re-run `calib_gpu.sbatch` for Llama-3.1-8B.
3. **whoever writes `edgekv.sim.engine` — inherit the gate.** Replay
   `results/raw/pace/apc/*/rounds.jsonl` in `server_only` and match
   `apc_sim`'s per-round numbers; then the same for the `_c4` logs, which is where
   the scheduler gets tested.
4. **Optional, cheap:** A100/H100 repeats of tasks 2–3 (`sbatch --partition=gpu-h100`),
   and a gate run with a text pool the model has not memorised (or `--temperature 1`)
   to remove the corpus artefact.
