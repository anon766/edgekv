# E6 — EdgeKV as an in-process vLLM plugin: first comparison grid on a real engine

**Status: draft 1 (2026-11-15), Milestone 5 of the plan `~/.claude/plans/purring-giggling-seal.md`.** The `sim`-schedule
half of the grid and the K=4 cells are complete and valid; 10 of the 14 `stagger600` cells lost their server tier
mid-run to a Slurm preemption (§7) and are awaiting a rerun decision. Every run is in `docs/04-experiment-log.md`
under "E6" (2026-11-09 … 2026-11-15); the pre-registration is `experiments/E6-edgekv-vllm/README.md`.

## 1. Why we ran this

**The project.** We study how an LLM agent that drives laboratory instruments should manage its key–value (KV) cache —
the per-token attention state a transformer keeps so it need not re-read a long prompt — when the agent runs on a small
GPU next to the instruments, the big GPU is across a network link, and a "tool call" (an instrument run) lasts minutes
to hours. During a tool call the session is idle; its KV either stays on the small GPU (blocking others), is copied
over the link to a server, or is thrown away and recomputed ("re-prefilled") when the tool returns. Phase I showed in
simulation that datacenter cache systems make the wrong choice in this regime; Phase II designs our own (EdgeKV).

**The question.** EdgeKV's rules existed only as simulator policies (`src/edgekv/sim/policies/timing.py`,
`predicted_reuse.py`; experiment E5). Does the *same* decision logic, running inside a real inference engine and
moving real bytes, (a) make the decisions the cost tables predict, and (b) beat the engine's own cache management and a
write-through tiering baseline on time-to-first-token (TTFT) at the tool return — and only on links where the design
says it should? The decision it informs: whether the Phase II deliverable is the plugin (continue hardening it toward
Milestone 6, real battery recordings) or whether the simulator result does not survive contact with vLLM.

**Where it sits.** Phase II, after E5 (offload timing in simulation) and before M6 (battery recordings through the same
orchestrator). It blocks the final report's "real system" section.

## 2. Inputs

**Data**

| Source | What it is | Size | License | Integrity |
|---|---|---|---|---|
| AgentX (`third_party/agentic-kv-cache/data/agentx.jsonl`) | 393 agent sessions / 68,266 requests with 64-token block hashes and token counts, no text | 569 MB | Apache-2.0 | `data/manifest.yaml` sha256 `e39cd2ff…7eef` (verified 2026-09-14) |
| `similar` pool (E5) | the AgentX session prefixes the simulator uses: sessions of 10 requests, 20–60k peak tokens | subset of the above | — | selected by `edgekv.runner.offload_timing.agentx_workload(pool="similar", seed=0)` |

The trace carries hashes, not tokens, so each 64-token hash is mapped to the same 64 seeded token ids
(`edgekv/vllm_ext/prompts.py`): prefix sharing is exact, content is meaningless. Tool-call gaps are retimed to the
`lab_mid` regime (2–20 min tools, `edgekv/traces/retime.py`) and **declared to the server exactly** (error-free form).

**Code**

| Path | Role | Version |
|---|---|---|
| `src/edgekv/vllm_ext/` (`costs.py gates.py sessions.py policy.py link_tier.py linkshape.py manager.py spec.py prompts.py decisions.py`) | the plugin: cost tables, decision gates, session registry, declared-need eviction policy, link-shaped server tier, manager | working tree on top of `9533acb` (uncommitted at the time of the grid; each run dir has a `src_snapshot/`) |
| `src/edgekv/runner/simdrive.py` | orchestrator: closed-loop sessions over HTTP with `kv_transfer_params` | same |
| `src/edgekv/analysis/simdrive_report.py` | `table` and `gates` (gate-agreement replay) | same |
| `scripts/remote/pace/edgekv_vllm.sbatch`, `e6_grid.sh` | one cell per job; the grid | same |
| vLLM | out-of-tree `OffloadingSpec`/`CachePolicy`/secondary tier; no fork | 0.33.0, env `uv_envs/edgekv-vllm033` |
| model | Qwen/Qwen2.5-7B-Instruct, bf16, YaRN ×2 to 65,536 context | HF snapshot `a09a3545…` |

**Configuration.** One PACE H200 node per cell (`--mem=160G`, 8 CPUs). GPU KV budget `--kv-cache-memory-bytes
8 GiB` (149,792 tokens; this is the "edge GPU"), CPU staging `cpu_bytes_to_use` 8 GiB (pinned host memory, the edge
DRAM), server tier = files on the node's local disk released at the emulated link's rate. 64-token offload chunks
(= one AgentX block; 3,670,016 bytes each for this model). Cost tables from **`calibration/pace_gpu_h200_vllm033.yaml`
(measured, job 15418509, sha256 `e93d618d…2afb`)**: linear prefill 45,150 tok/s (600 chunks = 38k tokens re-prefill in
1.40 s). Links `lan_10g / lan_25g / lan_40g / lan_100g` from `calibration/link_profiles.yaml`, **all unmeasured**
(RTT 0.5 ms, bandwidth-only axis; see §3 for why these and not the pre-registered set). `amortisation_k = 2`,
`headroom_chunks = 64`, `jit_slack = 1.0`, `recompute_scale = 1.0`. Workload: 8 sessions × 10 requests, seed 0,
`--max-tokens fixed:1`, time compression K = 1 (plus two K = 4 cells).

## 3. What we did

This is **policy evaluation** (not characterization); the hypothesis was frozen on 2026-10-12 and the E6 checks were
pre-registered in the README before the first smoke.

**Arms** (same workload and `kv_transfer_params` to every arm; only server flags differ):

| arm | what it is |
|---|---|
| `lru` | stock vLLM: GPU prefix cache only (the engine's LRU block pool), KV dropped on eviction |
| `cpu_lru` | vLLM's native CPU offload tier, LRU; no link |
| `tiering_lru` | vLLM's `TieringOffloadingSpec` with our link tier as its secondary: **write-through** — every chunk that reaches CPU staging is also copied across the link; on a miss it is fetched back on demand |
| `edgekv_lazy` | EdgeKV: declared-need eviction order in staging; a chunk about to be evicted is written back only if the whole prefix's loaded round trip U + F beats its recompute R; just-in-time (JIT) fetch at `t_return − F(n) − backlog`; fetch gate at return (load from no tier when F ≥ R) |
| `edgekv_proactive` | `edgekv_lazy` + at tool-call start, if pressure is predicted and the copy pays, copy the prefix to the server immediately |

**Grid.** 5 arms × links {10, 25, 40, 100 GbE} × schedules {`sim` = all 8 sessions launch together as in the trace,
`stagger600` = launches 600 s apart}; `lru`/`cpu_lru` once per schedule (they never touch the link); + one K = 4 cell
per EdgeKV arm on `lan_10g` (the link is scaled by K, so this is "≈40 GbE with 4× shorter stalls", labelled
`link_scaled_by_K`). 30 cells, jobs 15446649–15446679, submitted 2026-11-10, finished 2026-11-14.

**Why these links.** The pre-registered set was {campus_wan_phoenix, campus_x16, lan_1g, lan_10g}, chosen for an
edge-class GPU. The grid ran on an H200 (the only class with the calibration and queue time we had): it re-prefills a
38k-token prefix in 1.4 s, while the 10 GbE round trip for the same KV is 3.5 s — so at ≤10 GbE every pre-registered
link would behave identically (everything drops). `lan_10g` is kept as that control; `lan_25g` puts the
preserve-eligibility boundary inside the session-size range; 40/100 GbE are where write-back pays. The design's
boundary moves with GPU class (≈1 GbE for a Jetson/RTX edge GPU, ≈10 GbE L40S, ≈25 GbE H200); the grid tests whether
the real system lands on the right side of it in every cell. `recompute_scale` was deliberately **not** used to fake a
slower GPU.

**Validation of the decisions.** `simdrive_report gates <run>` replays every logged stall decision's inputs through
`vllm_ext.gates` and the run's own `cost_table.json` and counts disagreements with the simulator rule.

**Smokes before the grid** (log 2026-11-09/10): smoke1 (15408195/96) found per-batch pricing dropping everything →
whole-prefix verdict; smoke2 (15416255) found tails preserved under dropped heads → fix (d) (in-eviction verdict with a
hold set); smoke3 (15431391, lan_40g) passed the pre-registered checks (cached/expected 0.90 vs lru 0.68) and exposed a
transient-backlog flip re-pricing a dropped prefix → fix (e) (sticky prefix DROP per stall).

## 4. Metrics

**Reusable return.** A request with `round_idx > 0` whose trace prefix overlaps the session's previous request
(`expected_prefix_tokens > 0`): the tool has returned and the agent continues the same context. 55 of the 72 returns
per cell. This is the event the whole design is about; the launch requests (ordinal 1) and non-overlapping returns are
excluded from the headline numbers.

**Return TTFT (s)** — `first_token_ms` of the reusable return: time from sending the request to the first generated
token. It is prefill time plus any fetch the engine waits for; with `fixed:1` decode it is the whole request. p50 says
what a typical return costs, the mean is dominated by the returns whose KV was *not* in place. A lower TTFT at the same
hit rate means the KV was already where the engine needed it.

**cached/expected** — tokens vLLM reported as cached (`server_cached_prompt_tokens`, GPU prefix hits + connector
loads) over the tokens the trace says were reusable, summed over reusable returns (`simdrive_report`
`cached_of_expected`). 1.0 = every reusable token was served from cache. Because vLLM's prefix match stops at the first
missing 64-token chunk, one lost chunk at position k forfeits everything after k.

**Placement at return** (EdgeKV arms, from the `return` records in `decisions.jsonl`): for each chunk of the prefix,
`ready` (in staging), `pending` (fetch in flight), `server` (only on the server), `gone` (nowhere); `first_gone` is the
first hole. "Fully placed" = `gone = pending = 0`.

**Link bytes (GiB up / down)** — bytes the shaped link carried (`link_counters.json`; for `tiering_lru` cells, whose
stock manager never wrote the file, the Slurm epilogue's `du` of the server root). What the edge pays in uplink for
the hit rate it gets.

**Gate agreement** — fraction of logged stall/eviction decisions that the simulator rule reproduces from the same
inputs. 100% means the plugin implements the design; anything less is a bug in one of the two.

## 5. Results

### 5.1 The `sim` schedule (all 8 sessions launch together; high pressure on the 8 GiB edge GPU)

Reusable-return TTFT p50 / mean in seconds, 55 reusable returns per cell, H200, 8 GiB GPU KV + 8 GiB staging:

| link | lru | cpu_lru | tiering_lru (write-through) | edgekv_lazy | edgekv_proactive |
|---|---|---|---|---|---|
| lan_10g | 0.555 / 0.687 | 0.475 / 0.665 | 0.738 / 0.881 | 0.478 / 0.672 | 0.486 / 0.675 |
| lan_25g | — | — | 0.417 / 0.528 | 0.362 / 0.582 | **0.188 / 0.373** |
| lan_40g | — | — | 0.336 / 0.448 | 0.206 / 0.493 | **0.192 / 0.396** |
| lan_100g | — | — | 0.287 / **0.386** | 0.192 / 0.607 | **0.190** / 0.448 |
| lan_10g, K = 4 (≈40 GbE, stalls ÷4) | — | — | — | 0.393 / 0.924 | **0.190 / 0.342** |

Hit rate, placement and bytes for the link arms:

| cell (sim) | cached/expected | fully placed / 55 | head-gone returns | write-backs | drops | JIT fired / skipped | GiB up / down |
|---|---|---|---|---|---|---|---|
| tiering_lru 10g / 25g / 40g / 100g | 1.000 (all) | 55 (all) | 0 | — | — | — | ≈31 GB up each (du) |
| edgekv_lazy 10g | 0.637 | 34 of 71 returns resident | 0 | 0 | 152 | 0 / 0 | **0 / 0** |
| edgekv_lazy 25g | 0.713 | 32 | 4 | 24 | 562 | 7 / 28 | 11.5 / 7.9 |
| edgekv_lazy 40g | 0.890 | 46 | 10 | 75 | 546 | 26 / 40 | 26.7 / 31.7 |
| edgekv_lazy 100g | 0.894 | 45 | 9 | 80 | 523 | 27 / 40 | 28.5 / 33.1 |
| edgekv_proactive 10g | 0.637 | 33 of 71 resident | 0 | 0 | 192 | 0 / 0 | **0 / 0** |
| edgekv_proactive 25g | 0.963 | 51 | **0** | 65 | 659 | 25 / 31 | 25.5 / 30.6 |
| edgekv_proactive 40g | **1.000** | **55** | **0** | 86 | 480 | 27 / 40 | 29.2 / 34.5 |
| edgekv_proactive 100g | 0.967 | 53 | **0** | 89 | 398 | 27 / 40 | 29.2 / 34.5 |
| edgekv_lazy 10g K4 | 0.949 | 48 | 5 | 69 | 978 | 25 / 43 | 25.9 / 28.6 |
| edgekv_proactive 10g K4 | **1.000** | **55** | **0** | 84 | 248 | 26 / 39 | 29.2 / 32.4 |

`lru`: cached/expected 0.609; `cpu_lru`: 0.611. Gate agreement: **100% in all 12 EdgeKV cells** (71/71, 69/69, …).

Fully-placed returns cost 0.156–0.192 s p50 in every K = 1 EdgeKV cell above 10 GbE (0.190 s in proactive K4, 0.352 s
in lazy K4) — the prefix is in GPU/CPU when the return arrives — against 0.287–0.417 s for write-through, which pulls
it across the link on demand.

### 5.2 Where EdgeKV's misses come from (the lazy-mode means)

*Revised 2026-11-16 after validation cell 15709394 (same configuration as the lazy 40 GbE cell, with the
`first_gone_last` trace). Draft 1 of this section attributed the lazy misses mainly to late JIT fetches; the trace
shows that is the minor mechanism.*

A reusable return is under-placed when the server's `cached_tokens` falls short of the expected prefix. Reading each
such return's placement record (`ready / pending / server / gone` per prefix position) against its `cached_tokens`:

| sim cell | under-placed of 55 | bounded by the first **hole** (`cached = first_gone × 64`) | head hole / mid hole | no hole (late fetch only) |
|---|---|---|---|---|
| edgekv_lazy 25g | 23 | 19 | 12 / 7 | 3 (+1 mixed) |
| edgekv_lazy 40g (grid 15446657) | 9 | **9** | 2 / 7 | 0 |
| edgekv_lazy 40g (validation 15709394) | 6 | **6** | 1 / 5 | 0 |
| edgekv_lazy 100g | 10 | 8 | 1 / 7 | 2 |
| edgekv_proactive 25g | 4 | 2 | 2 / 0 | 2 |
| edgekv_proactive 40g | 0 | — | — | — |
| edgekv_proactive 100g | 2 | 0 | — | 2 |

1. **A hole in the prefix (lazy mode's defect).** vLLM's prefix match walks from chunk 0 and stops at the first
   chunk that is neither resident nor on the server; everything fetched behind the hole counts for nothing (15709394
   s0/2: 607 chunks landing, hole at chunk 192, `cached_tokens` = 192 × 64; s4/3: 274 chunks fetched, hole at chunk 6,
   cached 384 tokens). The `first_gone_last` field names the hole chunk's last event: in 5 of the 6 validation-cell
   cases it is **"stored"** — the chunk was in CPU staging and left it without any EdgeKV verdict (no drop, release,
   hold or write-back was ever logged for it). The one remaining case is a head hole by verdict (s5/4: whole-prefix
   DROP because the F estimate carried a 0.43 s *current* download backlog although the return was 6 min away —
   follow-up (h) below).
   Root cause, by code reading: the staging policy's `evict()` asked the manager about the n latest-need candidates,
   held back the preserve-eligible ones, drew replacements from the LRU heap and asked again — **but gave up after
   8 rounds and then evicted whatever was ranked, judged or not.** Under a 600-chunk store burst with 6–8 stalled
   preserve-eligible sessions the cap is hit routinely, and the unjudged victims are precisely chunks with no server
   copy. Proactive mode is immune — its chunks reach the server at stall start, so an unjudged eviction loses nothing
   — which is why holes were "lazy only". **Fix (g)** (2026-11-16, after the grid): the loop runs until a round holds
   nothing or fewer than n candidates remain (store refused, as before); a unit test drives 11 rounds and checks that
   only the judged chunk leaves. Not yet exercised on a GPU run (§9).
2. **JIT fetch lands late (minor; the only mechanism in proactive mode).** Every `jit_fired → job_done(down)` pair
   shows the download completing at a stable multiple of the F(n) estimate: **1.6–1.7× at 25 GbE, 2.0× at 40 GbE,
   4.2× at 100 GbE** — an effective 1.7–2.75 GiB/s however fast the emulated link. The shaped link time matches F;
   the excess is the server tier's *disk read* (node `/tmp` xfs through 4 reader threads). With `jit_slack = 1.0` the
   timer has no margin. It costs 0–3 lazy returns and 2 proactive returns per cell (the 100 GbE proactive mean, §6d).

Impact on the lazy 40 GbE mean (15709394): the 49 fully placed reusable returns average 0.385 s, the 6 under-placed
1.13 s; closing the holes would move the lazy mean to ≈0.39 s, i.e. onto proactive's.

**First GPU run with fix (g)** (`ekv4_edgekv_lazy_lan_40g_sim`, 15719910, log 2026-11-16): the eviction loop needed up
to **624** verdict rounds in one call (the old cap was 8), no return has a "stored" hole any more, drops fell 675 → 262
and cached/expected rose 0.927 → 0.954. The 5 remaining under-placed returns are all *judged* drops and expose two
further defects: **(i)** a whole-prefix verdict that is not consistent across the batches of one stall (262 chunks
held for write-back, then a 31-chunk batch of the same prefix priced under a backlog spike → DROP; the 262 were
written back and fetched for nothing), and **(j)** chunks shared between `similar`-pool sessions are judged as the
earliest-needing holder's, so a "session finished" DROP for one session removes the chunk for the others (s7/8:
cached 0 of 25,472). Neither is fixed. The cell's TTFT, however, is *worse* (p50 0.275 vs 0.203 s) by a uniform
60–120 ms on every request class including launches, with the connector's async-lookup delay histogram shifted up
— a per-request overhead. **Resolved by the same-source repeat** (`ekv4b_edgekv_lazy_lan_40g_sim`, 15732713, which
landed on the validation cell's node): reusable TTFT **0.187 / 0.474 s**, and paired per request against the no-(g)
run on that node the 46 reusable returns with identical `cached_tokens` differ by a median of −1 ms. The shift was
the node (or its co-tenants that hour), not the code; the (g) lazy numbers below are citeable, and the §5.1 lazy row
(grid, 0.206 / 0.493) stands as a lower-cached version of the same behaviour.

**Lazy mode with fix (g), citeable cell (15732713):** cached/expected **0.948** (grid 0.927), no "stored" holes,
52 of 55 reusable returns fully placed with a mean of **0.408 s** — the "≈0.39 s if the holes close" estimate above
holds for the placed returns. The mean, 0.474 s, is carried by three under-placed returns averaging 1.6 s: one
confirmed defect (j) (s6/5: s2's final request finished s2, and the shared `similar`-pool chunks were dropped as
"session finished" at the instant s6 was holding its own prefix — 64 chunks gone, TTFT 2.09 s), one late JIT fetch
(s3/5: 344 chunks still pending at return, mechanism 2), and one drop that predates the preceding stall (s6/4,
attribution open). So the cap was the sole source of the *unjudged* holes, but lazy mode still loses to proactive on
the mean (0.474 vs 0.396 s) through judged drops (i)/(j)/(k) and the fetch floor — the grid's conclusion, now with
named causes.

**Proactive run with fix (g)** (`ekv4_edgekv_proactive_lan_40g_sim`, 15719911, log 2026-11-16 later): reusable-return
TTFT **0.180 / 0.396 s** against the grid's 0.192 / 0.396 — a replication, not a shift: paired per-request against the
grid twin (same workload and seed), the 53 reusable returns with identical `cached_tokens` differ by a median of
−5 ms (mean +12 ms), with `policy_verdict_rounds_max` = 366. So the uncapped loop does not cost TTFT in proactive
mode; the lazy cell's +60–120 ms is lazy-specific (5× more holds per eviction call) or its node, and the same-source
lazy repeat decides. The cell's one whole-prefix miss (s1/2, cached 0 of 47,168) exposes defect **(k)**: the registry
learns a request's chunk keys only when the request *finishes*, so a verdict reached while the request is still
prefilling prices the *previous* request's prefix (6 chunks, R = 0.011 s) and, under a transient upload backlog, says
DROP — and because that stale prefix is "whole", fix (e)'s sticky drop mark is set during the active request and
survives into the stall, where it overrides a `retain_no_pressure` gate decision (R 1.87 s vs U+F 1.08 s) and evicts
all 737 chunks unwritten. The grid twin judged the same 6 chunks with an idle link and held them. Not fixed; the
mark must be stall-scoped and active sessions must be priced on their current prefix (log entry has the two options).

### 5.3 The `stagger600` schedule (launches 600 s apart; low pressure)

Valid cells only (§7 for why the link cells are not): `lru` 0.163 / 0.362 s (cached/expected 0.910), `cpu_lru`
0.150 / 0.281 (0.910), `edgekv_lazy lan_10g` 0.175 / 0.325 (0.915), `edgekv_proactive lan_10g` 0.170 / 0.303 (0.915).
With sessions rarely overlapping, the 8 GiB GPU cache holds most live prefixes and stock vLLM already places 91% of
reusable tokens; the four arms are within 25 ms at the median. This half of the grid asks "does EdgeKV stay out of
the way when the GPU suffices" — at 10 GbE it does (zero link traffic, TTFT ≈ lru).

### 5.4 Launch-wave outlier

The ordinal-1 launch (8 prompts of 18–47k tokens at t = 0) took 6.3–6.8 s p95 in lru/cpu_lru/tiering and in the EdgeKV
cells with little early link traffic, but 9.7–15.7 s in the cells with heavy early offload (lazy 100g, proactive
25/40/100g); a 384-token launch request waited 12.4 s. The tier's writer threads run inside the engine-core process
(Python GIL + multi-GB file writes) while the scheduler is prefilling. Not a return metric, but a design note: tier I/O
belongs out of process.

## 6. What this means

**(a) The decisions are the design's.** 100% gate agreement in 12 cells and ≈1,000 stall decisions; the 10 GbE
control behaves exactly as the H200 cost tables say (every verdict DROP, zero link bytes, TTFT equal to the best
no-link arm); the 25 GbE cell drops the "recompute cheaper" prefixes and writes back the rest (11.5 vs 31 GiB).

**(b) E5's claim holds in the real system.** Below the GPU's boundary (10 GbE on an H200) write-through across the
link is the *worst* arm (0.738 s p50, 31 GB up, 100% hits) and EdgeKV equals `cpu_lru`; above it,
`edgekv_proactive` is the fastest arm at the median on every link (0.188–0.192 s vs 0.287–0.417 s) and on the mean at
25 and 40 GbE, with the same 100% hit rate as write-through at 40 GbE and ≤ its bytes. The K = 4 cell reproduces the
40 GbE K = 1 cell to within 2 ms at the median, which is what the `link_scaled_by_K` label requires.

**(c) Lazy write-back is the weaker mode in this draft** — not because of its verdicts (identical to proactive's)
but because of an implementation defect in the staging policy's eviction loop (§5.2.1: after 8 hold rounds it
evicted unjudged chunks, punching holes in prefixes that had no server copy yet), plus a minor testbed artefact
(disk-floor fetch overshoot, §5.2.2). Fix (g) closes the first; until it is confirmed on a GPU run, proactive is the
mode to carry forward.

**(d) At 100 GbE write-through wins the mean** (0.386 vs 0.448 s): when the on-demand fetch of a 40k-token prefix
costs 0.29 s, two JIT overshoots cost proactive more than the median gain. The design's advantage is largest where
the link is fast enough to preserve but too slow to fetch on demand — the 25–40 GbE band on this GPU, the 1–10 GbE
band on the edge GPUs the design is for.

Established: (a), (b) for the `sim` schedule, the K4 equivalence, the regression of the lazy 40 GbE cell under fix
(f) (15709394: 0.203 / 0.466 s vs 0.206 / 0.493 s), the replication of the proactive 40 GbE cell under (f)+(g)
(15719911: 0.180 / 0.396 s vs 0.192 / 0.396 s), the hole mechanism as the bound on lazy misses (trace field), and the
8-round cap as the source of the "stored" holes (none remain in either (g) lazy cell), the lazy (g) numbers
(15732713: 0.187 / 0.474 s, cached/expected 0.948; the 15719910 shift was its node — same-source repeat, paired
median −1 ms on the validation node). Suggestive only: the stagger600 behaviour of the link arms (invalid cells),
the launch-wave cause, the attribution of the s6/4 drop.

## 7. Limitations and threats to validity

- **GPU class.** The H200 is ~10× the design's edge GPU; the link axis was shifted accordingly (25–100 GbE instead of
  campus-WAN–10 GbE), and the unmeasured `lan_25g/40g/100g` profiles are sweep points, not deployments. The claim
  transfers as a boundary that moves with GPU class; it has not been shown on an edge-class GPU.
- **Emulated server.** The server tier is local disk with emulated link timing (bandwidth, RTT, FIFO queueing; no loss
  or jitter), and its disk read path (1.7–2.75 GiB/s) is slower than the emulated 25–100 GbE link, so F(n) under-
  estimates the real fetch by 1.6–4.2×. This costs 0–3 returns per cell (§5.2.2). Fix for the next grid: RAM-backed
  server root is *not* available (§ below), so either an I/O term in F(n) with measured slack, or a faster server disk.
- **The lazy-mode numbers in §5.1 carry defect (g)** (eviction loop capped at 8 verdict rounds, then unjudged
  evictions): the lazy means at 25/40/100 GbE are upper bounds on what the design does; the medians (fully placed
  returns) are unaffected. The fix is in the code and unit-tested, not yet in a GPU cell.
- **F uses the instantaneous download backlog** at verdict time even when the fetch is minutes away (follow-up (h));
  one head drop per lazy 40 GbE cell (15446657 and 15709394, both s5/4) comes from this.
- **Ten stagger600 cells are invalid.** PACE's `embers` QOS exempts jobs from preemption for 1 h, then preempts with
  1 h grace, and its job container removes the job's private `/tmp` and `/dev/shm` at the signal. The stagger600 cells
  run ≈1 h 57; all 14 were preempted at ≈+1 h, finished inside the grace, and the 10 that use the link lost their
  server root at that moment (every store/load failed with ENOENT for the second half). Their first hour is intact in
  the logs; their table rows are not stagger600 results. The 4 no-link stagger600 cells, all 14 `sim` cells (58 min)
  and both K4 cells (16 min) are unaffected. Rerun needs `--qos=inferno` (credits) — decision pending.
- **The dead tier also exposed EdgeKV defect (f):** a failed write-back was re-judged and resubmitted at 10 Hz for the
  rest of the run (up to 21,254 failed jobs per cell), and `link_counters.json` counted reservations, so those cells
  report TiB of phantom uplink. Fixed after the grid (breaker + completed-byte accounting, tests added); not yet
  exercised on a GPU run.
- **GPU eviction order is vLLM's LRU**; the declared-need order governs the staging tier only. A `BlockPool`
  patch is the follow-up.
- **Synthetic prompts, exact declarations.** Decoded tokens never match the next prompt (`fixed:1` bounds it to one
  token); the final partial chunk (≤63 tokens) is re-prefilled on every return; declared durations are the true gaps.
  Declaration error is a separate sensitivity (T4-style), not run here.
- **One seed, 8 sessions, one workload pool.** 55 reusable returns per cell; medians are stable across cells (lru
  twice: 0.555 vs 0.609 cached/expected for sim vs its own smoke), means are not (dominated by ≤10 misses).
- **Time compression.** K = 4 scales the link, not prefill; it is a sensitivity cell, not a faster run of the same
  experiment.
- **`tiering_lru` bytes are from `du`**, not the link counters (stock manager never wrote them; fixed after the grid).
- **Code state.** The plugin was uncommitted on `t4-throughput` at `9533acb` during the grid; each run directory
  carries the `src_snapshot/` it ran. Commit before citing.

## 8. Reproduce

```bash
# env (once): sbatch scripts/remote/pace/build_env_vllm033.sbatch   # uv_envs/edgekv-vllm033, vLLM 0.33.0
# calibration (once per GPU class): sbatch --export=ALL,VLLM_ENV=...,OUT=calibration/pace_gpu_h200_vllm033.yaml scripts/remote/pace/calib_gpu.sbatch
# the grid (30 cells; pinned to H200; cells > 1 h need QOS=inferno, see §7):
SUBMIT=1 scripts/remote/pace/e6_grid.sh
# one cell:
sbatch --partition=gpu-h200 --constraint=H200 --time=02:00:00 \
  --export=ALL,ARM=edgekv_proactive,LINK=lan_40g,SCHEDULE=sim,K=1,SESSIONS=8,MAXREQ=10,KV=8589934592,CPU_GB=8,CALIB=auto,NAME=ekv_edgekv_proactive_lan_40g_sim \
  scripts/remote/pace/edgekv_vllm.sbatch
# tables (compute node or `timeout`-capped on login):
python -B -m edgekv.analysis.simdrive_report table results/raw/pace/runner/ekv_*          # -> e6_grid_table_2026-11-15.md
python -B -m edgekv.analysis.simdrive_report gates results/raw/pace/runner/ekv_edgekv_proactive_lan_40g_sim_15446661
# plugin tests without a GPU (vllm env, cpu-small): pytest tests/vllm_ext -q ; pure modules: pytest tests/test_vllm_ext_pure.py tests/test_simdrive.py
```

Runtime: 58 min per `sim` cell, 1 h 57 per `stagger600` cell, 16 min per K4 cell on one H200 (incl. ~2.5 min model
load); the embers queue added 3–20 h per cell in November 2026. Raw outputs: `results/raw/pace/runner/ekv_*_<job>/`
(`requests.jsonl.gz`, `decisions.jsonl`, `cost_table.json`, `link_counters.json`, `edgekv_counters.json`, `server.log`,
`run.json`, `src_snapshot/`), Slurm logs `results/raw/pace/slurm-<job>.out`, name→job map
`results/raw/pace/runner/e6_grid_submit_2026-11-10.txt`.

## 9. Verdict and next step

**PASS (sim schedule), INCONCLUSIVE (stagger600 link arms).** The plugin makes the design's decisions on a real vLLM
(100% gate agreement) and, in proactive mode, beats both the engine's own cache and write-through tiering at the tool
return on every link above this GPU's boundary while equalling the best no-link arm below it. Lazy mode's misses are
bounded by prefix holes from an eviction-loop defect, fixed after the grid (g) and awaiting a GPU rerun.

Validation 2026-11-16: `ekv3_edgekv_lazy_lan_40g_sim` (15709394, fix (f) + trace) reproduced the grid cell
(0.203 / 0.466 s; 0 failed jobs; breaker closed) and named the hole mechanism (§5.2); its proactive twin (15709395)
was cancelled unrun so `src/` could take fix (g). The (f)+(g) reruns of the 40 GbE sim cells: proactive (15719911)
replicates the grid (0.180 / 0.396 s, paired median −5 ms); lazy (15719910, 15732713) closes the "stored" holes
(cached/expected 0.954 / 0.948) — the first cell's +60–120 ms TTFT was its node (the same-source repeat on the
validation node pairs at −1 ms), so lazy (g) is **0.187 / 0.474 s**: the median matches proactive, the mean does not,
and the three cells' traces name why — defects (i), (j), (k) in the whole-prefix verdict's lifecycle plus the fetch
floor (§5.2). The prediction "lazy mean ≈ 0.39 s if the cap was the sole source of holes" was not met (0.474 s).

Next (owner: dax / this session): (1) decide the stagger600 rerun (`--qos=inferno`, ~20 H200-hours) — dax;
(2) fix (i)/(j)/(k) together — one stall-scoped verdict per prefix, judged by all holders, on the current prefix —
with CPU-node tests, then rerun the lazy 40 GbE cell (the mean should approach 0.41 s); (3) follow-up (h) (F with the backlog at
fetch time) and the F(n) I/O-floor term or measured JIT slack; (4) M6: battery recordings through
`simdrive --workload battery`. Summary mirrored in `docs/04-experiment-log.md` (2026-11-15, 2026-11-16).
