# EdgeKV: vLLM Implementation Plan

Source: `EdgeKV_TA_Checkin_nov5.pptx` (slides 4-13, 15). This file is written to be handed to a coding agent. Work milestone by milestone, in order.

---

## 0. Goal

Agentic sessions alternate LLM requests with external tool waits. During a wait the session's KV cache occupies edge GPU memory. We add a policy to vLLM (V1 engine) that:

1. **Orders requests** with a deadline-style score derived from declared tool duration (smallest score runs first).
2. **Chooses KV victims** by predicted next need (latest next need is evicted first, LRU as tie-break).
3. **Moves KV** between the GPU and a remote server tier (retain / drop / transfer), only when cheaper than recompute.
4. **Prefetches just in time** so KV is back on the GPU when the tool returns.

Evidence behind the design is simulator-only (slide 4). Do not hard-code thresholds from the deck (12-16 session transition, 18k-token crossover); they are calibration clues. Measure them.

---

## 1. Ground rules for the agent

- **Pin the vLLM revision first** (commit SHA recorded in `docs/PINNED_REVISION.md`). Every file path and class name in this plan comes from memory of vLLM V1 and **must be verified against the pinned checkout** before editing. If a name differs, adapt and note it in `docs/DEVIATIONS.md`.
- **Everything behind a flag, default off.** With the flag off, behaviour must be byte-identical to upstream (verify with a baseline test).
- Do not change ordering for existing policies. Prefer an explicit heap key over editing `Request.__lt__` globally.
- One milestone per branch/PR. Each milestone has exit conditions (Section 9); do not start the next until they pass.
- Do not invent vLLM APIs. If a hook does not exist, say so and propose the smallest patch.
- Use one clock. All timestamps are monotonic engine time, in seconds. Any external timestamp is converted at the API boundary.
- Write unit tests alongside every change. No untested scheduler logic.

---

## 2. Definitions (use these names in code)

| Symbol | Meaning |
|---|---|
| `n` | recoverable prefix length in tokens |
| `R(n)` | time to recompute the prefix (prefill) |
| `U(n)` | time to upload the prefix to the server tier |
| `F(n)` | time to fetch the prefix back from the server tier |
| `d` | declared tool duration (seconds), given at tool start |
| `t_return` | `t_tool_start + d` |
| `Q_up`, `Q_down` | queued link work, in seconds, for uplink / downlink |
| `next_need(session)` | active: `now`; future declared return: `t_return`; overdue: `now + max(d, elapsed_stall)` |
| `need_at(block)` | minimum `next_need` across all sessions holding the block |

Decision rules (all costs in seconds):

```
fetch existing server prefix:      F(n) < R(n)
upload prefix for later reuse:     U(n) + F(n) < R(n)
amortize proactive offload:        d >= 2 * (U(n) + F(n))
loaded fetch:                      Q_down + F(n) < R(n)
loaded preservation:               Q_up + U(n) + Q_down + F(n) < R(n)
JIT fetch time:                    t_fetch = max(now, t_return - estimated_fetch_time)
```

The 2x amortization factor reproduces the supplied heuristic, not a derived optimum. Keep it as a config value.

---

## 3. Architecture

```
Orchestrator --tool_start/tool_end events--> Session Registry
                                                  |
Offline profiles R(n), U(n), F(n) --> Policy Controller <-- Runtime state (pressure, link backlog)
                                                  |
                                      KV actions: retain / drop / transfer
                                                  |
                        Cache manager + KV connector (async transfer, completion callbacks)

Request scheduling (queue + preemption)  =  chooses WORK
Cache management (block eviction)        =  chooses BLOCKS
```

These are two separate hook sets. Do not conflate request preemption with KV block eviction.

---

## 4. Config surface

Add (names are suggestions; match the pinned repo's config style):

```
--scheduling-policy edgekv            # new enum value, scheduler-level ordering
--edgekv-mode {off,lazy,proactive}    # cache-management behaviour
--edgekv-profile-path <json>          # offline R/U/F curves
--edgekv-amortization-factor 2.0
--edgekv-victim-sample-size 256
--edgekv-jit-enabled true
```

Profiles are per (model, GPU, KV dtype, block layout, link). The profile file must record these keys and refuse to load on mismatch.

---

## 5. Milestones

### Milestone 1: Pin and instrument

**Output:** metadata traced through API and engine; baseline logging.

Tasks:
1. Pin the vLLM revision; record SHA and Python/CUDA versions.
2. Trace a dummy `extra_args` payload (`session_id`, `tool_call_id`, `duration_s`) from the OpenAI-compatible API through `SamplingParams.extra_args` and `EngineCoreRequest` to `Request`. **Verify it actually arrives**; slide 12 notes call `extra_args` a candidate transport, not a proven one.
3. Add structured logging (JSONL) for: request arrival, scheduled, preempted, finished; KV block allocate/evict; any existing offload/transfer events.
4. Write a baseline run script and save baseline logs.

Exit: a test shows `extra_args` reaching `Request`; baseline logs exist for a fixed trace.

---

### Milestone 2: Policy plumbing (scheduling and preemption)

**Output:** config, heap queue, deterministic score; admission and victim ordering verified.

Files to touch (verify paths):

| File / class | Change |
|---|---|
| `vllm/v1/core/sched/request_queue.py` (`SchedulingPolicy`, `create_request_queue()`) | Add `EDGEKV` enum value; route to new queue |
| same file, new `EdgeKVRequestQueue` | Copy `PriorityRequestQueue` (`heapq`); order by explicit key `(score, arrival_time, request_id)`; implement the full `RequestQueue` interface (`add_request`, `pop_request`, `peek_request`, `prepend_request`, remove, len, iteration) |
| `SchedulerConfig` in `vllm/config` | Widen the `policy` allowed values |
| `vllm/v1/request.py` (`Request`) | Add `score: float`, `expected_return: float | None`, `fetch_estimate: float | None`, `session_id: str | None`. Do **not** change `__lt__` for other policies |
| `vllm/v1/core/sched/scheduler.py` (`Scheduler`) | In `add_request`, call `edgekv.score.compute_score(request, now)` and store on the request. In the preemption path, select the victim by **largest score** (latest need) instead of `(priority, arrival_time)` when policy is `edgekv` |
| `SamplingParams.extra_args` / `EngineCoreRequest` | Carry per-request metadata |
| New `vllm/edgekv/score.py` | Pure function `compute_score(...)`; contains the predictor that maps declared duration and prefix length to expected return |

**Score definition (confirm before coding):**

```
score = expected_need_time - fetch_estimate
```

- Smallest score runs first (admission).
- Largest score is preempted first (victim).
- `compute_score` must be pure, deterministic, and unit-testable with an injected `now`.

**Open decision for the human:** the exact meaning of `expected_need_time` and `fetch_estimate` for a *resumed* request. Default if unanswered: `expected_need_time = request.expected_return`, `fetch_estimate = F(n)` from the profile for the missing prefix (0 if resident).

**Important caveat:** the request reaching `add_request` is the *resumed* LLM request, which arrives **after** the tool returns. Its `extra_args` cannot announce the start of the preceding wait (slide 11). So the queue score is computed from data the registry already holds (Milestone 3), not from `extra_args` alone. In Milestone 2, stub the registry lookup with `extra_args` values so the plumbing can be tested.

**Static vs dynamic score:** if the score can change while a request waits (overdue tools), the heap needs reheapification or versioned entries (lazy deletion with a version counter). Implement versioned entries; document the choice.

Exit: unit tests cover tie-breaking, pop order, remove-by-id, and preemption victim direction; flag-off run matches the Milestone 1 baseline exactly.

---

### Milestone 3: Preserve session KV

**Output:** tool events, session registry, connector round trip. Cached output matches recompute reference.

Tasks:
1. **Event API.** Add endpoints (or engine utility calls) `tool_start` and `tool_end` with the contract:
   ```
   {session_id, tool_call_id, duration_s, event_ts}
   ```
   - Idempotent (same `tool_call_id` twice is a no-op).
   - `tool_end` cancels any armed timer.
   - Convert `event_ts` to engine monotonic time at the boundary.
2. **Session registry** (`vllm/edgekv/registry.py`). It must **outlive completed LLM requests**. Track per session: `session_id`, prefix/block identity, block holders, `return_at`, residency (GPU / server / both), in-flight transfers, state (`active`, `stalled`, `overdue`).
3. **Shared prefixes.** Track holders per block. Eviction must be dependency-safe (never evict a block with a live reference or a dependent child in the prefix tree).
4. **Cache manager and connector.** Inspect the pinned checkout's KV connector interface (the docs mention `OffloadingConnector` for host/secondary tiers). Determine whether it can target our remote server tier. If not, write a thin connector. Requirements: async move, completion callback, failure reporting, duplicate-pull prevention.
5. **Correctness test:** with fixed inputs, output after retain/fetch must match recompute within tolerance (compare logits or tokens; allow for stochastic sampling with fixed seeds).

Exit: round trip GPU -> server -> GPU passes the correctness test; registry survives request completion; duplicate `tool_start` is a no-op.

---

### Milestone 4: Enable policy and JIT

**Output:** profile lookup, lazy path, then proactive mode; timers, cancellation, late returns exercised.

Tasks:
1. **Profile loader** (`vllm/edgekv/profile.py`): interpolating lookup for `R(n)`, `U(n)`, `F(n)`. If the measured curves cross more than once, use ranges, not a single token threshold.
2. **Policy controller** (`vllm/edgekv/controller.py`):

   Tool-start handling:
   ```
   on tool_start(session, d):
       registry.record_return(session, now + d)
       if mode == proactive
          and pressure_high
          and not first_synchronized_stall(session)      # suppress synchronized offload wave
          and economic(n)                                 # U + F < R, with queue delays
          and d >= amort_factor * (U(n) + F(n)):
              offload_now(session); arm_jit(session)
       else:
           retain until allocation pressure
   ```

   Allocation-pressure path (lazy mode enters here too):
   ```
   on allocation_pressure():
       candidates = sample(LRU leaf blocks, k=256)       # respect live refs and prefix deps
       victim = argmax(need_at(block)), tie-break LRU
       if valid_server_copy(victim):   release (no upload needed)
       elif Q_up + U + Q_down + F < R: write back, then release
       else:                           drop (recompute later)
   ```

   JIT prefetch:
   ```
   arm_jit(session):  fire at t_fetch = max(now, t_return - estimated_fetch_time)
   on jit_fire(session):
       if still_stalled and server_has_kv and (Q_down + F < R) and gpu_space:
           fetch missing KV; protect blocks until reuse
       else:
           defer; re-evaluate when the tool returns
   on tool_end(session):
       cancel timer; use resident KV, or fetch, or recompute (cheapest)
   on late_writeback_complete(session):
       re-arm timer or run immediate cost check
   ```
   Initial JIT schedule may conservatively assume the whole last chain is away. Use `F` for the missing recoverable prefix once residency is known.
3. **Timers.** The engine needs an explicit idle-engine timer/event path (the engine loop may be blocked waiting for requests). Design this carefully; it is the riskiest piece.
4. **Overdue handling.** If elapsed stall exceeds declared `d`, set `next_need = now + max(d, elapsed_stall)` and update scores (versioned entries from Milestone 2).
5. Plain JIT is the default. Do **not** implement backlog-aware lead time (no observed gain in the simulator); queue delays still enter the economic checks.

Exit: tests for timer fire, timer cancel on early return, late return, overdue tool, duplicate events, failed fetch (falls back to recompute), and victim ordering with shared blocks.

---

### Milestone 5: Replay and compare

**Output:** original-burst and randomized-arrival replays with ablations.

Tasks:
1. Replay driver that reads a trace (session starts, request timestamps, tool durations) and drives the vLLM server, including `tool_start`/`tool_end` events.
2. Two arrival modes: **original timestamps** (preserves bursts) and **hourly-randomized control** (same hourly counts, randomized within the hour). Note the control is conditional-Poisson-style, not globally stationary.
3. Launch staggering option (10-minute staggering removed 86% of loss at 16 sessions in the simulator).
4. Ablations (Section 6), multiple paired seeds.
5. Report script producing tables of the metrics below.

---

## 6. Evaluation matrix

| Axis | Variants |
|---|---|
| Baselines | default vLLM; drop + recompute; lazy write-back |
| Added components | cost gate; declared-return victims; JIT; proactive mode |
| Workload | original vs randomized arrivals; launch staggering |
| Resources | session concurrency; memory cap; uplink/downlink limits |
| Metrics | mean and p95 session completion; makespan; return-to-first-token delay; recompute tokens; bytes moved |
| Extra counters | connector queue wait; actual transfer time; GPU occupancy; preemption count; prefetch hit/miss; bytes re-evicted before reuse |
| Robustness | shared prefix; duplicate events; failed/late fetch; cancellation; early/late duration errors; overdue tools; heap updates |

Rules: match sessions and token counts across variants; use paired seeds; measure policy delay separately from tool wait; evaluate **queue-only changes separately from cache policy** so scheduling gains are not attributed to offload. Duration-error testing for the fetch rule has not been validated even in simulation, so treat it as new work.

---

## 7. Repository layout (proposed)

```
vllm/edgekv/
    __init__.py
    score.py            # compute_score, predictor (pure)
    registry.py         # session registry, holders, residency
    profile.py          # R/U/F lookup
    controller.py       # offload / evict / JIT decisions
    events.py           # tool_start / tool_end schema and handling
tests/edgekv/
    test_score.py
    test_queue.py
    test_registry.py
    test_controller.py
    test_events.py
    test_roundtrip.py
tools/edgekv_replay/    # trace replay and report scripts
docs/
    PINNED_REVISION.md
    DEVIATIONS.md
```

---

## 8. Risks and open questions

1. **`extra_args` transport** is unproven end to end (Milestone 1 must settle it).
2. **Resumed-request timing:** per-request metadata arrives too late for tool start; the event API is required.
3. **Connector fit:** existing offloading connectors target host/secondary tiers; they may not provide remote-server transfer, GPU-side victim selection, or JIT timing.
4. **Cache policy hooks:** existing CPU cache policy interfaces are not automatically the GPU victim hook.
5. **Idle-engine timers:** needs an explicit design.
6. **Fairness and starvation:** score-based ordering can starve long-deadline requests. Safeguards are **not yet designed**; add an aging term or max-wait bound before any evaluation claim.
7. **Single-crossing assumption:** a token threshold is only valid if profile curves cross once.
8. **Clock domains:** orchestrator vs engine time must be converted explicitly.
9. **Simulator vs real:** all quoted gains are simulator observations under tested configs, not measurements of this implementation.

---

## 9. Definition of done (per milestone)

| Milestone | Done when |
|---|---|
| 1 | `extra_args` reaches `Request`; baseline logs saved |
| 2 | Flag-off run identical to baseline; queue and victim-ordering unit tests pass |
| 3 | Round-trip correctness test passes; registry persists across requests; events idempotent |
| 4 | Timer, cancel, late-return, overdue, and failed-fetch tests pass; lazy then proactive modes work |
| 5 | Replay runs both arrival modes with paired seeds; ablation report generated |

---

## 10. Instructions to the implementing agent

1. Start with Milestone 1. Do not write policy code until the revision is pinned and the paths in this plan are verified.
2. Before each milestone, list the exact files and functions you will touch and any deviation from this plan.
3. Keep commits small; one logical change each; tests in the same commit.
4. Stop and ask the human when you hit an item under "Open decision" or Section 8.
5. At the end of each milestone, produce a short report: what changed, tests added, deviations, remaining risks.