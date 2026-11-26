# EdgeKV Progress and Remaining Work

## Brief for the presentation agent

This document summarizes EdgeKV work from and including root commit
`c117e8a8f30e3388abff05d2d7c19adc0870002d` through the current root commit
`6e536e76d309e0871a1f4ead7ff6f7e9160a83b2` on branch
`mahmed/t4-throughput`. It also covers the EdgeKV vLLM submodule work at
`474fe5e83421111d93ef1a2689315b898a7ae0aa`, based on upstream vLLM commit
`7ecc83a9877552a5f4be31c133ab8502dd40f50e`.

The project goal is to help a vLLM server keep, move, and prefetch the KV cache
of an agent session while that session waits for external tools. The work so
far proves request metadata, scheduling primitives, tool events, and a
synthetic transfer path. **It does not yet move or restore real KV tensors.**
There is no selected remote server or storage backend.

Use this as source material for a progress presentation. Avoid describing the
synthetic transfer as real KV offload or a completed cache connector.

## One paragraph summary

EdgeKV now has a client decorator that reports tool start/end and adds
session/timing values to the next vLLM request. The vLLM fork accepts those
values, exposes tool-event HTTP endpoints, records session/block metadata,
adds an opt-in deadline-style scheduling policy, and sends worker commands to
a simulated link backend. A live Qwen3-0.6B run captured two session block
keys, cancelled simulated work on an early tool return, completed two
synthetic 512 KiB block transfers on a later return, and exercised duplicate
and overlapping tool events. Tensor staging, safe GPU block retention,
request-driven restore, output equivalence, an idle-engine JIT path, and
end-to-end evaluation remain to be done.

## Repository and commit timeline

### Root repository

| Commit | Work included |
|---|---|
| `c117e8a8` — `added repo` | Adds `PLAN.md`, initializes the vLLM submodule, and establishes the implementation plan and pinned source checkout. This is the start of the scope summarized here. |
| `a41299b` — `milestone 2 added` | Adds the decorator plan, connector plan, simulated backend contract, EdgeKV client package, smoke and validation scripts, and client/backend tests. |
| `12f9316` — `added milestone 3` | Revises the connector integration plan based on the implementation findings and adds the live Milestone 3 connector smoke script. |
| `7a0e12f` — `removed big results` | Adds a root `.gitignore` rule and the Milestone 1–3 runbook. The ignore rule prevents generated result artifacts from being committed again. |
| `6e536e7` — `removed big files` | Advances the vLLM submodule pointer to the EdgeKV implementation commit. This is the current root commit. |

The commit sequence above follows the current rewritten branch history. Large
generated results were removed to address GitHub's 100 MiB per-file push
limit. The oversized sweep JSONL is experiment output, not source code, and is
not needed to run the vLLM integration checks.

### vLLM submodule

The submodule commit `474fe5e` (“milestone 1,2,3”) is a focused EdgeKV patch on
upstream vLLM `7ecc83a`. It adds the API/engine/scheduler/worker plumbing,
EdgeKV scheduler policy, connector, registry, profiles, controller, runtime,
replay helpers, and focused tests. See
[`vllm/docs/DEVIATIONS.md`](../vllm/docs/DEVIATIONS.md) and
[`vllm/docs/CONNECTOR_NOTES.md`](../vllm/docs/CONNECTOR_NOTES.md) for source
notes. Those notes may have historical wording; the current connector payload
size is derived from the KV cache group page size, as confirmed by the latest
live run.

## What has been implemented

### 1. Plan, source pin, and vLLM integration findings

- Added the main milestone plan in `PLAN.md`.
- Added separate plans for the agent-side decorator and vLLM connector.
- Pinned and inspected vLLM V1 connector and scheduler APIs. The custom
  `EdgeKVConnector` is loaded through vLLM's supported connector module path.
- Recorded integration findings, deviations, and the upstream vLLM revision
  under `vllm/docs/`.
- Added `docs/MILESTONE_RUNBOOK.md` with setup and test commands for
  Milestones 1–3.

### 2. Agent client and tool decorator

The framework-neutral package `edgekv_client/` provides:

- `@edgekv_tool` decorators for synchronous and asynchronous tools.
- A session context (`edgekv_session`) held in a context variable.
- A generated ID per tool call for event deduplication.
- A `tool_start` event sent before the wrapped tool starts, and a `tool_end`
  event sent on success, error, or cancellation.
- Static or callable declared tool durations and measured actual durations.
- Per-session tracking of concurrent tool calls and turn timing.
- `edgekv_request_args()` to attach flat scalar `edgekv_*` values to the next
  model request through `vllm_xargs`.
- HTTP and in-memory event sinks, client configuration, and timeouts.

Arguments passed to tools remain local to the agent; the client sends event
metadata and timing values, not tool argument contents.

Typical use:

```python
with edgekv_session(session_id, client=client):
    result = my_tool(...)
    request_metadata = edgekv_request_args()

response = model_client.chat.completions.create(
    ..., extra_body=request_metadata
)
```

The tool call is reported before it runs. The `edgekv_prev_*` timing values
for a completed tool wait are attached to the **following** LLM request,
because actual duration is only known after the tool returns.

### 3. Request argument transport and event API

- The OpenAI-compatible request's `vllm_xargs` values reach
  `SamplingParams.extra_args`, then the engine request and scheduler `Request`.
- Only flat scalar keys prefixed with `edgekv_` are logged by the scheduler.
- The vLLM API exposes `POST /edgekv/tool_start` and
  `POST /edgekv/tool_end`.
- `tool_call_id` provides idempotency: repeated starts/ends are rejected as
  duplicates rather than applied twice.
- Events are routed into the EdgeKV-aware scheduler/engine path. Logs include
  session, tool call, declared duration, expected return, current state, and
  active tool count.

### 4. EdgeKV scheduler policy

The policy is opt-in as `--scheduling-policy edgekv`; existing default FCFS
behavior is intended to remain unchanged when EdgeKV is not selected.

Request score:

```text
score = expected next-need time - estimated fetch time
```

Implemented behavior:

- Requests enter an EdgeKV heap ordered by `(score, arrival_time, request_id)`;
  lower scores are served first.
- Queue updates use versioned entries so a score change can be applied without
  reviving stale or removed requests.
- Under cache pressure, the running request with the largest score (latest
  predicted next need) is selected as the preemption victim.
- When no registry data exists yet, the score function can use request timing
  metadata and a zero fetch estimate. Registry-driven score refresh and
  overdue reordering are not fully connected.

### 5. Session registry and cost controller

`vllm/edgekv/registry.py` tracks session metadata beyond individual request
lifetime:

- Tool start/end state and active calls.
- Expected return time and declared duration.
- Session-to-block association, shared block holders, block dependencies,
  residency labels, last use, and transfer identity.
- Active, stalled, and overdue session states.
- Helpers for estimating the next time a block is needed and checking whether
  a block is dependency-safe to release.

`profile.py` stores interpolated cost curves for recompute (`R(n)`), upload
(`U(n)`), and fetch (`F(n)`), keyed by model/GPU/cache/link properties.
`controller.py` contains policy decisions for retain, drop, transfer, fetch,
defer, and recompute, with configurable mode, victim sample size, JIT timers,
queue costs, and amortization factor.

These are implemented as policy components and unit-tested. They are not yet
fully wired to vLLM's allocation-pressure victim lifecycle or tensor restore
path.

### 6. Connector and simulated transfer backend

- `src/edgekv/transfer_backend.py` defines the abstract async
  `KVTransferBackend` interface and an in-memory `SimulatedLinkBackend`.
- The simulator has independent upload and fetch queues, configurable
  bandwidth and latency, `Q_up` and `Q_down` in seconds, completion/failure
  callbacks, and deterministic transfer failure injection for tests.
- The vLLM connector builds stable namespaced keys from the vLLM prefix block
  hash, cache group, and model/cache configuration. It avoids assigning keys
  to non-hashable partial physical blocks.
- Completed request hooks capture session block keys before request blocks are
  released by vLLM.
- Tool-start worker commands run simulator coroutines on a dedicated asyncio
  thread; tool-end can cancel pending simulated fetches.
- Synthetic payload size now uses the cache group's configured
  `page_size_bytes`. The latest live run showed two completed transfers of
  **524,288 bytes (512 KiB) each**. Payload contents are deterministic digest
  bytes, not tensor data.
- Worker completions distinguish cancellation from failure, and a cancelled
  operation does not erase a previously successful simulated-copy state.

The simulated backend is process-local memory. There is no network transfer,
disk storage, remote KV service, or real tensor copy.

### 7. Scripts and tests

Added or updated:

- `scripts/edgekv_vllm_smoke.py`: short request-argument/event smoke.
- `scripts/milestone2_validation.py`: EdgeKV queue, score, preemption, and
  default scheduler checks without starting a model server.
- `scripts/milestone3_validation.py`: scheduler/registry/controller checks
  using a synthetic block and simulated link.
- `scripts/milestone3_live_connector_smoke.py`: live server check of session
  key capture, early/late tool returns, resumed request args, retries, and
  overlapping tool calls.
- Client decorator and HTTP event tests, simulated transfer backend tests,
  vLLM request/scheduler/connector tests, and replay transformation helpers.

Recorded results from this work:

- The focused decorator request-argument/scheduler logging check passed:
  `2 passed`.
- The focused vLLM EdgeKV suite passed: `27 passed` (after payload sizing and
  cancellation reporting updates).
- Live server logs from Nov. 10 showed session key capture, early-return
  cancellation, successful 512 KiB synthetic transfers, resumed request args,
  duplicate rejection, and correct overlapping tool state transitions.
- The live run showed external prefix cache hit rate `0.0%`. This is expected;
  no external tensor cache is implemented.

## Full milestone definitions and current status

This section makes the milestone plan self-contained; the reader does not need
to open `PLAN.md` to understand the scope or exit conditions.

### Milestone 1 — Pin and instrument

**Purpose:** establish the vLLM source baseline and prove that EdgeKV metadata
can travel from the OpenAI-compatible request to the scheduler.

**Planned work:** pin the vLLM commit and runtime versions; trace a dummy
`vllm_xargs`/`extra_args` payload through API request parsing,
`SamplingParams`, `EngineCoreRequest`, and `Request`; add structured lifecycle
and KV-event logging; save a fixed-trace baseline run.

**Exit condition:** a test proves the metadata reaches `Request`, and
reproducible baseline logs exist for a fixed trace.

**Current status:** metadata transport, scheduler logging, source pinning, and
live event/request logging are demonstrated. A canonical fixed-trace baseline
artifact is not recorded in the current branch, so describe this as complete
for metadata transport and instrumented, with baseline capture still to
confirm.

### Milestone 2 — Policy plumbing: scheduling and preemption

**Purpose:** prioritize requests according to their predicted next need and
preempt requests whose KV is expected to be needed later.

**Planned work:** add an opt-in `EDGEKV` scheduling policy and heap queue; use
an explicit score; implement deterministic queue tie-breaking, removal and
score updates; choose the largest-score running request as the preemption
victim; preserve behavior for other scheduling policies; carry timing fields
on `Request` and test scheduler admission/preemption.

**Score and order:**

```text
expected_return = declared engine return time, or now + declared duration
fetch_estimate = estimated fetch duration (zero when unavailable/resident)
score = expected_return - fetch_estimate

queue/admission: smallest score first
preemption:      largest score first
ties:            arrival_time, then request_id in queue ordering
```

**Exit condition:** queue and victim tests pass, and an EdgeKV-off run matches
the Milestone 1 baseline.

**Current status:** EdgeKV queue, score calculation, scheduler admission, and
preemption direction are implemented and tested. The focused validation checks
that the default FCFS path still admits in its original order. A byte-for-byte
baseline equivalence run remains unverified. Registry-driven overdue score
refresh is also not fully connected.

**Important timing detail:** resumed-request timing arrives after the tool
returns, so it cannot announce tool start. The pre-tool `tool_start` event is
the early timing signal; the next LLM request carries declared/actual wait
summary values for logging and later prediction.

### Milestone 3 — Preserve session KV

**Purpose:** keep session and block identity across separate LLM requests and
tool calls, and establish a connector lifecycle for saving/fetching KV.

**Planned work:** implement idempotent `tool_start`/`tool_end`; maintain a
session registry beyond request lifetime; track stable prefix keys, shared
holders and dependencies; integrate an asynchronous connector; test cache
round-trip output equivalence against recomputation.

**Exit condition:** an actual GPU → server-tier → GPU KV round trip returns
the same result as recomputation, the registry survives request completion,
and duplicate tool events are no-ops.

**Current status:** event API, session registry, idempotency, block-key capture,
worker RPC, simulator upload/fetch, cancellation, and live control flow are
implemented. The simulated bytes match cache group page size, but tensor
staging and restore are not implemented. Therefore the milestone is partial;
its core correctness exit has not passed.

### Milestone 4 — Enable cost policy and just-in-time prefetch

**Purpose:** decide whether to keep, drop, upload, or fetch blocks based on
measured costs and tool return times.

**Planned work:** load/interpolate model/GPU/cache/link-specific cost profiles
for recompute, upload and fetch; implement lazy and proactive policies; select
safe leaf-block victims under memory pressure; account for link queue delays;
arm/cancel JIT timers; handle early, late and overdue tools; fall back to
recomputation when fetch is unavailable or not worthwhile; refresh waiting
request scores when expected need changes.

**Planned cost rules:**

```text
fetch existing copy:       F(n) < R(n)
upload for later reuse:    U(n) + F(n) < R(n)
proactive amortization:    d >= 2 * (U(n) + F(n))
loaded fetch:              Q_down + F(n) < R(n)
loaded preservation:       Q_up + U(n) + Q_down + F(n) < R(n)
JIT fetch start:           max(now, t_return - estimated_fetch_time)
```

The factor `2` is a configurable heuristic from the plan, not an established
optimum. The policy must suppress a synchronized first-stall offload wave and
must account for shared holders and prefix dependencies.

**Exit condition:** tests cover timer fire/cancel, late and overdue return,
duplicate events, failed fetch fallback and shared-block victim ordering; lazy
and proactive modes work through the vLLM engine.

**Current status:** profile interpolation and controller decisions/timer data
structures exist with unit tests. Real allocation-pressure actions, idle-engine
timer wakeups, restore completion, fairness/aging, and cost-driven tensor
operations are not wired end to end. This milestone remains mostly open.

### Milestone 5 — Replay and evaluation

**Purpose:** evaluate whether request scheduling and KV preservation improve
agent-session performance across realistic workloads.

**Planned work:** build a trace driver that sends requests and tool events
through vLLM; run original burst timestamps and hourly-randomized arrivals;
support launch staggering; compare baselines and ablations with paired seeds;
report session latency, makespan, TTFT after tool return, recompute work,
transfer and queue costs, GPU occupancy, preemption, prefetch hit/miss, and
re-eviction before reuse.

**Exit condition:** both arrival modes and paired-seed ablations run, and a
report is generated. Queue-only effects must be separated from cache-policy
effects.

**Current status:** trace transformation and result summary helpers exist.
There is no complete live-server replay driver or ablation/evaluation report.
This milestone remains open.

## Code map and implementation details

### Client package

| Path | Role |
|---|---|
| `edgekv_client/decorator.py` | Wrap sync/async tools; report start before invocation and end in `finally`; preserve wrapped callable behavior. |
| `edgekv_client/session.py` | Context-local session ID, turn count, outstanding calls, and observed timing. |
| `edgekv_client/events.py` | Event sink contract, HTTP delivery, and recording sink used by tests. |
| `edgekv_client/request_args.py` | Create scalar `edgekv_*` args for the next LLM request. |
| `edgekv_client/config.py` | Client endpoint, timeout, enablement, and duration settings. |

### vLLM fork

| Path | Role |
|---|---|
| `vllm/vllm/entrypoints/serve/edgekv/api_router.py` | HTTP schemas/routes for `/edgekv/tool_start` and `/edgekv/tool_end`. |
| `vllm/vllm/v1/engine/core.py` | Dispatch scheduler and worker utility calls; run tool-start/tool-end connector commands and collect simulator completions. |
| `vllm/vllm/v1/core/sched/scheduler.py` | Log flat request args; calculate EdgeKV request scores; accept tool events; select score-based preemption victims; record session block keys and simulated transfer state. |
| `vllm/vllm/v1/core/sched/request_queue.py` | `SchedulingPolicy.EDGEKV` and the versioned score heap. |
| `vllm/vllm/v1/request.py` | Request timing/score fields used by policy logic. |
| `vllm/vllm/edgekv/score.py` | Pure score function and largest-score victim selector. |
| `vllm/vllm/edgekv/registry.py` | `Session`, `Block`, `SessionRegistry`, shared holders, timing, state and residency metadata. |
| `vllm/vllm/edgekv/profile.py` | Cost curves and compatibility-key validation. |
| `vllm/vllm/edgekv/controller.py` | Retain/drop/transfer/fetch/defer/recompute choices, victim sampling, and JIT timer heap. |
| `vllm/vllm/edgekv/connector.py` | Namespaced keys, session block-key capture, tool lifecycle queues, worker RPC handlers, synthetic payload sizing and no-op tensor hooks. |
| `vllm/vllm/edgekv/runtime.py` | Background asyncio runtime for simulated upload/fetch; completion/cancellation reporting. |
| `src/edgekv/transfer_backend.py` | Abstract async backend contract and process-local `SimulatedLinkBackend`. |

The custom connector's tensor hooks (`start_load_kv`, `save_kv_layer`, etc.)
currently pass through/do nothing. That is the main gap between the live
control path and actual cache preservation.

## Object model

The diagram shows intended metadata ownership and the currently implemented
objects. It is a logical object diagram: the arrows indicate references or
associations, not necessarily direct Python object pointers across processes.

```mermaid
classDiagram
    class EdgeKVSession {
      +session_id: str
      +block_ids: set
      +return_at: float
      +duration_s: float
      +state: active|stalled|overdue
      +active_tool_calls: dict
      +prefix_tokens: int
    }
    class EdgeKVBlock {
      +block_id: key/hash
      +holders: set[session_id]
      +parent: block_id
      +children: set[block_id]
      +residency: GPU|SERVER|BOTH|NONE
      +simulated_copy_available: bool
      +last_used: float
      +transfer_id: str
    }
    class Request {
      +request_id: str
      +session_id: str
      +block_hashes: list
      +expected_return: float
      +fetch_estimate: float
      +score: float
      +sampling_params.extra_args
    }
    class EdgeKVController {
      +profile: EdgeKVProfile
      +mode: off|lazy|proactive
      +amortization_factor: float
      +victim_sample_size: int
      +on_tool_start()
      +select_victim()
      +drain_due_timers()
    }
    class EdgeKVProfile {
      +keys: model/GPU/dtype/layout/link
      +recompute: R(n)
      +upload: U(n)
      +fetch: F(n)
    }
    class EdgeKVConnector {
      +session_block_keys
      +key_namespace
      +simulate_tool_start()
      +simulate_tool_end()
      +start_load_kv() no-op
      +save_kv_layer() no-op
    }
    class SimulatedTransferRuntime {
      +submit_round_trip()
      +cancel_session()
      +take_completed()
    }
    class SimulatedLinkBackend {
      +upload(key, bytes)
      +fetch(key)
      +exists(key)
      +Q_up: seconds
      +Q_down: seconds
    }
    class EdgeKVRequestQueue {
      +heap key(score, arrival, request_id)
      +versioned update/remove
    }

    Request "many" --> "1" EdgeKVSession : session_id
    EdgeKVSession "many" --> "many" EdgeKVBlock : block_ids / holders
    EdgeKVController --> EdgeKVProfile : cost lookup
    EdgeKVController --> EdgeKVSession : return estimates/state
    EdgeKVController --> EdgeKVBlock : victim and residency decisions
    EdgeKVRequestQueue --> Request : orders waiting work
    EdgeKVConnector --> EdgeKVBlock : stable hash key mapping
    EdgeKVConnector --> SimulatedTransferRuntime : worker command
    SimulatedTransferRuntime --> SimulatedLinkBackend : async synthetic bytes
```

`SERVER` in this object model is an intended residency state. The current
simulator can mark a simulated copy available, but no actual remote server
exists, so do not interpret it as a live remote replica.

## Code flow: current live control path

The sequence below reflects the live smoke flow. Only the synthetic transfer
part is exercised; there is no tensor read/write in the connector.

```mermaid
sequenceDiagram
    autonumber
    participant A as Agent code
    participant C as edgekv_client decorator
    participant API as vLLM HTTP API
    participant E as EngineCore
    participant S as Scheduler
    participant X as EdgeKVConnector
    participant W as Worker simulator
    participant B as SimulatedLinkBackend

    A->>API: LLM request with edgekv_session_id in vllm_xargs
    API->>E: SamplingParams.extra_args
    E->>S: add Request and schedule
    S->>X: request_finished with block hashes/IDs
    X-->>S: namespaced session block keys captured
    A->>C: invoke decorated tool
    C->>API: POST /edgekv/tool_start (before function runs)
    API->>E: event utility call
    E->>S: edgekv_tool_start(session, call, duration)
    S->>E: dispatch connector worker command
    E->>W: collective RPC simulate_tool_start(keys, duration)
    W->>B: synthetic upload, wait, synthetic fetch
    A->>C: tool returns / raises
    C->>API: POST /edgekv/tool_end
    API->>E: event utility call
    E->>S: edgekv_tool_end(session, call, status)
    S->>E: cancel pending session simulator tasks
    E->>W: collective RPC simulate_tool_end(session)
    W-->>E: completed/cancelled synthetic results
    C->>A: edgekv_request_args() for the following LLM turn
    A->>API: resumed LLM request with edgekv_prev_* and session ID
    API->>E: request args
    E->>S: schedule and log request_args
```

Live evidence from the reported smoke run:

- First request logs `request_args` and captures two session block keys.
- The declared-5-second tool returns early; both pending simulator operations
  are cancelled and logged as `simulated_transfer_cancelled`.
- The declared-0.15-second tool returns later; two synthetic 524,288-byte
  transfers complete and are logged as successful.
- The resumed request contains previous declared/actual duration and tool
  count.
- Duplicate HTTP events return `accepted: false`; overlapping tools keep the
  session stalled until both calls end.

## Code flow: intended tensor save/restore path still to implement

```mermaid
sequenceDiagram
    participant S as Scheduler / cache manager
    participant X as EdgeKVConnector scheduler role
    participant W as EdgeKVConnector worker role
    participant GPU as vLLM KV tensors on GPU
    participant H as Host staging buffer
    participant B as SimulatedLinkBackend
    participant R as Resumed request

    S->>X: choose eligible block and request save
    X->>W: send block/group/layer transfer metadata
    W->>GPU: copy actual block bytes to host (not implemented)
    W->>H: synchronized staging copy (not implemented)
    W->>B: upload staged bytes (replace synthetic digest payload)
    B-->>W: completion/failure callback
    W-->>S: completion and safe-release signal (not implemented)
    S->>S: release block only through valid block-pool path
    R->>S: allocate destination block for matching prefix
    S->>X: normal connector load request for matched key
    X->>B: fetch staged block bytes
    B-->>X: fetched bytes
    X->>GPU: restore into newly allocated KV block (not implemented)
    X-->>R: mark prefix loaded; continue generation
```

This is the planned correctness path. The immediate GPU collaborator task is
to implement and test one block, one cache group, and deterministic output
equivalence, using the in-memory simulator as the byte store.

## Current architecture and data flow

### High-level structure

```text
Agent / orchestrator
  |  tool_start before tool; tool_end on return
  v
EdgeKV client decorator  ------ HTTP ------> vLLM EdgeKV event API
  |                                             |
  | next-request vllm_xargs                    v
  +-----------------------------> vLLM API -> EngineCore -> Scheduler
                                                        |         |
                                             request args         | queue,
                                             + event state        | score,
                                                        |         | victim
                                                        v         v
                                                  SessionRegistry / Controller
                                                        |
                                      scheduler-to-worker RPC command
                                                        v
                                            EdgeKVConnector worker
                                                        |
                                            SimulatedLinkBackend
                                       (synthetic bytes; Q_up / Q_down)
```

This overview combines the live control path with the intended policy
architecture. The scheduler currently uses the registry for event and block
metadata. The profile/controller components are implemented and tested, but
the controller is not yet driving the production allocation-pressure and
restore lifecycle.

### Tool and request workflow

1. The agent starts an LLM request with `edgekv_session_id` in `vllm_xargs`.
2. vLLM processes it. The connector records namespaced prefix block keys
   associated with that session when the request finishes.
3. Before a decorated tool starts, the client sends `tool_start` with session,
   call ID, name, and declared duration. The scheduler updates the session
   return estimate and can issue a worker simulator command.
4. The tool runs locally. When it returns, the client sends `tool_end`; the
   engine updates active tool state and cancels pending simulated work if
   appropriate.
5. The client records actual wait duration. The next model request includes
   flat `edgekv_prev_*`, `edgekv_turn`, and `edgekv_session_id` values.
6. The scheduler logs those args and schedules the resumed request.

### Scheduling policy in more detail

The intended EdgeKV policy separates **which request runs next** from **which
KV block is retained or transferred**.

- Request ordering: smallest score first, where a smaller score means the
  request is expected to need its cache sooner after accounting for fetch
  time.
- Request preemption: largest score first, so a request whose cache is
  expected to be needed later is the first candidate to preempt.
- Block choice: among sampled eligible leaf blocks, choose the block with the
  latest `need_at`, using LRU as a tie-break. Shared holders must all be
  considered before a block can be released.
- Cost gate: use profile estimates to compare transfer plus queue delay against
  recomputing the prefix. Keep the block if preservation is not worthwhile.
- JIT: schedule a fetch close to declared return time using estimated fetch
  duration; cancel or re-evaluate when the tool returns early, late, or fails.

The queue/preemption pieces have vLLM scheduler integration. Cost-based block
placement and JIT timer behavior currently live mainly in controller logic and
tests; they do not yet drive real tensor movement in the live engine.

## What is validated and what that evidence means

| Validation | What it proves | What it does not prove |
|---|---|---|
| Request argument unit test | Flat `edgekv_*` metadata survives vLLM request construction and scheduler logging filter. | That args predict the previous tool's duration before it happens; actual duration is only known afterward. |
| Milestone 2 validation | EdgeKV queue ordering, score updates/removal, preemption direction, and default FCFS scheduler path. | Exact byte-for-byte baseline equivalence for every flag-off serving path. |
| Milestone 3 synthetic validation | Registry/controller logic, simulator upload/fetch semantics, independent queues, and event idempotency at component level. | Engine idle wakeups, real tensor layout, or GPU block lifecycle. |
| Live connector smoke | Real vLLM API, scheduler, connector worker RPC, event endpoints, block-key capture, synthetic transfer completion/cancel, and overlapping calls. | Actual KV export, network transfer, restore, cache hit, or output equivalence. |

## Remaining work

### Priority 1: Real KV tensor path on a supported GPU

This is the largest correctness gap and the best next collaboration task for a
GPU-equipped developer.

1. In the worker connector, identify the live KV tensors, cache groups, and
   physical block slots through vLLM's connector APIs.
2. Safely copy a chosen KV block from GPU memory to host staging memory. Add
   CUDA stream/event synchronization so vLLM cannot reuse or overwrite the
   block during the copy.
3. Keep the staged bytes in the simulated backend. This tests real tensor
   bytes without selecting or implementing a remote network/storage service.
4. On a cache miss, allocate destination blocks through vLLM's normal request
   path and restore staged data into those blocks through connector hooks.
5. Handle missing keys, failed or cancelled transfers, partial blocks,
   multiple cache groups/layers, and dtype/layout mismatch by safely
   recomputing the prefix.
6. Compare deterministic outputs (or logits within tolerance) between normal
   recomputation and save/evict/restore. Confirm actual prefix-cache reuse and
   measure bytes and restore latency.

### Priority 2: Correct block lifetime and allocation-pressure integration

- Ensure blocks to be saved remain valid until GPU-to-host staging completes.
- Respect all shared holders and prefix dependencies when releasing blocks.
- Use vLLM's block-pool lifecycle APIs; do not free or pin blocks by directly
  changing registry state alone.
- Connect controller victim decisions to the actual scheduler/cache-manager
  pressure path.
- Protect fetched blocks until the resumed request consumes them; handle
  blocks evicted again before reuse.

### Priority 3: Production JIT timing and idle completion

- Add an engine wakeup/timer path that fires while the engine is waiting for
  new requests, not only during a model step.
- Send JIT fetch at `max(now, t_return - estimated_fetch_time)` and act on
  asynchronous completion/failure.
- Test early return cancellation, late return, overdue tool calls, timer
  cancellation, duplicate events, failed fetch fallback, and no GPU space.
- Connect registry timing updates to scheduler score refresh/reheapification.
- Convert client timestamps into engine monotonic time at the HTTP boundary.

### Priority 4: Profile calibration, safety, and fairness

- Measure recompute, upload, and fetch curves per model/GPU/dtype/layout/link.
- Validate profile-key mismatch rejection and cost decisions at multiple
  prefix lengths and link backlogs.
- Add an explicit starvation bound or aging rule for deadline-score ordering;
  the plan flags fairness as unresolved.
- Verify behavior under duration error: declared tool durations may differ
  from observed duration.
- Verify EdgeKV-off behavior against a saved fixed-trace baseline.

### Priority 5: Replay and evaluation

- Complete a trace replay driver that sends requests and tool events through a
  live server.
- Compare original burst timestamps with hourly-randomized arrivals and
  launch staggering.
- Run paired seeds and ablations: default vLLM, drop/recompute, lazy writeback,
  cost gate, return-aware victim choice, JIT, and proactive policy.
- Report mean/p95 session completion, makespan, return-to-first-token delay,
  recompute tokens, transferred bytes, queue wait, cache hit/miss, GPU
  occupancy, preemptions, and blocks re-evicted before use.
- Keep scheduling-only gains separate from cache-policy gains.

### Explicitly not selected or implemented

- No remote KV server, network protocol, or persistent storage product has
  been selected. Continue using `SimulatedLinkBackend` until the team chooses
  otherwise.
- No real remote KV bytes are transferred.
- No vLLM KV tensor is currently exported and restored.
- No multi-node TP/PP remote-cache correctness is claimed.

## Recommended work sequence

1. Pair with the GPU-equipped collaborator and implement one-block GPU-to-host
   staging into the simulated backend.
2. Add one-block restore through normal allocation/load hooks.
3. Pass deterministic output-equivalence for a single cache group.
4. Add shared-prefix and multi-group lifetime cases and pressure safety.
5. Wire the controller and idle JIT wakeup to actual worker transfers.
6. Calibrate costs, add fairness, and run replay/evaluation.

The progress estimate should be expressed as **Milestone 1 complete or nearly
complete; Milestone 2 implemented with baseline-equivalence still to verify;
Milestone 3 partial; Milestones 4–5 mostly remaining**. A single overall
percentage is not a measured result and should be presented as a rough estimate
only.

## Suggested presentation flow

1. **Problem:** agent sessions alternate model work and tool waits; KV cache
   sits idle during the wait.
2. **Goal and policy idea:** schedule requests by next expected need and decide
   whether to keep, drop, upload, or fetch KV based on recompute/transfer cost.
3. **Client path:** decorator reports tool start/end and passes session timing
   with the next request.
4. **vLLM integration:** API event endpoints, EngineCore, scheduler queue,
   registry, connector, and worker path.
5. **Scheduler policy:** score definition, min-score-first queue, max-score
   preemption, and separate block-victim selection.
6. **What works today:** live event and simulated transfer logs; 512 KiB per
   synthetic block; cancellation/retry/overlap checks.
7. **What the result means:** control-plane integration is demonstrated;
   real KV tensor correctness is not.
8. **Next work:** GPU staging/restore and output equivalence, then idle JIT,
   cost profiles, fairness, and replay evaluation.

Suggested visual: a sequence diagram for agent → EdgeKV client → vLLM API /
scheduler → connector worker → simulated backend, with a bold boundary around
the still-missing tensor staging/restore step.

## Commands to reproduce current validation

See [`MILESTONE_RUNBOOK.md`](MILESTONE_RUNBOOK.md) for the full environment
setup and server command. The core checks are:

```bash
# From the project root; scheduler only, no model server required.
./vllm/.venv/bin/python scripts/milestone2_validation.py
./vllm/.venv/bin/python scripts/milestone3_validation.py

# With the EdgeKV-enabled vLLM server already running.
./vllm/.venv/bin/python scripts/milestone3_live_connector_smoke.py \
  --base-url http://127.0.0.1:8000 --model edgekv-smoke

# Focused vLLM EdgeKV tests.
cd vllm
./.venv/bin/python -m pytest --noconftest tests/v1/test_edgekv.py -q
```

## Approaches tried, lessons learned, and decisions

This section records design changes that explain why the implementation has
its current shape. These are useful presentation points: they show how the
integration moved from passing metadata to an event-driven control path.

### 1. Passing tool timing only with the next model request was too late

**First approach:** the client ran the tool, measured its duration, then
attached the duration to the next vLLM request through `vllm_xargs`.

**Why it was insufficient:** that request is sent after the tool has returned.
The scheduler therefore learned about the wait too late to use the declared
duration to prepare for the tool call or schedule a just-in-time fetch during
the wait. Actual duration is inherently only known after the tool ends.

**Current approach:** the decorator sends `tool_start` with the declared
duration before invoking the tool, then sends `tool_end` when it returns. The
next LLM request still carries the measured actual duration and previous-wait
summary. This gives the engine an early return-time estimate and later a
measurement for comparison.

**Presentation point:** pre-tool events provide the prediction; post-tool
request args provide the observed timing. They serve different purposes.

### 2. A scheduler-only validation is not the same as a live server test

**Early source of confusion:** Milestone 2 was discussed alongside a vLLM
server command, which made it sound as if the scheduler validation depended on
a live server.

**Clarification and better split:** `milestone2_validation.py` constructs the
V1 scheduler and checks queue ordering, preemption, and default FCFS behavior
without starting an API server or loading model weights. A live server is
needed for the separate API/connector smoke that checks request routing,
HTTP events, worker RPC, and simulator logs.

**Presentation point:** distinguish unit/scheduler validation from live
integration validation; a server log is evidence for the latter, not required
for the former.

### 3. No remote KV backend was selected

**Options considered:** vLLM has existing connector and offloading patterns,
and there are external storage connector examples. Those interfaces provide
copy primitives but do not automatically supply EdgeKV's session-driven
tool-start actions, cross-request session lifetime, or idle-time JIT flow.

**Decision:** do not choose or implement a real remote service yet. Keep the
backend contract abstract and exercise it with `SimulatedLinkBackend`, as
requested. The current connector path demonstrates control messages and
transfer scheduling with synthetic payloads only.

**Presentation point:** a backend can transport bytes, but the hard integration
work is exposing, safely retaining, and restoring vLLM's cache tensors at the
connector boundary. Choosing a backend alone would not solve that work.

### 4. The initial 4 KiB payload did not represent a KV block transfer

**First simulator payload:** a fixed 4 KiB deterministic payload was used to
exercise asynchronous upload/fetch and event flow.

**Why it was insufficient:** its size was far smaller than a real per-worker KV
cache block, so bandwidth timing and queue load were not representative.

**Current approach:** derive the synthetic payload length from each cache
group's vLLM `page_size_bytes`; use a configurable 1 MiB fallback only if the
size is unavailable. The latest live log showed 524,288 bytes per block.
Payload content remains synthetic, so this improves the transfer-size model
without claiming tensor correctness.

### 5. Expected cancellation was initially reported as transfer failure

**First behavior:** cancelling a pending simulated fetch raised
`CancelledError`, which was logged like a failed transfer.

**Why it was misleading:** an early tool return is an expected cancellation
case, not a backend failure. It also should not invalidate a prior successful
simulated copy.

**Current approach:** record cancellation separately and log
`simulated_transfer_cancelled`; leave the prior simulated-copy state intact.
The live smoke now checks both early-return cancellation and later successful
transfer completion.

### 6. Synthetic round-trip success is not real cache restoration

**What the simulator proves:** the configured queues accept bytes, apply
latency/bandwidth timing, support fetch after upload, expose `Q_up` and
`Q_down`, and report completion, failure, or cancellation.

**What it cannot prove:** that vLLM read the right layer/head/page bytes from
GPU memory, kept the source block safe during staging, restored bytes into a
newly allocated block, or generated the same output as recomputation. Those
need the separate GPU tensor-staging and output-equivalence work described
above.

