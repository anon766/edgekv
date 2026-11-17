# EdgeKV: Connector Integration Plan

Companion to `PLAN.md` and `PLAN_EDGEKV_DECORATOR.md`.

Reviewed against vLLM commit `7ecc83a9877552a5f4be31c133ab8502dd40f50e`.

## 1. Purpose

Connect EdgeKV's session events, registry, and controller decisions to vLLM's existing KV transfer support. First determine whether an existing connector can provide the required lifecycle. Reuse its copy and transfer mechanisms where possible; add a custom EdgeKV connector only for operations the existing connector interface cannot support.

Use `SimulatedLinkBackend` only. This plan does not select or implement a real remote service/backend.

## 2. Verified vLLM support

The checkout already provides:

- A pluggable V1 interface, `KVConnectorBase_V1`, with separate scheduler and worker roles. The scheduler side checks external prefix hits, updates state after allocation, builds worker metadata, receives transfer results, and handles request completion.
- Worker hooks for starting KV loads, waiting for layer loads, saving KV layers, and registering KV cache tensors.
- Scheduler access to `KVCacheManager` and `BlockPool` through connector binding.
- Dynamic connector loading through `KVTransferConfig.kv_connector_module_path`.
- An in-tree `OffloadingConnector` and other connectors that demonstrate cache movement and asynchronous transfer patterns.

These interfaces provide KV movement primitives. They do not, by themselves, connect EdgeKV tool events, session lifetime, predicted returns, or idle-time JIT decisions to those operations. Connector metadata normally travels with scheduler/model steps; the idle-engine command/completion path must be verified before relying on it.

## 3. Integration design

### Existing connector first

Inspect `OffloadingConnector` and relevant external-store connectors for a safe way to initiate EdgeKV-directed store and prefetch operations. Reuse existing tier and tensor-copy code where possible. If no existing connector can accept explicit session-driven store/prefetch commands and report completion while the engine is idle, implement a small custom V1 connector and the minimum scheduler-to-worker command path needed for those operations.

Do not modify an existing connector's behavior for unrelated users. Keep EdgeKV behavior opt-in. Load a custom connector through the supported module-path configuration rather than adding a factory registration unless inspection shows that is necessary.

### Session and block identity

- Capture the session-to-block mapping from the completed request before its blocks are released, using its session identifier, block IDs, block hashes, cache groups, and token count.
- Treat GPU block IDs as temporary local slots. Remote keys use the vLLM token-chain block hash plus a namespace for model/cache compatibility and cache group. Preserve hash-relevant request metadata such as LoRA, multimodal inputs, and cache salt; avoid rebuilding a weaker key that omits these dimensions.
- On `tool_start`, act only on blocks still available and safe to retain/copy. If a required block is already unavailable or a transfer fails, fall back to recomputation.
- Restore into newly allocated GPU blocks through vLLM's normal request-driven connector load path. Host staging is the initial JIT target; direct prefetch into unowned GPU blocks is deferred.

### Backend and async execution

Reuse the existing `edgekv.transfer_backend.KVTransferBackend` and `SimulatedLinkBackend`; do not define another incompatible interface or simulator. Its contract is string keys, byte payloads, async `upload`, `fetch`, and `exists`, completion/failure callbacks, and `Q_up`/`Q_down` properties.

The implementation must define how the worker runs these async operations without blocking model execution, how GPU-to-host staging is synchronized before blocks can be reused, and how completions reach the scheduler even when no model step is running. Make the `edgekv` package importable in the vLLM runtime environment without relying on script-only `sys.path` changes.

## 4. Phases and exit criteria

### Phase 0: Verify connector reuse and idle signaling

Write `docs/CONNECTOR_NOTES.md` with exact APIs and findings for connector loading, cache tensor registration, scheduler block visibility, `OffloadingConnector` reuse options, session/block hash extraction, safe block pin/release, idle worker commands, async completion delivery, and worker copy synchronization.

Exit when the notes identify a concrete existing-connector route or show which lifecycle operations require a custom adapter/connector. Do not proceed on assumptions about idle metadata delivery or GPU tensor access.

### Phase 1: Opt-in plumbing

Load the selected existing/custom connector with EdgeKV disabled and verify it behaves as the baseline. Add only configuration needed for the selected integration path; keep all EdgeKV behavior off by default.

### Phase 2: Session mapping and simulated lifecycle

Persist request session-to-block metadata across request completion; connect tool events to the controller; execute store/fetch actions through the simulator and track residency/in-flight state. Preserve block safety until staging completes; release or evict only through valid vLLM block-pool lifecycle operations.

### Phase 3: Request-driven staged restore

Use normal connector token-match and allocation hooks to restore staged bytes into newly allocated KV blocks. A miss or invalid/failed transfer must use the recompute path.

### Phase 4: Idle-time JIT and controller integration

Implement the verified worker command and completion path. Fire/cancel JIT work from tool events, including early return, late return, overdue tools, duplicate events, and failures. Apply profile costs, `Q_up`/`Q_down`, victim ordering, and protection for fetched data until reuse.

### Phase 5: Real KV correctness and later evaluation

On CUDA, compare deterministic outputs from recomputation and simulated store/evict/restore. Do not claim full connector completion from synthetic byte tests alone. Evaluate real backend options only after a separate explicit choice; replay and performance evaluation follow afterward.

## 5. Validation

**Mac / Apple Silicon:** validate connector configuration/import, scheduler and event flow, key construction, registry lifetime, controller decisions, simulator queues/callbacks, duplicate/shared-prefix behavior, and safe recompute fallbacks. Do not claim GPU KV tensor correctness from these tests.

**CUDA:** validate actual tensor staging and restore across KV layers/groups, deterministic output equivalence, block lifetime under pressure, idle-engine JIT completion, and failure fallback. Also verify EdgeKV-off behavior matches the baseline.

Required scenarios include stable namespaced keys; shared-prefix holders; upload completion before block release; restore hit/miss; duplicate events; early/late/overdue return; engine idle during prefetch; independent uplink/downlink queueing; upload/fetch failure; staging exhaustion; and recompute fallback.

## 6. Assumptions and constraints

- This plan authorizes investigation and simulated-only connector integration; it does not choose a real backend or service.
- Validation is staged: Mac for control-path and simulator behavior, CUDA for actual KV tensor correctness.
- Multi-node tensor/pipeline parallelism and arbitrary direct-to-GPU prefetch are out of scope for the first implementation.
- Preserve vLLM behavior when EdgeKV is disabled.
