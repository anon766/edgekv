"""Discrete-event replay driver.

Seeded from third_party/agentic-kv-cache/src/sim.py (MIT), which pushes events
`(t, session_id, chain, input_tokens, api_duration)` through a flat cache and
accounts recompute tokens.

TODO(dax, W2) — what we add:

  1. TIME. Upstream accounts token counts; we need wall-clock TTFT, so the engine
     must track transfer and recompute time through edgekv.sim.cost.

  2. TOOL-CALL STALLS AS EVENTS. Upstream's `api` field IS the tool-call duration,
     but it only advances a session's `last_end` -- nothing happens during the stall.
     TokenCake's whole temporal scheduler operates inside that window, so we must
     emit on_tool_call_start / on_tool_call_end and let time pass between them.
     Without this, TokenCake cannot be reimplemented at all, let alone falsified.

  3. LINK ACCOUNTING. Bytes crossing the link, and the link being busy or down.

Metrics (docs/01-system-model.md): prefix hit rate, TTFT p50/p95, recomputed tokens,
bytes over link, tier occupancy over time, tool-stall idle-HBM-seconds, gap-to-Belady.
The last two are the ones the server-only literature never reports; lead with them.
"""
raise NotImplementedError("W2 — dax: port from third_party/agentic-kv-cache/src/sim.py")
