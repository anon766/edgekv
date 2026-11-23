"""Canonical trace schema. Every loader normalizes to these records so that a policy
never sees a trace-specific field, and a result on one trace is directly comparable
to a result on another.

Sources differ in ways that matter and must be normalized here, not worked around
downstream: AgentX uses 64-token blocks with session-local hashing, Mooncake uses
512-token blocks with global hashing. A policy that accidentally depends on either
would produce a result about the trace rather than about the policy.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ToolCall:
    name: str
    start_time: float
    duration_s: float          # actual duration; see traces/retime.py
    status: str = "ok"
    # --- added 2026-10-13 for the executed runner (all optional; older traces load) ---
    wall_duration_s: float | None = None   # wall seconds actually waited under time compression
    device_id: str | None = None
    planned_duration_s: float | None = None  # estimate available to the policy at tool start
    planning_error_sigma: float | None = None  # LabGen's log-normal noise parameter


@dataclass
class Request:
    session_id: str
    round_idx: int
    arrival_time: float
    block_hashes: list[int]          # prefix structure, one entry per block
    input_tokens: int
    output_tokens: int
    cached_prefix_tokens: int | None = None   # ground truth for the E1 validation gate
    tool_calls: list[ToolCall] = field(default_factory=list)
    # --- added 2026-10-13 for the executed runner (all optional; older traces load) ---
    llm_latency_s: float | None = None   # done - submit, WALL seconds, never compressed -> Engine `api`
    ttft_s: float | None = None          # first streamed token - submit, wall seconds
    wall_time: float | None = None       # unix epoch of submit; arrival_time stays the physical clock
    role: str | None = None              # "channel" | "campaign" | "safety" ...
    prompt_sha: str | None = None        # sha256 of the canonical messages JSON (key into prompts/)
    request_id: str | None = None
    preempted: bool | None = None


@dataclass
class Session:
    session_id: str
    start_time: float
    requests: list[Request] = field(default_factory=list)


@dataclass
class TraceMeta:
    """Provenance travels with the data. A run whose trace we cannot identify later
    is not evidence -- see docs/03-workloads.md."""
    name: str
    source_url: str
    sha256: str
    license: str
    tok_per_block: int
    hashing: str                 # "session-local" | "global"
    retimed_as: str | None = None   # None = as-collected; else a regime in retime.py
    # --- added 2026-10-13 for the executed runner ---
    time_compression: float = 1.0       # K: physical seconds per wall second during the run
    clock: str = "physical"             # what arrival_time / tool start_time are measured in
    run_manifest: str | None = None     # path or sha of the run's manifest.json
