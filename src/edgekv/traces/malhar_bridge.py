"""Load the Malhar LabGen request trace into simulator events with tool labels."""
from __future__ import annotations

import json
import pathlib

from ..sim.policies.base import ToolCallContext
from .retime import rescale_arrivals

ROOT = pathlib.Path(__file__).resolve().parents[3]
# The E7 LabGen run committed on mj/e6-larger-context (job 6425462, ICE H100,
# 2026-10-20): 12 requests over 6 lab processes, 355 model calls, real Qwen
# tokenizer. data/ is gitignored, so the trace is read where it is version
# controlled rather than copied into data/. Pinned in data/manifest.yaml.
DEFAULT_TRACE = ROOT / "results" / "e7" / "job_6425462_h100" / "trace.json"
TOK_PER_BLOCK_DEFAULT = 64


def _trace_metadata(trace_path: pathlib.Path, doc: dict | list) -> dict:
    if isinstance(doc, dict) and doc.get("meta"):
        return doc["meta"]
    candidates = ([trace_path.with_name("trace.meta.json")] if trace_path.name == "trace.json"
                  else [trace_path.with_suffix(".meta.json")])
    for path in candidates:
        if path.exists() and path != trace_path:
            return json.loads(path.read_text())
    return {}


def load_malhar_events(trace_path: str | pathlib.Path = DEFAULT_TRACE, *,
                       n_sessions: int | None = None, arrival_window_s: float | None = None,
                       seed: int = 0) -> tuple[list[tuple], int]:
    """Return `(events, tok_per_block)` from a Malhar session-list JSON.

    Events retain the simulator's five standard fields and append `ToolCallContext`.
    When the sweep requests more sessions than the trace contains, sessions are tiled;
    each instance gets a unique integer session ID and distinct KV block identities.
    """
    trace_path = pathlib.Path(trace_path)
    doc = json.loads(trace_path.read_text())
    sessions = doc if isinstance(doc, list) else doc.get("sessions", [])
    metadata = _trace_metadata(trace_path, doc)
    default_api_s = (metadata.get("args") or {}).get("call_s")
    tok_per_block = int(metadata.get("tok_per_block", TOK_PER_BLOCK_DEFAULT))
    if not sessions:
        raise ValueError(f"trace contains no sessions: {trace_path}")

    target_sessions = len(sessions) if n_sessions is None else int(n_sessions)
    if target_sessions < 1:
        raise ValueError("n_sessions must be positive")
    events = []
    added_sessions = 0
    copy_round = 0
    while added_sessions < target_sessions:
        for session in sessions:
            if added_sessions >= target_sessions:
                break
            # Several existing policies use session IDs in deterministic numeric
            # calculations, so keep simulator IDs as integers even when source
            # trace IDs are strings (or a session is a tiled copy).
            sid = added_sessions
            fallback_protocol = session.get("process") or session.get("protocol")
            for request in session.get("requests", []):
                arrival = float(request["arrival_time"])
                calls = request.get("tool_calls") or []
                starts = [float(call["start_time"]) for call in calls
                          if call.get("start_time") is not None]
                if request.get("llm_latency_s") is not None:
                    api = float(request["llm_latency_s"])
                elif starts:
                    api = max(0.0, min(starts) - arrival)
                elif default_api_s is not None:
                    api = float(default_api_s)
                else:
                    raise ValueError(
                        f"request {sid}/{request.get('round_idx')} has no response duration")

                protocol = request.get("protocol") or fallback_protocol
                # Masih's LabGen writes planned_duration_s; E7 LabGen writes declared_duration_s.
                planned = [call.get("planned_duration_s", call.get("declared_duration_s")) for call in calls]
                planned = [float(value) for value in planned if value is not None]
                planned_duration_s = (
                    sum(planned) if planned and len(planned) == len(calls) else None
                )
                if len(calls) == 1 and calls[0].get("name"):
                    declared = calls[0].get("declared_duration_s")
                    context = ToolCallContext(tool_name=str(calls[0]["name"]),
                                              protocol=str(protocol) if protocol else None,
                                              declared_duration_s=None if declared is None else float(declared),
                                              planned_duration_s=planned_duration_s)
                else:
                    # The whole gap cannot be assigned to one tool.
                    context = ToolCallContext(
                        protocol=str(protocol) if protocol else None,
                        planned_duration_s=planned_duration_s,
                    )

                chain = tuple(int(x) for x in request.get("block_hashes", []))
                if copy_round:
                    chain = tuple((copy_round << 32) | (block & 0xFFFFFFFF) for block in chain)
                events.append((arrival, sid, chain, int(request.get("input_tokens", 0)),
                               api, context))
            added_sessions += 1
        copy_round += 1

    events.sort(key=lambda event: (event[0], str(event[1])))
    if arrival_window_s is not None:
        events = rescale_arrivals(events, arrival_window_s, seed=seed)
    return events, tok_per_block
