"""What the orchestrator declares per request, and what the plugin has learnt per session.

The signal arrives as the `kv_transfer_params` dict of each /v1/completions request:

    {"session_id": "s3", "ordinal": 4, "declared_duration_s": 420.0 | null, "final": false,
     "launch_wave": 0 | null, "n_tokens": 31744}

`declared_duration_s` is the tool call the session is about to start when this request's
response ends (the orchestrator knows it: in the simulator workload it is the retimed gap, in
a lab it is the instrument's declared run time). `null`/`final` = no further request.

One registry per engine-core process, shared by the manager and the eviction policy (both
run in that process, under the manager's lock).
"""
from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any

ACTIVE, STALLED, FINISHED, IDLE = "active", "stalled", "finished", "idle"


@dataclass
class SessionState:
    sid: str
    ordinal: int = -1
    state: str = IDLE
    launch_wave: int | None = None
    declared_s: float | None = None
    t_start: float | None = None          # when the current/last request was seen
    stall_start: float | None = None
    t_return: float | None = None
    n_tokens: int = 0
    keys: list[Hashable] = field(default_factory=list)       # last request's chunk keys, prefix order
    server_keys: set[Hashable] = field(default_factory=set)  # copies known to be on the server
    inflight_up: dict[int, list[Hashable]] = field(default_factory=dict)
    inflight_down: dict[int, list[Hashable]] = field(default_factory=dict)
    dropped: set[Hashable] = field(default_factory=set)
    jit_at: float | None = None
    jit_lead_s: float | None = None
    stalls: int = 0
    writebacks: int = 0
    jit_fired: int = 0
    last_req_id: str | None = None
    final: bool = False
    offload_wanted: bool = False      # proactive offload decided; chunks still landing from the GPU
    # The whole-prefix verdict is taken once per stall and then holds for the rest of it (fixes (e) and (i),
    # 2026-11-16): a DROP (stall gate, or the first eviction verdict) means evict without write-back; a
    # WRITEBACK means every later batch of the prefix is written back too, whatever the link backlog does
    # meanwhile. Both reset when the session's next request starts. Neither is set while the session is
    # ACTIVE (fix (k)): a verdict reached during a request prices the previous prefix.
    drop_marked: bool = False
    preserve_marked: bool = False
    pending_declared_s: float | None = None   # a declaration that arrived while the request was still running

    @property
    def stalled(self) -> bool:
        return self.state == STALLED


def parse_params(params: dict | None) -> dict[str, Any] | None:
    """The fields we read from kv_transfer_params, type-checked; None if not an edgekv request."""
    if not params or "session_id" not in params:
        return None
    d = params.get("declared_duration_s")
    out = {"session_id": str(params["session_id"]),
           "ordinal": int(params.get("ordinal", -1)),
           # 0 is a real declaration (AgentX sub-agent fan-out: the next request follows at once),
           # not "no further request" -- smoke 15408195 ended 9 sessions on 0-gaps. None/absent = final.
           "declared_s": float(d) if isinstance(d, (int, float)) and d >= 0 else None,
           "final": bool(params.get("final", False)),
           "launch_wave": params.get("launch_wave"),
           "n_tokens": int(params.get("n_tokens", 0) or 0),
           "jit": bool(params.get("jit", False)),
           # a control request from the agent side (edgekv_client.DeclarationSink): "the tool wait that
           # follows my last request is declared_duration_s" -- it is not a request of the session
           "declare": bool(params.get("declare", False))}
    return out


class SessionRegistry:
    def __init__(self):
        self.sessions: dict[str, SessionState] = {}
        # chunk -> sessions whose recorded prefix contains it. `similar`-pool sessions share prefixes, and
        # the staging policy's own holder set misses a session whose requests hit the shared chunks on the
        # GPU (fix (j), 2026-11-16: s6/5 in 15732713 lost 64 chunks dropped as another session's
        # "session finished"). The manager judges a chunk for the union of both sets.
        self.owners: dict[Hashable, set[str]] = {}

    def get_or_create(self, sid: str) -> SessionState:
        st = self.sessions.get(sid)
        if st is None:
            st = self.sessions[sid] = SessionState(sid)
        return st

    def set_keys(self, sid: str, keys: list[Hashable]) -> SessionState:
        """Record a session's prefix (chunk keys in order) and keep the reverse index current."""
        st = self.get_or_create(sid)
        new = set(keys)
        for k in st.keys:
            if k not in new:
                owners = self.owners.get(k)
                if owners is not None:
                    owners.discard(sid)
                    if not owners:
                        del self.owners[k]
        for k in new:
            self.owners.setdefault(k, set()).add(sid)
        st.keys = list(keys)
        return st

    def owners_of(self, key: Hashable) -> set[str]:
        return self.owners.get(key, set())

    def from_params(self, params: dict | None) -> SessionState | None:
        p = parse_params(params)
        return None if p is None else self.get_or_create(p["session_id"])

    # --- lifecycle -------------------------------------------------------------------------
    def on_request_start(self, params: dict | None, now: float, req_id: str | None = None) -> SessionState | None:
        p = parse_params(params)
        if p is None or p["jit"] or p["declare"]:
            return None
        st = self.get_or_create(p["session_id"])
        st.ordinal = p["ordinal"]
        st.state = ACTIVE
        st.t_start = now
        st.stall_start = None
        st.t_return = None
        st.declared_s = None if p["final"] else p["declared_s"]
        st.launch_wave = p["launch_wave"] if p["launch_wave"] is not None else st.launch_wave
        st.n_tokens = p["n_tokens"]
        st.jit_at = None
        st.last_req_id = req_id
        st.final = p["final"]
        st.offload_wanted = False
        st.drop_marked = False
        st.preserve_marked = False
        return st

    def on_request_finished(self, sid: str, keys: list[Hashable] | None, now: float) -> SessionState:
        st = self.get_or_create(sid)
        if keys is not None:
            self.set_keys(sid, keys)
        if st.pending_declared_s is not None and not st.final:
            st.declared_s = st.pending_declared_s         # the agent declared the wait while this request ran
            st.pending_declared_s = None
        if st.final or st.declared_s is None:
            st.state = FINISHED
            st.stall_start = now
            st.t_return = None
        else:
            st.state = STALLED
            st.stall_start = now
            st.t_return = now + st.declared_s
            st.stalls += 1
        return st

    def declare(self, sid: str, declared_s: float | None, now: float) -> tuple[SessionState, bool]:
        """The agent side declares the wait that follows the session's last request (tool start).
        Returns (state, applied): applied when the session was stalled (or had been marked finished
        by a request that declared nothing) -- its return time becomes stall_start + declared_s and
        the caller re-runs the stall gate; not applied when the request is still running, in which
        case the value is kept and used when it finishes. A declaration of None means "no further
        request" and finishes a stalled session."""
        st = self.get_or_create(sid)
        if st.state == ACTIVE or st.state == IDLE:
            st.pending_declared_s = declared_s
            return st, False
        started = st.stall_start if st.stall_start is not None else now
        st.declared_s = declared_s
        if declared_s is None:
            st.state = FINISHED
            st.t_return = None
            st.jit_at = None
            return st, True
        if st.state == FINISHED:
            st.stalls += 1
        st.state = STALLED
        st.stall_start = started
        st.t_return = started + declared_s
        return st, True

    # --- the declared-need clock (mirrors predicted_reuse._session_key, predictor="known") ---
    def need_at(self, sid: str, now: float) -> float:
        st = self.sessions.get(sid)
        if st is None or st.state == FINISHED:
            return math.inf
        if st.state != STALLED or st.t_return is None:
            return now                                   # in use now (or about to be)
        if st.t_return <= now:
            # overdue: away longer than declared means at least as long again is the better bet
            elapsed = now - (st.stall_start if st.stall_start is not None else now)
            return now + max(st.declared_s or 0.0, elapsed)
        return st.t_return

    def known_returns(self, now: float) -> dict[str, float | str | None]:
        out: dict[str, float | str | None] = {}
        for sid, st in self.sessions.items():
            if st.state == ACTIVE:
                out[sid] = "active"
            elif st.state == STALLED:
                out[sid] = self.need_at(sid, now)
            else:
                out[sid] = None
        return out

    def first_stall_after_launch(self, st: SessionState) -> bool:
        """The design's bypass: a session's first stall when it was launched together with
        others (same launch wave) goes straight to the write-back-vs-drop test."""
        if st.ordinal != 0 or st.launch_wave is None:
            return False
        return any(o is not st and o.launch_wave == st.launch_wave and o.state in (ACTIVE, STALLED)
                   for o in self.sessions.values())

    def armed(self) -> list[SessionState]:
        return [st for st in self.sessions.values() if st.jit_at is not None]


_REGISTRY: SessionRegistry | None = None


def get_registry() -> SessionRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = SessionRegistry()
    return _REGISTRY


def reset_registry() -> SessionRegistry:
    global _REGISTRY
    _REGISTRY = SessionRegistry()
    return _REGISTRY
