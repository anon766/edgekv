"""traces.schema Sessions -> sim.engine event tuples (t, session_idx, chain, in_tokens, api).

Decisions that matter and are therefore parameters, not defaults hidden in code:
  namespace="global"   content hashes as recorded; sessions that share a system prompt share
                       leading blocks, which is what vLLM does (the executed system).
  namespace="session"  (session_idx << 32) ^ hash: the AgentX/E2 convention (no sharing), kept
                       so a recorded trace can be run under the E2 conventions for comparison.
  clock="physical"     arrival times in physical seconds (compressed run reconstructed);
  clock="wall"         wall seconds since the first request.
  api_from="llm_latency_s"  the measured call duration becomes `api`; the stall a policy sees
                       is t_next - (t + api). Under time compression K>1 this gap is overstated
                       by (K-1)*api (see runner/clock.py); refuse silently-missing latency."""
from __future__ import annotations

from edgekv.traces.schema import Session


def events_from_sessions(sessions: list[Session], *, namespace: str = "global",
                         api_from: str = "llm_latency_s", allow_missing_api: bool = False) -> list[tuple]:
    if namespace not in ("global", "session"):
        raise ValueError(namespace)
    events = []
    order = sorted(range(len(sessions)), key=lambda i: sessions[i].start_time)
    sidx = {sessions[i].session_id: k for k, i in enumerate(order)}
    for s in sessions:
        si = sidx[s.session_id]
        for r in s.requests:
            api = getattr(r, api_from, None)
            if api is None:
                if not allow_missing_api:
                    raise ValueError(f"request {s.session_id}/{r.round_idx} has no {api_from}; pass allow_missing_api")
                api = 0.0
            chain = tuple(r.block_hashes) if namespace == "global" else tuple((si << 32) ^ (h & 0xFFFFFFFF) for h in r.block_hashes)
            events.append((float(r.arrival_time), si, chain, int(r.input_tokens), float(api)))
    events.sort(key=lambda e: (e[0], e[1]))
    return events


def stall_gaps(events: list[tuple]) -> dict[int, list[float]]:
    """Per session: the gaps a policy would see, t_next - (t + api)."""
    last: dict[int, tuple[float, float]] = {}
    gaps: dict[int, list[float]] = {}
    for t, si, _chain, _n, api in events:
        if si in last:
            pt, papi = last[si]
            gaps.setdefault(si, []).append(t - (pt + papi))
        last[si] = (t, api)
    return gaps
