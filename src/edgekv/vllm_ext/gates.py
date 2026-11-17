"""The runtime decisions of the design as pure functions of (registry, cost tables, link state).

Mirrors, branch for branch, the simulator rules that produced E5:
  stall_decision  <- sim/policies/timing.py PressureAware(action="cheapest") + the flowchart's
                     "first stall after a simultaneous launch" bypass
  victim_action   <- sim/policies/predicted_reuse.py PredictedReuseDemote.place(cost_aware=True)
  fetch_allowed   <- the flowchart's fetch-eligibility gate (loaded fetch < recompute)
  jit_time        <- sim/policies/timing.py PrefetchKnownReturn / TimingRule._arm_jit
Keeping them here, vLLM-free, is what lets the tests assert "same inputs -> same decision as
the simulator" and lets the report replay a run's logged inputs through the same code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .costs import CostTables
from .sessions import ACTIVE, FINISHED, STALLED, SessionRegistry, SessionState

RETAIN, RETAIN_NO_PRESSURE, OFFLOAD, DROP_MARK, NOTHING = "retain", "retain_no_pressure", "offload", "drop_mark", "nothing_resident"
RELEASE, WRITEBACK, DROP = "release", "writeback", "drop"


@dataclass
class Decision:
    action: str
    reason: str = ""
    n_chunks: int = 0
    estimates: dict = field(default_factory=dict)


def demand_chunks(st: SessionState, reg: SessionRegistry, now: float, resident: set, t_return: float) -> int:
    """Chunks the OTHER sessions' last chains still need in the staging tier, counting sessions
    that are active now or return before this one (PressureAware's `demand`)."""
    d = 0
    for other in reg.sessions.values():
        if other is st or other.state not in (ACTIVE, STALLED):
            continue
        ret = reg.need_at(other.sid, now)
        if other.state == ACTIVE or ret < t_return:
            d += sum(1 for k in other.keys if k not in resident)
    return d


def stall_decision(st: SessionState, reg: SessionRegistry, costs: CostTables, *, mode: str, now: float,
                   resident: set, free_chunks: int, backlog_up_s: float, backlog_down_s: float,
                   server_available: bool = True) -> Decision:
    """At tool-call start (the request just finished, `st.t_return` is set)."""
    n = sum(1 for k in st.keys if k in resident and k not in st.server_keys)
    if n <= 0:
        return Decision(NOTHING, "no resident chunk without a server copy", 0)
    if st.t_return is None:
        return Decision(RETAIN, "final request: nothing declared", n)
    if not server_available:
        # the link tier's breaker is open (grid 15446671-77: the server root vanished at the embers
        # preemption signal and every store failed): nothing can be preserved, so the policy evicts unaided
        return Decision(DROP_MARK, "server tier unavailable", n)
    est = {"R_s": costs.recompute_s(n), "U_s": costs.upload_s(n, backlog_up_s), "F_s": costs.fetch_s(n, backlog_down_s),
           "d_min_s": costs.d_min_s(n), "declared_s": st.declared_s}
    first = reg.first_stall_after_launch(st)
    if first:
        # simultaneous launch: everyone stalls at once, pressure is certain -> straight to the cost test
        if costs.preserve_eligible(n, backlog_up_s, backlog_down_s) and costs.amortised(n, st.declared_s):
            return Decision(OFFLOAD, "first stall after launch, round trip < recompute", n, est)
        return Decision(DROP_MARK, "first stall after launch, recompute cheaper or not amortised", n, est)
    if mode == "lazy":
        return Decision(RETAIN, "lazy mode: decide at pressure", n, est)
    demand = demand_chunks(st, reg, now, resident, st.t_return)
    est["demand_chunks"], est["free_chunks"] = demand, free_chunks
    if demand <= free_chunks:
        return Decision(RETAIN_NO_PRESSURE, "others' demand fits in free staging", n, est)
    amortised = costs.amortised(n, st.declared_s)
    recompute, reload = est["R_s"], est["F_s"]
    if recompute <= reload or not amortised:
        return Decision(DROP_MARK, "recompute <= loaded reload" if recompute <= reload else "stall shorter than d_min", n, est)
    return Decision(OFFLOAD, "pressure, amortised, reload cheaper", n, est)


def victim_action(st: SessionState | None, keys: list, costs: CostTables, *, backlog_up_s: float, backlog_down_s: float,
                  server_available: bool = True, prefix_hint: int | None = None) -> Decision:
    """On allocation pressure, for the chunks of one session the policy is about to evict.
    `prefix_hint`: the prefix length the session is known to be building (its running request's
    prompt in chunks) when `st.keys` is stale -- the registry learns a request's chunks only when it
    finishes, so during the request the recorded prefix is the previous one (fix (k), 2026-11-16:
    15719911 s1/2 priced 6 chunks of a 737-chunk prefix, said DROP, and lost the whole session)."""
    n = len(keys)
    if st is None:
        return Decision(DROP, "orphan chunks (no session)", n)
    if st.state == FINISHED:
        return Decision(DROP, "session finished", n)
    if not server_available:
        # breaker open: no write-back can land and no "valid" server copy can be trusted either
        return Decision(DROP, "server tier unavailable", n)
    missing = [k for k in keys if k not in st.server_keys]
    if not missing:
        return Decision(RELEASE, "server copy already valid", n)
    m = len(missing)
    # The prefix is the unit (the prefix cache stops at the first hole), so the verdict is for the
    # session's whole KV, as the design's table reads it: preserve-eligible iff U(all chunks not yet
    # on the server) + F(N) < R(N), N = the session's chunks. Per-batch pricing (smoke 15408195)
    # dropped everything; per-depth pricing (smoke2 15416255) preserved tails whose heads were
    # dropped. `keys` only says which chunks are being evicted now.
    in_prefix = set(st.keys)
    whole = any(k in in_prefix for k in keys)
    new_chain = False
    if whole:
        n_prefix = max(len(st.keys), prefix_hint or 0)
        m_total = sum(1 for k in st.keys if k not in st.server_keys) + max(0, n_prefix - len(st.keys))
    elif st.state == ACTIVE and prefix_hint:
        # fix (l), 2026-11-17 (15764211 s3/1): chunks the RUNNING request has just stored and that do not
        # extend the recorded prefix are a new chain -- the prefix the request is building, not an old
        # one. Priced alone, 31 of a 293-chunk prefix said DROP (R 47 ms); the other 262 were then written
        # back and fetched for nothing. Nothing of a new chain is on the server yet.
        whole, new_chain = True, True
        n_prefix = max(n, prefix_hint)
        m_total = n_prefix
    else:                                                    # an older chain of the session: price it alone
        n_prefix, m_total = n, m
    est = {"R_s": costs.recompute_s(n_prefix), "U_s": costs.upload_s(m_total, backlog_up_s),
           "F_s": costs.fetch_s(n_prefix, backlog_down_s), "prefix_chunks": n_prefix, "missing_chunks": m_total,
           "whole_prefix": whole}
    if new_chain:
        est["new_chain"] = True
    if est["U_s"] + est["F_s"] < est["R_s"]:
        return Decision(WRITEBACK, "loaded upload + reload of the prefix < its recompute", m, est)
    return Decision(DROP, "recompute of the prefix cheaper than loaded round trip", m, est)


def fetch_allowed(n_missing: int, costs: CostTables, *, backlog_down_s: float) -> tuple[bool, dict]:
    est = {"R_s": costs.recompute_s(n_missing), "F_s": costs.fetch_s(n_missing, backlog_down_s)}
    return (n_missing > 0 and est["F_s"] < est["R_s"]), est


def jit_time(st: SessionState, n_server: int, costs: CostTables, *, now: float, backlog_down_s: float, slack: float = 1.0,
             io_floor_bps: float | None = None) -> float | None:
    """When to start the just-in-time fetch: t_return - fetch time (x slack) - down-link backlog.
    `io_floor_bps`: the server tier's observed real transfer rate (linkshape.IORateMeter); when it is below
    the link's, the fetch takes bytes / floor, not F(n) -- 15764211 s6/4 and s3/5 landed at the return
    instant because the node-local disk reads at 2.5 GB/s against a 5 GB/s link (fix (n), 2026-11-17)."""
    if st.t_return is None or n_server <= 0:
        return None
    fetch = costs.fetch_s(n_server)
    if io_floor_bps:
        fetch = max(fetch, costs.bytes(n_server) / io_floor_bps)
    lead = slack * fetch + backlog_down_s
    return max(now, st.t_return - lead)
