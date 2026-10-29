"""Offload TIMING rules for the closed-loop engine (sim/closed_loop.py), E5 (2026-10-28).

A timing rule decides, when a session stalls on a tool call, whether and WHEN its device-resident
KV moves: stay (retain), go across the link now or later (offload), come back before the session
returns (prefetch), or be discarded and re-prefilled (drop). It is a layer OVER the eviction
policy (`base.Policy`, which still answers `select_victim`/`place` under memory pressure), so the
same baselines run under every rule and a difference is attributable to timing alone.

The rule sees the engine through a small surface: `eng.offload_session`, `eng.prefetch_session`,
`eng.drop_session`, `eng.schedule_timer`, `eng.link_idle`, `eng.round_trip_s`,
`eng.reload_estimate_s`, `eng.recompute_estimate_s`, `eng.free_fast_bytes`,
`eng.session_fast_bytes`, `eng.known_returns`, `eng.next_chain_missing_fast_bytes`.

Every rule here that uses `gap` uses the TRUE stall length (the closed loop hands it over
exactly: the session returns at response_end + gap). That is the declared-duration signal of
the lab orchestrator in its error-free form; rows record `oracle_stalls`. The rules are:

  Retain                 never move proactively (the eviction policy alone)
  OffloadImmediate(T)    stall >= T: offload now; fetch on demand when the session returns
                         (edge_aware.StallOffload's semantics, +jit optional)
  OffloadAmortised(k)    offload only if stall >= k x unloaded round trip; JIT prefetch
                         (edge_aware.StallOffloadAmortized's semantics)
  OffloadWhenLinkIdle(k) as amortised, but wait for the up-link to be idle; give up when the
                         remaining stall no longer covers the round trip
  PressureAware(k)       offload only when the KV that OTHER sessions will need before this one
                         returns does not fit in free device memory; `action="cheapest"` then
                         picks drop vs offload by comparing recompute with the link-loaded reload
  DropIfRecomputeCheaper every stall >= T: drop if recompute <= loaded reload, else offload+JIT
  ExplicitSchedule       a per-(session, stall ordinal) decision table -- the offline search's
                         vehicle; decisions are relative to the stall so they survive timeline shifts
"""
from __future__ import annotations

import collections

INF = float("inf")


class TimingRule:
    name = "retain"

    def __init__(self):
        self.eng = None
        self.n = collections.Counter()

    def bind(self, eng) -> None:
        self.eng = eng

    # hooks
    def on_stall_start(self, t: float, sid, gap: float, ordinal: int) -> None: ...
    def on_return(self, t: float, sid) -> None: ...
    def on_session_end(self, t: float, sid) -> None: ...
    def on_link_free(self, t: float, direction: str) -> None: ...

    def summary(self) -> dict:
        return {"rule": self.name, **{k: v for k, v in sorted(self.n.items())}}

    # shared helpers
    def _offload(self, t: float, sid, jit: bool, t_return: float) -> int:
        n = self.eng.offload_session(t, sid)
        if n:
            self.n["offloads"] += 1
            self.n["offload_blocks"] += n
            if jit:
                self._arm_jit(t, sid, n, t_return)
        else:
            self.n["offload_empty"] += 1
        return n

    def _arm_jit(self, t: float, sid, n_blocks: int, t_return: float) -> None:
        _up, down = self.eng.round_trip_s(n_blocks * self.eng.bb)
        self.eng.schedule_timer(max(t, t_return - down), self._prefetch, sid)

    def _prefetch(self, t: float, sid) -> None:
        if self.eng.sessions[sid].state != "stalled":
            self.n["prefetch_skipped"] += 1
            return
        n = self.eng.prefetch_session(t, sid)
        if n:
            self.n["prefetches"] += 1
            self.n["prefetch_blocks"] += n

    def _drop(self, t: float, sid) -> int:
        n = self.eng.drop_session(t, sid)
        if n:
            self.n["drops"] += 1
            self.n["drop_blocks"] += n
        return n

    def _round_trip(self, sid) -> tuple[float, float, float]:
        nbytes = self.eng.session_fast_bytes(sid)
        up, down = self.eng.round_trip_s(nbytes)
        return nbytes, up, down


class Retain(TimingRule):
    name = "retain"


class OffloadImmediate(TimingRule):
    def __init__(self, threshold_s: float = 300.0, jit: bool = False):
        super().__init__()
        self.threshold_s, self.jit = threshold_s, jit
        self.name = f"offload-now({threshold_s:g}s{',jit' if jit else ''})"

    def on_stall_start(self, t, sid, gap, ordinal):
        if gap < self.threshold_s:
            self.n["skipped_short"] += 1
            return
        self._offload(t, sid, self.jit, t + gap)


class OffloadAmortised(TimingRule):
    def __init__(self, k: float = 2.0, jit: bool = True):
        super().__init__()
        self.k, self.jit = k, jit
        self.name = f"offload-amortised(x{k:g}{',jit' if jit else ''})"

    def on_stall_start(self, t, sid, gap, ordinal):
        nbytes, up, down = self._round_trip(sid)
        if nbytes <= 0:
            self.n["nothing_resident"] += 1
            return
        if gap < self.k * (up + down):
            self.n["skipped_short"] += 1
            return
        self._offload(t, sid, self.jit, t + gap)


class OffloadWhenLinkIdle(TimingRule):
    def __init__(self, k: float = 2.0, jit: bool = True):
        super().__init__()
        self.k, self.jit = k, jit
        self.name = f"offload-when-idle(x{k:g}{',jit' if jit else ''})"
        self.pending: dict = collections.OrderedDict()     # sid -> t_return

    def _try(self, t, sid, t_return) -> bool:
        nbytes, up, down = self._round_trip(sid)
        if nbytes <= 0:
            self.n["nothing_resident"] += 1
            return True
        if t_return - t < self.k * (up + down):
            self.n["skipped_short"] += 1
            return True
        if not self.eng.link_idle("up", t):
            return False
        self._offload(t, sid, self.jit, t_return)
        return True

    def on_stall_start(self, t, sid, gap, ordinal):
        if not self._try(t, sid, t + gap):
            self.pending[sid] = t + gap
            self.n["deferred"] += 1

    def on_link_free(self, t, direction):
        if direction != "up":
            return
        for sid in list(self.pending):
            t_return = self.pending[sid]
            if self._try(t, sid, t_return):
                self.pending.pop(sid, None)
                self.n["deferred_fired"] += 1
                if not self.eng.link_idle("up", t):
                    break           # the link is busy again; the rest wait for the next free

    def on_return(self, t, sid):
        if self.pending.pop(sid, None) is not None:
            self.n["deferred_expired"] += 1


class PressureAware(TimingRule):
    """Offload (or drop) a stalled session only when other sessions will need the memory before
    it returns. `demand` = bytes of the other sessions' NEXT chains not already resident, for
    sessions that are active now or return before this one (their returns are known to the
    orchestrator in the same way this session's is)."""

    def __init__(self, k: float = 2.0, jit: bool = True, action: str = "offload"):
        super().__init__()
        if action not in ("offload", "cheapest"):
            raise ValueError(action)
        self.k, self.jit, self.action = k, jit, action
        self.name = f"pressure-aware({action},x{k:g}{',jit' if jit else ''})"

    def on_stall_start(self, t, sid, gap, ordinal):
        eng = self.eng
        t_return = t + gap
        demand = 0.0
        for other, ret in eng.known_returns(t).items():
            if other == sid or ret is None:
                continue
            if ret == "active" or ret < t_return:
                demand += eng.next_chain_missing_fast_bytes(other)
        free = eng.free_fast_bytes(t)
        if demand <= free:
            self.n["retained_no_pressure"] += 1
            return
        nbytes, up, down = self._round_trip(sid)
        if nbytes <= 0:
            self.n["nothing_resident"] += 1
            return
        amortised = gap >= self.k * (up + down)
        if self.action == "offload":
            if amortised:
                self._offload(t, sid, self.jit, t_return)
            else:
                self.n["retained_short"] += 1
            return
        chain = eng.cache.last_chain.get(sid) or ()
        tokens = eng.cache.chain_blocks_in(chain, eng.fast) * eng.tpb
        recompute = eng.recompute_estimate_s(tokens)
        reload = eng.reload_estimate_s(nbytes, t)
        if recompute <= reload or not amortised:
            self._drop(t, sid)
            self.n["chose_drop"] += 1
        else:
            self._offload(t, sid, self.jit, t_return)
            self.n["chose_offload"] += 1


class DropIfRecomputeCheaper(TimingRule):
    def __init__(self, threshold_s: float = 60.0, jit: bool = True):
        super().__init__()
        self.threshold_s, self.jit = threshold_s, jit
        self.name = f"drop-or-offload({threshold_s:g}s{',jit' if jit else ''})"

    def on_stall_start(self, t, sid, gap, ordinal):
        if gap < self.threshold_s:
            self.n["skipped_short"] += 1
            return
        eng = self.eng
        nbytes, up, down = self._round_trip(sid)
        if nbytes <= 0:
            self.n["nothing_resident"] += 1
            return
        chain = eng.cache.last_chain.get(sid) or ()
        tokens = eng.cache.chain_blocks_in(chain, eng.fast) * eng.tpb
        recompute = eng.recompute_estimate_s(tokens)
        reload = eng.reload_estimate_s(nbytes, t)
        if recompute <= reload:
            self._drop(t, sid)
            self.n["chose_drop"] += 1
        else:
            self._offload(t, sid, self.jit, t + gap)
            self.n["chose_offload"] += 1


DECISIONS = ("retain", "drop", "offload", "offload_jit", "offload_late_jit")


class ExplicitSchedule(TimingRule):
    """Decision table (sid, stall ordinal) -> one of DECISIONS; anything absent is `retain`.
    `late_frac` places the delayed offload at stall start + late_frac x stall."""

    def __init__(self, table: dict | None = None, late_frac: float = 0.5, name: str = "schedule"):
        super().__init__()
        self.table = dict(table or {})
        self.late_frac = late_frac
        self.name = name
        for d in self.table.values():
            if d not in DECISIONS:
                raise ValueError(d)

    def on_stall_start(self, t, sid, gap, ordinal):
        d = self.table.get((sid, ordinal), "retain")
        self.n[d] += 1
        t_return = t + gap
        if d == "drop":
            self._drop(t, sid)
        elif d == "offload":
            self._offload(t, sid, False, t_return)
        elif d == "offload_jit":
            self._offload(t, sid, True, t_return)
        elif d == "offload_late_jit":
            self.eng.schedule_timer(t + self.late_frac * gap, self._late, sid, t_return)

    def _late(self, t, sid, t_return):
        if self.eng.sessions[sid].state != "stalled":
            return
        self._offload(t, sid, True, t_return)


RULES = {
    "retain": lambda: Retain(),
    "offload_now_60": lambda: OffloadImmediate(60.0),
    "offload_now_300": lambda: OffloadImmediate(300.0),
    "offload_now_300_jit": lambda: OffloadImmediate(300.0, jit=True),
    "offload_amort": lambda: OffloadAmortised(2.0, jit=True),
    "offload_amort_nopf": lambda: OffloadAmortised(2.0, jit=False),
    "offload_idle": lambda: OffloadWhenLinkIdle(2.0, jit=True),
    "pressure_offload": lambda: PressureAware(2.0, jit=True, action="offload"),
    "pressure_cheapest": lambda: PressureAware(2.0, jit=True, action="cheapest"),
    "drop_or_offload": lambda: DropIfRecomputeCheaper(60.0, jit=True),
    "jit_prefetch": lambda: PrefetchKnownReturn(backlog_aware=False),
    "jit_prefetch_backlog": lambda: PrefetchKnownReturn(backlog_aware=True),
}


class PrefetchKnownReturn(TimingRule):
    """No proactive offload. For EVERY stall, arm a just-in-time prefetch at the declared return
    minus the fetch time of whatever of the session's KV is then on the server -- however it got
    there (a lazy write-back forced by another session's insert, or nothing at all, in which case
    the timer is a no-op). `backlog_aware=True` adds the down-link's committed backlog at arming
    time to the lead, so a prefetch behind other sessions' traffic is issued earlier.
    E5 (2026-10-28): the "bring it back in time" half of lazy write-back."""

    def __init__(self, backlog_aware: bool = False, slack: float = 1.0):
        super().__init__()
        self.backlog_aware, self.slack = backlog_aware, slack
        self.name = f"jit-prefetch({'backlog-aware' if backlog_aware else 'unloaded'}{'' if slack == 1.0 else f',x{slack:g}'})"

    def on_stall_start(self, t, sid, gap, ordinal):
        eng = self.eng
        chain = eng.cache.last_chain.get(sid) or ()
        nbytes = len(chain) * eng.bb                     # worst case: the whole chain is away by then
        _up, down = eng.round_trip_s(nbytes)
        lead = down * self.slack
        if self.backlog_aware:
            lead += eng.stack.link_backlog("down", t)
        if lead <= 0 or gap <= 0:
            return
        self.n["armed"] += 1
        eng.schedule_timer(max(t, t + gap - lead), self._prefetch, sid)
