"""EdgeKV's manager: vLLM's tiering manager with the design's decisions in place of write-through.

Tiers: GPU (vLLM's own prefix cache) -> CPU staging (vLLM's CPU offload tier, evicted by
DeclaredNeedCachePolicy) -> server (LinkShapedFsTier behind the emulated link).

What changes versus TieringOffloadingManager (vLLM 0.33, tiering/manager.py):
  complete_store      no cascade to the server; a GPU->CPU store stays in staging ("retain")
  on_request_finished = tool-call start: record the declared return, run the stall gate
                        (gates.stall_decision); proactive mode may cascade now ("offload")
  on_schedule_end     + headroom pass = lazy write-back: when the staging tier is about to
                        evict, the chunks the policy would take are written back if the loaded
                        round trip beats re-prefill, released if the server copy is valid,
                        otherwise dropped (gates.victim_action)
                      + JIT timers: at t_return - F(n) promote the session's server copies
                        back into staging (gates.jit_time), re-checked against the fetch gate
  on_new_request      = tool return: if the loaded fetch of what is on the server would take
                        longer than re-prefill, the request loads from no tier (recompute)
Everything is logged to decisions.jsonl (vllm_ext.decisions) and counted for /metrics.
"""
from __future__ import annotations

import json
import pathlib
import time
from collections import Counter
from collections.abc import Collection

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext, TierFilter
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

from . import gates
from .costs import CostTables
from .decisions import DecisionLog
from .link_tier import LinkShapedFsTier
from .sessions import ACTIVE, FINISHED, STALLED, SessionRegistry, SessionState, get_registry, parse_params

logger = init_logger(__name__)

NO_TIERS = TierFilter(matchers=())


class EdgeKVOffloadingManager(TieringOffloadingManager):
    """Constructed by EdgeKVOffloadingSpec with the parent's arguments, then `configure`d."""

    def configure(self, cfg: dict, costs: CostTables, log: DecisionLog, clock=time.monotonic) -> None:
        self.cfg = cfg
        self.placement_profile = cfg.get("placement_profile", "edgekv")
        self.fetch_profile = cfg.get("fetch_profile", "edgekv")
        if self.placement_profile not in ("stock", "edgekv") or self.fetch_profile not in ("stock", "edgekv"):
            raise ValueError("placement_profile/fetch_profile must each be 'stock' or 'edgekv'")
        self.placement_enabled = self.placement_profile == "edgekv"
        self.fetch_enabled = self.fetch_profile == "edgekv"
        self.mode = cfg.get("mode", "lazy")
        if self.mode not in ("lazy", "proactive"):
            raise ValueError(f"edgekv mode {self.mode!r}")
        self.headroom = int(cfg.get("headroom_chunks", 64))
        self.jit_slack = float(cfg.get("jit_slack", 1.0))
        self.jit_enabled = self.fetch_enabled and bool(cfg.get("jit", True))
        self.costs = costs
        self.log = log
        self.clock = clock
        self.reg: SessionRegistry = get_registry()
        # the server tier: LinkShapedFsTier (files behind the emulated link) or RemoteKVTier (the blob service over
        # TCP) -- anything with the manager-facing surface the gates and the run record read
        needed = ("backlog_s", "broken", "last_results", "job_keys", "forget_job", "counters", "write_counters",
                  "submit_store", "consecutive_failures")
        tier0 = self.secondary_tiers[0] if self.secondary_tiers else None
        missing = [a for a in needed if not hasattr(tier0, a)]
        if tier0 is None or missing:
            raise TypeError(f"EdgeKVOffloadingManager needs secondary_tiers[0] to be a server tier "
                            f"(LinkShapedFsTier / RemoteKVTier); got {type(tier0).__name__} missing {missing}")
        self.tier: LinkShapedFsTier = tier0        # typed as the fs tier for the editor; RemoteKVTier matches the surface
        self.policy = self.primary_tier._policy
        self.policy.clock = clock
        if hasattr(self.policy, "pool"):
            self.policy.pool = int(cfg.get("sample_pool", 256))
        self._ctx: dict[str, ReqContext] = {}            # sid -> last real request's context
        self._our_jobs: dict[int, tuple[str, str]] = {}  # job_id -> (sid, "up"|"down")
        self._stock_store_jobs: dict[int, str] = {}
        self._stock_keys: dict[str, set[OffloadKey]] = {}
        self._jit_pending: dict[str, tuple[ReqContext, list[OffloadKey]]] = {}
        # headroom pass bookkeeping: a drop/release verdict is logged once per chunk (the policy
        # evicts it in its own time), and the pass runs only when the free count moved or 100 ms
        # passed -- while a JIT timer is armed the engine steps every ~1 ms (smoke 15408195 logged
        # 210k identical "drop" lines in 130 s).
        self._decided: dict[OffloadKey, str] = {}
        self._last_pass = (-1, float("-inf"))              # (free chunks, time)
        self._pending_wb: dict[str, set[OffloadKey]] = {}  # sid -> chunks held for a write-back not yet started
        # last thing that happened to a chunk, for the `return` record's first hole (grid 15446657:
        # 10/71 returns had a head chunk that was neither resident nor on the server, with no verdict logged)
        self._key_last: dict[OffloadKey, str] = {}
        self.counters: Counter = Counter()
        if self.placement_enabled and hasattr(self.policy, "hold"):
            self.policy.verdict = self._verdict
        logger.info("EdgeKV manager configured: placement=%s fetch=%s mode=%s link=%s K=%s headroom=%d chunks, chunk=%d B",
                    self.placement_profile, self.fetch_profile, self.mode, costs.link_profile, costs.K,
                    self.headroom, costs.kv_bytes_per_chunk)

    # --- helpers ------------------------------------------------------------------------------
    def _now(self) -> float:
        return self.clock()

    def _ready(self, key: OffloadKey) -> bool:
        c = self.policy.get(key)
        return c is not None and c.is_ready

    def _in_staging(self, key: OffloadKey) -> bool:
        return self.policy.get(key) is not None

    def _free_chunks(self) -> int:
        return self.primary_tier._get_num_free_chunks()

    def _backlogs(self) -> tuple[float, float]:
        return self.tier.backlog_s("up"), self.tier.backlog_s("down")

    def _server_ok(self) -> bool:
        return not self.tier.broken

    def _note(self, keys, what: str) -> None:
        for k in keys:
            self._key_last[k] = what
        if len(self._key_last) > 200_000:
            self._key_last = {k: v for k, v in self._key_last.items() if self._in_staging(k)}

    def _inflight_up_keys(self, st: SessionState) -> set:
        return {k for ks in st.inflight_up.values() for k in ks}

    def _session_of(self, key: OffloadKey) -> SessionState | None:
        """The session a victim chunk is judged for. Candidates are the policy's holders of the chunk
        and every session whose recorded prefix contains it (fix (j): the two sets differ when a
        session's requests hit the shared chunk on the GPU). Among the LIVE candidates, one that is
        preserving this stall wins over an unmarked one, which wins over a drop-marked one -- a
        session's "recompute is cheaper for me" must not delete a chunk another live session is keeping
        -- and ties go to the earliest need (the key the policy ordered by). A chunk no live session
        wants is judged for a finished holder ("session finished" -> drop), or as an orphan."""
        sids = set(self.policy.holders.get(key, ())) if hasattr(self.policy, "holders") else set()
        sids |= self.reg.owners_of(key)
        if not sids:
            return None
        now = self._now()
        states = [self.reg.sessions[s] for s in sids if s in self.reg.sessions]
        live = [st for st in states if st.state in (ACTIVE, STALLED)]
        if live:
            return min(live, key=lambda st: (not st.preserve_marked, st.drop_marked, self.reg.need_at(st.sid, now)))
        return states[0] if states else None

    def _cancel_holds(self, st: SessionState) -> None:
        """A session just became drop-marked: holds taken for its write-back are released and those
        chunks are decided DROP (fix (i): 15719910 s3/2 held 262 chunks, then dropped the prefix,
        and wrote the 262 back anyway). Write-backs already in flight cannot be cancelled; they land
        as (unneeded) server copies."""
        want = self._pending_wb.pop(st.sid, set())
        if want:
            self.policy.hold.difference_update(want)
            for k in want:
                self._decided[k] = gates.DROP
            self._note(want, "hold_cancelled")
            self.log.log("hold_cancelled", st.sid, st.ordinal, chunks=len(want),
                         nbytes=len(want) * self.costs.kv_bytes_per_chunk, reason="session drop-marked")
            self.counters["hold_cancelled"] += 1

    # --- tool return ------------------------------------------------------------------------
    def on_new_request(self, req_context: ReqContext, *, exclude_tier_idx: int | None = None):
        ctx = super().on_new_request(req_context, exclude_tier_idx=exclude_tier_idx)
        p = parse_params(req_context.kv_transfer_params)
        if p is None or p["jit"]:
            return ctx
        now = self._now()
        if p["declare"]:
            # The agent-side declaration channel (edgekv_client.DeclarationSink): a one-token control request
            # carrying the wait that follows the session's last request. It is NOT a request of the session:
            # it loads from no tier, leaves the recorded prefix, the ordinal and the stall marks alone, and
            # only moves the declared return -- then the stall gate and the JIT timer are re-evaluated.
            req_context.load_tier_filter = NO_TIERS
            st, applied = self.reg.declare(p["session_id"], p["declared_s"], now)
            self.log.log("declare", st.sid, st.ordinal, chunks=len(st.keys), reason="applied" if applied else "kept for request end",
                         declared_s=p["declared_s"], t_return=st.t_return, state=st.state)
            self.counters["declare"] += 1
            if applied and st.state != FINISHED:
                self._apply_stall_gate(st, now)
            elif applied:
                self.log.log("session_end", st.sid, st.ordinal, chunks=len(st.keys), reason="declared: no further request")
                self.counters["session_end"] += 1
            return ctx
        st = self.reg.on_request_start(req_context.kv_transfer_params, now, req_context.req_id)
        if st is None:
            return ctx
        self._ctx[st.sid] = req_context
        self._jit_pending.pop(st.sid, None)
        if st.keys and self.fetch_enabled:
            # where the previous request's chunks are at return time, by prefix position; the first
            # hole is what bounds the prefix-cache hit (the lookup walks from chunk 0 to the first MISS)
            where = []
            for k in st.keys:
                if self._ready(k):
                    where.append("ready")
                elif self._in_staging(k):
                    where.append("pending")
                elif k in st.server_keys:
                    where.append("server")
                else:
                    where.append("gone")
            first_gone = next((i for i, w in enumerate(where) if w == "gone"), len(where))
            first_gone_last = self._key_last.get(st.keys[first_gone], "never stored") if first_gone < len(where) else None
            self.log.log("return", st.sid, st.ordinal, chunks=len(st.keys), reason="chunk placement at return",
                         ready=where.count("ready"), pending=where.count("pending"), server=where.count("server"),
                         gone=where.count("gone"), first_gone=first_gone, first_gone_last=first_gone_last,
                         jit_fired=st.jit_fired)
        if not self.fetch_enabled:
            return ctx
        on_server = [k for k in st.keys if k in st.server_keys and not self._in_staging(k)]
        if on_server:
            _up, down = self._backlogs()
            ok, est = gates.fetch_allowed(len(on_server), self.costs, backlog_down_s=down)
            if ok:
                self.log.log("fetch_on_return", st.sid, st.ordinal, chunks=len(on_server),
                             nbytes=len(on_server) * self.costs.kv_bytes_per_chunk, reason="loaded fetch < recompute", **est)
                self.counters["fetch_on_return"] += 1
            else:
                req_context.load_tier_filter = NO_TIERS
                self.log.log("recompute_on_return", st.sid, st.ordinal, chunks=len(on_server),
                             nbytes=len(on_server) * self.costs.kv_bytes_per_chunk, reason="loaded fetch >= recompute", **est)
                self.counters["recompute_on_return"] += 1
        return ctx

    # --- GPU -> staging store completes: retain (no write-through) ----------------------------
    def complete_store(self, keys: Collection[OffloadKey], req_context: ReqContext, success: bool = True) -> None:
        if not self.placement_enabled:
            before = set(self._jobs)
            super().complete_store(keys, req_context, success)
            p = parse_params(req_context.kv_transfer_params)
            if success and p is not None:
                sid = p["session_id"]
                self._stock_keys.setdefault(sid, set()).update(keys)
                self.reg.set_keys(sid, sorted(self._stock_keys[sid],
                                              key=lambda k: req_context.get_offload_key_position(k)
                                              if req_context.get_offload_key_position(k) is not None else 2**63))
                for job_id in set(self._jobs) - before:
                    self._stock_store_jobs[job_id] = sid
                    st = self.reg.sessions.get(sid)
                    if st is not None:
                        st.inflight_up[job_id] = list(self.tier.job_keys(job_id))
            return
        self.primary_tier.complete_store(keys, req_context, success)
        for k in keys:
            self._decided.pop(k, None)                        # a fresh copy gets a fresh verdict
        self._note(keys, "stored" if success else "store_to_staging_failed")
        state = self._req_state.get(req_context.req_id)
        if state is not None:
            assert state.pending_primary_stores > 0
            state.pending_primary_stores -= 1
            self._maybe_finalize_request(req_context.req_id)

    # --- tool-call start ----------------------------------------------------------------------
    def on_request_finished(self, req_context: ReqContext, *, exclude_tier_idx: int | None = None) -> None:
        super().on_request_finished(req_context, exclude_tier_idx=exclude_tier_idx)
        p = parse_params(req_context.kv_transfer_params)
        if p is None or p["jit"] or p["declare"]:
            return
        now = self._now()
        st = self.reg.on_request_finished(p["session_id"], None, now)     # keys were recorded by the policy
        if not self.placement_enabled:
            self._arm_jit(st)
            return
        if st.state == FINISHED:
            self.log.log("session_end", st.sid, st.ordinal, chunks=len(st.keys), reason="final request")
            self.counters["session_end"] += 1
            return
        self._apply_stall_gate(st, now)

    def _apply_stall_gate(self, st: SessionState, now: float) -> None:
        """Tool-call start (or a later declaration of its duration): the design's retain / offload /
        drop decision for the stalled session, then the JIT timer."""
        if not self.placement_enabled:
            self._arm_jit(st)
            return
        up, down = self._backlogs()
        d = gates.stall_decision(st, self.reg, self.costs, mode=self.mode, now=now, resident=self.policy.chunks,
                                 free_chunks=self._free_chunks(), backlog_up_s=up, backlog_down_s=down,
                                 server_available=self._server_ok())
        est = dict(d.estimates)
        est.setdefault("declared_s", st.declared_s)
        self.log.log(d.action, st.sid, st.ordinal, chunks=d.n_chunks, nbytes=d.n_chunks * self.costs.kv_bytes_per_chunk,
                     reason=d.reason, t_return=st.t_return, **est)
        self.counters[d.action] += 1
        if d.action == gates.OFFLOAD:
            st.offload_wanted = True
            self._try_offload(st)
        elif d.action == gates.DROP_MARK:
            st.drop_marked = True        # the policy will evict it unaided; nothing is written back
            self._cancel_holds(st)       # incl. holds taken while the request was still running
        self._arm_jit(st)

    # --- write-back ---------------------------------------------------------------------------
    def _writeback(self, st: SessionState, keys: list[OffloadKey], why: str) -> int:
        ctx = self._ctx.get(st.sid)
        if ctx is None or not keys:
            return 0
        job = self.create_store_job(keys, ctx, 0)          # pins the chunks until the copy lands
        self.tier.submit_store(job)
        st.inflight_up[job.job_id] = list(keys)
        st.writebacks += 1
        self._note(keys, "writeback_submitted")
        self._our_jobs[job.job_id] = (st.sid, "up")
        self.log.log("writeback", st.sid, st.ordinal, chunks=len(keys), nbytes=len(keys) * self.costs.kv_bytes_per_chunk,
                     reason=why, job=job.job_id, backlog_up_s=self.tier.backlog_s("up"))
        self.counters["writeback"] += 1
        return len(keys)

    def _try_offload(self, st: SessionState) -> None:
        """Proactive offload of everything of this session that is ready in staging and not yet on
        (or on its way to) the server; chunks still landing from the GPU are picked up next step."""
        if not self._server_ok():
            st.offload_wanted = False
            return
        inflight = self._inflight_up_keys(st)
        keys = [k for k in st.keys if k not in st.server_keys and k not in inflight and self._ready(k)]
        if keys:
            self._writeback(st, keys, "offload_now")
        pending = [k for k in st.keys if k not in st.server_keys and k not in inflight and self._in_staging(k) and not self._ready(k)]
        st.offload_wanted = bool(pending)

    def _judge(self, keys: list[OffloadKey], *, start_writebacks: bool) -> set[OffloadKey]:
        """The verdict on chunks about to leave staging, per session and for the whole prefix
        (gates.victim_action). Returns the chunks to hold back for a write-back; starts those
        write-backs now (headroom pass, called from on_schedule_end) or leaves them for
        _flush_writebacks (called from inside the policy's evict(), i.e. inside prepare_store)."""
        up, down = self._backlogs()
        by_session: dict[str | None, list[OffloadKey]] = {}
        for k in keys:
            if k in self._decided:
                continue
            st = self._session_of(k)
            if st is not None and k in self._inflight_up_keys(st):
                continue                                     # already on its way: the job pins it
            by_session.setdefault(st.sid if st else None, []).append(k)
        held: set[OffloadKey] = set()
        for sid, ks in by_session.items():
            st = self.reg.sessions.get(sid) if sid else None
            live = st is not None and st.state in (ACTIVE, STALLED) and self._server_ok()
            if live and st.drop_marked:
                d = gates.Decision(gates.DROP, "drop-marked (stall start, or earlier prefix verdict this stall)", len(ks))
            elif live and st.preserve_marked:
                # fix (i): the whole-prefix verdict was WRITEBACK earlier this stall; a later batch of the
                # same prefix is not re-priced (15719910 s3/2: 262 chunks held, then a 31-chunk batch priced
                # under a backlog spike said DROP, and the 262 were written back and fetched for nothing)
                want_n = sum(1 for k in ks if k not in st.server_keys)
                d = (gates.Decision(gates.WRITEBACK, "preserve-marked (earlier prefix verdict this stall)", want_n)
                     if want_n else gates.Decision(gates.RELEASE, "server copy already valid", len(ks)))
            else:
                # fix (k): while the session's request is running, the recorded prefix is the previous
                # request's; price the prefix the request is building (its prompt, in chunks)
                hint = (st.n_tokens // self.costs.chunk_tokens) if st is not None and st.state == ACTIVE else None
                d = gates.victim_action(st, ks, self.costs, backlog_up_s=up, backlog_down_s=down,
                                        server_available=self._server_ok(), prefix_hint=hint)
                if d.action == gates.WRITEBACK and st.state == STALLED:
                    # fix (m), 2026-11-17 (15764211 s3/2): the prefix cache stops at the first hole, so a
                    # write-back of chunks BEHIND a chunk that already left staging without a server copy
                    # (dropped by an earlier verdict, e.g. under a backlog spike) buys nothing: 262 chunks
                    # were written back and fetched for a return that hit 0. Head gone -> drop the rest.
                    gone = self._head_gone(st, ks)
                    if gone:
                        d = gates.Decision(gates.DROP, f"head gone: {gone} chunk(s) ahead of these have no copy anywhere we can see",
                                           len(ks), {**d.estimates, "head_gone": gone, "whole_prefix": True})
                # The prefix is the unit: its first verdict in a stall is THE verdict for the stall (fixes
                # (e), (i)). Not while ACTIVE (fix (k): 15719911 s1/2 -- a DROP priced on the stale 6-chunk
                # prefix during the next request's prefill was marked and survived into the stall, where it
                # overrode the stall gate's own "preserve" and evicted all 737 chunks unwritten).
                if st is not None and st.state == STALLED and d.estimates.get("whole_prefix"):
                    if d.action == gates.DROP:
                        st.drop_marked = True
                        self._cancel_holds(st)
                    elif d.action == gates.WRITEBACK:
                        st.preserve_marked = True
            if d.action == gates.WRITEBACK and st is not None:
                want = [k for k in ks if k not in st.server_keys]
                held.update(want)
                self._pending_wb.setdefault(st.sid, set()).update(want)
                self.log.log("hold", st.sid, st.ordinal, chunks=len(want), nbytes=len(want) * self.costs.kv_bytes_per_chunk,
                             reason=d.reason, **d.estimates)
                self.counters["hold"] += 1
                continue
            if d.action in (gates.DROP, gates.RELEASE):      # the policy evicts; we don't re-judge the chunk
                for k in ks:
                    self._decided[k] = d.action
            self._note(ks, f"verdict:{d.action}")
            self.log.log(d.action, sid, st.ordinal if st else None, chunks=d.n_chunks,
                         nbytes=d.n_chunks * self.costs.kv_bytes_per_chunk, reason=d.reason, **d.estimates)
            self.counters[d.action] += 1
        if start_writebacks:
            self._flush_writebacks()
        return held

    def _head_gone(self, st: SessionState, ks: list[OffloadKey]) -> int:
        """How many chunks ahead of `ks` in the session's prefix are in neither staging nor on the server
        nor on their way there. (A chunk can still sit in the GPU cache -- the manager cannot see that
        tier -- so this is a lower bound on the usable prefix, and the event is logged for the audit.)"""
        if not st.keys:
            return 0
        pos = {k: i for i, k in enumerate(st.keys)}
        idx = [pos[k] for k in ks if k in pos]
        if not idx:
            return 0
        inflight = self._inflight_up_keys(st)
        return sum(1 for k in st.keys[:min(idx)]
                   if k not in st.server_keys and k not in inflight and not self._in_staging(k))

    def _usable_prefix(self, st: SessionState) -> list[OffloadKey]:
        """The prefix up to its first hole (same visibility caveat as _head_gone)."""
        inflight = self._inflight_up_keys(st)
        out = []
        for k in st.keys:
            if k in st.server_keys or k in inflight or self._in_staging(k):
                out.append(k)
            else:
                break
        return out

    def _verdict(self, keys: list[OffloadKey]) -> set[OffloadKey]:
        """policy.evict() asks: which of these must not go yet?"""
        return self._judge(keys, start_writebacks=False)

    def _flush_writebacks(self) -> None:
        """Start the write-backs the verdicts asked for (chunks ready in staging, not yet on the
        server, not already in flight). Chunks still landing from the GPU stay pending; chunks that
        meanwhile left staging or reached the server are released from the hold."""
        for sid in list(self._pending_wb):
            st = self.reg.sessions.get(sid)
            want = self._pending_wb[sid]
            if st is None:
                self.policy.hold.difference_update(want)
                del self._pending_wb[sid]
                continue
            if st.drop_marked:                              # decided since the hold was taken (fix (i))
                self._cancel_holds(st)
                continue
            inflight = self._inflight_up_keys(st)
            gone = {k for k in want if not self._in_staging(k) or k in st.server_keys}
            self.policy.hold.difference_update(gone)
            want.difference_update(gone)
            ready = [k for k in want if k not in inflight and self._ready(k)]
            if ready:
                self._writeback(st, ready, "write-back before eviction")
                want.difference_update(ready)       # the job pins them; the hold ends when it lands
            if not want:
                del self._pending_wb[sid]

    def _write_ahead_chunks(self) -> int:
        """How much staging to keep free: the configured headroom, or the chunks the running
        requests are about to store (their prompts, chunked), capped at half the staging tier."""
        burst = sum(st.n_tokens // self.costs.chunk_tokens for st in self.reg.sessions.values() if st.state == ACTIVE)
        cap = max(self.headroom, getattr(self.primary_tier, "_num_chunks", 2 * burst) // 2)
        return min(max(self.headroom, burst), cap)

    def _maintain_headroom(self) -> None:
        """Write-ahead: judge the chunks the policy would evict next and start their write-backs
        before the store burst that will evict them arrives (the verdict hook inside evict() is
        the safety net: it holds chunks whose copy has not landed yet)."""
        free = self._free_chunks()
        headroom = self._write_ahead_chunks()
        if free >= headroom:
            self._flush_writebacks()
            return
        now = self._now()
        if free == self._last_pass[0] and now - self._last_pass[1] < 0.1:
            self._flush_writebacks()
            return
        self._last_pass = (free, now)
        if len(self._decided) > 8 * self.headroom:           # forget verdicts on chunks already evicted
            self._decided = {k: v for k, v in self._decided.items() if self._in_staging(k)}
        victims = self.policy.peek_victims(headroom - free)
        if victims:
            held = self._judge(victims, start_writebacks=False)
            self.policy.hold.update(held)
        self._flush_writebacks()

    # --- JIT fetch ----------------------------------------------------------------------------
    def _arm_jit(self, st: SessionState) -> None:
        if not self.jit_enabled or not st.stalled:
            return
        n = len(st.server_keys | self._inflight_up_keys(st))
        # fix (n): the tier's observed real rate floors the fetch time (15764211 s6/4, s3/5: the fetch
        # priced at the link's 5 GB/s took 0.8 s at the disk's 2.5 GB/s and landed at the return)
        floor = self._io_floor_bps("down")
        t = gates.jit_time(st, n, self.costs, now=self._now(), backlog_down_s=self.tier.backlog_s("down"), slack=self.jit_slack,
                           io_floor_bps=floor)
        if t is None:
            st.jit_at = None
            return
        if st.jit_at is None or abs(t - st.jit_at) > 1e-6:
            st.jit_at = t
            st.jit_lead_s = st.t_return - t if st.t_return is not None else None
            self.log.log("jit_armed", st.sid, st.ordinal, chunks=n, reason="t_return - max(F(n), bytes/io_floor) - backlog", at=t,
                         lead_s=st.jit_lead_s, io_floor_bps=(round(floor) if floor else None))
            self.counters["jit_armed"] += 1

    def _io_floor_bps(self, direction: str) -> float | None:
        f = getattr(self.tier, "io_rate_bps", None)
        return f(direction) if callable(f) else None

    def _fire_timers(self) -> None:
        now = self._now()
        for st in self.reg.armed():
            if st.jit_at is None or st.jit_at > now:
                continue
            st.jit_at = None
            if not st.stalled:
                self.log.log("jit_skipped", st.sid, st.ordinal, reason="session no longer stalled")
                self.counters["jit_skipped"] += 1
                continue
            if not self._server_ok():
                self.log.log("jit_skipped", st.sid, st.ordinal, reason="server tier unavailable")
                self.counters["jit_skipped"] += 1
                continue
            usable = self._usable_prefix(st)
            keys = [k for k in usable if k in st.server_keys and not self._in_staging(k)]
            behind = sum(1 for k in st.keys[len(usable):] if k in st.server_keys and not self._in_staging(k))
            if behind:
                # fix (m): server copies behind the first hole are not fetched ahead of time (the prefix
                # cache will not reach them); the return's own lookup still can, if the hole is on the GPU
                self.log.log("jit_truncated", st.sid, st.ordinal, chunks=behind, reason="server copies behind the first hole",
                             hole_at=len(usable), fetched=len(keys))
                self.counters["jit_truncated"] += 1
            if not keys:
                self.log.log("jit_skipped", st.sid, st.ordinal, reason="nothing on the server to fetch" if not behind
                             else "prefix head gone: nothing ahead of the first hole to fetch")
                self.counters["jit_skipped"] += 1
                continue
            down = self.tier.backlog_s("down")
            ok, est = gates.fetch_allowed(len(keys), self.costs, backlog_down_s=down)
            # Only EdgeKV placement holds eviction candidates for pending write-back.
            held = len(self.policy.hold) if self.placement_enabled else 0
            admit = self._free_chunks() + self.primary_tier._num_evictable_cache_chunks - held
            if not ok or admit < len(keys):
                self.log.log("jit_skipped", st.sid, st.ordinal, chunks=len(keys),
                             reason="loaded fetch >= recompute" if not ok else "no staging space", admit=admit, **est)
                self.counters["jit_skipped"] += 1
                continue
            ctx = ReqContext(req_id=f"jit:{st.sid}:{st.ordinal}:{int(now)}",
                             kv_transfer_params={"session_id": st.sid, "jit": True})
            TieringOffloadingManager.on_new_request(self, ctx)
            self._jit_pending[st.sid] = (ctx, keys)
            st.jit_fired += 1
            self.log.log("jit_fired", st.sid, st.ordinal, chunks=len(keys), nbytes=len(keys) * self.costs.kv_bytes_per_chunk,
                         reason="t_fetch reached", **est)
            self.counters["jit_fired"] += 1
        self._drive_jit_lookups()

    def _drive_jit_lookups(self) -> None:
        """A promotion is started by lookup(); the fs tier answers RETRY until its async lookup
        resolves, so keep asking each step until every key is pending, present or missing."""
        for sid in list(self._jit_pending):
            ctx, keys = self._jit_pending[sid]
            st = self.reg.sessions.get(sid)
            if st is None or not st.stalled:
                # the session is back (or gone): its own request looks up what is left
                if keys:
                    self.log.log("jit_abandoned", sid, st.ordinal if st else None, chunks=len(keys), reason="session returned")
                    self.counters["jit_abandoned"] += 1
                del self._jit_pending[sid]
                TieringOffloadingManager.on_request_finished(self, ctx)
                continue
            left = []
            for k in keys:
                r = self.lookup(k, ctx)
                if r is LookupResult.RETRY:
                    left.append(k)
                elif r is LookupResult.HIT_PENDING or r is LookupResult.HIT:
                    self.counters["jit_promotions"] += 1
                    self._key_last[k] = "promoted"
                elif r is LookupResult.MISS and k in st.server_keys:
                    # on the server but staging could not take it (chunks held for write-back, or
                    # busy): try again next step until the return
                    left.append(k)
                    self.counters["jit_retry"] += 1
                elif r is LookupResult.MISS:
                    self.counters["jit_miss"] += 1
            if left:
                self._jit_pending[sid] = (ctx, left)
            else:
                del self._jit_pending[sid]
                TieringOffloadingManager.on_request_finished(self, ctx)

    # --- per step -----------------------------------------------------------------------------
    def _reap_jobs(self) -> None:
        """Our write-back jobs that the parent has processed: their keys are now server copies."""
        for job_id in [j for j in self._our_jobs if j not in self._jobs]:
            sid, direction = self._our_jobs.pop(job_id)
            st = self.reg.sessions.get(sid)
            r = self.tier.last_results.pop(job_id, None)
            keys = st.inflight_up.pop(job_id, []) if st is not None else []
            if st is None:
                continue
            if r is not None and r.success:
                st.server_keys.update(keys)
                self._note(keys, "on_server")
                self.log.log("job_done", sid, st.ordinal, chunks=len(keys), nbytes=len(keys) * self.costs.kv_bytes_per_chunk,
                             reason=direction, job=job_id, transfer_s=r.transfer_time)
            else:
                # A failed write-back must not be judged again this stall: with the hold released and
                # no server copy, the headroom pass re-priced the same chunks WRITEBACK every 100 ms
                # (grid 15446673: 21,254 failed jobs after the server root vanished). The prefix is the
                # unit, so the whole session is drop-marked until its next request.
                for k in keys:
                    self._decided[k] = gates.DROP
                self._note(keys, "store_failed")
                st.drop_marked = True
                st.preserve_marked = False
                self._cancel_holds(st)
                self.log.log("job_failed", sid, st.ordinal, chunks=len(keys), job=job_id,
                             reason=f"{direction}: transfer failed; session drop-marked for this stall",
                             consecutive_failures=self.tier.consecutive_failures, breaker_open=self.tier.broken)
                self.counters["job_failed"] += 1
                if self.tier.broken and not self.counters["breaker_open"]:
                    logger.warning("EdgeKV: link tier breaker open after %d consecutive failed jobs; "
                                   "dropping instead of writing back until a job succeeds", self.tier.consecutive_failures)
                self.counters["breaker_open"] = int(self.tier.broken)
            self.policy.hold.difference_update(keys)         # copy landed (or failed): the chunk may go
            self.tier.forget_job(job_id)
            if st.stalled:
                self._arm_jit(st)
        for job_id in [j for j in self._stock_store_jobs if j not in self._jobs]:
            sid = self._stock_store_jobs.pop(job_id)
            st = self.reg.sessions.get(sid)
            r = self.tier.last_results.pop(job_id, None)
            keys = self.tier.job_keys(job_id)
            if st is None:
                self.tier.forget_job(job_id)
                continue
            if r is not None and r.success:
                st.server_keys.update(keys)
                st.inflight_up.pop(job_id, None)
                self._arm_jit(st)
            else:
                st.inflight_up.pop(job_id, None)
            self.tier.forget_job(job_id)
        # promotions (server -> staging) are the parent's jobs; log them once they have left its table
        for job_id in [j for j in list(self.tier.last_results) if j not in self._our_jobs and j not in self._jobs]:
            r = self.tier.last_results.get(job_id)
            keys = self.tier.job_keys(job_id)
            st = self._session_of(keys[0]) if keys else None
            if r is not None and r.success:
                self.log.log("job_done", st.sid if st else None, st.ordinal if st else None, chunks=len(keys),
                             nbytes=len(keys) * self.costs.kv_bytes_per_chunk, reason="down", job=job_id,
                             transfer_s=r.transfer_time)
                self.counters["promotion_done"] += 1
            else:
                self.log.log("job_failed", st.sid if st else None, st.ordinal if st else None, chunks=len(keys),
                             reason="down", job=job_id)
                self.counters["job_failed"] += 1
            self.tier.forget_job(job_id)

    def on_schedule_end(self, context) -> None:
        if self.placement_enabled:
            with_pending = [st for st in self.reg.sessions.values() if st.offload_wanted]
            for st in with_pending:
                self._try_offload(st)
        if self.fetch_enabled:
            self._fire_timers()                       # before the parent flushes promotions this step
        super().on_schedule_end(context)
        self._reap_jobs()
        if self.placement_enabled:
            self._maintain_headroom()
        self.log.flush()
        self._snapshot_counters()

    def _snapshot_counters(self, force: bool = False) -> None:
        """Write edgekv_counters.json / link_counters.json every 10 s: the engine core is torn
        down in abort mode (smoke 15408195: `[shutdown] EngineCore: start mode=abort timeout=0s`)
        and shutdown() did not run, so an end-of-run write alone loses everything."""
        now = self._now()
        if not force and now - getattr(self, "_last_snapshot", float("-inf")) < 10.0:
            return
        self._last_snapshot = now
        p = self.cfg.get("log_dir")
        if not p:
            return
        try:
            pathlib.Path(p, "edgekv_counters.json").write_text(json.dumps(self.edgekv_counters(), indent=1))
            self.tier.write_counters()
        except Exception:        # never let bookkeeping break a scheduler step
            logger.exception("edgekv counters not written")

    def has_pending_work(self) -> bool:
        return (super().has_pending_work() or bool(self._jit_pending) or bool(self._our_jobs)
                or any(st.jit_at is not None for st in self.reg.sessions.values()))

    def get_stats(self):
        return super().get_stats()

    def edgekv_counters(self) -> dict:
        d = dict(self.counters)
        d.update({"policy_evicted_by_need": getattr(self.policy, "n_evicted_by_need", None),
                  "policy_evicted_orphans": getattr(self.policy, "n_evicted_orphans", None),
                  "policy_held": getattr(self.policy, "n_held", None),
                  "policy_store_refused": getattr(self.policy, "n_refused", None),
                  "policy_verdict_rounds_max": getattr(self.policy, "n_verdict_rounds_max", None),
                  "held_now": len(getattr(self.policy, "hold", ()))})
        d["link"] = self.tier.counters()
        return d

    def shutdown(self) -> None:
        self._snapshot_counters(force=True)
        self.log.close()
        super().shutdown()
