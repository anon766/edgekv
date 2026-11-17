"""edgekv.vllm_ext against the real vLLM 0.33 offloading classes, without a GPU.

Run in the vllm env on a compute node:
    srun -A gts-ag117 -q embers -p cpu-small -c 2 --mem=16G -t 20 \
        env EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src $VLLM_ENV/bin/python -B -m pytest tests/vllm_ext -q
The scheduler-side objects (CPU staging tier = a SharedOffloadRegion mmap, server tier = files
under tmp_path, policy, manager) are built by EdgeKVOffloadingSpec exactly as vllm serve would;
only the GPU<->CPU worker copies are absent, so stores are "completed" by calling
complete_store as the connector would after the worker reported them.
"""
from __future__ import annotations

import json
import os
import pathlib
import time

import pytest

vllm = pytest.importorskip("vllm")
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

from edgekv.vllm_ext import gates as gates_mod
from edgekv.vllm_ext import sessions as sess_mod
from edgekv.vllm_ext.policy import DeclaredNeedCachePolicy
from edgekv.vllm_ext.spec import EdgeKVOffloadingSpec

KV_PER_BLOCK = 4096          # bytes per 16-token GPU block (tiny, so the mmap is small)
BLOCKS_PER_CHUNK = 4         # 64-token chunks


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _config(tmp_path, n_chunks, link="lan_10g", mode="lazy", K=1.0, extra=None, tier_extra=None, remote_port=None):
    chunk_bytes = KV_PER_BLOCK * BLOCKS_PER_CHUNK
    if remote_port is not None:                   # the server tier is the blob service (edgekv.kvserver) over TCP
        tier = {"type": "RemoteKVTier", "module_path": "edgekv.vllm_ext.remote_tier", "host": "127.0.0.1", "port": remote_port,
                "link_profile": link, "K": K, "n_read_threads": 2, "n_write_threads": 2, "connect_timeout_s": 1.0,
                "counters_path": str(tmp_path / "link_counters.json")}
    else:
        tier = {"type": "LinkShapedFsTier", "module_path": "edgekv.vllm_ext.link_tier",
                "root_dir": str(tmp_path / "server"), "link_profile": link, "K": K,
                "n_read_threads": 2, "n_write_threads": 2,
                "counters_path": str(tmp_path / "link_counters.json")}
    ec = {"spec_name": "EdgeKVOffloadingSpec", "spec_module_path": "edgekv.vllm_ext.spec",
          "cpu_bytes_to_use": n_chunks * chunk_bytes, "block_size": 16 * BLOCKS_PER_CHUNK,
          "eviction_policy": "DeclaredNeedCachePolicy", "cache_policy_module_path": "edgekv.vllm_ext.policy",
          "tier_poll_interval_s": 0,              # no poll thread: the test drives steps itself
          "secondary_tiers": [tier],
          "edgekv": {"mode": mode, "calibration": "pace_gpu", "model": "qwen2.5-7b", "device": "server_gpu",
                     "link_profile": link, "K": K, "headroom_chunks": 4, "jit_slack": 1.0,
                     "log_dir": str(tmp_path)}}
    if extra:
        ec["edgekv"].update(extra)
    if tier_extra:
        ec["secondary_tiers"][0].update(tier_extra)
    return OffloadingConfig(
        groups=(OffloadingGroupConfig(tokens_per_block=16, layer_names=("l0",), group_id=0),),
        worker_kv_bytes_per_block=KV_PER_BLOCK, enable_kv_cache_events=False, extra_config=ec,
        engine_id=f"edgekv-test-{os.getpid()}-{time.time_ns()}",
        model=OffloadingModelConfig(name="qwen-test", dtype="float16", max_model_len=4096),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=BLOCKS_PER_CHUNK),
        parallel=OffloadingParallelConfig(rank=0, world_size=1, tp_size=1, pp_size=1, pcp_size=1, dcp_size=1,
                                          data_parallel_index=0, data_parallel_size=1, data_parallel_rank_local=None,
                                          is_parallelism_agnostic=True))


def _key(sid: str, i: int):
    return make_offload_key((f"{sid}:{i:06d}".encode().ljust(32, b"\0"))[:32], 0)


def _ctx(sid, ordinal, declared, keys=(), final=False, wave=None, req_id=None):
    ctx = ReqContext(req_id=req_id or f"{sid}-{ordinal}",
                     kv_transfer_params={"session_id": sid, "ordinal": ordinal, "declared_duration_s": declared,
                                         "final": final, "launch_wave": wave, "n_tokens": 64 * len(keys)})
    for i, k in enumerate(keys):
        ctx.set_offload_key_position(k, 64 * (i + 1))
    return ctx


class Harness:
    """Drives the manager the way OffloadingConnectorScheduler does, one step at a time."""

    def __init__(self, tmp_path, n_chunks, **kw):
        sess_mod.reset_registry()
        self.clock = FakeClock()
        self.spec = EdgeKVOffloadingSpec(_config(tmp_path, n_chunks, **kw))
        self.mgr = self.spec.get_manager()
        self.mgr.clock = self.clock
        self.mgr.policy.clock = self.clock
        self.mgr.log.clock = self.clock
        self.tier = self.mgr.tier
        self.tier.sched.set_clock(self.clock)
        self.tmp = tmp_path

    def request(self, sid, ordinal, keys, declared, final=False, wave=None):
        """A request arrives, computes, stores its chunks into staging, finishes (= tool call starts)."""
        ctx = _ctx(sid, ordinal, declared, keys, final, wave)
        self.mgr.on_new_request(ctx)
        stored = []
        for k in keys:
            if self.mgr.lookup(k, ctx) is LookupResult.HIT:
                continue
            out = self.mgr.prepare_store([k], ctx)
            if out is None:
                continue                                     # staging full and nothing evictable
            if out.keys_to_store:
                self.mgr.complete_store(out.keys_to_store, ctx, True)
                stored.extend(out.keys_to_store)
        self.mgr.on_request_finished(ctx)
        self.step()
        return ctx, stored

    def step(self, dt=0.0, n=1):
        for _ in range(n):
            self.clock.t += dt
            with self.mgr.lock:
                self.mgr.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))

    def settle(self):
        """Let the fs thread pool finish real I/O (the link decides release)."""
        self.tier.drain_jobs()

    def until(self, cond, dt=0.0, steps=200, pause=0.02):
        """Step (and let the fs lookup/transfer threads run) until cond() holds."""
        for _ in range(steps):
            if cond():
                return True
            time.sleep(pause)
            self.step(dt=dt)
        return cond()

    def decisions(self):
        self.mgr.log.flush()
        p = pathlib.Path(self.tmp, "decisions.jsonl")
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []

    def events(self, sid=None):
        return [d["event"] for d in self.decisions() if sid is None or d["sid"] == sid]

    def close(self):
        try:
            self.mgr.shutdown()
        finally:
            if self.spec._scheduler_mmap is not None:
                try:
                    self.spec._scheduler_mmap.cleanup()
                except (OSError, ValueError, RuntimeError):      # already released by the manager
                    pass


@pytest.fixture
def harness(tmp_path):
    hs = []

    def make(n_chunks=16, **kw):
        h = Harness(tmp_path, n_chunks, **kw)
        hs.append(h)
        return h
    yield make
    for h in hs:
        h.close()


# --- policy alone -----------------------------------------------------------------------------
def test_policy_evicts_latest_declared_need_first(harness):
    h = harness(n_chunks=16)
    a = [_key("a", i) for i in range(4)]
    b = [_key("b", i) for i in range(4)]
    h.request("a", 0, a, declared=100.0)          # a returns at ~1100
    h.request("b", 0, b, declared=5000.0)         # b returns at ~6000
    pol: DeclaredNeedCachePolicy = h.mgr.policy
    pol.verdict = None                            # the order alone; the manager's hold is tested below
    assert pol.holders[a[0]] == {"a"} and pol.holders[b[0]] == {"b"}
    victims = pol.peek_victims(4)
    assert set(victims) == set(b)                 # b is needed latest -> evicted first
    assert h.mgr.reg.sessions["a"].keys == a      # prefix order recorded for the manager
    ev = pol.evict(2, protected=set())
    assert ev is not None and {k for k, _ in ev} <= set(b)
    assert pol.evict(100, protected=set()) is None  # atomic None when short


# --- lazy write-back + JIT on a fast link ----------------------------------------------------
def test_lazy_writeback_then_jit_fetch_before_return(harness):
    # 8 staging chunks; A fills 4, stalls for 5000 s; B fills 4 and stalls shortly; C's 4 chunks
    # force eviction: headroom pass writes A's chunks back (needed latest; 10 GbE round trip beats
    # recompute at this size? no -- 4 chunks are tiny, so make the cost say yes via recompute_scale)
    h = harness(n_chunks=8, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 4})
    a = [_key("a", i) for i in range(4)]
    b = [_key("b", i) for i in range(4)]
    c = [_key("c", i) for i in range(4)]
    h.request("a", 0, a, declared=5000.0)
    assert "retain" in h.events()                             # lazy: nothing happens at stall start
    h.request("b", 0, b, declared=50.0)
    # staging is full: the headroom pass must have written A back (victims = A, needed latest)
    assert "writeback" in h.events(), h.decisions()
    st_a = h.mgr.reg.sessions["a"]
    assert st_a.inflight_up and not st_a.server_keys
    h.settle()
    # the link has not delivered yet (fake clock): the server copy is not valid, lookups RETRY
    jit_ctx = ReqContext(req_id="probe", kv_transfer_params={"session_id": "a", "jit": True})
    assert h.tier.lookup(a[0], jit_ctx) is LookupResult.RETRY
    h.step(dt=5.0)                                            # link delivers; manager reaps
    assert st_a.server_keys == set(a) and not st_a.inflight_up
    assert "job_done" in h.events() and st_a.jit_at is not None
    # C arrives and evicts A's chunks from staging: server copy valid -> release, no second write-back
    h.request("c", 0, c, declared=50.0)
    assert h.events("a").count("writeback") == 1              # (B's chunks may be written back now: fine)
    assert any(h.mgr.policy.get(k) is None for k in a)
    # time passes to the JIT point: the fetch is initiated (promotion), then the chunks are back
    h.clock.t = st_a.jit_at + 0.01
    h.step()                                                  # fires: lookup -> RETRY (async fs lookup)
    assert "jit_fired" in h.events()
    # lookups resolve -> promotion; staging is full of B's and C's preserve-eligible chunks, which are
    # held until their own write-backs land (the clock must advance for the link), then the retrying
    # JIT promotion gets its space
    assert h.until(lambda: not h.mgr._jit_pending, dt=1.0), h.mgr.edgekv_counters()
    h.settle()
    h.step(dt=10.0, n=2)                                      # link delivers the download
    assert h.until(lambda: all(h.mgr.policy.get(k) is not None and h.mgr.policy.get(k).is_ready for k in a), dt=1.0), \
        [(h.mgr.policy.get(k).ref_cnt if h.mgr.policy.get(k) else None) for k in a]
    assert h.mgr.policy.holders[a[0]] == {"a"}               # reserved for A until it returns
    # A returns: everything is a staging HIT
    ctx = _ctx("a", 1, 100.0, a)
    h.mgr.on_new_request(ctx)
    assert all(h.mgr.lookup(k, ctx) is LookupResult.HIT for k in a)
    counters = h.tier.counters()
    assert counters["jobs"]["down"] == 1 and counters["jobs"]["up"] >= 1
    assert counters["bytes"]["down"] == 4 * h.mgr.costs.kv_bytes_per_chunk


# --- recompute wins on the campus link ------------------------------------------------------
def test_campus_link_drops_instead_of_writing_back(harness):
    h = harness(n_chunks=8, link="campus_wan_phoenix")
    a = [_key("a", i) for i in range(4)]
    b = [_key("b", i) for i in range(4)]
    c = [_key("c", i) for i in range(4)]
    h.request("a", 0, a, declared=5000.0)
    h.request("b", 0, b, declared=50.0)
    h.request("c", 0, c, declared=50.0)
    ev = h.events()
    assert "drop" in ev and "writeback" not in ev
    assert h.tier.counters()["jobs"] == {"up": 0, "down": 0}
    # A returns with its head gone: the return record names what last happened to the first hole
    h.mgr.on_new_request(_ctx("a", 1, 100.0, a))
    ret = [d for d in h.decisions() if d["event"] == "return" and d["sid"] == "a"][-1]
    assert ret["gone"] > 0 and ret["first_gone_last"] == "verdict:drop", ret


def test_prefix_drop_verdict_sticks_for_the_rest_of_the_stall(harness, monkeypatch):
    """smoke3 15431391, s4/3: a transient down-link backlog made the whole-prefix verdict DROP for
    363 chunks; 200 ms later 41 other chunks of the same prefix were priced afresh, written back
    and JIT-fetched for nothing (the head was gone). One prefix DROP marks the session for the
    rest of this stall; the next request resets it."""
    h = harness(n_chunks=16, link="lan_10g")
    a = [_key("a", i) for i in range(8)]
    h.request("a", 0, a, declared=50.0)
    st = h.mgr.reg.sessions["a"]
    calls = []
    real = gates_mod.victim_action

    def forced(st_, keys, costs, **kw):
        calls.append(len(keys))
        d = real(st_, keys, costs, **kw)
        return gates_mod.Decision(gates_mod.DROP, "forced: transient backlog", len(keys),
                                  {**d.estimates, "prefix_chunks": len(st_.keys)})
    monkeypatch.setattr(gates_mod, "victim_action", forced)
    assert h.mgr._judge(a[:4], start_writebacks=False) == set()
    assert st.drop_marked
    assert h.mgr._judge(a[4:], start_writebacks=False) == set()
    assert calls == [4]                                   # the second batch was not priced again
    reasons = [d["reason"] for d in h.decisions() if d["event"] == "drop" and d["sid"] == "a"]
    assert len(reasons) == 2 and "earlier prefix verdict" in reasons[1]
    h.request("a", 1, a, declared=50.0)
    assert not st.drop_marked                             # a new request starts a new epoch


# --- proactive mode offloads at stall start under pressure ----------------------------------
def test_proactive_offload_now_and_fetch_gate_on_return(harness):
    h = harness(n_chunks=8, link="lan_10g", mode="proactive", extra={"recompute_scale": 1e6})
    a = [_key("a", i) for i in range(4)]
    b = [_key("b", i) for i in range(4)]
    h.request("b", 0, b, declared=50.0)                       # B active/soon back: demand
    st_b = h.mgr.reg.sessions["b"]
    st_b.keys = b + [_key("b", 9), _key("b", 10), _key("b", 11), _key("b", 12), _key("b", 13)]  # B's next chain needs more
    h.request("a", 0, a, declared=5000.0)
    assert "offload" in h.events(), h.decisions()
    assert h.mgr.reg.sessions["a"].inflight_up
    h.settle(); h.step(dt=5.0)
    assert h.mgr.reg.sessions["a"].server_keys == set(a)
    # D fills staging: A's chunks (needed latest, server copy valid) are released, not written again
    d = [_key("d", i) for i in range(8)]
    h.request("d", 0, d, declared=50.0)
    assert all(h.mgr.policy.get(k) is None for k in a) and h.events("a").count("writeback") == 1
    # on return with a loaded down-link the fetch gate sends the request to no tier (recompute)
    from edgekv.vllm_ext.manager import NO_TIERS
    h.mgr.costs.recompute_scale = 1.0                         # real prefill cost again: 4 chunks re-prefill in ~20 ms
    h.tier.sched.down.reserve(10**9)                          # seconds of backlog ahead of any fetch
    ctx = _ctx("a", 1, 100.0, a)
    h.mgr.on_new_request(ctx)
    assert ctx.load_tier_filter is NO_TIERS and "recompute_on_return" in h.events()
    assert all(h.mgr.lookup(k, ctx) is LookupResult.MISS for k in a)
    h.mgr.on_request_finished(ctx)


def test_first_stall_after_launch_bypass(harness):
    h = harness(n_chunks=16, link="lan_10g", mode="lazy", extra={"recompute_scale": 1e6})
    a = [_key("a", i) for i in range(4)]
    b = [_key("b", i) for i in range(4)]
    ctx_b = _ctx("b", 0, 1000.0, b, wave=0)
    h.mgr.on_new_request(ctx_b)                               # launched together with A
    h.request("a", 0, a, declared=1000.0, wave=0)
    assert "offload" in h.events(), h.decisions()             # straight to the cost test
    h.mgr.on_request_finished(ctx_b)


# --- a store burst larger than the headroom: the verdict inside evict() --------------------------
def test_burst_eviction_holds_preserve_eligible_chunks_until_the_copy_lands(harness):
    """Smoke2 15416255: a 600-chunk store evicted past the headroom pass and took a session's head
    while its tail was being written back. Now evict() asks the manager: chunks of a
    preserve-eligible prefix are held (store refused, counted) until their write-back has landed,
    then released; nothing of the prefix is lost."""
    h = harness(n_chunks=8, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 1})
    a = [_key("a", i) for i in range(4)]
    b = [_key("b", i) for i in range(8)]
    h.request("a", 0, a, declared=5000.0)
    pol: DeclaredNeedCachePolicy = h.mgr.policy
    # B stores all 8 chunks in one burst: 4 must be evicted, all candidates are A's preserve-eligible prefix
    ctx_b = _ctx("b", 0, 50.0, b)
    h.mgr.on_new_request(ctx_b)
    assert h.mgr.prepare_store(b, ctx_b) is None               # refused: A is held for write-back
    assert pol.n_refused == 1 and pol.hold == set(a) and "hold" in h.events("a")
    assert all(pol.get(k) is not None for k in a)              # nothing of A left staging
    h.step()                                                   # on_schedule_end starts the held write-back
    st_a = h.mgr.reg.sessions["a"]
    assert "writeback" in h.events("a") and st_a.inflight_up
    h.settle()
    h.step(dt=5.0)                                             # link delivers -> server copy valid, hold released
    assert st_a.server_keys == set(a) and not pol.hold
    out = h.mgr.prepare_store(b, ctx_b)                        # now A's chunks may go (release)
    assert out is not None and len(out.keys_to_store) == 8
    h.mgr.complete_store(out.keys_to_store, ctx_b, True)
    h.step()
    assert all(pol.get(k) is None for k in a) and all(pol.get(k) is not None for k in b)
    assert "release" in h.events("a") and h.events("a").count("writeback") == 1
    # the chunks are on the server, not gone: a return would fetch, not recompute
    h.mgr.on_request_finished(ctx_b)
    ctx_a = _ctx("a", 1, 100.0, a)
    h.mgr.on_new_request(ctx_a)
    ret = [d for d in h.decisions() if d["event"] == "return" and d["sid"] == "a"][-1]
    assert ret["server"] == 4 and ret["gone"] == 0


# --- fix (g): nothing leaves staging unjudged, however many verdict rounds that takes -------------
def test_eviction_never_takes_an_unjudged_chunk_after_many_hold_rounds(harness):
    """Grid 15446657 / validation 15709394 (2026-11-16): lazy mode's under-placed returns were bounded
    by a mid-prefix hole whose chunk had been stored in staging and never judged (`first_gone_last`
    = "stored"). evict() asked the manager about the n latest-need candidates, held the
    preserve-eligible ones, drew replacements and asked again -- but gave up after 8 rounds and
    evicted whatever was ranked. Here n = 1 and ten stalled sessions each hold one preserve-eligible
    chunk ranked ahead of the one droppable chunk, so the old loop hit its cap and evicted an
    unjudged chunk that had no server copy."""
    h = harness(n_chunks=12, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 1})
    pol: DeclaredNeedCachePolicy = h.mgr.policy
    judged: list = []
    real = pol.verdict

    def recording_verdict(keys):
        judged.extend(keys)
        return real(keys)
    pol.verdict = recording_verdict

    def stall(sid, keys, declared):          # request -> store -> finish, without an on_schedule_end
        ctx = _ctx(sid, 0, declared, keys)
        h.mgr.on_new_request(ctx)
        for k in keys:
            out = h.mgr.prepare_store([k], ctx)
            assert out is not None and list(out.keys_to_store) == [k]
            h.mgr.complete_store([k], ctx, True)
        h.mgr.on_request_finished(ctx)

    z = [_key("z", i) for i in range(2)]
    stall("z", z, declared=100.0)                     # needed soonest -> ranked last
    h.mgr.reg.sessions["z"].drop_marked = True        # ... and droppable: its verdict is DROP, not a hold
    hk = {f"h{i}": _key(f"h{i}", 0) for i in range(10)}
    for sid, k in hk.items():
        stall(sid, [k], declared=5000.0)              # needed latest -> candidates first; all preserve-eligible
    assert pol.evictable_count() == 12 and h.mgr._free_chunks() == 0
    b = [_key("b", 0)]
    ctx_b = _ctx("b", 0, 50.0, b)
    h.mgr.on_new_request(ctx_b)
    out = h.mgr.prepare_store(b, ctx_b)               # one chunk must go: ten holds, then z's verdict
    assert out is not None and list(out.keys_to_store) == b
    gone = [k for k in z if pol.get(k) is None]
    assert len(gone) == 1 and gone[0] in judged       # the chunk that left was priced (DROP)
    held = set(hk.values())
    assert pol.hold == held and all(pol.get(k) is not None for k in held)   # nothing unjudged left staging
    assert pol.n_verdict_rounds_max >= 11 and pol.n_refused == 0           # past the old cap of 8
    assert len([k for k in judged if k in held]) == 10


# --- fix (f): a failed write-back is not retried, and the breaker turns write-backs into drops ----
def test_failed_writeback_is_not_retried_and_breaker_opens(harness):
    """Grid 15446671-77 (2026-11-14): the server root vanished mid-run (embers preemption removed the
    job's /tmp); every store failed, the hold was released, and the headroom pass re-priced the same
    chunks WRITEBACK every 100 ms -- 21,254 failed jobs in one cell, TiB of phantom "bytes up"."""
    import shutil
    h = harness(n_chunks=8, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 4},
                tier_extra={"break_after": 2})
    a = [_key("a", i) for i in range(4)]
    b = [_key("b", i) for i in range(4)]
    c = [_key("c", i) for i in range(4)]
    d = [_key("d", i) for i in range(4)]
    h.request("a", 0, a, declared=5000.0)
    # the server tier's root is gone: replace the directory by a file so that neither the chunk
    # writes nor a makedirs() can succeed (rmtree alone is undone by the tier's own mkdir)
    shutil.rmtree(h.tmp / "server")
    (h.tmp / "server").write_text("")
    h.request("b", 0, b, declared=4000.0)                      # pressure: A is written back ...
    assert h.events("a").count("writeback") == 1
    h.settle(); h.step(dt=5.0)                                 # ... and the store fails at link time
    st_a = h.mgr.reg.sessions["a"]
    assert "job_failed" in h.events("a") and not st_a.server_keys and st_a.drop_marked
    # ten more headroom passes (100 ms apart): no second write-back of A's chunks
    h.step(dt=0.2, n=10)
    assert h.events("a").count("writeback") == 1, h.events("a")
    cnt = h.tier.counters()
    assert cnt["failed_jobs"]["up"] == 1 and cnt["completed_bytes"]["up"] == 0 and cnt["bytes"]["up"] > 0
    assert not h.tier.broken                                   # break_after=2: one failure is not a verdict on the tier
    # B's chunks are the next victims: one more failed write-back opens the breaker ...
    h.request("c", 0, c, declared=3000.0)
    h.settle()
    assert h.until(lambda: h.tier.counters()["failed_jobs"]["up"] >= 2, dt=1.0), h.tier.counters()
    assert h.tier.broken
    # ... after which eviction drops instead of writing back, and the stall gate drop-marks
    h.request("d", 0, d, declared=2000.0)
    ev = h.decisions()
    reasons = {e["reason"] for e in ev if e["event"] in ("drop", "drop_mark")}
    assert any("server tier unavailable" in r for r in reasons), reasons
    assert sum(1 for e in ev if e["event"] == "writeback") == 2
    assert h.tier.counters()["broken"] is True


# --- fixes (i), (j), (k): the whole-prefix verdict's lifecycle (ekv4 cells 15719910/15719911/15732713) ----------
def test_whole_prefix_writeback_verdict_sticks_for_the_stall(harness, monkeypatch):
    """Fix (i), 15719910 s3/2: 262 chunks of a prefix were held for write-back, then a 31-chunk batch of
    the same prefix was priced under an upload-backlog spike, said DROP and drop-marked the session;
    the 262 were written back and JIT-fetched for nothing. The first whole-prefix verdict of a stall is
    the verdict: later batches are not re-priced."""
    h = harness(n_chunks=16, link="lan_10g", extra={"recompute_scale": 1e6})
    a = [_key("a", i) for i in range(8)]
    h.request("a", 0, a, declared=5000.0)
    st = h.mgr.reg.sessions["a"]
    assert h.mgr._judge(a[:4], start_writebacks=False) == set(a[:4])          # preserve-eligible: held
    assert st.preserve_marked and not st.drop_marked
    calls = []
    real = gates_mod.victim_action

    def spiking(st_, keys, costs, **kw):                                      # the backlog spike says DROP now
        calls.append(len(keys))
        d = real(st_, keys, costs, **kw)
        return gates_mod.Decision(gates_mod.DROP, "forced: transient backlog", len(keys), d.estimates)
    monkeypatch.setattr(gates_mod, "victim_action", spiking)
    assert h.mgr._judge(a[4:], start_writebacks=False) == set(a[4:])          # still held, not priced
    assert calls == [] and not st.drop_marked and h.mgr._pending_wb["a"] == set(a)
    assert "drop" not in h.events("a") and h.events("a").count("hold") == 2
    h.request("a", 1, a, declared=50.0)
    assert not st.preserve_marked                                             # the next request resets it


def _stall_no_step(h, sid, ordinal, keys, declared):
    """request -> store -> finish, without an on_schedule_end (no headroom pass, no write-back starts)."""
    ctx = _ctx(sid, ordinal, declared, keys)
    h.mgr.on_new_request(ctx)
    for k in keys:
        if h.mgr.lookup(k, ctx) is LookupResult.HIT:
            continue
        out = h.mgr.prepare_store([k], ctx)
        assert out is not None and list(out.keys_to_store) == [k]
        h.mgr.complete_store([k], ctx, True)
    h.mgr.on_request_finished(ctx)
    return ctx


def test_drop_mark_cancels_holds_taken_earlier(harness, monkeypatch):
    """Fix (i), second half: holds taken for a session (here while its request was still running) are
    released, and the chunks decided DROP, when the stall gate then drop-marks the session -- instead
    of being written back to a server copy nobody will fetch."""
    h = harness(n_chunks=2, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 1})
    pol: DeclaredNeedCachePolicy = h.mgr.policy
    a0 = [_key("a", i) for i in range(2)]
    _stall_no_step(h, "a", 0, a0, declared=1000.0)            # A's first request: stores 2 (staging full), stalls
    st = h.mgr.reg.sessions["a"]
    # A's next request arrives (ACTIVE) and its own new chunks force the old ones out: held for write-back
    a1 = a0 + [_key("a", 2), _key("a", 3)]
    ctx_a1 = _ctx("a", 1, 1000.0, a1)
    h.mgr.on_new_request(ctx_a1)
    assert h.mgr.prepare_store([a1[2]], ctx_a1) is None       # refused: A's chunks are held
    assert pol.hold == set(a0) and h.mgr._pending_wb["a"] == set(a0)
    assert not st.preserve_marked and not st.drop_marked      # no stall-scoped mark while ACTIVE
    # the stall gate at A's finish says drop
    monkeypatch.setattr(gates_mod, "stall_decision",
                        lambda st_, reg, costs, **kw: gates_mod.Decision(gates_mod.DROP_MARK, "forced", 2))
    h.mgr.on_request_finished(ctx_a1)
    assert st.drop_marked and "drop_mark" in h.events("a")
    assert "a" not in h.mgr._pending_wb and not (pol.hold & set(a0))
    assert all(h.mgr._decided.get(k) == gates_mod.DROP for k in a0)
    assert "hold_cancelled" in h.events("a") and "writeback" not in h.events("a")
    h.step()                                                  # the flush has nothing left to start
    assert "writeback" not in h.events("a")


def test_active_request_is_priced_on_its_current_prompt_and_never_drop_marked(harness, monkeypatch):
    """Fix (k), 15719911 s1/2: while s1's 47k-token request was prefilling, its 6 old chunks were evicted
    and the verdict priced a 6-chunk prefix (R = 11 ms) under a backlog -> DROP; the stale prefix counted
    as "whole", so the sticky mark was set during the request and survived into the stall, overriding the
    stall gate's own "preserve" for all 737 chunks. Now an ACTIVE session is priced on the prompt it is
    building, and no stall-scoped mark is set until it stalls."""
    h = harness(n_chunks=2, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 1})
    a0 = [_key("a", i) for i in range(2)]
    _stall_no_step(h, "a", 0, a0, declared=50.0)              # staging holds exactly A's 2 chunks
    st = h.mgr.reg.sessions["a"]
    seen = {}
    real = gates_mod.victim_action

    def recording(st_, keys, costs, **kw):
        seen["prefix_hint"] = kw.get("prefix_hint")
        d = real(st_, keys, costs, **kw)
        seen["decision"] = d
        return d
    monkeypatch.setattr(gates_mod, "victim_action", recording)
    a1 = a0 + [_key("a", i) for i in range(2, 40)]            # the next request: 40 chunks (2560 tokens)
    ctx_a1 = _ctx("a", 1, 50.0, a1)
    h.mgr.on_new_request(ctx_a1)
    assert st.state == sess_mod.ACTIVE and st.keys == a0       # the registry still has the old prefix
    assert h.mgr.prepare_store([a1[2]], ctx_a1) is None       # A's old chunks are the only victims: judged
    assert seen["prefix_hint"] == 40 and seen["decision"].estimates["prefix_chunks"] == 40
    assert seen["decision"].action == gates_mod.WRITEBACK and seen["decision"].estimates["whole_prefix"]
    assert not st.preserve_marked and not st.drop_marked      # nothing stall-scoped while ACTIVE
    # the same eviction with a verdict that says DROP: decided per chunk, still no mark on the session
    h.mgr.policy.hold.clear(); h.mgr._pending_wb.clear(); h.mgr._decided.clear()
    monkeypatch.setattr(gates_mod, "victim_action",
                        lambda st_, keys, costs, **kw: gates_mod.Decision(gates_mod.DROP, "forced", len(keys),
                                                                           {"prefix_chunks": 40, "whole_prefix": True}))
    out = h.mgr.prepare_store([a1[2]], ctx_a1)
    assert out is not None and not st.drop_marked
    h.mgr.on_request_finished(ctx_a1)


def test_shared_chunk_is_judged_for_its_live_holder_not_the_finished_one(harness):
    """Fix (j), 15732713 s6/5 (and 15719910 s7/7, s3/5, s7/8): `similar`-pool sessions share prefix chunks.
    A session whose requests hit the shared chunks on the GPU is in the registry's prefix but not in the
    staging policy's holder set, so the chunk was judged as the other session's and dropped as "session
    finished" while the live session was holding that same prefix (64 chunks, TTFT 2.09 s)."""
    h = harness(n_chunks=8, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 1})
    pol: DeclaredNeedCachePolicy = h.mgr.policy
    shared = [_key("p", i) for i in range(4)]
    h.request("a", 0, shared, declared=50.0)                  # A stores the shared prefix
    ctx_b = _ctx("b", 0, 5000.0, shared)                      # B's request reuses it: lookup HIT -> load
    h.mgr.on_new_request(ctx_b)
    assert all(h.mgr.lookup(k, ctx_b) is LookupResult.HIT for k in shared)
    h.mgr.prepare_load(shared, ctx_b)
    h.mgr.complete_load(shared, ctx_b)
    h.mgr.on_request_finished(ctx_b)
    h.step()
    for k in shared:
        pol.holders[k].discard("b")                           # the GPU-hit path: staging never sees B touch them
    assert all(pol.holders[k] == {"a"} for k in shared)
    assert h.mgr.reg.sessions["b"].keys == shared and all("b" in h.mgr.reg.owners_of(k) for k in shared)
    h.request("a", 1, shared, declared=None, final=True)      # A is finished; B is stalled and needs the prefix
    assert h.mgr.reg.sessions["a"].state == sess_mod.FINISHED
    c = [_key("c", i) for i in range(4)]
    ctx_c = _ctx("c", 0, 50.0, c)
    h.mgr.on_new_request(ctx_c)
    for k in c:                                               # pressure: the shared chunks are the victims
        h.mgr.prepare_store([k], ctx_c)
    h.step()
    drops = [d for d in h.decisions() if d["event"] == "drop" and d["reason"] == "session finished"]
    assert drops == [], drops                                 # not dropped as A's leftovers ...
    assert "hold" in h.events("b") or "writeback" in h.events("b")   # ... judged for B, who is preserving
    assert h.mgr.reg.sessions["b"].preserve_marked
    h.mgr.on_request_finished(ctx_c)


def test_writeback_behind_a_gone_head_is_dropped_and_jit_skips_it(harness, monkeypatch):
    """Fix (m), 15764211 s3/2: 31 head chunks of a stalled session's prefix had been dropped (a batch-priced
    verdict, see fix (l)); the remaining 262 were then judged whole -> WRITEBACK, written back (0.96 GB) and
    fetched by JIT (0.96 GB) for a return that hit nothing: the prefix cache stops at the first hole. Now a
    write-back verdict behind a gone head becomes DROP (and drop-marks the stall), and the JIT fetch never
    asks for server copies behind the first hole."""
    h = harness(n_chunks=4, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 1})
    pol: DeclaredNeedCachePolicy = h.mgr.policy
    a = [_key("a", i) for i in range(4)]
    _stall_no_step(h, "a", 0, a, declared=1000.0)             # A fills staging and stalls (preserve-eligible)
    st = h.mgr.reg.sessions["a"]
    assert st.stalled and st.keys == a
    # pressure from B evicts A's first chunk under a verdict that says DROP without the whole-prefix mark --
    # the batch-priced verdict of defect (l) -- so nothing else of A is decided yet
    monkeypatch.setattr(gates_mod, "victim_action",
                        lambda st_, keys, costs, **kw: gates_mod.Decision(gates_mod.DROP, "forced batch drop", len(keys),
                                                                           {"prefix_chunks": len(keys), "whole_prefix": False}))
    b = [_key("b", i) for i in range(3)]
    ctx_b = _ctx("b", 0, 50.0, b)
    h.mgr.on_new_request(ctx_b)
    pol.hold.update(a[1:])                                    # pin the tail so the HEAD chunk is the victim
    out = h.mgr.prepare_store([b[0]], ctx_b)
    assert out is not None and list(out.keys_to_store) == [b[0]]
    h.mgr.complete_store([b[0]], ctx_b, True)
    pol.hold.difference_update(a[1:])
    assert not st.drop_marked and not h.mgr._in_staging(a[0]) and a[0] not in st.server_keys   # the head is gone
    assert all(h.mgr._in_staging(k) for k in a[1:])
    monkeypatch.undo()                                        # the real verdict again: WRITEBACK for A's prefix
    assert gates_mod.victim_action(st, [a[1]], h.mgr.costs, backlog_up_s=0, backlog_down_s=0).action == gates_mod.WRITEBACK
    out = h.mgr.prepare_store([b[1]], ctx_b)                  # next victim: a[1], behind the hole
    assert out is not None and list(out.keys_to_store) == [b[1]]
    h.mgr.complete_store([b[1]], ctx_b, True)
    drops = [d for d in h.decisions() if d["sid"] == "a" and d["event"] == "drop" and d["reason"].startswith("head gone")]
    assert drops and drops[0]["head_gone"] == 1
    assert st.drop_marked and "a" not in h.mgr._pending_wb and not (pol.hold & set(a))
    assert "hold" not in h.events("a") and "writeback" not in h.events("a")
    h.mgr.on_request_finished(ctx_b)
    # JIT: server copies behind a hole are not fetched ahead of the return
    h.mgr.reg.on_request_start({"session_id": "a", "ordinal": 1, "declared_duration_s": 1000.0, "n_tokens": 256}, h.clock.t, "a-1")
    h.mgr.reg.on_request_finished("a", a, h.clock.t)
    st.server_keys = {a[2], a[3]}                             # copies exist behind the (still gone) head
    st.jit_at = h.clock.t - 1.0
    h.mgr._fire_timers()
    ev = [d for d in h.decisions() if d["sid"] == "a" and d["event"] in ("jit_truncated", "jit_skipped", "jit_fired")]
    assert [d["event"] for d in ev][-2:] == ["jit_truncated", "jit_skipped"], ev
    # (how many of a[2], a[3] are still in staging depends on what B's stores evicted; what matters is the hole)
    assert ev[-2]["chunks"] >= 1 and ev[-2]["hole_at"] == 0 and ev[-2]["fetched"] == 0
    assert ev[-1]["reason"].startswith("prefix head gone")


# --- the `declare` control request (edgekv_client.DeclarationSink -> plugin), 2026-11-17 ---------------------------
def _declare(sid, declared_s, n=1):
    return ReqContext(req_id=f"declare:{sid}:{n}", kv_transfer_params={"session_id": sid, "declare": True, "declared_duration_s": declared_s})


def test_declare_control_request_moves_the_return_without_touching_the_session(harness):
    """A real agent learns the tool wait only at tool start, after the request has finished; the
    DeclarationSink then sends a one-token completion with declare=true. The plugin must treat it as a
    message about the stalled session, not as its next request: no ACTIVE transition, no reset of the
    marks, no change to the recorded prefix or ordinal, no load from any tier; just a new t_return,
    the stall gate re-run and the JIT timer re-armed."""
    from edgekv.vllm_ext.manager import NO_TIERS
    h = harness(n_chunks=16, link="lan_10g", extra={"recompute_scale": 1e6})
    a = [_key("a", i) for i in range(4)]
    h.request("a", 0, a, declared=5000.0)                     # request-time guess: 5000 s
    st = h.mgr.reg.sessions["a"]
    t_stall = st.stall_start
    st.preserve_marked = True                                 # a stall-scoped mark that must survive
    h.clock.t += 10.0
    ctl = _declare("a", 60.0)
    h.mgr.on_new_request(ctl)                                 # the agent says: the tool takes 60 s
    assert ctl.load_tier_filter is NO_TIERS
    assert st.state == sess_mod.STALLED and st.t_return == t_stall + 60.0 and st.declared_s == 60.0
    assert st.keys == a and st.ordinal == 0 and st.preserve_marked and st.pending_declared_s is None
    assert h.events("a").count("retain") == 2 and "declare" in h.events("a")   # stall gate re-run (lazy: retain)
    assert h.mgr.counters["declare"] == 1
    h.mgr.on_request_finished(ctl)                            # the control request completes: nothing happens
    assert st.state == sess_mod.STALLED and st.keys == a and "session_end" not in h.events("a")
    h.mgr.on_new_request(_declare("a", None, 2))              # None = no further request
    assert st.state == sess_mod.FINISHED and "session_end" in h.events("a")


def test_declaration_during_a_running_request_is_applied_when_it_finishes(harness):
    h = harness(n_chunks=16, link="lan_10g", extra={"recompute_scale": 1e6})
    a = [_key("a", i) for i in range(4)]
    ctx = _ctx("a", 0, 50.0, a)
    h.mgr.on_new_request(ctx)                                 # ACTIVE, request-time guess 50 s
    st = h.mgr.reg.sessions["a"]
    h.mgr.on_new_request(_declare("a", 777.0))                # the declaration raced ahead of the request's end
    assert st.state == sess_mod.ACTIVE and st.pending_declared_s == 777.0 and st.t_return is None
    for k in a:
        out = h.mgr.prepare_store([k], ctx)
        h.mgr.complete_store(out.keys_to_store, ctx, True)
    h.mgr.on_request_finished(ctx)
    assert st.state == sess_mod.STALLED and st.declared_s == 777.0 and st.t_return == st.stall_start + 777.0
    assert st.pending_declared_s is None and st.keys == a


# --- the manager on the remote KV tier (edgekv.kvserver over TCP), 2026-11-17 ----------------------------------
def test_manager_writes_back_and_fetches_through_the_remote_tier(harness, tmp_path):
    from edgekv.kvserver import KVServer
    try:
        srv = KVServer("127.0.0.1", 0, capacity_bytes=64 * KV_PER_BLOCK * BLOCKS_PER_CHUNK, stats_path=str(tmp_path / "kv_stats.json"), stats_every_s=1000)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost server")
    srv.serve_in_thread()
    try:
        h = harness(n_chunks=8, link="lan_10g", extra={"recompute_scale": 1e6, "headroom_chunks": 4}, remote_port=srv.port)
        assert type(h.tier).__name__ == "RemoteKVTier"
        a = [_key("a", i) for i in range(4)]
        b = [_key("b", i) for i in range(4)]
        c = [_key("c", i) for i in range(4)]
        h.request("a", 0, a, declared=5000.0)
        h.request("b", 0, b, declared=50.0)                   # pressure: A (needed latest) is written back ...
        assert "writeback" in h.events("a"), h.decisions()
        st_a = h.mgr.reg.sessions["a"]
        h.settle()                                            # ... the bytes cross TCP now ...
        assert srv.store.snapshot()["n_keys"] == 4            # ... and the service holds them
        assert h.tier.lookup(a[0], ReqContext(req_id="probe", kv_transfer_params={"session_id": "a", "jit": True})) is LookupResult.RETRY
        h.step(dt=5.0)                                        # ... but the 10 GbE link delivers only now
        assert st_a.server_keys == set(a) and "job_done" in h.events("a") and st_a.jit_at is not None
        h.request("c", 0, c, declared=50.0)                   # A evicted: server copy valid -> release, no second write-back
        assert h.events("a").count("writeback") == 1 and any(h.mgr.policy.get(k) is None for k in a)
        h.clock.t = st_a.jit_at + 0.01
        h.step()
        assert "jit_fired" in h.events("a")
        assert h.until(lambda: not h.mgr._jit_pending, dt=1.0), h.mgr.edgekv_counters()
        h.settle(); h.step(dt=10.0, n=2)
        assert h.until(lambda: all(h.mgr.policy.get(k) is not None and h.mgr.policy.get(k).is_ready for k in a), dt=1.0)
        ctx = _ctx("a", 1, 100.0, a)
        h.mgr.on_new_request(ctx)
        assert all(h.mgr.lookup(k, ctx) is LookupResult.HIT for k in a)
        cnt = h.tier.counters()
        # B's and C's chunks are preserve-eligible too and may have been written back under pressure: up >= 1
        assert cnt["released"]["up"] >= 1 and cnt["released"]["down"] == 1 and cnt["failed_jobs"] == {"up": 0, "down": 0}
        assert cnt["server"]["hits"] == 4 and cnt["server"]["bytes_in"] >= 4 * KV_PER_BLOCK * BLOCKS_PER_CHUNK
        assert cnt["completed_bytes"]["down"] == 4 * KV_PER_BLOCK * BLOCKS_PER_CHUNK
    finally:
        srv.stop()
