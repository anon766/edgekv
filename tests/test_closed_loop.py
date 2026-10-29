"""Closed-loop engine (sim/closed_loop.py), E5 2026-10-28: sessions interact through the shared
link, the device memory and one GPU; a request's delay moves its session's later requests.
Toy traces on the 10 Mb/s link (1.25 MB/s; one 3.67 MB block ~ 2.94 s), as test_cost_model_v2."""
import math

from edgekv.sim.closed_loop import (ClosedLoopEngine, LinkServer, Req, nominal_order,
                                    sessions_from_events)
from edgekv.sim.cost import load_link
from edgekv.sim.engine import Engine
from edgekv.sim.policies.lru_leaf import LRULeafDemote, LRULeafDrop
from edgekv.sim.policies.timing import ExplicitSchedule, OffloadImmediate, Retain
from edgekv.sim.tiers import LinkQueue
from test_cost_model_v2 import BB, BS, KVB, _calib, _no_local_stack

A, B, C = 1, 2, 3
BLK_S = BB / (10e6 / 8)          # serialisation of one block on constrained_10m


def _reqs(sid, chains, api=1.0, gaps=()):
    out = []
    for k, ch in enumerate(chains):
        gap = gaps[k] if k < len(gaps) else None
        out.append(Req(sid, k, tuple(ch), len(ch) * BS, api, gap))
    return out


def _run(sessions, arrivals, stack=None, policy=None, timing=None, gpu="none", disc="fifo", **kw):
    st = stack if stack is not None else _no_local_stack(nblocks=400)
    kw.setdefault("response_model", "max")      # gpu_queue's convention; "add" is exercised below
    eng = ClosedLoopEngine(sessions, arrivals, st, policy or LRULeafDrop(), BS, KVB, _calib(),
                           gpu=gpu, link_discipline=disc, timing=timing, **kw)
    return eng.run(), eng


def _recs(res, sid):
    return [r for r in res.per_request if r["sid"] == sid]


def test_single_session_arrival_is_response_end_plus_gap():
    a = tuple(range(1, 21))
    sess = {A: _reqs(A, [a, a + (21,), a + (21, 22)], api=1.0, gaps=[300.0, 50.0])}
    res, _ = _run(sess, {A: 0.0})
    r = _recs(res, A)
    assert len(r) == 3
    for k in range(2):
        assert math.isclose(r[k + 1]["t_arrive"], r[k]["response_end_t"] + sess[A][k].gap_s)
        assert math.isclose(r[k]["response_end_t"], r[k]["prefill_start_t"] + max(r[k]["service_s"], 1.0))
    s = res.per_session[0]
    assert math.isclose(s["completion_s"], r[-1]["response_end_t"] - r[0]["t_arrive"])
    assert math.isclose(s["added_delay_s"], s["completion_s"] - (3 * 1.0 + 350.0))


def test_offload_delays_own_return_and_shifts_later_arrivals():
    """A offloads 200 blocks at stall start (upload ~588 s), returns after 300 s and must wait
    for its own data to land and come back: its third arrival moves later by that wait."""
    a = tuple(range(1, 201))
    sess = {A: _reqs(A, [a, a + (201,), a + (201, 202)], api=1.0, gaps=[300.0, 10.0])}
    base, _ = _run(sess, {A: 0.0}, timing=Retain())
    off, _ = _run(sess, {A: 0.0}, timing=OffloadImmediate(0.0))
    rb, ro = _recs(base, A), _recs(off, A)
    assert rb[1]["fetch_wait_s"] == 0.0 and ro[1]["fetch_wait_s"] > 200.0
    assert ro[1]["wait_avail_s"] > 0.0 or ro[1]["wait_self_s"] > 0.0      # waits on its own upload
    shift = ro[1]["response_end_t"] - rb[1]["response_end_t"]
    assert shift > 200.0
    assert math.isclose(ro[2]["t_arrive"] - rb[2]["t_arrive"], shift)
    assert off.per_session[0]["added_delay_s"] > base.per_session[0]["added_delay_s"] + 200.0


def test_one_sessions_offload_changes_anothers_fetch_wait():
    """Both sessions offload at their first stall. A returns first and its 200-block demand fetch
    occupies the down link; B's 50-block fetch, issued 20 s later, queues behind it. Take A's
    offload away and B's fetch waits for nobody."""
    a, b = tuple(range(1, 201)), tuple(range(1001, 1051))
    sess = {A: _reqs(A, [a, a + (201,)], gaps=[900.0]),
            B: _reqs(B, [b, b + (1051,)], gaps=[920.0])}
    both, _ = _run(sess, {A: 0.0, B: 0.0}, timing=ExplicitSchedule({(A, 0): "offload", (B, 0): "offload"}))
    only_b, _ = _run(sess, {A: 0.0, B: 0.0}, timing=ExplicitSchedule({(B, 0): "offload"}))
    rb_both, rb_only = _recs(both, B)[1], _recs(only_b, B)[1]
    assert rb_both["wait_other_s"] > 400.0
    assert rb_only["wait_other_s"] == 0.0
    assert rb_both["fetch_wait_s"] > rb_only["fetch_wait_s"] + 400.0
    assert both.congestion["down_demand_wait_other_s"] > 400.0 > only_b.congestion["down_demand_wait_other_s"]


def test_fifo_link_server_reproduces_linkqueue_for_demand_traffic():
    link = load_link("constrained_10m")
    q, s = LinkQueue(link), LinkServer(link, "fifo")
    seq = [(125e6, "up", 0.0, 0.0, "A"), (125e6, "up", 10.0, 0.0, "B"), (1.0, "up", 10.0, 0.0, "A"),
           (5e6, "down", 50.0, 80.0, "A"), (3e6, "down", 51.0, 0.0, "B")]
    for nb, d, t, nbf, o in seq:
        assert q.reserve(nb, d, t, nbf, owner=o) == s.reserve(nb, d, t, nbf, owner=o)
        assert (q.last_wait_self, q.last_wait_other, q.last_wait_avail) == (s.last_wait_self, s.last_wait_other, s.last_wait_avail)
    assert len(s.transfers) == len(seq) and all(tr.cls == "demand" for tr in s.transfers)


def test_priority_discipline_puts_demand_ahead_of_queued_background():
    link = load_link("constrained_10m")
    nb = 100 * BB                                    # ~294 s on the link
    ser = link.serialisation_time(nb, "down")
    for disc in ("fifo", "priority"):
        s = LinkServer(link, disc)
        x = s.submit_background(nb, "down", 0.0, 0.0, "X")
        y = s.submit_background(nb, "down", 1.0, 0.0, "Y")
        start_d, _end = s.reserve(nb, "down", 2.0, 0.0, owner="D")
        if disc == "fifo":
            assert math.isclose(start_d, 2 * ser) and y.start_t is not None
        else:
            assert math.isclose(start_d, ser) and y.start_t is None
            d = s.transfers[-1]
            assert math.isclose(d.behind_bg_s, ser - 2.0)
            assert s.pump("down", 2 * ser) is None and math.isclose(y.start_t, 2 * ser)
        assert math.isclose(x.start_t, 0.0)


def test_background_upload_a_request_waits_on_is_promoted():
    link = load_link("constrained_10m")
    s = LinkServer(link, "priority")
    nb = 100 * BB
    ser = link.serialisation_time(nb, "up")
    x = s.submit_background(nb, "up", 0.0, 0.0, "X")          # runs 0..ser
    a = s.submit_background(nb, "up", 1.0, 0.0, "A")          # queued
    assert a.start_t is None
    s.promote_to_demand(a, 50.0)
    assert a.cls == "demand" and a.promoted_t == 50.0 and math.isclose(a.start_t, ser)
    assert math.isclose(a.behind_bg_s, ser - 50.0)
    assert x.cls == "bg"


def test_infinite_capacity_hits_match_open_loop_engine():
    """With no pressure and no proactive moves, each session's hit count cannot depend on timing,
    so the closed loop must reproduce the open-loop Engine's per-session hits."""
    a, b = tuple(range(1, 31)), tuple(range(1001, 1021))
    sess = {A: _reqs(A, [a[:10], a[:20], a, a + (31,)], api=2.0, gaps=[5.0, 1.0, 40.0]),
            B: _reqs(B, [b[:5], b, b[:10] + (9999,)], api=1.0, gaps=[3.0, 3.0])}
    arr = {A: 0.0, B: 1.0}
    ev, _idx = nominal_order(sess, arr)
    open_r = Engine(ev, _no_local_stack(nblocks=10_000), LRULeafDrop(), BS, KVB, _calib(),
                    occupancy_every=0, record_requests=True).run()
    closed_r, _ = _run(sess, arr, stack=_no_local_stack(nblocks=10_000))
    for sid in (A, B):
        oh = [r["hit_blocks"] for r in open_r.per_request if r["session"] == sid]
        ch = [r["hit_blocks"] for r in _recs(closed_r, sid)]
        assert oh == ch
    assert closed_r.hit_blocks == open_r.hit_blocks and closed_r.ref_blocks == open_r.ref_blocks
    # round trip through the event format
    s2, a2 = sessions_from_events(ev)
    assert a2 == arr and [r.gap_s for r in s2[A]] == [r.gap_s for r in sess[A]]


def test_completion_and_makespan_definitions():
    a, b = tuple(range(1, 6)), tuple(range(1001, 1004))
    sess = {A: _reqs(A, [a, a + (6,)], api=10.0, gaps=[100.0]),
            B: _reqs(B, [b, b + (1004,)], api=10.0, gaps=[20.0])}
    res, _ = _run(sess, {A: 0.0, B: 100.0}, stack=_no_local_stack(nblocks=1000))
    by = {s["sid"]: s for s in res.per_session}
    ra, rb = _recs(res, A), _recs(res, B)
    assert math.isclose(by[A]["completion_s"], ra[-1]["response_end_t"] - 0.0)
    assert math.isclose(by[B]["completion_s"], rb[-1]["response_end_t"] - 100.0)
    assert math.isclose(res.makespan_s, max(ra[-1]["response_end_t"], rb[-1]["response_end_t"]) - 0.0)
    # api >= service and nothing to fetch: no added delay at all
    assert all(abs(s["added_delay_s"]) < 1e-9 for s in res.per_session)


def test_forced_writeback_delays_prefill_start():
    """B's 4 new blocks force 4 write-backs of A's blocks across the link (LRU+demote); B's prefill
    cannot start before those bytes have left (evict_wait), as the open loop charges it."""
    sess = {A: _reqs(A, [(1, 2, 3, 4)], api=1.0), B: _reqs(B, [(11, 12, 13, 14)], api=1.0)}
    res, _ = _run(sess, {A: 0.0, B: 10.0}, stack=_no_local_stack(nblocks=4), policy=LRULeafDemote())
    rb = _recs(res, B)[0]
    assert rb["evict_wait_s"] > 4 * BLK_S - 1.0
    assert rb["prefill_start_t"] >= 10.0 + rb["evict_wait_s"] - 1e-9
    assert res.congestion["up_demand_n"] >= 1 and res.congestion["up_bytes"] == 4 * BB


def test_active_sessions_chain_stays_pinned_across_other_inserts():
    """A is mid-response (api 1000 s) with the whole 4-block device; B arrives and finds nothing
    evictable: B is blocked, A's chain is intact when A's response ends."""
    sess = {A: _reqs(A, [(1, 2, 3, 4)], api=1000.0), B: _reqs(B, [(11, 12, 13, 14)], api=1.0)}
    res, eng = _run(sess, {A: 0.0, B: 10.0}, stack=_no_local_stack(nblocks=4))
    rb = _recs(res, B)[0]
    assert rb["blocked"] is True
    assert all(eng.cache.node[b].tier == eng.fast for b in (1, 2, 3, 4))


def test_oracle_gap_equals_true_stall():
    seen = []

    class Spy(LRULeafDrop):
        def on_tool_call_start(self, cache, sid, t, expected):
            seen.append((sid, t, expected))

    a = tuple(range(1, 11))
    sess = {A: _reqs(A, [a, a + (11,), a + (11, 12)], api=1.0, gaps=[123.0, 45.0])}
    res, _ = _run(sess, {A: 0.0}, policy=Spy())
    r = _recs(res, A)
    assert [e[2] for e in seen] == [123.0, 45.0, None]
    for k in range(2):
        assert math.isclose(seen[k][1], r[k]["response_end_t"])
        assert math.isclose(r[k + 1]["t_arrive"] - r[k]["response_end_t"], seen[k][2])


def test_gpu_fifo_serialises_prefill():
    a, b = tuple(range(1, 201)), tuple(range(1001, 1201))
    sess = {A: _reqs(A, [a], api=1.0), B: _reqs(B, [b], api=1.0)}
    res, _ = _run(sess, {A: 0.0, B: 0.0}, gpu="fifo")
    ra, rb = _recs(res, A)[0], _recs(res, B)[0]
    first, second = sorted([ra, rb], key=lambda r: r["prefill_start_t"])
    assert math.isclose(second["prefill_start_t"], first["prefill_end_t"])
    assert second["gpu_wait_s"] > 0.0 and first["gpu_wait_s"] == 0.0
    none, _ = _run(sess, {A: 0.0, B: 0.0}, gpu="none")
    assert all(r["gpu_wait_s"] == 0.0 for r in none.per_request)


def test_explicit_schedule_executes_late_offload_and_jit_prefetch():
    a = tuple(range(1, 51))                                   # 50 blocks: ~147 s each way
    sess = {A: _reqs(A, [a, a + (51,)], api=1.0, gaps=[2000.0])}
    res, eng = _run(sess, {A: 0.0}, timing=ExplicitSchedule({(A, 0): "offload_late_jit"}))
    r = _recs(res, A)
    off = [e for e in eng.offload_events if e[3] == "offload"]
    pf = [e for e in eng.offload_events if e[3] == "prefetch"]
    assert len(off) == 1 and len(pf) == 1
    assert math.isclose(off[0][0], r[0]["response_end_t"] + 0.5 * 2000.0)
    _up, down = eng.round_trip_s(50 * BB)
    assert math.isclose(pf[0][0], r[1]["t_arrive"] - down, abs_tol=1e-6)
    assert r[1]["hit_blocks"] == 50 and r[1]["fetch_wait_s"] == 0.0     # landed just in time
    assert res.summary()["prefetch_late"] == 0
    kinds = sorted(tr["purpose"] for tr in res.transfers)
    assert kinds == ["offload", "prefetch"]
    assert res.congestion["up_bg_n"] == 1 and res.congestion["down_bg_n"] == 1


def test_drop_decision_recomputes_on_return():
    a = tuple(range(1, 51))
    sess = {A: _reqs(A, [a, a + (51,)], api=1.0, gaps=[500.0])}
    res, _ = _run(sess, {A: 0.0}, timing=ExplicitSchedule({(A, 0): "drop"}))
    r = _recs(res, A)
    assert r[1]["hit_blocks"] == 0 and r[1]["recompute_s"] > r[0]["recompute_s"] * 0.99
    assert res.summary()["proactive_drop_blocks"] == 50 and res.congestion["up_bytes"] == 0.0


def test_response_model_add_puts_prefill_on_the_critical_path():
    a = tuple(range(1, 21))
    sess = {A: _reqs(A, [a, a + (21,)], api=30.0, gaps=[100.0])}
    mx, _ = _run(sess, {A: 0.0}, response_model="max")
    ad, _ = _run(sess, {A: 0.0}, response_model="add")
    rm, ra = _recs(mx, A)[0], _recs(ad, A)[0]
    assert math.isclose(rm["response_end_t"], rm["prefill_start_t"] + max(rm["service_s"], 30.0))
    assert math.isclose(ra["response_end_t"], ra["prefill_start_t"] + ra["service_s"] + 30.0)
    assert ad.per_session[0]["added_delay_s"] > mx.per_session[0]["added_delay_s"]
    assert math.isclose(ad.per_session[0]["added_delay_s"], sum(r["service_s"] for r in _recs(ad, A)))


def test_lazy_writeback_with_jit_prefetch_brings_kv_back_in_time():
    """A's 100 blocks are forced out by B's insert into a 120-block device (write-back across the
    link, LRU+demote); the jit-prefetch rule arms at A's stall start and brings them back before
    A returns, so A's second request hits without a fetch wait; without the rule A fetches on demand."""
    from edgekv.sim.policies.timing import PrefetchKnownReturn
    a, b = tuple(range(1, 101)), tuple(range(1001, 1101))
    sess = {A: _reqs(A, [a, a + (101,)], api=1.0, gaps=[2000.0]),
            B: _reqs(B, [b, b + (1101,)], api=1.0, gaps=[3000.0])}
    arr = {A: 0.0, B: 5.0}
    lazy, _ = _run(sess, arr, stack=_no_local_stack(nblocks=120), policy=LRULeafDemote())
    jit, eng = _run(sess, arr, stack=_no_local_stack(nblocks=120), policy=LRULeafDemote(), timing=PrefetchKnownReturn())
    ra_lazy, ra_jit = _recs(lazy, A)[1], _recs(jit, A)[1]
    assert ra_lazy["fetch_wait_s"] > 100.0                       # demand fetch of the written-back prefix
    assert ra_jit["fetch_wait_s"] == 0.0 and ra_jit["hit_blocks"] >= 90
    assert any(e[3] == "prefetch" for e in eng.offload_events)
    assert jit.summary()["prefetch_late"] == 0


def test_pred_known_demote_writes_back_latest_return_first():
    from edgekv.sim.policies.predicted_reuse import PredictedReuseDemote
    a, b, c = tuple(range(1, 41)), tuple(range(1001, 1041)), tuple(range(2001, 2041))
    # A returns in 100 s, B in 5000 s; C's insert into a 100-block device must evict 20 blocks: B's go first
    sess = {A: _reqs(A, [a, a + (41,)], api=1.0, gaps=[100.0]), B: _reqs(B, [b, b + (1041,)], api=1.0, gaps=[5000.0]),
            C: _reqs(C, [c], api=1.0)}
    res, eng = _run(sess, {A: 0.0, B: 0.0, C: 10.0}, stack=_no_local_stack(nblocks=100), policy=PredictedReuseDemote("known"))
    ra, rb = _recs(res, A)[1], _recs(res, B)[1]
    assert ra["hit_blocks"] == 40 and ra["fetch_wait_s"] == 0.0        # A (returns in 100 s) was left alone
    assert rb["hit_blocks"] == 40 and rb["fetch_wait_s"] > 50.0        # B (returns in 5000 s) was written back and fetched
    assert res.congestion["up_demand_n"] >= 1 and res.evictions == 0
