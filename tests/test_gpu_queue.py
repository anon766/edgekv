"""T4: GPU occupancy as a post-pass over per-request records (sim/gpu_queue.py)."""
import math

import pytest

from edgekv.sim import gpu_queue as gq
from edgekv.sim.cost import load_calibration


def _req(t, recompute_s, hit_blocks=0, transfer_s=0.0, evict_wait_s=0.0, session=None, api=0.0):
    return {"t": t, "session": t if session is None else session, "recompute_s": recompute_s,
            "hit_blocks": hit_blocks, "n_blocks": hit_blocks + 1,
            "transfer_s": transfer_s, "evict_wait_s": evict_wait_s, "api": api,
            "ttft_s": transfer_s + recompute_s + evict_wait_s, "infeasible": False}


def test_spaced_arrivals_never_wait_and_busy_is_the_sum_of_service():
    reqs = [_req(10.0 * i, 1.0) for i in range(5)]
    s = gq.summarize(reqs, span_s=40.0, tok_per_block=64, floor_s=0.0, b_per_token=0.0)
    assert s["queue_wait_max_s"] == 0.0 and s["queued_frac"] == 0.0
    assert s["gpu_busy_s"] == pytest.approx(5.0)
    assert s["gpu_util"] == pytest.approx(5.0 / 41.0)      # over the achieved span (last done = 41)
    assert s["span_stretch"] == pytest.approx(41.0 / 40.0)
    assert s["offered_req_s"] == pytest.approx(5 / 40.0)
    assert s["capacity_req_s"] == pytest.approx(1.0)
    assert s["ttft_q_p50"] == pytest.approx(1.0)


def test_back_to_back_arrivals_queue_fifo():
    reqs = [_req(0.0, 2.0, session=i) for i in range(3)]     # three sessions, one burst
    starts = gq.fifo([r["t"] for r in reqs], [2.0] * 3)
    assert starts == [0.0, 2.0, 4.0]
    s = gq.summarize(reqs, span_s=1.0, tok_per_block=64, floor_s=0.0, b_per_token=0.0)
    assert s["queue_wait_max_s"] == pytest.approx(4.0)
    assert s["ttft_q_mean"] == pytest.approx((2 + 4 + 6) / 3)
    assert s["queued_frac"] == pytest.approx(2 / 3)
    assert s["achieved_req_s"] == pytest.approx(3 / 6.0)


def test_a_session_does_not_queue_behind_itself():
    # one session, trace says each answer took 1 s and the next request came 0.5 s later,
    # but our prefill takes 3 s: arrivals shift so the session waits for its own answer
    reqs = [_req(0.0, 3.0, session=7, api=1.0), _req(1.5, 3.0, session=7, api=1.0),
            _req(3.0, 3.0, session=7, api=1.0)]
    svc = [3.0, 3.0, 3.0]
    arr, st, done = gq.closed_loop(reqs, svc)
    assert arr == [0.0, 3.5, 7.0] and st == arr and done == [3.0, 6.5, 10.0]
    s = gq.summarize(reqs, span_s=3.0, tok_per_block=64, floor_s=0.0, b_per_token=0.0)
    assert s["queue_wait_max_s"] == 0.0 and s["late_frac"] == pytest.approx(2 / 3)
    assert s["span_stretch"] == pytest.approx(10.0 / 3.0)
    # when the modelled service is shorter than the trace's latency, arrivals are the trace's
    arr2, _, _ = gq.closed_loop(reqs, [0.5, 0.5, 0.5])
    assert arr2 == [0.0, 1.5, 3.0]


def test_closed_loop_fifo_reduces_to_open_loop_when_nothing_is_late():
    reqs = [_req(float(i), 0.4, session=i % 3, api=0.5) for i in range(9)]
    svc = [0.4] * 9
    arr, st, _ = gq.closed_loop(reqs, svc)
    assert arr == [float(i) for i in range(9)]
    assert st == gq.fifo(arr, svc)


def test_closed_loop_sjf_picks_the_shortest_waiting_request():
    reqs = [_req(0.0, 10.0, session=0), _req(0.5, 5.0, session=1), _req(0.6, 1.0, session=2)]
    _, st, _ = gq.closed_loop(reqs, [10.0, 5.0, 1.0], sched="sjf")
    assert st == [0.0, 11.0, 10.0]


def test_sjf_serves_the_short_job_first_but_never_preempts():
    # long job arrives first and is already running; two waiters: 5 s then 1 s
    arr = [0.0, 0.5, 0.6]
    svc = [10.0, 5.0, 1.0]
    starts = gq.sjf(arr, svc)
    assert starts == [0.0, 11.0, 10.0]
    assert gq.fifo(arr, svc) == [0.0, 10.0, 15.0]


def test_context_term_charges_the_cached_prefix_and_the_floor():
    r = _req(0.0, 0.0, hit_blocks=10)
    assert gq.service_seconds(r, 64, 0.02, 1e-6) == pytest.approx(0.02 + 640e-6)
    floor, b = gq.context_fit(load_calibration("pace_gpu_a100")[0])
    assert 0.01 < floor < 0.05 and 1e-6 < b < 3e-6


def test_peak_is_interpolated_between_the_last_pass_and_the_first_fail():
    pts = [(1.0, 1.0), (2.0, 2.0), (4.0, 40.0), (8.0, 400.0)]
    k = gq.peak_sustainable(pts, slo_s=10.0)
    assert k["reached"] and 2.0 < k["peak_req_s"] < 4.0
    # log-log: half way in log(p95) between 2 and 40 at slo 10 -> about 0.537 of the way in log(load)
    f = (math.log(10) - math.log(2)) / (math.log(40) - math.log(2))
    assert k["peak_req_s"] == pytest.approx(math.exp(math.log(2) + f * math.log(2)))


def test_peak_not_reached_and_never_sustainable_cases():
    assert gq.peak_sustainable([(1.0, 1.0), (2.0, 2.0)], 10.0) == {
        "peak_req_s": 2.0, "reached": False, "upper_req_s": None, "n_points": 2}
    k = gq.peak_sustainable([(1.0, 50.0), (2.0, 90.0)], 10.0)
    assert k["peak_req_s"] is None and k["upper_req_s"] == 1.0


def test_agentx_replication_tiles_sessions_and_keeps_small_loads_identical(monkeypatch):
    # A real session is ~14 MB of block-id tuples, so the tiling logic is tested on a
    # synthetic 3-session upstream; the identity for n <= len(upstream) is upstream's own slice.
    import sys
    from edgekv.traces import agentx_bridge as ab
    ab._ensure_path()
    import traces  # noqa: E402  (upstream flat module)
    fake = [[{"t": 0.0, "api": 1.0, "inn": 64 * (s + 1), "out": 8, "hash_ids": [s * 10 + 1, s * 10 + 2]},
             {"t": 5.0, "api": 1.0, "inn": 64 * (s + 2), "out": 8, "hash_ids": [s * 10 + 1, s * 10 + 2, s * 10 + 3]}]
            for s in range(3)]
    monkeypatch.setattr(traces, "agentx", lambda max_sessions=None: fake[:max_sessions] if max_sessions else fake)
    ev2, bs = ab.load_events(2, 7200.0, 0)
    assert ev2 == traces.agentx_events(fake[:2], 7200.0, 0)
    ev5, _ = ab.load_events(5, 7200.0, 0)
    assert len({e[1] for e in ev5}) == 5 and len(ev5) == 10
    s0 = sorted(e for e in ev5 if e[1] == 0)
    s3 = sorted(e for e in ev5 if e[1] == 3)          # copy of session 0
    assert [e[3] for e in s0] == [e[3] for e in s3]
    assert all((b >> 24) == 3 for b in s3[0][2]) and all((b >> 24) == 0 for b in s0[0][2])
    assert set(s0[0][2]).isdisjoint(s3[0][2])
