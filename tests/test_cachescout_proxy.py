"""CacheScout mechanism proxy (sim/policies/cachescout_proxy.py): the gap model learns from
observed stalls, eviction prefers the lowest survival x recency x size score, and the learned
prefetch is issued before the predicted return -- never from the oracle duration."""
import pytest

from edgekv.sim.cost import load_calibration, load_stack
from edgekv.sim.engine import Engine
from edgekv.sim.policies.cachescout_proxy import SurvivalDemotePrefetch, SurvivalDrop, SurvivalLocalPrefetch, _GapModel
from edgekv.sim.policies.lru_leaf import LRULeafDrop

TPB, KVB = 64, 57_344
BLOCK = TPB * KVB


def test_gap_model_learns_and_conditions_on_elapsed():
    m = _GapModel(min_samples=3)
    for g in (10, 20, 30, 40, 100):
        m.observe("a", g)
    assert m.median("a") == 30
    # P(return within 15 | away 25): gaps in (25, 40] are {30, 40} of the tail {30, 40, 100}
    assert m.survival("a", 25, 15) == pytest.approx(2 / 3)
    # away longer than anything seen -> small but not zero
    assert 0 < m.survival("a", 500, 15) < 0.2
    # a session with too few samples falls back to the global distribution
    m.observe("b", 1.0)
    assert m.median("b") == m.median()


def _stack(nblocks, link="constrained_10m"):
    return load_stack("edge_gpu", ["thinkpad_cpu_edge", "pace_gpu"], link_profile=link,
                      capacity_overrides={"edge_hbm": nblocks * BLOCK, "edge_dram": 16e9, "edge_nvme": 1e12,
                                          "server_hbm": 64e9, "server_dram": 512e9, "server_nvme": 4e12},
                      allow_uncalibrated=["server_hbm", "server_nvme", "edge_hbm"])


def _events():
    """Two sessions: A returns every 100 s (fast), B every 10,000 s (slow). Each request grows
    its private chain by one block. Capacity forces evictions."""
    ev = []
    for r in range(8):
        ev.append((r * 100.0, 0, tuple((0 << 32) | i for i in range(3 + r)), (3 + r) * TPB, 1.0))
    for r in range(4):
        ev.append((50.0 + r * 10_000.0, 1, tuple((1 << 32) | i for i in range(3 + r)), (3 + r) * TPB, 1.0))
    return sorted(ev)


def test_eviction_prefers_the_session_least_likely_to_return():
    calib = load_calibration("pace_gpu")[0]
    pol = SurvivalDrop(pool=8)
    r = Engine(_events(), _stack(9), pol, TPB, KVB, calib, record_requests=True).run()
    lru = Engine(_events(), _stack(9), LRULeafDrop(), TPB, KVB, calib, record_requests=True).run()
    assert r.evictions > 0 and pol.summary()["learned_gaps"] > 0
    # the fast session (A) should keep its prefix more often under survival scoring than under LRU
    a_hits = sum(p["hit_blocks"] for p in r.per_request if p["session"] == 0)
    a_hits_lru = sum(p["hit_blocks"] for p in lru.per_request if p["session"] == 0)
    assert a_hits >= a_hits_lru


def test_learned_prefetch_is_issued_before_the_predicted_return_and_never_uses_the_oracle():
    pol = SurvivalLocalPrefetch()
    calib = load_calibration("pace_gpu")[0]
    stack = _stack(6)

    class Cache:   # minimal stand-in for what on_tool_call_start reads
        last_chain = {"s": (1, 2, 3)}
        node = {}
        tier_names = ["edge_hbm", "edge_dram"]
        block_bytes = BLOCK
        stack = None
    Cache.stack = stack
    # before any gap is learned: no prediction, regardless of the oracle duration passed
    pol.on_tool_call_start(Cache, "s", 0.0, expected_duration=5000.0)
    assert "s" not in pol.predicted and pol.pf_none == 1
    pol.on_tool_call_end(Cache, "s", 300.0)
    for t0, t1 in ((400.0, 700.0), (800.0, 1100.0)):
        pol.on_tool_call_start(Cache, "s", t0, None); pol.on_tool_call_end(Cache, "s", t1)
    pol.on_tool_call_start(Cache, "s", 2000.0, expected_duration=99999.0)   # oracle says 99,999 s
    pred_return, issue = pol.predicted["s"]
    assert pred_return == pytest.approx(2300.0)      # learned median gap 300 s, not the oracle
    assert issue <= pred_return
    assert pol.prefetch_issue_time(Cache, "s", 2300.0) == pytest.approx(issue)
    pol.on_tool_call_end(Cache, "s", 2250.0)
    assert pol.pf_late == 1 and pol.pf_err_s[-1] == pytest.approx(50.0)   # the two warm-up gaps were predicted exactly


def test_variants_have_distinct_names_and_run_end_to_end():
    calib = load_calibration("pace_gpu")[0]
    names = {SurvivalDrop().name, SurvivalLocalPrefetch().name, SurvivalLocalPrefetch(prefetch=False).name,
             SurvivalDemotePrefetch().name}
    assert len(names) == 4
    for pol in (SurvivalLocalPrefetch(), SurvivalDemotePrefetch()):
        r = Engine(_events(), _stack(9), pol, TPB, KVB, calib).run()
        assert r.n_requests == 12 and r.hit_rate >= 0
