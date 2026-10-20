"""T4 mechanism proxies: pin-TTL (Continuum) and predicted-reuse (CacheWise)."""
import pytest

from edgekv.analysis import tier_sweep as ts
from edgekv.sim.cost import load_calibration, load_stack
from edgekv.sim.engine import Engine
from edgekv.sim.policies.belady import BeladyLeaf, next_use_index
from edgekv.sim.policies.cachettl import PinTTL
from edgekv.sim.policies.lru_leaf import LRULeafDrop
from edgekv.sim.policies.predicted_reuse import DeclaredNoise, PredictedReuseDrop

TPB, KVB = 64, 57_344
BLOCK = TPB * KVB


def _stack(nblocks):
    return load_stack("server_only", ["thinkpad_cpu_edge", "pace_gpu"], link_profile=None,
                      capacity_overrides={"server_hbm": nblocks * BLOCK, "server_dram": 512e9, "server_nvme": 4e12},
                      allow_uncalibrated=["server_hbm", "server_nvme"])


def _run(ev, pol, nblocks, **kw):
    return Engine(ev, _stack(nblocks), pol, TPB, KVB, load_calibration("pace_gpu")[0], **kw).run()


def _two_sessions(gap_a, gap_b, rounds=4, chain=4):
    """Session A returns after gap_a, B after gap_b; both grow a private chain each round."""
    ev = []
    for r in range(rounds):
        for s, gap in ((0, gap_a), (1, gap_b)):
            t = r * (gap + 1.0) + s * 0.01
            ev.append((t, s, tuple((s << 32) | i for i in range(chain + r)), (chain + r) * TPB, 1.0))
    return sorted(ev)


def test_pinned_session_blocks_are_never_the_victim_and_expire():
    # capacity for one session's chain only: with LRU, each session evicts the other.
    ev = _two_sessions(5.0, 5.0, rounds=3, chain=4)
    lru = _run(ev, LRULeafDrop(), 6)
    pinned = _run(ev, PinTTL(100.0), 6)
    # a 100 s pin outlives every 5 s gap: the first session to stall keeps its blocks, so
    # the other cannot be admitted in full and the engine records blocked inserts
    assert pinned.blocked > 0 and lru.blocked == 0
    pol = PinTTL(100.0)
    r = _run(ev, pol, 6)
    s = pol.summary()
    # every pin is honoured, expired, or still open at the end of the trace
    assert s["pins"] > 0 and s["pins_honoured"] + s["pins_expired"] + len(pol.pin_until) == s["pins"]
    assert s["pinned_block_seconds"] > 0 and s["all_pinned_returns"] > 0
    # a 1 s pin expires before the 5 s return: counted as wasted memory-time
    pol2 = PinTTL(1.0)
    _run(ev, pol2, 6)
    assert pol2.summary()["pins_expired"] > 0 and pol2.summary()["pinned_block_seconds_wasted"] > 0
    # no pin at all is LRU-leaf exactly (the control)
    r0 = _run(ev, PinTTL(0.0), 6)
    assert (r0.hit_rate, r0.evictions, r0.blocked) == (lru.hit_rate, lru.evictions, lru.blocked)


def test_learned_ttl_is_the_p90_of_observed_gaps_after_warmup():
    pol = PinTTL("learned")
    assert pol.ttl() == 2.0
    for g in range(100):
        pol.gaps.append(float(g))                 # 0..99 already sorted
    assert pol.ttl() == 90.0
    assert pol.name == "pin-ttl-learned" and PinTTL(300.0).name == "pin-ttl-300s"


def _three_sessions(rounds=3, chain=3):
    """A returns after 2 s, C after 50 s, B after 200 s; fixed chains so repeats hit in full."""
    ev = []
    for r in range(rounds):
        for s, period, off in ((0, 3.0, 0.0), (1, 201.0, 0.01), (2, 51.0, 0.02)):
            t = r * period + off
            ev.append((t, s, tuple((s << 32) | i for i in range(chain)), chain * TPB, 1.0))
    return sorted(ev)


def test_predicted_reuse_evicts_the_session_predicted_to_return_latest():
    # room for two chains of three. When C arrives at t=0.02, LRU evicts A (least recent)
    # although A is back at t=3; the known-duration arm evicts B, away until t=201.
    ev = _three_sessions()
    known = PredictedReuseDrop("known")
    rk = _run(ev, known, 6, oracle_stalls=True)
    lru = _run(ev, LRULeafDrop(), 6)
    assert rk.hit_rate > lru.hit_rate
    assert known.summary()["evicted_stalled"] > 0
    bel = _run(ev, BeladyLeaf(next_use_index(ev)), 6)
    assert rk.hit_rate >= lru.hit_rate and bel.hit_rate >= rk.hit_rate
    # the history predictor starts with one guess for everyone (LRU-like) and learns the sessions apart
    cd = PredictedReuseDrop("cond")
    rc = _run(ev, cd, 6)
    assert rc.hit_rate >= lru.hit_rate
    assert cd.summary()["predictions"] > 0


def test_an_overdue_session_is_not_protected_over_one_about_to_return():
    # 2026-10-19 regression. A stalled session whose predicted return has passed must rank
    # as "unknown, probably far", not as "needed now"; otherwise it is never evicted and the
    # session that really is about to return loses its blocks.
    class FakeNode:
        def __init__(self, sess, last=0.0): self.sess, self.last = sess, last
    class FakeCache:
        def __init__(self): self.node = {1: FakeNode({"overdue"}), 2: FakeNode({"soon"})}
    for predictor in ("ewma", "cond"):
        pol = PredictedReuseDrop(predictor)
        pol.gaps_all = [1.0, 2.0, 1000.0]          # cond: one long gap has been seen globally
        pol.gaps_s["soon"] = [10.0, 10.0, 10.0]    # cond: 'soon' has its own history, 10 s gaps
        pol.stall_start = {"overdue": 0.0, "soon": 95.0}
        pol.pred_dur = {"overdue": 2.0, "soon": 10.0}
        pol.predicted = {"overdue": 2.0, "soon": 105.0}
        t = 100.0                                  # 'overdue' predicted back at t=2; 'soon' returns at 105
        c = FakeCache()
        assert pol._key(c, 1, t) > pol._key(c, 2, t), predictor


def test_known_arm_treats_a_finished_session_as_never_returning():
    pol = PredictedReuseDrop("known")
    assert pol._predict(0, None) == float("inf") and pol._predict(0, 12.5) == 12.5


def test_registry_names_and_oracle_flag():
    for key in ("ttl_2s", "ttl_300s", "ttl_learned", "pred_cond", "pred_ewma", "pred_known"):
        assert key in ts.POLICIES
        assert ts.POLICY_NAMES[ts.POLICIES[key]([]).name] == key
    assert "pred_known" in ts.ORACLE_POLICIES and "pred_cond" not in ts.ORACLE_POLICIES


# --- 2026-10-20: the declared-duration arm with synthetic timing error -----------------

def test_declared_without_noise_is_the_known_arm_decision_for_decision():
    ev = _three_sessions()
    known, decl = PredictedReuseDrop("known", log_evictions=True), PredictedReuseDrop("declared", log_evictions=True)
    rk, rd = _run(ev, known, 6, oracle_stalls=True), _run(ev, decl, 6, oracle_stalls=True)
    assert rk.hit_rate == rd.hit_rate and rk.evictions == rd.evictions
    assert known.evict_log == decl.evict_log and len(decl.evict_log) == rd.evictions
    assert decl.summary()["declared_noise"] == "none" and decl.summary()["declared_n"] == 0


def test_declared_fixed_error_scales_every_declaration_and_is_never_redrawn():
    for e in (-0.10, +0.10):
        pol = PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=e))
        pol.on_tool_call_start(None, 7, 100.0, 50.0)
        assert pol.pred_dur[7] == 50.0 * (1 + e) and pol.predicted[7] == 100.0 + 50.0 * (1 + e)
        # the policy keeps only the declaration; remaining time is derived from it and the clock
        assert pol._session_key(7, 110.0) == 100.0 + 50.0 * (1 + e)
        assert pol._session_key(7, 110.0) == pol._session_key(7, 110.0)
        assert pol._predict(7, None) == float("inf")           # finished session: stated oracle knowledge
    s = PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=-0.10))
    s.on_tool_call_start(None, 1, 0.0, 10.0)
    s.on_tool_call_end(None, 1, 10.0)
    assert abs(s.summary()["mean_abs_factor"] - 1 / 0.9) < 1e-9 and s.summary()["under"] == 1


def test_declared_mixture_draws_are_bounded_stable_and_seed_dependent():
    a, b, c = DeclaredNoise(0), DeclaredNoise(0), DeclaredNoise(1)
    es = [a.e_for(sid, k) for sid in range(40) for k in range(50)]
    assert all(abs(e) <= 0.10 or 0.20 <= abs(e) <= 0.50 for e in es)
    assert all(a.e_for(sid, k) == b.e_for(sid, k) for sid in range(10) for k in range(10))
    assert any(a.e_for(sid, k) != c.e_for(sid, k) for sid in range(10) for k in range(10))
    assert a.e_for(3, 4) == a.e_for(3, 4)                       # repeated query: same declaration
    frac_out = sum(abs(e) > 0.10 for e in es) / len(es)
    frac_neg = sum(e < 0 for e in es) / len(es)
    assert 0.02 < frac_out < 0.09 and 0.42 < frac_neg < 0.58


def test_short_declaration_evicts_the_session_about_to_return():
    # The pre-registered mechanism: a session declared 10 % short becomes 'overdue' during the
    # last tenth of its real stall and is keyed as furthest away, so it is evicted right before
    # it returns; the exact declaration evicts the session that really is away longer.
    class FakeNode:
        def __init__(self, sess): self.sess, self.last = sess, 0.0
    class FakeCache:
        def __init__(self): self.node = {1: FakeNode({"soon"}), 2: FakeNode({"later"})}
    exact, short = PredictedReuseDrop("declared"), PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=-0.10))
    for pol in (exact, short):
        pol.on_tool_call_start(None, "soon", 0.0, 100.0)      # returns at 100
        pol.on_tool_call_start(None, "later", 0.0, 150.0)     # returns at 150
    t = 95.0                                                 # 'soon' declared back at 90 under -10 %
    c = FakeCache()
    assert exact._key(c, 1, t) < exact._key(c, 2, t)         # exact: evict 'later'
    assert short._key(c, 1, t) > short._key(c, 2, t)         # short: evict 'soon', which returns in 5 s


def test_declared_registry_keys_and_coding_bypass():
    for key in ("pred_declared_s0", "pred_declared_s1", "pred_declared_s2", "pred_declared_m10", "pred_declared_p10"):
        assert key in ts.POLICIES and key in ts.ORACLE_POLICIES
        pol = ts.POLICIES[key]([])
        assert ts.POLICY_NAMES[pol.name] == key and pol.noise is not None
    names = {ts.POLICIES[k]([]).name for k in ts.POLICIES}
    assert len(names) == len(ts.POLICIES)
    assert ts.POLICIES["pred_declared_m10"]([]).noise.describe() == "fixed-0.10"
    assert ts.POLICIES["pred_declared_s2"]([]).noise.describe() == "mixture-s2"
