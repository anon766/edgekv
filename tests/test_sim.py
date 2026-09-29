"""Tests for the tiered simulator: radix invariants, tier mechanics, and the bridge.

The bridge test is the important one. Everything else guards an invariant whose
violation would produce plausible numbers that are wrong.
"""
import pytest
import yaml

from edgekv.sim.cost import load_stack
from edgekv.sim.engine import Engine
from edgekv.sim.policies.base import Decision, Policy
from edgekv.sim.policies.lru_leaf import LRULeafDemote, LRULeafDrop
from edgekv.sim.radix import TieredCache

BS = 64
KVB = 57344
BLOCK_BYTES = BS * KVB


def _stack(topology="server_only", nblocks=10, **kw):
    caps = {"server_hbm": nblocks * BLOCK_BYTES, "server_dram": 1e12,
            "server_nvme": 1e13, "edge_dram": nblocks * BLOCK_BYTES, "edge_nvme": 1e12}
    if topology != "server_only":
        kw.setdefault("link_profile", "campus_wan_phoenix")
    return load_stack(topology, ["thinkpad_cpu_edge", "pace_gpu"],
                      capacity_overrides=caps,
                      allow_uncalibrated=["server_hbm", "server_nvme"], **kw)


def _cache(policy, topology="server_only", nblocks=10):
    return TieredCache(_stack(topology, nblocks), policy, BS, KVB)


# --- radix invariants (ported from upstream; violating any is silent corruption) ---

def test_hits_are_prefix_contiguous():
    """A gap breaks the chain: blocks past the gap are NOT usable even though they
    are physically resident. Getting this wrong inflates every hit rate."""
    c = _cache(LRULeafDrop(), nblocks=100)
    c.insert((1, 2, 3, 4, 5), 0, 0.0, "s")
    c.drop(3)
    assert c.lp((1, 2, 3, 4, 5)) == 2


def test_block_with_resident_children_is_not_a_leaf():
    c = _cache(LRULeafDrop(), nblocks=100)
    c.insert((1, 2, 3), 0, 0.0, "s")
    assert not c.is_leaf(1) and not c.is_leaf(2)
    assert c.is_leaf(3)


def test_dropping_a_child_promotes_the_parent_to_leaf():
    c = _cache(LRULeafDrop(), nblocks=100)
    c.insert((1, 2, 3), 0, 0.0, "s")
    c.drop(3)
    assert c.is_leaf(2)


def test_in_flight_chain_is_pinned_during_insert():
    """Without pinning, a policy cannibalises the request it is serving."""
    seen = []

    class Spy(LRULeafDrop):
        def select_victim(self, cache, tier, t):
            v = super().select_victim(cache, tier, t)
            if v is not None:
                seen.append(v)
            return v

    c = _cache(Spy(), nblocks=4)
    c.insert(tuple(range(10)), 0, 0.0, "s")
    assert not (set(seen) & set(range(10))), "evicted a block from the in-flight chain"


# --- tier mechanics ---

def test_capacity_is_enforced_in_bytes_per_tier():
    c = _cache(LRULeafDrop(), nblocks=5)
    c.insert(tuple(range(50)), 0, 0.0, "s")
    assert c.bytes_in["server_hbm"] <= c.cap["server_hbm"]
    assert c.blocks_per_tier()["server_hbm"] <= 5


def test_demote_moves_bytes_between_tiers_and_keeps_residency():
    """Insert two chains in separate calls: the first is unpinned by the time the
    second needs room, so its blocks can be demoted rather than dropped.

    (A single chain longer than the fast tier cannot be demoted mid-insert, because
    the whole in-flight chain is pinned -- see
    test_a_chain_longer_than_the_fast_tier_is_blocked_not_demoted.)
    """
    c = _cache(LRULeafDemote(), nblocks=3)
    c.insert((1, 2, 3), 0, 0.0, "s0")
    c.insert((11, 12, 13), 0, 1.0, "s1")

    assert c.demotions > 0, "the first chain should have spilled, not been dropped"
    assert c.blocks_per_tier()["server_hbm"] <= 3
    # nothing was lost: still resident somewhere
    assert c.lp((1, 2, 3)) == 3
    assert c.lp((11, 12, 13)) == 3
    assert sum(c.bytes_in.values()) == pytest.approx(6 * BLOCK_BYTES)


def test_a_chain_longer_than_the_fast_tier_is_blocked_not_demoted():
    """The whole in-flight chain is pinned during insert, so a chain that does not fit
    in the fast tier cannot be admitted at all -- it is counted as `blocked`.

    This is upstream's behaviour and it models something real: vLLM preempts a request
    whose KV will not fit (E1 observed real preemptions in the 4-session runs). It also
    matters for E2: AgentX's median chain is 1,387 blocks while a Jetson Orin 8 GB
    holds ~1,090, so at edge capacities `blocked` may dominate -- which is falsification
    criterion F4 (capacity, not policy choice, explains everything) and must be reported
    rather than buried.
    """
    c = _cache(LRULeafDemote(), nblocks=3)
    c.insert(tuple(range(12)), 0, 0.0, "s")
    assert c.blocked == 1
    assert c.blocks_per_tier()["server_hbm"] <= 3


def test_demote_must_move_downward():
    c = _cache(LRULeafDrop(), nblocks=100)
    c.insert((1,), 0, 0.0, "s")
    c.demote(1, "server_dram", 0.0)
    with pytest.raises(ValueError):
        c.demote(1, "server_hbm", 0.0)


def test_link_bytes_counted_only_when_the_boundary_is_crossed():
    c = _cache(LRULeafDrop(), "edge_cpu", nblocks=100)
    c.insert((1, 2), 0, 0.0, "s")
    c.demote(1, "edge_nvme", 0.0)
    assert c.link_bytes == 0
    c.demote(2, "server_hbm", 0.0)
    assert c.link_bytes == pytest.approx(BLOCK_BYTES)


def test_a_keep_decision_on_a_full_tier_does_not_hang():
    """A policy that refuses to act must not spin forever."""
    class Stubborn(LRULeafDrop):
        def place(self, cache, block, t, stack):
            return Decision("keep")

    c = _cache(Stubborn(), nblocks=2)
    c.insert(tuple(range(20)), 0, 0.0, "s")   # must return
    assert c.blocked > 0


# --- the bridge: our rewrite must not have changed the baseline ---

@pytest.mark.parametrize("cap_blocks,hit_pct,evictions", [
    (8000, 60.75, 10231968),
    (20000, 80.13, 5164347),
    (50000, 92.28, 1964511),
])
def test_server_only_lru_reproduces_f2_exactly(cap_blocks, hit_pct, evictions):
    """LRU-leaf in server_only must match F-2's measured miss-ratio curve EXACTLY --
    hit rate and eviction count. F-2 was produced by the unmodified upstream cache, so
    this is the bridge proving the multi-tier rewrite left the baseline alone.

    Slow (~1 min/case, needs the AgentX pickle). Skipped if the trace is absent.
    """
    pytest.importorskip("numpy")
    try:
        from edgekv.traces.agentx_bridge import load_events
        ev, bs = load_events(120, 7200.0)
    except SystemExit as e:
        pytest.skip(str(e))

    calib = yaml.safe_load(open("calibration/pace_gpu.yaml"))
    kvb = calib["models"]["qwen2.5-7b"]["kv_bytes_per_token"]
    st = load_stack("server_only", "pace_gpu",
                    capacity_overrides={"server_hbm": cap_blocks * bs * kvb,
                                        "server_dram": 512e9, "server_nvme": 4e12},
                    allow_uncalibrated=["server_hbm", "server_nvme"])
    r = Engine(ev, st, LRULeafDrop(), bs, kvb, calib, occupancy_every=0).run()
    assert 100 * r.hit_rate == pytest.approx(hit_pct, abs=0.005)
    assert r.evictions == evictions
    assert r.link_bytes == 0, "server_only must never touch a link"


def test_policy_abc_requires_both_decisions():
    """A policy that implements neither select_victim nor place must not instantiate --
    the two-method split is the contract SOTA reimplementations are built against."""
    class Incomplete(Policy):
        pass

    with pytest.raises(TypeError):
        Incomplete()
