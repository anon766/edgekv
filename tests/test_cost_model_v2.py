"""Tests for the 2026-10-11 cost model: charged write-back, pipelined fetch, the
stall-offload and cost-aware proxies. Small synthetic stacks; no trace needed."""
import pytest

from edgekv.sim.cost import load_calibration, load_stack
from edgekv.sim.engine import Engine
from edgekv.sim.policies.edge_aware import (LRULeafCostAware, LRULeafDemoteLocal, StallOffload,
                                            StallOffloadAmortized)
from edgekv.sim.policies.lru_leaf import LRULeafDemote, LRULeafDrop

BS = 64
KVB = 57344
BB = BS * KVB


def _edge_stack(nblocks=4, link="constrained_10m", **kw):
    caps = {"edge_hbm": nblocks * BB, "edge_dram": 1e12, "edge_nvme": 1e13,
            "server_hbm": 1e12, "server_dram": 1e13}
    return load_stack("edge_gpu", ["thinkpad_cpu_edge", "pace_gpu"], link_profile=link,
                      capacity_overrides=caps,
                      allow_uncalibrated=["server_hbm", "server_nvme", "edge_hbm"], **kw)


def _no_local_stack(nblocks=4, link="constrained_10m", **kw):
    """edge_gpu with the local DRAM/NVMe tiers shrunk to nothing, so the first
    demotion crosses the link. Isolates the link path."""
    caps = {"edge_hbm": nblocks * BB, "edge_dram": 0.0, "edge_nvme": 0.0,
            "server_hbm": 1e12, "server_dram": 1e13}
    return load_stack("edge_gpu", ["thinkpad_cpu_edge", "pace_gpu"], link_profile=link,
                      capacity_overrides=caps,
                      allow_uncalibrated=["server_hbm", "server_nvme", "edge_hbm"], **kw)


def _calib():
    return load_calibration("pace_gpu")[0]


def _run(stack, policy, events, **kw):
    return Engine(events, stack, policy, BS, KVB, _calib(), occupancy_every=0, **kw).run()


def test_link_demotion_is_charged_as_evict_wait():
    """Session A fills a 4-block device; session B's 4 new blocks force 4 write-backs
    across a 10 Mb/s link (3.67 MB each ~ 2.9 s). B must wait for them under v2 and
    not under legacy."""
    ev = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0),
          (10.0, "B", (11, 12, 13, 14), 4 * BS, 1.0)]
    r = _run(_no_local_stack(), LRULeafDemote(), ev)
    assert r.link_bytes == 4 * BB      # (each block cascades HBM->DRAM->NVMe->server)
    assert r.evict_wait_seconds > 4 * 2.9
    assert r.ttfts[1] > r.ttfts[0]
    r_old = _run(_no_local_stack(link_model="unconstrained", legacy_link_units=True),
                 LRULeafDemote(), ev, legacy=True)
    assert r_old.evict_wait_seconds == 0.0


def test_fetch_waits_for_its_own_write_back():
    """A block queued for upload cannot be fetched back before it has arrived."""
    ev = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0),
          (1.0, "B", (11, 12, 13, 14), 4 * BS, 1.0),   # evicts A to the server
          (2.0, "A", (1, 2, 3, 4, 5), 5 * BS, 1.0)]    # fetches A back
    r = _run(_no_local_stack(nblocks=5), LRULeafDemote(), ev)
    # 5-block device: B's insert pushes 3 of A's blocks across the link; A's 5-block
    # return finds 4 resident (1 still in HBM, 3 on the server) and fetches 3.
    assert r.promotions == 3
    # The up-queue finishes those 3 blocks at ~1 + 3*2.9 s; A's fetch is issued at t=2,
    # must wait for that, then pays 3 blocks down at 10 Mb/s (~8.8 s).
    assert r.link_queue_wait_seconds > 5.0
    assert r.ttfts[2] > 15.0


def test_pipelined_fetch_pays_rtt_once():
    st = _no_local_stack(link="constrained_10m")
    ev = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0),
          (1000.0, "B", (11, 12, 13, 14), 4 * BS, 1.0),
          (5000.0, "A", (1, 2, 3, 4), 4 * BS, 1.0)]
    r = _run(st, LRULeafDemote(), ev)
    unloaded = st.move_time(4 * BB, "server_hbm", "edge_hbm")
    # one bulk transfer: within a hair of the unloaded bulk price, not 4x RTT more
    assert r.transfer_seconds == pytest.approx(unloaded, rel=1e-6)


def test_demote_local_never_crosses_the_link():
    ev = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0),
          (1.0, "B", (11, 12, 13, 14), 4 * BS, 1.0)]
    r = _run(_no_local_stack(), LRULeafDemoteLocal(), ev)
    assert r.link_bytes == 0 and r.evictions == 4
    r2 = _run(_edge_stack(), LRULeafDemoteLocal(), ev)
    assert r2.link_bytes == 0 and r2.demotions == 4 and r2.evictions == 0  # local DRAM


def test_cost_aware_declines_the_slow_link_and_takes_the_fast_one():
    ev = [(0.0, "A", tuple(range(1, 41)), 40 * BS, 1.0),
          (1.0, "B", tuple(range(101, 141)), 40 * BS, 1.0)]
    slow = _run(_no_local_stack(nblocks=40, link="constrained_10m"), LRULeafCostAware(), ev)
    fast = _run(_no_local_stack(nblocks=40, link="lan_10g"), LRULeafCostAware(), ev)
    # 40 blocks = 2,560 tokens: prefill ~0.19 s; fetching 147 MB at 10 Mb/s ~ 2 min
    assert slow.link_bytes == 0 and slow.evictions == 40
    # at 10 Gb/s a deep prefix is cheaper to fetch than to prefill, so the first
    # victims (deepest leaves) are demoted -- until the up-queue backlog the policy
    # itself created tips the balance back toward dropping. Backlog-awareness is the
    # point, so expect "some but not all".
    assert fast.link_bytes > 0 and 0 < fast.evictions < 40


def test_stall_offload_needs_the_oracle_and_fires_on_long_stalls():
    ev = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0),
          (1000.0, "A", (1, 2, 3, 4, 5), 5 * BS, 1.0)]
    quiet = _run(_no_local_stack(nblocks=8), StallOffload(300.0), ev, oracle_stalls=False)
    assert quiet.demotions == 0 and quiet.link_bytes == 0
    fired = _run(_no_local_stack(nblocks=8), StallOffload(300.0), ev, oracle_stalls=True)
    assert fired.demotions == 4
    assert fired.promotions == 4                 # fetched back on return
    assert fired.link_bytes == 8 * BB            # 4 blocks up, 4 blocks down
    assert fired.ttfts[1] > quiet.ttfts[1]  # and paid for it
    short = _run(_no_local_stack(nblocks=8), StallOffload(5000.0), ev, oracle_stalls=True)
    assert short.demotions == 0


def test_idle_kv_is_per_session_and_bucketed_by_stall():
    ev = [(0.0, "A", (1, 2), 2 * BS, 1.0),      # stall 5 s  -> lt10s
          (6.0, "A", (1, 2, 3), 3 * BS, 1.0),   # stall ~1 h -> 5m_1h (3593 s)
          (3600.0, "A", (1, 2, 3, 4), 4 * BS, 1.0)]
    r = _run(_edge_stack(nblocks=8), LRULeafDrop(), ev)
    s = r.summary()
    assert s["stall_held_bs_lt10s"] == pytest.approx(2 * BB * 5.0)
    assert s["stall_held_bs_5m_1h"] == pytest.approx(3 * BB * 3593.0)
    assert s["stall_held_bs_gt1h"] == 0.0
    assert s["idle_hbm_byte_seconds"] == pytest.approx(2 * BB * 5.0 + 3 * BB * 3593.0)
    assert s["sim_span_s"] == 3600.0
    # Retained vs demand: if another session evicts A's KV mid-stall, "retained" drops
    # to what survived, "demand" keeps what A held when it left.
    ev2 = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0),
           (10.0, "B", (11, 12, 13, 14, 15, 16), 6 * BS, 1.0),   # evicts 2 of A's 4
           (1000.0, "A", (1, 2, 3, 4, 5), 5 * BS, 1.0)]
    s2 = _run(_edge_stack(nblocks=8), LRULeafDrop(), ev2).summary()
    assert s2["stall_demand_bs_5m_1h"] == pytest.approx(4 * BB * 999.0)
    assert s2["stall_held_bs_5m_1h"] == pytest.approx(2 * BB * 999.0)


def test_recompute_scale_multiplies_prefill_only():
    ev = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0)]
    base = _run(_edge_stack(), LRULeafDrop(), ev)
    slow = _run(_edge_stack(), LRULeafDrop(), ev, recompute_scale=10.0)
    assert slow.recompute_seconds == pytest.approx(10 * base.recompute_seconds)


@pytest.mark.parametrize("policy_key,expect", [
    # results/e2/sweep_7495112_seed0.jsonl, edge_gpu / a100_80g / constrained_10m /
    # coding / 40 sessions / seed 0 -- the committed 2026-09-30 grid.
    ("lru_drop", {"hit_rate": 0.9332553978169091, "evictions": 538485,
                  "ttft_mean": 1.2563961794818979}),
    ("lru_demote", {"hit_rate": 0.9646492757687858, "evictions": 0,
                    "ttft_mean": 1.530478181552328, "link_bytes": 605552640.0}),
])
def test_legacy_mode_reproduces_the_committed_e2_grid(policy_key, expect):
    """`--cost-model legacy` must regenerate the 2026-09-30 rows byte-for-byte, so
    that the v2 numbers can be attributed to the model changes and nothing else.
    Slow (~10 s / ~60 s); needs the AgentX pickle."""
    pytest.importorskip("numpy")
    try:
        from edgekv.traces.agentx_bridge import load_events
    except SystemExit as e:
        pytest.skip(str(e))
    from edgekv.analysis.tier_sweep import DEVICES, one_cell
    cell = {"topology": "edge_gpu", "device": "a100_80g", "device_bytes": DEVICES["a100_80g"],
            "link": "constrained_10m", "regime": "coding", "policy": policy_key,
            "sessions": 40, "seed": 0, "arrival_window_s": 7200.0, "model": "qwen2.5-7b",
            "cost_model": "legacy", "edge_prefill_slowdown": 1.0, "kv_bytes_scale": 1.0}
    try:
        row = one_cell(cell)
    except SystemExit as e:
        pytest.skip(str(e))
    for k, v in expect.items():
        assert row[k] == pytest.approx(v, rel=1e-9), k


def test_infeasible_request_is_full_prefill_and_blocked_under_v2():
    """A chain bigger than the device is not a cache question: no hits, no promotion,
    full prefill, counted as blocked -- for every policy. Legacy credited lower-tier
    prefixes it could never attend over."""
    ev = [(0.0, "A", (1, 2, 3, 4, 5, 6), 6 * BS, 1.0),
          (10.0, "A", (1, 2, 3, 4, 5, 6, 7), 7 * BS, 1.0)]
    for pol in (LRULeafDrop(), LRULeafDemote(), LRULeafDemoteLocal()):
        r = _run(_edge_stack(nblocks=4), pol, ev)
        assert r.blocked == 2 and r.hit_blocks == 0 and r.promotions == 0
        assert r.recomputed_tokens == 13 * BS
    ok = _run(_edge_stack(nblocks=8), LRULeafDrop(), ev)
    assert ok.blocked == 0 and ok.hit_blocks == 6


def test_amortised_stall_offload_fires_only_when_the_stall_pays_for_the_round_trip():
    st = _no_local_stack(nblocks=8, link="constrained_10m")
    rt = st.move_time(4 * BB, "edge_hbm", "server_hbm") + st.move_time(4 * BB, "server_hbm", "edge_hbm")
    short = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0), (1.0 + rt, "A", (1, 2, 3, 4, 5), 5 * BS, 1.0)]
    long_ = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0), (1.0 + 3 * rt, "A", (1, 2, 3, 4, 5), 5 * BS, 1.0)]
    r_short = _run(_no_local_stack(nblocks=8, link="constrained_10m"),
                   StallOffloadAmortized(2.0), short, oracle_stalls=True)
    r_long = _run(_no_local_stack(nblocks=8, link="constrained_10m"),
                  StallOffloadAmortized(2.0), long_, oracle_stalls=True)
    assert r_short.demotions == 0
    assert r_long.demotions == 4 and r_long.promotions == 4


def test_jit_prefetch_hides_the_fetch_on_an_idle_link():
    st = _no_local_stack(nblocks=8, link="constrained_10m")
    rt = st.move_time(4 * BB, "edge_hbm", "server_hbm") + st.move_time(4 * BB, "server_hbm", "edge_hbm")
    ev = [(0.0, "A", (1, 2, 3, 4), 4 * BS, 1.0), (1.0 + 3 * rt, "A", (1, 2, 3, 4, 5), 5 * BS, 1.0)]
    pf = _run(_no_local_stack(nblocks=8, link="constrained_10m"),
              StallOffloadAmortized(2.0, prefetch=True), ev, oracle_stalls=True)
    nopf = _run(_no_local_stack(nblocks=8, link="constrained_10m"),
                StallOffloadAmortized(2.0, prefetch=False), ev, oracle_stalls=True)
    assert pf.promotions == nopf.promotions == 4
    assert nopf.transfer_seconds > 10.0           # 4 blocks down at 10 Mb/s ~ 11.7 s
    assert pf.transfer_seconds == pytest.approx(0.0, abs=1e-6)
