"""Attribution of link queue wait to the session's own earlier transfers vs other sessions'
(2026-10-15: "how is there waiting time at one session?")."""
from edgekv.sim.cost import load_link
from edgekv.sim.engine import Engine
from edgekv.sim.policies.edge_aware import StallOffload
from edgekv.sim.tiers import LinkQueue
from test_cost_model_v2 import BS, KVB, _calib, _no_local_stack


def test_queue_attributes_wait_by_owner():
    q = LinkQueue(load_link("constrained_10m"))           # 10 Mb/s = 1.25 MB/s
    q.reserve(125e6, "up", 0.0, owner="A")               # busy 0..100
    q.reserve(125e6, "up", 10.0, owner="B")              # waits 90 s, all behind A
    assert (q.last_wait_self, q.last_wait_other) == (0.0, 90.0)
    q.reserve(1.0, "up", 10.0, owner="A")                # waits 190: 90 behind itself, 100 behind B
    assert abs(q.last_wait_self - 90.0) < 1e-9 and abs(q.last_wait_other - 100.0) < 1e-9
    q.reserve(1.0, "down", 50.0, owner="A", not_before=80.0)   # idle direction: only data availability
    assert (q.last_wait_self, q.last_wait_other, q.last_wait_avail) == (0.0, 0.0, 30.0)


def _run(stack, policy, events, **kw):
    return Engine(events, stack, policy, BS, KVB, _calib(), occupancy_every=0, **kw).run()


def test_lone_session_waits_only_on_itself():
    """One session offloads a 200-block context at the start of a 301 s stall; the upload
    takes ~580 s at 10 Mb/s, so its return waits for its own data, never for anyone else."""
    chain = tuple(range(1, 201))
    ev = [(0.0, "A", chain, 200 * BS, 1.0), (302.0, "A", chain + (201,), 201 * BS, 1.0)]
    r = _run(_no_local_stack(nblocks=400), StallOffload(300.0), ev, oracle_stalls=True)
    assert r.link_queue_wait_seconds > 200.0
    assert r.link_queue_wait_other_s == 0.0
    assert r.link_queue_wait_self_s + r.link_queue_wait_avail_s > 200.0
    tot = r.link_queue_wait_self_s + r.link_queue_wait_other_s + r.link_queue_wait_avail_s
    assert abs(tot - r.link_queue_wait_seconds) < 1e-6


def test_second_session_waits_behind_the_first():
    """B's fetch (100 blocks, ~290 s down) is on the link when A's fetch is issued 1 s later:
    A waits ~289 s behind B, and that is attributed to 'other'."""
    a, b = tuple(range(1, 201)), tuple(range(1001, 1101))
    ev = [(0.0, "A", a, 200 * BS, 1.0), (1.0, "B", b, 100 * BS, 1.0),
          (1500.0, "B", b + (1101,), 101 * BS, 1.0), (1501.0, "A", a + (201,), 201 * BS, 1.0)]
    r = _run(_no_local_stack(nblocks=400), StallOffload(300.0), ev, oracle_stalls=True)
    assert r.link_queue_wait_other_s > 250.0
    tot = r.link_queue_wait_self_s + r.link_queue_wait_other_s + r.link_queue_wait_avail_s
    assert abs(tot - r.link_queue_wait_seconds) < 1e-6
