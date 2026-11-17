"""The vLLM-free half of edgekv.vllm_ext: cost tables, declared-need clock, gates, link schedule,
prompt synthesis, decision log. Same inputs -> same decisions as the simulator rules."""
from __future__ import annotations

import json

import pytest

from edgekv.sim.cost import load_calibration, load_link, recompute_time
from edgekv.traces.hashing import block_hashes
from edgekv.vllm_ext.costs import CostTables
from edgekv.vllm_ext.decisions import DecisionLog
from edgekv.vllm_ext.gates import (
    DROP,
    DROP_MARK,
    NOTHING,
    OFFLOAD,
    RELEASE,
    RETAIN,
    RETAIN_NO_PRESSURE,
    WRITEBACK,
    fetch_allowed,
    jit_time,
    stall_decision,
    victim_action,
)
from edgekv.vllm_ext.linkshape import IORateMeter, LinkSchedule
from edgekv.vllm_ext.prompts import synth_prompt
from edgekv.vllm_ext.sessions import ACTIVE, FINISHED, STALLED, SessionRegistry

CAMPUS = "campus_wan_phoenix"


# --- costs ------------------------------------------------------------------------------------
def test_cost_tables_match_sim_cost():
    c = CostTables(calibration="pace_gpu", link_profile=CAMPUS)
    calib, _ = load_calibration("pace_gpu")
    link = load_link(CAMPUS)
    assert c.kv_bytes_per_chunk == 64 * calib["models"]["qwen2.5-7b"]["kv_bytes_per_token"]
    n = 500                                   # 32k tokens
    assert c.recompute_s(n) == pytest.approx(recompute_time(n * 64, "server_gpu", calib))
    assert c.upload_s(n) == pytest.approx(link.transfer_time(c.bytes(n), "up"))
    assert c.fetch_s(n) == pytest.approx(link.transfer_time(c.bytes(n), "down"))
    assert c.fetch_s(n, backlog_down_s=3.0) == pytest.approx(c.fetch_s(n) + 3.0)
    assert c.d_min_s(n) == pytest.approx(2.0 * (c.upload_s(n) + c.fetch_s(n)))
    assert c.recompute_s(0) == 0.0 and c.upload_s(0) == 0.0


def test_campus_link_never_eligible_lan_is():
    # 3.4 GB of KV (60k tokens) over 74.7 Mb/s is minutes; re-prefill is ~8 s.
    campus = CostTables(calibration="pace_gpu", link_profile=CAMPUS)
    n = 60_000 // 64
    assert campus.fetch_s(n) > 300 and campus.recompute_s(n) < 20
    assert not campus.fetch_eligible(n) and not campus.preserve_eligible(n)
    lan = CostTables(calibration="pace_gpu", link_profile="lan_10g")
    assert lan.fetch_eligible(n) and lan.preserve_eligible(n)
    # K scaling divides the link times, not recompute
    k4 = CostTables(calibration="pace_gpu", link_profile=CAMPUS, K=4.0)
    assert k4.fetch_s(n) == pytest.approx(campus.fetch_s(n) / 4.0)
    assert k4.recompute_s(n) == pytest.approx(campus.recompute_s(n))


def test_cost_table_dump(tmp_path):
    c = CostTables(calibration="pace_gpu", link_profile=CAMPUS)
    c.dump(tmp_path / "t.json", max_chunks=64)
    d = json.loads((tmp_path / "t.json").read_text())
    assert d["calibration_sha256"] == c.calib_sha and d["rows"][-1]["chunks"] == 64
    assert "fetch_eligible" in d["rows"][0]


# --- sessions: the declared-need clock -------------------------------------------------------
def _params(sid, ordinal=0, d=100.0, final=False, wave=None, n=6400):
    return {"session_id": sid, "ordinal": ordinal, "declared_duration_s": d, "final": final,
            "launch_wave": wave, "n_tokens": n}


def test_need_at_mirrors_session_key():
    reg = SessionRegistry()
    st = reg.on_request_start(_params("a", d=100.0), now=0.0)
    assert reg.need_at("a", 5.0) == 5.0                       # active: needed now
    reg.on_request_finished("a", ["k1", "k2"], now=10.0)
    assert st.state == STALLED and st.t_return == 110.0
    assert reg.need_at("a", 50.0) == 110.0                    # stalled: the declared return
    # overdue: away longer than declared -> at least as long again (max(declared, elapsed))
    assert reg.need_at("a", 150.0) == 150.0 + max(100.0, 140.0)
    assert reg.need_at("a", 120.0) == 120.0 + max(100.0, 110.0)
    assert reg.need_at("zzz", 0.0) == float("inf")
    reg.on_request_start(_params("a", ordinal=1, final=True), now=200.0)
    reg.on_request_finished("a", ["k1", "k2", "k3"], now=210.0)
    assert st.state == FINISHED and reg.need_at("a", 300.0) == float("inf")


def test_jit_requests_do_not_touch_session_state():
    reg = SessionRegistry()
    reg.on_request_start(_params("a", d=100.0), now=0.0)
    reg.on_request_finished("a", ["k1"], now=1.0)
    assert reg.on_request_start({"session_id": "a", "jit": True}, now=50.0) is None
    assert reg.sessions["a"].state == STALLED


def test_first_stall_after_launch():
    reg = SessionRegistry()
    a = reg.on_request_start(_params("a", wave=0), now=0.0)
    reg.on_request_start(_params("b", wave=0), now=0.0)
    reg.on_request_start(_params("c", wave=1), now=0.0)
    reg.on_request_finished("a", ["ka"], now=5.0)
    assert reg.first_stall_after_launch(a)                    # b shares the wave and is live
    reg.on_request_start(_params("a", ordinal=1, wave=0), now=200.0)
    reg.on_request_finished("a", ["ka"], now=205.0)
    assert not reg.first_stall_after_launch(a)                # only the first stall
    solo = reg.on_request_start(_params("s", wave=None), now=0.0)
    assert not reg.first_stall_after_launch(solo)


# --- gates ------------------------------------------------------------------------------------
def _setup(link, mode, *, declared=1000.0, n_keys=100, others_active=0, free=0, wave=None):
    costs = CostTables(calibration="pace_gpu", link_profile=link)
    reg = SessionRegistry()
    st = reg.on_request_start(_params("s", d=declared, wave=wave), now=0.0)
    keys = [("s", i) for i in range(n_keys)]
    resident = set(keys)
    for j in range(others_active):
        o = reg.on_request_start(_params(f"o{j}", d=50.0), now=0.0)
        o.keys = [(f"o{j}", i) for i in range(n_keys)]      # active, wants n_keys chunks not resident
    reg.on_request_finished("s", keys, now=1.0)
    return costs, reg, st, resident


def _decide(costs, reg, st, resident, mode, free=0, up=0.0, down=0.0):
    return stall_decision(st, reg, costs, mode=mode, now=1.0, resident=resident, free_chunks=free,
                          backlog_up_s=up, backlog_down_s=down)


def test_stall_decision_branches_match_pressure_aware():
    # no pressure -> retain (proactive); lazy always retains outside the launch bypass
    costs, reg, st, res = _setup("lan_10g", "proactive", others_active=0)
    assert _decide(costs, reg, st, res, "proactive", free=0).action == RETAIN_NO_PRESSURE
    assert _decide(costs, reg, st, res, "lazy", free=0).action == RETAIN
    # pressure + fast link + long stall -> offload
    costs, reg, st, res = _setup("lan_10g", "proactive", others_active=2, declared=1000.0)
    d = _decide(costs, reg, st, res, "proactive", free=10)
    assert d.action == OFFLOAD and d.estimates["demand_chunks"] == 200
    # pressure but stall shorter than d_min -> drop_mark
    costs, reg, st, res = _setup("lan_10g", "proactive", others_active=2, declared=1e-6)
    assert _decide(costs, reg, st, res, "proactive").action == DROP_MARK
    # pressure on the campus link: recompute cheaper than reload -> drop_mark
    costs, reg, st, res = _setup(CAMPUS, "proactive", others_active=2, declared=1e9)
    assert _decide(costs, reg, st, res, "proactive").action == DROP_MARK
    # nothing resident without a server copy
    costs, reg, st, res = _setup("lan_10g", "proactive", others_active=2)
    st.server_keys = set(st.keys)
    assert _decide(costs, reg, st, res, "proactive").action == NOTHING


def test_first_stall_after_launch_bypasses_pressure_even_in_lazy_mode():
    # 500 chunks = 32k tokens: on 10 GbE the round trip (2.9 s) beats re-prefill (3.4 s); at
    # 100 chunks it does not (0.6 s vs 0.5 s) -- the quadratic prefill is what makes KV worth keeping
    costs, reg, st, res = _setup("lan_10g", "lazy", wave=0, declared=1000.0, n_keys=500)
    reg.on_request_start(_params("twin", wave=0), now=0.0)
    assert _decide(costs, reg, st, res, "lazy").action == OFFLOAD
    costs, reg, st, res = _setup("lan_10g", "lazy", wave=0, declared=1000.0, n_keys=100)
    reg.on_request_start(_params("twin", wave=0), now=0.0)
    assert _decide(costs, reg, st, res, "lazy").action == DROP_MARK
    costs, reg, st, res = _setup(CAMPUS, "lazy", wave=0, declared=1000.0)
    reg.on_request_start(_params("twin", wave=0), now=0.0)
    assert _decide(costs, reg, st, res, "lazy").action == DROP_MARK


def test_victim_action_and_fetch_gate():
    lan = CostTables(calibration="pace_gpu", link_profile="lan_10g")
    campus = CostTables(calibration="pace_gpu", link_profile=CAMPUS)
    reg = SessionRegistry()
    st = reg.on_request_start(_params("s"), now=0.0)
    keys = [("s", i) for i in range(500)]
    reg.on_request_finished("s", keys, now=1.0)
    assert victim_action(None, keys, lan, backlog_up_s=0, backlog_down_s=0).action == DROP
    assert victim_action(st, keys, lan, backlog_up_s=0, backlog_down_s=0).action == WRITEBACK
    assert victim_action(st, keys[:50], lan, backlog_up_s=0, backlog_down_s=0).action == WRITEBACK   # judged as part of the 500-chunk prefix
    small = reg.on_request_start(_params("t"), now=0.0)
    reg.on_request_finished("t", keys[:50], now=1.0)
    assert victim_action(small, keys[:50], lan, backlog_up_s=0, backlog_down_s=0).action == DROP   # a 50-chunk session is too small to pay
    assert victim_action(st, keys, campus, backlog_up_s=0, backlog_down_s=0).action == DROP
    st.server_keys = set(keys)
    assert victim_action(st, keys, campus, backlog_up_s=0, backlog_down_s=0).action == RELEASE
    # a loaded link flips an otherwise-eligible write-back to drop; only the chunks without a
    # server copy are priced
    st.server_keys = set(keys[:100])
    assert victim_action(st, keys, lan, backlog_up_s=0, backlog_down_s=0).n_chunks == 400
    d = victim_action(st, keys, lan, backlog_up_s=1e6, backlog_down_s=0)
    assert d.action == DROP and d.n_chunks == 400
    ok, est = fetch_allowed(50, lan, backlog_down_s=0.0)
    assert ok and est["F_s"] < est["R_s"]
    assert not fetch_allowed(50, campus, backlog_down_s=0.0)[0]
    assert not fetch_allowed(0, lan, backlog_down_s=0.0)[0]


def test_new_chain_stored_by_a_running_request_is_priced_as_its_prefix():
    """Fix (l), 15764211 s3/1: the running request's chunks did not extend the recorded prefix (a new
    chain), so they were priced as a 31-chunk batch (R 47 ms) -> DROP, while the same prefix priced whole
    (293 chunks) is preserve-eligible at 40 GbE. With the request's prompt size as the hint they are the
    prefix being built; nothing of a new chain is on the server yet."""
    lan = CostTables(calibration="pace_gpu", link_profile="lan_10g")
    reg = SessionRegistry()
    st = reg.on_request_start(_params("s"), now=0.0)
    old = [("s", i) for i in range(27)]
    reg.on_request_finished("s", old, now=1.0)
    reg.on_request_start(_params("s", ordinal=1, n=64 * 500), now=100.0)          # a 500-chunk prompt, new chain
    assert st.state == ACTIVE and st.keys == old
    fresh = [("s2", i) for i in range(31)]                                      # none of these is in st.keys
    alone = victim_action(st, fresh, lan, backlog_up_s=0, backlog_down_s=0)
    assert alone.action == DROP and not alone.estimates["whole_prefix"]           # the old behaviour, for reference
    d = victim_action(st, fresh, lan, backlog_up_s=0, backlog_down_s=0, prefix_hint=500)
    assert d.action == WRITEBACK and d.estimates["whole_prefix"] and d.estimates["new_chain"]
    assert d.estimates["prefix_chunks"] == 500 and d.estimates["missing_chunks"] == 500
    # a stalled session's unrelated old chain is still priced alone (the hint only applies while ACTIVE)
    reg.on_request_finished("s", [("s2", i) for i in range(500)], now=200.0)
    assert st.state == STALLED
    assert not victim_action(st, old, lan, backlog_up_s=0, backlog_down_s=0, prefix_hint=500).estimates["whole_prefix"]


def test_jit_time_floors_the_fetch_at_the_observed_io_rate():
    """Fix (n): F(n) at the link's rate started 15764211's fetches too late when the disk read at half the
    link's speed; the tier's observed rate floors the lead. A floor above the link's rate changes nothing."""
    lan = CostTables(calibration="pace_gpu", link_profile="lan_10g")
    reg = SessionRegistry()
    st = reg.on_request_start(_params("s", d=1000.0), now=0.0)
    reg.on_request_finished("s", [("s", i) for i in range(500)], now=1.0)
    base = jit_time(st, 500, lan, now=1.0, backlog_down_s=0.0)
    assert base == pytest.approx(st.t_return - lan.fetch_s(500))
    slow = jit_time(st, 500, lan, now=1.0, backlog_down_s=0.0, io_floor_bps=lan.bytes(500) / (4 * lan.fetch_s(500)))
    assert slow == pytest.approx(st.t_return - 4 * lan.fetch_s(500))
    fast = jit_time(st, 500, lan, now=1.0, backlog_down_s=0.0, io_floor_bps=1e15)
    assert fast == pytest.approx(base)
    assert jit_time(st, 500, lan, now=1.0, backlog_down_s=0.0, io_floor_bps=None) == pytest.approx(base)


def test_io_rate_meter_learns_from_large_jobs_only():
    m = IORateMeter(alpha=0.5, min_bytes=1000)
    assert m.bps("down") is None
    m.observe("down", 100, 1.0)                       # latency-dominated: ignored
    assert m.bps("down") is None and m.jobs["down"] == 0
    m.observe("down", 4000, 2.0)                      # 2000 B/s
    m.observe("down", 8000, 2.0)                      # 4000 B/s -> EWMA 3000
    assert m.bps("down") == pytest.approx(3000) and m.min_rate["down"] == 2000 and m.jobs["down"] == 2
    m.observe("up", 5000, 0.0)                        # no time, no sample
    assert m.bps("up") is None
    snap = m.snapshot()
    assert snap["bps"] == {"up": None, "down": 3000} and snap["jobs"] == {"up": 0, "down": 2}


def test_jit_time_is_return_minus_fetch_minus_backlog():
    lan = CostTables(calibration="pace_gpu", link_profile="lan_10g")
    reg = SessionRegistry()
    st = reg.on_request_start(_params("s", d=500.0), now=0.0)
    reg.on_request_finished("s", [("s", i) for i in range(50)], now=10.0)
    t = jit_time(st, 50, lan, now=10.0, backlog_down_s=2.0, slack=1.0)
    assert t == pytest.approx(510.0 - lan.fetch_s(50) - 2.0)
    assert jit_time(st, 50, lan, now=10.0, backlog_down_s=0.0, slack=1e9) == 10.0   # never before now
    assert jit_time(st, 0, lan, now=10.0, backlog_down_s=0.0) is None


# --- link schedule ----------------------------------------------------------------------------
class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_link_schedule_serialises_per_direction_and_scales_with_K():
    clk = FakeClock(100.0)
    ls = LinkSchedule(down_bps=8e6, up_bps=8e6, rtt_s=0.1, clock=clk)      # 1 MB/s each way
    r1 = ls.reserve(1, "up", 1_000_000)                 # 1 s + rtt
    r2 = ls.reserve(2, "up", 1_000_000)                 # queued behind job 1
    r3 = ls.reserve(3, "down", 500_000)                 # other direction: independent
    assert r1 == pytest.approx(101.1) and r2 == pytest.approx(102.1) and r3 == pytest.approx(100.6)
    assert ls.backlog_s("up") == pytest.approx(2.0) and ls.backlog_s("down") == pytest.approx(0.5)
    assert ls.release_due({1, 2, 3}) == []              # fs may be done; the link is not
    clk.t = 101.2
    assert sorted(ls.release_due({1, 2, 3})) == [1, 3]
    clk.t = 103.0
    assert ls.release_due({2}) == [2] and ls.pending() == 0
    snap = ls.snapshot()
    assert snap["bytes"] == {"up": 2_000_000, "down": 500_000} and snap["queue_wait_s"]["up"] == pytest.approx(1.0)
    fast = LinkSchedule(down_bps=8e6, up_bps=8e6, rtt_s=0.1, K=4.0, clock=FakeClock(0.0))
    assert fast.reserve(9, "up", 1_000_000) == pytest.approx(0.25 + 0.025)


def test_link_schedule_from_profile():
    ls = LinkSchedule(CAMPUS, clock=FakeClock(0.0))
    link = load_link(CAMPUS)
    assert ls.down.bps == link.bandwidth_bps and ls.up.bps == link.bandwidth_up_bps and ls.rtt_s == link.rtt_s


# --- prompts ----------------------------------------------------------------------------------
def test_synth_prompt_reproduces_prefix_structure():
    vocab = 151_936
    a = (11, 22, 33)
    b = (11, 22, 33, 44, 55)
    c = (11, 99, 33, 44, 55)
    pa, pb, pc = synth_prompt(a, 192, vocab), synth_prompt(b, 320, vocab), synth_prompt(c, 320, vocab)
    assert pb[:192] == pa and len(pb) == 320
    ha, hb, hc = block_hashes(pa, 64), block_hashes(pb, 64), block_hashes(pc, 64)
    assert hb[:3] == ha and hb[1] != hc[1] and hc[0] == hb[0]
    assert all(1000 <= x < vocab - 1000 for x in pb)
    # length honoured: cut and pad
    assert len(synth_prompt(b, 300, vocab)) == 300 and len(synth_prompt(a, 250, vocab)) == 250
    assert synth_prompt(a, 250, vocab)[:192] == pa
    assert synth_prompt(a, 250, vocab) == synth_prompt(a, 250, vocab)          # deterministic


# --- decision log -----------------------------------------------------------------------------
def test_decision_log_roundtrip(tmp_path):
    clk = FakeClock(5.0)
    log = DecisionLog(tmp_path / "d" / "decisions.jsonl", clock=clk)
    log.log("writeback", "s1", 3, chunks=10, nbytes=1234, reason="x", R_s=1.5, keys={b"\x01"})
    log.log("jit_fired", "s1", 3)
    log.close()
    rows = [json.loads(l) for l in (tmp_path / "d" / "decisions.jsonl").read_text().splitlines()]
    assert [r["event"] for r in rows] == ["writeback", "jit_fired"] and rows[0]["t"] == 5.0
    assert rows[0]["keys"] == ["01"] and log.summary() == {"writeback": 1, "jit_fired": 1}


def test_zero_gap_is_a_declaration_not_the_end():
    """AgentX fan-out: gap 0 means the next request follows at once (smoke 15408195 closed 9
    sessions on it). Only None / final ends a session."""
    reg = SessionRegistry()
    reg.on_request_start(_params("z", d=0.0), now=0.0)
    st = reg.on_request_finished("z", [("z", 0)], now=1.0)
    assert st.state == STALLED and st.t_return == 1.0 and reg.need_at("z", 1.0) == 1.0
    reg.on_request_start(_params("f", d=None), now=0.0)
    assert reg.on_request_finished("f", [("f", 0)], now=1.0).state == FINISHED
    reg.on_request_start(_params("g", d=50.0, final=True), now=0.0)
    assert reg.on_request_finished("g", [("g", 0)], now=1.0).state == FINISHED


def test_victim_action_prices_the_whole_prefix():
    """The prefix is the unit: any 64-chunk batch of a 737-chunk prefix is judged by U(missing) +
    F(737) vs R(737) -- tail and head alike (smoke2 15416255 wrote tails back while heads were
    dropped). An older chain of the same session is priced alone; a finished session is dropped."""
    lan = CostTables(calibration="pace_gpu", link_profile="lan_10g")
    reg = SessionRegistry()
    st = reg.on_request_start(_params("s"), now=0.0)
    keys = [("s", i) for i in range(737)]
    reg.on_request_finished("s", keys, now=1.0)
    tail = victim_action(st, keys[-64:], lan, backlog_up_s=0, backlog_down_s=0)
    assert tail.action == WRITEBACK and tail.estimates["prefix_chunks"] == 737 and tail.n_chunks == 64
    head = victim_action(st, keys[:64], lan, backlog_up_s=0, backlog_down_s=0)
    assert head.action == WRITEBACK and head.estimates["prefix_chunks"] == 737 and head.estimates["missing_chunks"] == 737
    st.server_keys = set(keys[64:])
    assert victim_action(st, keys[:64], lan, backlog_up_s=0, backlog_down_s=0).estimates["missing_chunks"] == 64
    old_chain = [("s", "old", i) for i in range(40)]           # not in st.keys: a sub-agent's chain
    assert victim_action(st, old_chain, lan, backlog_up_s=0, backlog_down_s=0).action == DROP
    st.state = FINISHED
    assert victim_action(st, keys[-64:], lan, backlog_up_s=0, backlog_down_s=0).reason == "session finished"
