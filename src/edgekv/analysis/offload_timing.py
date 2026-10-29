"""E5 (2026-10-28): when should KV offload happen when 3-8 sessions share a congestible link?

Runs the closed-loop engine (sim/closed_loop.py) over small session sets under explicit arrival
schedules and timing rules (sim/policies/timing.py), and reports two objectives separately --
mean session completion latency and makespan -- with the link's congestion measured explicitly
(queueing delay by class, peak queued bytes, demand transfers held behind background ones; bytes
and busy time reported beside them, never folded into a score).

    python -m edgekv.analysis.offload_timing describe-pools
    python -m edgekv.analysis.offload_timing grid --set core --out results/e5 --jobs 23
    python -m edgekv.analysis.offload_timing search --pool similar --sessions 3 --schedule sim --out results/e5

WORKLOADS. AgentX sessions chosen by SIZE (not pickle order: the first eight sessions have 25-545
requests and 26-40 h spans), gaps retimed to the lab regimes by `traces.retime`; and the real
eight-channel battery-lab recording (results/raw/pace/runner/bat8_k48_14035925, physical clock),
channels as sessions. Every session set is a prefix of a fixed ordering, so session i is the same
session at every count and every policy sees identical workloads and schedules.

Everything trace-sized runs on a compute node (srun/sbatch); see scripts/remote/pace/e5_offload_timing.sbatch.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import functools
import itertools
import json
import os
import pathlib
import random
import subprocess
import time

from ..paths import REPO as EDGEKV_ROOT
from ..sim.closed_loop import ClosedLoopEngine, nominal_order, sessions_from_events
from ..sim.cost import load_calibration, load_stack
from ..sim.policies.belady import BeladyLeafTraceOrder, next_use_index
from ..sim.policies.cachettl import PinTTL
from ..sim.policies.edge_aware import LRULeafCostAware
from ..sim.policies.lru_leaf import LRULeafDemote, LRULeafDrop
from ..sim.policies.predicted_reuse import PredictedReuseDemote, PredictedReuseDrop
from ..sim.policies.timing import DECISIONS, RULES, ExplicitSchedule
from ..traces.agentx_bridge import _ensure_path
from ..traces.retime import retime_events
from .tier_sweep import DEVICES as _DEVICES

# plus a device that holds everything: the no-pressure floor for the "I cannot retain everything" set
DEVICES = {**_DEVICES, "unbounded_1pb": 1e15}

RESULTS = EDGEKV_ROOT / "results" / "e5"
BATTERY_RUN = EDGEKV_ROOT / "results" / "raw" / "pace" / "runner" / "bat8_k48_14035925"
MODEL = "qwen2.5-7b"
BLOCK = 64

# --- session pools -----------------------------------------------------------------
# AgentX has no short sessions (p10 = 27 requests, p10 peak context 95k tokens; 2026-10-28
# describe-pools), so a pool member is a session PREFIX: its first `req` requests, which is a valid
# agent trajectory in its own right. Filters are on that prefix: peak input tokens (= peak KV) and
# the longest as-collected gap (gaps above the human-pause threshold are kept as recorded by
# retime, so an hours-long pause would dominate a small case's completion time).
POOLS = {
    "similar": dict(req=10, max_tokens=(20_000, 60_000), max_gap_s=3_600.0),
    # no AgentX prefix is under ~40k tokens (the first request already carries the repository
    # context), so "small" is the bottom quartile of 6-request prefixes and "large" the top
    # quartile of 16-request prefixes: 6 vs 16 requests, ~2.5 vs ~6.5 GB of KV
    "small": dict(req=6, max_tokens=(30_000, 55_000), max_gap_s=3_600.0),
    "large": dict(req=16, max_tokens=(90_000, 130_000), max_gap_s=3_600.0),
}
# heterogeneous = alternate small and large sessions
HETERO = ("small", "large")

SCHEDULES = {
    "sim": lambda i, n: 0.0,
    "stagger60": lambda i, n: 60.0 * i,
    "stagger600": lambda i, n: 600.0 * i,
    "groups2x300": lambda i, n: 300.0 * (i // 2),
    "groups4x1800": lambda i, n: 1800.0 * (i // 4),
}

POLICIES = {
    "lru_drop": lambda ev: LRULeafDrop(),
    "lru_demote": lambda ev: LRULeafDemote(),
    "lru_cost_aware": lambda ev: LRULeafCostAware(),
    "pred_known": lambda ev: PredictedReuseDrop("known"),
    "pred_known_demote": lambda ev: PredictedReuseDemote("known"),
    "pred_known_costaware": lambda ev: PredictedReuseDemote("known", cost_aware=True),
    "ttl_learned": lambda ev: PinTTL("learned"),
    "belady_approx": lambda ev: BeladyLeafTraceOrder(next_use_index(ev)),
}

# (rule, eviction policy) arms. Background-transfer arms are run under both link disciplines;
# the others have only demand traffic and are identical under either, so fifo only.
ARMS = [
    ("retain", "lru_drop"), ("retain", "pred_known"), ("retain", "ttl_learned"), ("retain", "belady_approx"),
    ("retain", "lru_demote"), ("retain", "lru_cost_aware"),
    ("offload_now_60", "lru_drop"), ("offload_now_300", "lru_drop"), ("offload_now_300_jit", "lru_drop"),
    ("offload_amort", "lru_drop"), ("offload_amort_nopf", "lru_drop"), ("offload_idle", "lru_drop"),
    ("pressure_offload", "lru_drop"), ("pressure_cheapest", "lru_drop"), ("drop_or_offload", "lru_drop"),
]
BG_RULES = {"offload_now_60", "offload_now_300", "offload_now_300_jit", "offload_amort", "offload_amort_nopf",
            "offload_idle", "pressure_offload", "pressure_cheapest", "drop_or_offload", "schedule",
            "jit_prefetch", "jit_prefetch_backlog"}

CELL_KEY = ("workload", "pool", "sessions", "schedule", "regime", "seed", "device", "device_bytes", "link",
            "local_spill", "discipline", "rule", "policy", "gpu", "max_req", "slowdown", "resp", "kv_scale")


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=EDGEKV_ROOT).stdout.strip()
    except Exception:
        return "unknown"


# --- workloads --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _agentx_sessions():
    _ensure_path()
    from traces import agentx  # noqa: E402
    return agentx(None)


def session_stats(rs) -> dict:
    gaps = [rs[i]["t"] - (rs[i - 1]["t"] + rs[i - 1]["api"]) for i in range(1, len(rs))]
    return {"n_req": len(rs), "max_tokens": max(r["inn"] for r in rs), "max_blocks": max(len(r["hash_ids"]) for r in rs),
            "max_gap_s": max(gaps) if gaps else 0.0, "span_s": rs[-1]["t"] - rs[0]["t"],
            "sum_api_s": sum(r["api"] for r in rs)}


def pool_members(pool: str) -> list[int]:
    """AgentX session indices (pickle order) whose `req`-request prefix meets the pool's filter."""
    spec = POOLS[pool]
    out = []
    for i, rs in enumerate(_agentx_sessions()):
        if len(rs) < spec["req"]:
            continue
        st = session_stats(rs[:spec["req"]])
        if (spec["max_tokens"][0] <= st["max_tokens"] <= spec["max_tokens"][1]
                and st["max_gap_s"] <= spec["max_gap_s"]):
            out.append(i)
    return out


def pool_prefix(pool: str, idx: int) -> int:
    """Prefix length for AgentX session `idx` in `pool` (hetero alternates small/large)."""
    if pool == "hetero":
        for sub in HETERO:
            if idx in set(pool_members(sub)):
                return POOLS[sub]["req"]
    return POOLS[pool]["req"]


def pool_order(pool: str) -> list[int]:
    if pool == "hetero":
        a, b = pool_members(HETERO[0]), pool_members(HETERO[1])
        out = []
        for x, y in itertools.zip_longest(a, b):
            if x is not None:
                out.append(x)
            if y is not None:
                out.append(y)
        return out
    return pool_members(pool)


def agentx_workload(pool: str, n: int, regime: str, seed: int, max_req: int | None = None):
    """-> (sessions {sid: [Req]}, arrivals {sid: 0.0}, meta). sid = position in the pool order."""
    order = pool_order(pool)
    if len(order) < n:
        raise SystemExit(f"pool {pool!r} has {len(order)} sessions, {n} requested")
    chosen = order[:n]
    all_s = _agentx_sessions()
    ev = []
    for si, idx in enumerate(chosen):
        rs = all_s[idx][:pool_prefix(pool, idx)]
        if max_req:
            rs = rs[:max_req]
        for r in rs:
            chain = tuple((si << 24) | h for h in r["hash_ids"])
            ev.append((r["t"] - rs[0]["t"], si, chain, r["inn"], r["api"]))
    ev.sort(key=lambda e: (e[0], e[1]))
    ev = retime_events(ev, regime, seed=seed)
    sessions, arrivals = sessions_from_events(ev)
    meta = {"agentx_ids": chosen, "prefix": {si: pool_prefix(pool, idx) for si, idx in enumerate(chosen)},
            "per_session": {si: session_stats(all_s[idx][:pool_prefix(pool, idx)]) for si, idx in enumerate(chosen)}}
    return sessions, arrivals, meta


def battery_workload(n: int, max_req: int | None = None, run_dir: pathlib.Path = BATTERY_RUN):
    from ..runner.convert import events_from_sessions
    from ..runner.to_schema import read_rows, sessions_from_rows
    rows = read_rows(run_dir)
    sess = [s for s in sessions_from_rows(rows, tok_per_block=BLOCK, clock="physical") if len(s.requests) >= 10]
    sess.sort(key=lambda s: s.session_id)
    if len(sess) < n:
        raise SystemExit(f"battery recording has {len(sess)} channels, {n} requested")
    sess = sess[:n]
    if max_req:
        # the LAST max_req cycles: prompts grow ~233 tokens per cycle, so the early cycles hold
        # ~0.1 GB of KV per channel and nothing is under pressure; the final cycles hold 1.2-1.35 GB
        for s in sess:
            s.requests = s.requests[-max_req:]
            for i, r in enumerate(s.requests):
                r.round_idx = i
    ev = events_from_sessions(sess, namespace="session", allow_missing_api=True)
    sessions, arrivals = sessions_from_events(ev)
    # the recording's channels start within seconds of each other; the schedule sets the offsets
    for sid in arrivals:
        reqs = sessions[sid]
        arrivals[sid] = 0.0
    meta = {"channels": [s.session_id for s in sess], "run_dir": str(run_dir), "window": f"last {max_req}" if max_req else "all"}
    return sessions, arrivals, meta


def apply_schedule(arrivals: dict, schedule: str) -> dict:
    fn = SCHEDULES[schedule]
    sids = sorted(arrivals)
    return {sid: fn(i, len(sids)) for i, sid in enumerate(sids)}


def build_workload(cell: dict):
    if cell["workload"] == "agentx":
        sessions, arrivals, meta = agentx_workload(cell["pool"], cell["sessions"], cell["regime"],
                                                  cell["seed"], cell.get("max_req"))
    elif cell["workload"] == "battery":
        sessions, arrivals, meta = battery_workload(cell["sessions"], cell.get("max_req"))
    else:
        raise KeyError(cell["workload"])
    arrivals = apply_schedule(arrivals, cell["schedule"])
    return sessions, arrivals, meta


def workload_summary(sessions: dict, arrivals: dict, bb: float) -> dict:
    out = {}
    for sid, reqs in sessions.items():
        gaps = [r.gap_s for r in reqs if r.gap_s is not None]
        out[sid] = {"arrival": arrivals[sid], "n_req": len(reqs),
                    "peak_blocks": max(len(r.chain) for r in reqs),
                    "peak_kv_gb": max(len(r.chain) for r in reqs) * bb / 1e9,
                    "sum_api_s": sum(r.api_s for r in reqs), "sum_gap_s": sum(gaps),
                    "gap_p50_s": sorted(gaps)[len(gaps) // 2] if gaps else 0.0,
                    "gap_max_s": max(gaps) if gaps else 0.0}
    return out


# --- stack / engine --------------------------------------------------------------------
def build_stack(device_bytes: float, link: str, local_spill: bool):
    caps = {"edge_hbm": float(device_bytes), "edge_dram": 16e9 if local_spill else 0.0, "edge_nvme": 0.0,
            "server_hbm": 64e9, "server_dram": 512e9}
    return load_stack("edge_gpu", ["thinkpad_cpu_edge", "pace_gpu"], link_profile=link, capacity_overrides=caps,
                      allow_uncalibrated=["server_hbm", "server_nvme", "edge_hbm"], link_model="fifo")


def run_one(cell: dict, sessions: dict, arrivals: dict, timing=None, keep_records: bool = False) -> dict:
    calib, _sha = load_calibration("pace_gpu")
    # kv_scale < 1 models a quantised KV (0.5 = int8, 0.25 = int4) against the measured fp16 geometry:
    # it changes every transfer's bytes and the device's block count, not the prefill (tier_sweep's axis)
    kvb = int(round(calib["models"][MODEL]["kv_bytes_per_token"] * float(cell.get("kv_scale", 1.0))))
    stack = build_stack(cell["device_bytes"], cell["link"], cell["local_spill"])
    ev, nidx = nominal_order(sessions, arrivals)
    policy = POLICIES[cell["policy"]](ev)
    rule = timing if timing is not None else RULES[cell["rule"]]()
    t0 = time.time()
    eng = ClosedLoopEngine(sessions, arrivals, stack, policy, BLOCK, kvb, calib, device="server_gpu",
                           gpu=cell.get("gpu", "fifo"), link_discipline=cell["discipline"], timing=rule,
                           oracle_stalls=True, recompute_scale=float(cell.get("slowdown", 1.0)),
                           nominal_index=nidx, response_model=cell.get("resp", "add"))
    res = eng.run()
    row = {**cell, **res.summary(), "per_session": res.per_session, "wall_s": time.time() - t0,
           "oracle_stalls": True, "block_size": BLOCK, "kv_bytes_per_token": kvb,
           "calibration_sha": _sha[:12], "git_sha": git_sha()}
    if keep_records:
        row["_records"] = {"per_request": res.per_request, "transfers": res.transfers,
                           "offload_events": res.offload_events}
    return row


def cell_key(c: dict) -> tuple:
    return tuple(json.dumps(c.get(k), sort_keys=True, default=str) for k in CELL_KEY)


# --- grids --------------------------------------------------------------------------------
def _cells(workload, pools, sessions, schedules, regimes, seeds, devices, links, local_spills,
           arms, disciplines=("fifo", "priority"), gpu="fifo", max_req=None, slowdown=1.0, resp="add", kv_scale=1.0):
    out = []
    for pool, n, sch, reg, seed, dev, link, spill in itertools.product(
            pools, sessions, schedules, regimes, seeds, devices, links, local_spills):
        for rule, pol in arms:
            for disc in disciplines:
                if disc != "fifo" and rule not in BG_RULES:
                    continue
                out.append({"workload": workload, "pool": pool, "sessions": n, "schedule": sch, "regime": reg,
                            "seed": seed, "device": dev, "device_bytes": DEVICES[dev], "link": link,
                            "local_spill": spill, "discipline": disc, "rule": rule, "policy": pol, "gpu": gpu,
                            "max_req": max_req, "slowdown": slowdown, "resp": resp, "kv_scale": kv_scale})
    return out


def grid(set_name: str) -> list[dict]:
    S = list(range(3, 9))
    if set_name == "smoke":
        return _cells("agentx", ["similar"], [4], ["sim"], ["lab_mid"], [0], ["rtx3090_24g"],
                      ["campus_wan_phoenix"], [False], ARMS)
    if set_name == "core":
        cells = _cells("agentx", ["similar", "hetero"], S, ["sim", "stagger600", "groups2x300"], ["lab_mid"], [0],
                       ["rtx3090_24g"], ["campus_wan_phoenix"], [False], ARMS)
        cells += _cells("agentx", ["similar"], S, ["sim", "stagger600"], ["lab_mid"], [1, 2],
                        ["rtx3090_24g"], ["campus_wan_phoenix"], [False], ARMS)
        cells += _cells("battery", ["battery"], S, ["sim", "stagger600"], ["recorded"], [0],
                        ["rtx3090_24g", "jetson_orin_8g"], ["campus_wan_phoenix"], [False], ARMS, max_req=12)
        return cells
    if set_name == "expand":
        cells = _cells("agentx", ["similar"], S, ["sim", "stagger600"], ["lab_slow", "coding"], [0],
                       ["rtx3090_24g"], ["campus_wan_phoenix"], [False], ARMS)
        cells += _cells("agentx", ["similar"], S, ["sim", "stagger600"], ["lab_mid"], [0],
                        ["jetson_orin_8g", "jetson_agx_64g"], ["campus_wan_phoenix"], [False], ARMS)
        cells += _cells("agentx", ["similar"], S, ["sim", "stagger600"], ["lab_mid"], [0],
                        ["rtx3090_24g"], ["campus_x8"], [False], ARMS)
        cells += _cells("agentx", ["similar"], S, ["sim", "stagger600"], ["lab_mid"], [0],
                        ["rtx3090_24g"], ["campus_wan_phoenix"], [True], ARMS)
        cells += _cells("agentx", ["similar"], S, ["sim", "stagger600"], ["lab_mid"], [0],
                        ["rtx3090_24g"], ["campus_wan_phoenix"], [False], ARMS, gpu="none")
        cells += _cells("agentx", ["similar", "hetero"], S, ["stagger60", "groups4x1800"], ["lab_mid"], [0],
                        ["rtx3090_24g"], ["campus_wan_phoenix"], [False], ARMS)
        cells += _cells("battery", ["battery"], [8], ["sim"], ["recorded"], [0],
                        ["rtx3090_24g"], ["campus_wan_phoenix"], [False], ARMS, max_req=None)
        # a slower edge GPU (E2's edge_prefill_slowdown): recompute stops being nearly free, which
        # is the regime where offload timing can matter at all
        for slow in (4.0, 10.0):
            cells += _cells("agentx", ["similar"], S, ["sim", "stagger600"], ["lab_mid"], [0],
                            ["rtx3090_24g"], ["campus_wan_phoenix", "campus_x8"], [False], ARMS, slowdown=slow)
        return cells
    if set_name == "crossover":
        # where does offloading start to pay? reload/recompute ratio swept through link speed and
        # edge prefill speed, at four session counts; the arms that matter, fifo only
        arms = [("retain", "lru_drop"), ("retain", "pred_known"), ("retain", "belady_approx"),
                ("pressure_cheapest", "lru_drop"), ("pressure_offload", "lru_drop"), ("offload_amort", "lru_drop"),
                ("offload_now_300_jit", "lru_drop"), ("retain", "lru_demote")]
        cells = []
        for slow in (1.0, 4.0, 10.0, 30.0):
            cells += _cells("agentx", ["similar"], [4, 8, 12, 16], ["sim", "stagger600"], ["lab_mid"], [0], ["rtx3090_24g"],
                            ["campus_wan_phoenix", "campus_x2", "campus_x4", "campus_x8", "campus_x32"], [False], arms,
                            disciplines=("fifo",), slowdown=slow)
        # quantised KV: int8 and int4 make every transfer 2x / 4x cheaper, recompute unchanged
        for kvs in (0.5, 0.25):
            for slow in (1.0, 10.0):
                cells += _cells("agentx", ["similar"], [4, 8, 12, 16], ["sim", "stagger600"], ["lab_mid"], [0], ["rtx3090_24g"],
                                ["campus_wan_phoenix", "campus_x8"], [False], arms, disciplines=("fifo",), slowdown=slow, kv_scale=kvs)
        return cells
    if set_name == "literature":
        # the link classes of docs/14-autolab-link-survey.md, ordered by UPLOAD speed (the offload
        # direction): field cellular, GEO VSAT vessel, Starlink, business broadband, UMass commodity
        # campus (Xu et al. SC17), our measured campus VPN, lab LAN 1 GbE, UMass Science DMZ (Xu et al.
        # SC17), lab LAN 10 GbE
        links = ["cellular_field", "vessel_vsat", "starlink", "broadband_business", "umass_campus",
                 "campus_wan_phoenix", "lan_1g", "umass_dmz", "lan_10g"]
        arms = [("retain", "lru_drop"), ("retain", "pred_known"), ("retain", "belady_approx"),
                ("pressure_cheapest", "lru_drop"), ("pressure_offload", "lru_drop"), ("offload_amort", "lru_drop"),
                ("offload_now_300_jit", "lru_drop"), ("retain", "lru_demote")]
        cells = []
        for slow in (1.0, 4.0, 10.0, 30.0):
            cells += _cells("agentx", ["similar"], [8, 12, 16], ["sim", "stagger600"], ["lab_mid"], [0], ["rtx3090_24g"],
                            links, [False], arms, disciplines=("fifo",), slowdown=slow)
        return cells
    if set_name == "pressure":
        # "I cannot retain everything": working sets of 22-90 GB on an 8 GB (and 4 GB) device, across the
        # link classes where the loss can be moved around, with a no-pressure floor (40 GB device, retain)
        arms = [("retain", "lru_drop"), ("retain", "pred_known"), ("retain", "belady_approx"),
                ("retain", "lru_demote"), ("retain", "lru_cost_aware"),
                ("retain", "pred_known_demote"), ("retain", "pred_known_costaware"),
                ("jit_prefetch", "lru_demote"), ("jit_prefetch", "pred_known_demote"), ("jit_prefetch", "pred_known_costaware"),
                ("jit_prefetch_backlog", "pred_known_demote"), ("jit_prefetch_backlog", "lru_demote"),
                ("pressure_offload", "lru_drop"), ("pressure_cheapest", "lru_drop"), ("offload_idle", "lru_drop"),
                ("offload_amort", "lru_drop"), ("drop_or_offload", "lru_drop")]
        links = ["lan_1g", "umass_dmz", "broadband_business", "campus_wan_phoenix"]
        cells = []
        for slow in (1.0, 4.0, 10.0):
            cells += _cells("agentx", ["similar"], [8, 12, 16, 24, 32], ["sim", "stagger600"], ["lab_mid"], [0],
                            ["rtx3090_24g"], links, [False], arms, disciplines=("fifo",), slowdown=slow)
            cells += _cells("agentx", ["similar"], [8, 16], ["sim", "stagger600"], ["lab_mid"], [0],
                            ["jetson_orin_8g"], links, [False], arms, disciplines=("fifo",), slowdown=slow)
            # the floor: a device that holds everything (40 GB holds only ~14 of these sessions)
            cells += _cells("agentx", ["similar"], [8, 12, 16, 24, 32], ["sim", "stagger600"], ["lab_mid"], [0],
                            ["unbounded_1pb"], links, [False], [("retain", "lru_drop")], disciplines=("fifo",), slowdown=slow)
        return cells
    if set_name == "many":
        # the session ladder past 8 on the main setting and on the two settings where offload pays
        cells = _cells("agentx", ["similar"], [8, 12, 16, 24, 32], ["sim", "stagger600"], ["lab_mid"], [0], ["rtx3090_24g"],
                       ["campus_wan_phoenix"], [False], ARMS, disciplines=("fifo",))
        cells += _cells("agentx", ["similar"], [8, 12, 16, 24, 32], ["sim", "stagger600"], ["lab_mid"], [0], ["rtx3090_24g"],
                        ["campus_x8"], [False], ARMS, disciplines=("fifo",), slowdown=10.0)
        cells += _cells("agentx", ["similar"], [8, 12, 16, 24, 32], ["sim", "stagger600"], ["lab_mid"], [0], ["jetson_agx_64g"],
                        ["campus_wan_phoenix"], [False], ARMS, disciplines=("fifo",))
        return cells
    raise KeyError(set_name)


def _wkey(c: dict) -> tuple:
    return (c["workload"], c["pool"], c["sessions"], c["schedule"], c["regime"], c["seed"], c.get("max_req"))


def _run_job(args):
    cell, sessions, arrivals, keep = args
    try:
        return run_one(cell, sessions, arrivals, keep_records=keep)
    except Exception as e:      # pragma: no cover - reported in the row stream
        return {**cell, "error": f"{type(e).__name__}: {e}"}


def timeline_wanted(cell: dict) -> bool:
    return (cell["seed"] == 0 and cell["schedule"] in ("sim", "stagger600")
            and cell["sessions"] in (3, 4, 8) and cell["pool"] in ("similar", "battery"))


def cmd_grid(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "timelines").mkdir(exist_ok=True)
    cells = grid(a.set)
    if a.limit:
        cells = cells[:a.limit]
    done = set()
    if not a.no_resume:
        for p in list(out.glob("rows_*.jsonl")) + list(out.glob("rows_*.jsonl.gz")):
            import gzip
            for line in (gzip.open(p, "rt") if p.suffix == ".gz" else p.open()):
                try:
                    done.add(cell_key(json.loads(line)))
                except Exception:
                    pass
    todo = [c for c in cells if cell_key(c) not in done]
    print(f"grid {a.set}: {len(cells)} cells, {len(todo)} to run, {len(done)} present", flush=True)
    if a.dry_run:
        return
    rows_path = out / f"rows_{a.tag}.jsonl"
    meta_path = out / f"workloads_{a.tag}.json"
    workloads: dict = {}
    jobs = []
    for c in todo:
        wk = _wkey(c)
        if wk not in workloads:
            s, arr, meta = build_workload(c)
            calib, _ = load_calibration("pace_gpu")
            bb = BLOCK * int(calib["models"][MODEL]["kv_bytes_per_token"])
            workloads[wk] = (s, arr, {**meta, "sessions": workload_summary(s, arr, bb)})
        s, arr, _m = workloads[wk]
        jobs.append((c, s, arr, timeline_wanted(c) and a.timelines))
    with meta_path.open("w") as f:
        json.dump({json.dumps(k, default=str): m for k, (_s, _a, m) in workloads.items()}, f, indent=1, default=str)
    t0 = time.time()
    n_err = 0
    with rows_path.open("a") as f, cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for i, row in enumerate(ex.map(_run_job, jobs, chunksize=4)):
            recs = row.pop("_records", None)
            if recs is not None:
                name = "_".join(str(row[k]) for k in ("workload", "pool", "sessions", "schedule", "regime", "seed",
                                                      "device", "link", "discipline", "rule", "policy"))
                with (out / "timelines" / f"{name}.json").open("w") as tf:
                    json.dump({"cell": {k: row[k] for k in CELL_KEY}, **recs}, tf, default=str)
            if "error" in row:
                n_err += 1
                print("ERROR", row["error"], {k: row[k] for k in ("pool", "sessions", "rule", "policy", "discipline")}, flush=True)
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)} rows, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {len(jobs)} rows ({n_err} errors) in {time.time() - t0:.0f}s -> {rows_path}", flush=True)


# --- offline schedule search ---------------------------------------------------------------
def decided_stalls(sessions: dict, min_gap_s: float) -> list[tuple]:
    out = []
    for sid, reqs in sorted(sessions.items()):
        for r in reqs:
            if r.gap_s is not None and r.gap_s >= min_gap_s:
                out.append((sid, r.k))
    return out


def _eval_table(args):
    cell, sessions, arrivals, stalls, choice = args
    table = {st: d for st, d in zip(stalls, choice) if d != "retain"}
    row = run_one(cell, sessions, arrivals, timing=ExplicitSchedule(table, name="schedule"))
    keep = ("mean_completion_s", "makespan_s", "mean_added_delay_s", "max_added_delay_s", "link_bytes",
            "up_peak_queued_bytes", "down_peak_queued_bytes", "down_demand_wait_sum_s", "up_demand_wait_sum_s",
            "down_demand_behind_bg_s", "down_demand_behind_bg_n", "recomputed_tokens", "hit_rate",
            "offload_blocks", "prefetch_blocks", "proactive_drop_blocks", "prefetch_late")
    return {"choice": list(choice), **{k: row.get(k) for k in keep}}


def cmd_search(a):
    out = pathlib.Path(a.out)
    (out / "search").mkdir(parents=True, exist_ok=True)
    cell = {"workload": a.workload, "pool": a.pool, "sessions": a.sessions, "schedule": a.schedule,
            "regime": a.regime, "seed": a.seed, "device": a.device, "device_bytes": DEVICES[a.device],
            "link": a.link, "local_spill": False, "discipline": a.discipline, "rule": "schedule",
            "policy": a.policy, "gpu": a.gpu, "max_req": a.max_req, "slowdown": a.slowdown, "resp": a.resp, "kv_scale": 1.0}
    sessions, arrivals, meta = build_workload(cell)
    stalls = decided_stalls(sessions, a.min_gap)
    menu = list(DECISIONS) if a.menu == "all" else ["retain", "drop", "offload_jit"]
    n = len(stalls)
    combos = len(menu) ** n
    mode = "exhaustive" if combos <= a.exhaustive_max else "coordinate-descent"
    if mode == "coordinate-descent" and len(menu) ** n > a.exhaustive_max and a.menu == "all":
        menu3 = ["retain", "drop", "offload_jit"]
        if len(menu3) ** n <= a.exhaustive_max:
            menu, mode = menu3, "exhaustive"
    print(f"search: {n} decided stalls (gap >= {a.min_gap:g}s), menu {menu}, {mode}, "
          f"{combos if mode == 'exhaustive' else 'n/a'} combinations", flush=True)
    evals = []
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        if mode == "exhaustive":
            jobs = ((cell, sessions, arrivals, stalls, ch) for ch in itertools.product(menu, repeat=n))
            for r in ex.map(_eval_table, jobs, chunksize=16):
                evals.append(r)
        else:
            rng = random.Random(a.seed)
            seen: dict = {}

            def ev_many(choices):
                need = [c for c in choices if tuple(c) not in seen]
                for r in ex.map(_eval_table, [(cell, sessions, arrivals, stalls, c) for c in need]):
                    seen[tuple(r["choice"])] = r
                    evals.append(r)
                return [seen[tuple(c)] for c in choices]

            bests = {}
            for obj in ("mean_completion_s", "makespan_s"):
                best = None
                starts = [tuple(["retain"] * n), tuple(["offload_jit"] * n), tuple(["drop"] * n)]
                starts += [tuple(rng.choice(menu) for _ in range(n)) for _ in range(a.restarts - 3)]
                for start in starts:
                    cur = list(start)
                    cur_v = ev_many([cur])[0][obj]
                    improved = True
                    sweeps = 0
                    while improved and sweeps < 6:
                        improved, sweeps = False, sweeps + 1
                        for i in range(n):
                            cands = [cur[:i] + [d] + cur[i + 1:] for d in menu if d != cur[i]]
                            rs = ev_many(cands)
                            j = min(range(len(rs)), key=lambda q: rs[q][obj])
                            if rs[j][obj] < cur_v - 1e-9:
                                cur, cur_v, improved = cands[j], rs[j][obj], True
                    if best is None or cur_v < best[obj]:
                        best = seen[tuple(cur)]
                bests[obj] = best
    wall = time.time() - t0
    result = {"cell": cell, "meta": meta, "stalls": stalls, "menu": menu, "mode": mode,
              "n_evaluations": len(evals), "wall_s": wall, "git_sha": git_sha(),
              "best": {}, "baselines": {}}
    for obj in ("mean_completion_s", "makespan_s"):
        best = min(evals, key=lambda r: r[obj])
        result["best"][obj] = best
    result["all_retain"] = next((r for r in evals if all(c == "retain" for c in r["choice"])), None)
    result["all_offload_jit"] = next((r for r in evals if all(c == "offload_jit" for c in r["choice"])), None)
    result["all_drop"] = next((r for r in evals if all(c == "drop" for c in r["choice"])), None)
    # heuristic arms on the same case
    for rule, pol in ARMS:
        for disc in (("fifo", "priority") if rule in BG_RULES else ("fifo",)):
            c2 = {**cell, "rule": rule, "policy": pol, "discipline": disc}
            row = run_one(c2, sessions, arrivals)
            result["baselines"][f"{rule}/{pol}/{disc}"] = {k: row.get(k) for k in (
                "mean_completion_s", "makespan_s", "mean_added_delay_s", "max_added_delay_s", "link_bytes",
                "up_peak_queued_bytes", "down_peak_queued_bytes", "down_demand_wait_sum_s", "up_demand_wait_sum_s",
                "down_demand_behind_bg_s", "recomputed_tokens", "hit_rate", "offload_blocks", "prefetch_blocks",
                "proactive_drop_blocks")}
    if a.keep_evals:
        result["evaluations"] = evals
    name = f"search_{a.workload}_{a.pool}_s{a.sessions}_{a.schedule}_{a.regime}_seed{a.seed}_{a.device}_{a.link}_{a.discipline}_{a.policy}" \
           + (f"_r{a.max_req}" if a.max_req else "") + f"_x{a.slowdown:g}_{a.resp}_{a.menu}.json"
    with (out / "search" / name).open("w") as f:
        json.dump(result, f, indent=1, default=str)
    print(f"best mean completion {result['best']['mean_completion_s']['mean_completion_s']:.1f}s "
          f"{result['best']['mean_completion_s']['choice']}", flush=True)
    print(f"best makespan {result['best']['makespan_s']['makespan_s']:.1f}s {result['best']['makespan_s']['choice']}", flush=True)
    print(f"{len(evals)} evaluations in {wall:.0f}s -> {out / 'search' / name}", flush=True)


def cmd_describe(a):
    calib, _ = load_calibration("pace_gpu")
    bb = BLOCK * int(calib["models"][MODEL]["kv_bytes_per_token"])
    stats = [session_stats(rs) for rs in _agentx_sessions()]
    def q(key, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
        v = sorted(st[key] for st in stats)
        return {x: v[min(len(v) - 1, int(x * len(v)))] for x in qs}
    print(f"AgentX: {len(stats)} sessions")
    for key in ("n_req", "max_tokens", "max_gap_s", "span_s", "sum_api_s"):
        print(f"  {key} quantiles: {q(key)}")
    import collections as _c
    nb = _c.Counter()
    for st in stats:
        nb[(min(st["n_req"] // 5 * 5, 40), min(st["max_tokens"] // 20000 * 20, 200))] += 1
    print("  (n_req bucket of 5, max_tokens bucket of 20k) -> count:")
    for k in sorted(nb):
        print(f"    {k}: {nb[k]}")
    gap_ok = sum(1 for st in stats if st["max_gap_s"] <= 3600)
    print(f"  sessions with max gap <= 1 h: {gap_ok}")
    for R in (6, 10, 16):
        pre = [session_stats(rs[:R]) for rs in _agentx_sessions() if len(rs) >= R]
        v = sorted(st["max_tokens"] for st in pre)
        g = sorted(st["max_gap_s"] for st in pre)
        print(f"  prefix {R}: {len(pre)} sessions; peak tokens quantiles "
              f"{ {x: v[int(x * len(v))] for x in (0.1, 0.25, 0.5, 0.75, 0.9)} }; max gap p50 {g[len(g) // 2]:.0f}s, "
              f"share with max gap <= 1h {sum(1 for x in g if x <= 3600) / len(g):.2f}")
    for pool in ("similar", "small", "large", "hetero"):
        order = pool_order(pool)
        print(f"pool {pool}: {len(order)} sessions; first 8 ids {order[:8]}")
        all_s = _agentx_sessions()
        for idx in order[:8]:
            st = session_stats(all_s[idx][:pool_prefix(pool, idx)])
            print(f"   #{idx}: {st['n_req']} req, peak {st['max_tokens']} tok = {st['max_blocks'] * bb / 1e9:.2f} GB, "
                  f"span {st['span_s'] / 60:.1f} min, max gap {st['max_gap_s']:.0f}s, sum api {st['sum_api_s']:.0f}s")
    for reg in ("lab_mid", "lab_slow"):
        s, arr, _m = agentx_workload("similar", 8, reg, 0)
        ws = workload_summary(s, arr, bb)
        tot = sum(v["peak_kv_gb"] for v in ws.values())
        print(f"similar x8 {reg}: total peak KV {tot:.1f} GB; per session gap p50 "
              f"{[round(v['gap_p50_s']) for v in ws.values()]}, sum gaps h {[round(v['sum_gap_s'] / 3600, 2) for v in ws.values()]}")
    try:
        s, arr, m = battery_workload(8, 12)
        ws = workload_summary(s, arr, bb)
        print(f"battery x8 (12 cycles): channels {m['channels']}; peak KV GB {[round(v['peak_kv_gb'], 2) for v in ws.values()]}; "
              f"gap p50 {[round(v['gap_p50_s']) for v in ws.values()]}; sum gaps h {[round(v['sum_gap_s'] / 3600, 2) for v in ws.values()]}")
    except Exception as e:
        print("battery:", e)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--set", default="core", choices=["smoke", "core", "expand", "crossover", "many", "literature", "pressure"])
    g.add_argument("--out", default=str(RESULTS))
    g.add_argument("--tag", default=os.environ.get("E5_TAG", git_sha()))
    g.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--no-resume", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--timelines", action="store_true", default=True)
    g.set_defaults(fn=cmd_grid)
    s = sub.add_parser("search")
    s.add_argument("--workload", default="agentx")
    s.add_argument("--pool", default="similar")
    s.add_argument("--sessions", type=int, default=3)
    s.add_argument("--schedule", default="sim", choices=list(SCHEDULES))
    s.add_argument("--regime", default="lab_mid")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default="rtx3090_24g", choices=list(DEVICES))
    s.add_argument("--link", default="campus_wan_phoenix")
    s.add_argument("--discipline", default="fifo", choices=["fifo", "priority"])
    s.add_argument("--policy", default="lru_drop", choices=list(POLICIES))
    s.add_argument("--gpu", default="fifo", choices=["fifo", "none"])
    s.add_argument("--max-req", type=int, default=None)
    s.add_argument("--slowdown", type=float, default=1.0)
    s.add_argument("--resp", default="add", choices=["add", "max"])
    s.add_argument("--min-gap", type=float, default=60.0)
    s.add_argument("--menu", default="all", choices=["all", "three"])
    s.add_argument("--exhaustive-max", type=int, default=20_000)
    s.add_argument("--restarts", type=int, default=20)
    s.add_argument("--keep-evals", action="store_true")
    s.add_argument("--out", default=str(RESULTS))
    s.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.set_defaults(fn=cmd_search)
    d = sub.add_parser("describe-pools")
    d.set_defaults(fn=cmd_describe)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
