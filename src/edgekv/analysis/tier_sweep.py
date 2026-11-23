"""E2: sweep the edge-server parameter space and find where each policy loses to LRU.

Phase I's deliverable. Runs every (topology x capacity x link x regime x policy) cell
and writes one JSON row per run, so the phase diagram is a query over the output rather
than a thing this module decides.

WHAT IS BEING TESTED (docs/00-hypothesis.md, frozen 2026-09-29):
  P1  a region exists where a SOTA policy is WORSE than LRU-leaf by >0.1 pt
  P4  gap-to-Belady is larger in the edge regime than in server_only
  P5  a policy allowed to discard-and-recompute beats every offload-restricted one

The 0.1-point floor is not arbitrary: E1's gate matched real vLLM to 0.03 pt, so
anything above ~0.1 pt is signal. See M4.

DESIGN CHOICES THAT MATTER:

  * `server_only` is run for every cell as the CONTROL, not as a baseline to beat.
    A policy's edge behaviour is only interpretable against its own server behaviour.
  * Capacities come from REAL DEVICES (F-2), converted through the MEASURED KV
    geometry, and the model is named -- geometry varies 2.3x across 7-8B models, so a
    capacity without a model is ambiguous.
  * Session count is swept alongside capacity, because F-2 showed the miss-ratio knee
    moves with concurrency: "contended" is a ratio, not a capacity.
  * `blocked` is reported per cell. At edge capacities a chain may not fit at all
    (AgentX median 1,387 blocks over the whole trace = 88,768 tokens / 64; finding-01's
    40-session sample has p50 1,552; a Jetson Orin holds ~1,090), and if `blocked` dominates
    then capacity explains the result rather than policy choice -- which is
    falsification criterion F4, not support for P1.

    python -m edgekv.analysis.tier_sweep --out results/e2 --jobs 8
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import json
import os
import pathlib
import subprocess
import time

import yaml

from ..sim.cost import load_calibration, load_stack
from ..sim.engine import Engine
from ..sim.gpu_queue import context_fit, summarize as gpu_summarize
from ..sim.policies.belady import BeladyLeaf, next_use_index
from ..sim.policies.cachescout_proxy import SurvivalDemotePrefetch, SurvivalDrop, SurvivalLocalPrefetch
from ..sim.policies.edge_aware import (LRULeafCostAware, LRULeafDemoteLocal, StallOffload,
                                        StallOffloadAmortized)
from ..sim.policies.lru_leaf import LRULeafDemote, LRULeafDrop
from ..sim.policies.bounds import INFINITE_BYTES, InfiniteLRU, NoCache
from ..sim.policies.cachettl import PinTTL
from ..sim.policies.predicted_reuse import DeclaredNoise, PredictedReuseDrop
from ..sim.policies.return_aware import ReturnAwareLeaf
from ..sim.policies.residual_life_estimator import ResidualLifeEstimatorDrop
from ..sim.policies.trace_profile import TraceProfileReturnDrop
from ..sim.policies.trace_profile_by_tool import TraceProfileByToolDrop
from ..traces.agentx_bridge import load_events
from ..traces.malhar_bridge import load_malhar_events
from ..traces.retime import retime_events
from .footprint import load_footprint

# Real devices, from F-2's table. KV budget after model weights.
DEVICES = {
    "jetson_orin_8g": 4e9,
    "rtx3090_24g": 8e9,
    "jetson_agx_64g": 40e9,
    "a100_80g": 64e9,
    # 2026-10-13: the GPU the executed runs (E4) actually land on. Spec-sheet budget:
    # 48 GB minus 15.2 GB fp16 weights minus ~1 GB runtime.
    "l40s_48g": 32e9,
}

# v3 (2026-10-13): what vLLM itself reports as KV-usable on that GPU class, read from a
# server log ("Available KV cache memory") by `footprint.py from-server-log`. Spec-sheet
# subtraction ignores activation workspace, CUDA graphs and the allocator; the gap is a
# measurement, not an assumption. Devices absent here cannot run with
# --device-kv-budget-from vllm (no silent fallback to the spec number).
from ..paths import CALIB_DIR  # noqa: E402
VLLM_KV_BUDGET_FILE = CALIB_DIR / "vllm_kv_budget.yaml"


def vllm_kv_budget(device: str) -> float:
    if not VLLM_KV_BUDGET_FILE.exists():
        raise FileNotFoundError(f"{VLLM_KV_BUDGET_FILE} missing: run footprint.py from-server-log")
    doc = yaml.safe_load(VLLM_KV_BUDGET_FILE.read_text()) or {}
    ent = (doc.get("devices") or {}).get(device)
    if not ent or not ent.get("available_kv_bytes"):
        raise KeyError(f"no measured vLLM KV budget for {device!r} in {VLLM_KV_BUDGET_FILE}; "
                       f"have {sorted((doc.get('devices') or {}))}")
    return float(ent["available_kv_bytes"])

# Link profiles: the two measured, plus constrained points to bracket them.
LINKS = ["campus_wan_phoenix", "campus_wan_ice", "constrained_100m", "constrained_10m"]

# "native" (2026-11-18): replay a trace with its OWN durations, retiming nothing. Added
# for the E7 LabGen trace, whose gaps are already lab-scale and are sampled per STEP
# (heatchill hours, filter minutes) with real shared-instrument queueing. Retiming it
# onto a regime redraws every gap from one distribution and destroys the tool-name ->
# duration correlation that trace_profile_by_tool, residual_life_estimator and any
# declared-duration policy depend on. Not in the default list: AgentX has no native
# lab timescale, so `native` there is just the coding trace under another name.
REGIMES = ["coding", "lab_fast", "lab_mid", "lab_slow", "lab_mixed"]
ALL_REGIMES = REGIMES + ["native"]

POLICIES = {
    "lru_drop": lambda ev: LRULeafDrop(),
    "lru_demote": lambda ev: LRULeafDemote(),
    "belady": lambda ev: BeladyLeaf(next_use_index(ev)),
    # 2026-10-11: mechanism proxies (sim/policies/edge_aware.py). Not named systems.
    "lru_demote_local": lambda ev: LRULeafDemoteLocal(),
    "lru_cost_aware": lambda ev: LRULeafCostAware(),
    "stall_offload_60": lambda ev: StallOffload(60.0),
    "stall_offload_300": lambda ev: StallOffload(300.0),
    "stall_offload_amort": lambda ev: StallOffloadAmortized(2.0, prefetch=True),
    "stall_offload_amort_nopf": lambda ev: StallOffloadAmortized(2.0, prefetch=False),
    # 2026-10-14: CacheScout mechanism proxies (sim/policies/cachescout_proxy.py). Learned, not oracle.
    "survival_drop": lambda ev: SurvivalDrop(),
    "survival_local_pf": lambda ev: SurvivalLocalPrefetch(),
    "survival_local_nopf": lambda ev: SurvivalLocalPrefetch(prefetch=False),
    "survival_demote_pf": lambda ev: SurvivalDemotePrefetch(),
    # 2026-10-16 (T4): the bounds (sim/policies/bounds.py). one_cell sets their fast-tier
    # capacity: zero bytes (floor) and 1e18 bytes (ceiling).
    "nocache": lambda ev: NoCache(),
    "lru_infinite": lambda ev: InfiniteLRU(),
    # 2026-10-16 (T4): retention mechanism proxies (sim/policies/cachettl.py,
    # predicted_reuse.py). Not Continuum, not CacheWise. pred_known is the oracle arm.
    "ttl_2s": lambda ev: PinTTL(2.0),
    "ttl_300s": lambda ev: PinTTL(300.0),
    "ttl_learned": lambda ev: PinTTL("learned"),
    "pred_cond": lambda ev: PredictedReuseDrop("cond"),
    # Learns only from completed stalls in the current replay; never uses expected_duration.
    "trace_return_drop": lambda ev: TraceProfileReturnDrop(),
    "trace_return_by_tool_drop": lambda ev: TraceProfileByToolDrop(),
    # Warm-start priors remain separate from the last 100 completed observations/category.
    "residual_life_estimator": lambda ev: ResidualLifeEstimatorDrop(),
    "pred_ewma": lambda ev: PredictedReuseDrop("ewma"),       # superseded 2026-10-19 (overdue bug); kept for the record
    "pred_known": lambda ev: PredictedReuseDrop("known"),
    # 2026-10-20: the declared-duration arm with synthetic timing error (DeclaredNoise in
    # predicted_reuse.py): three error seeds for the figure, two fixed errors for the diagnostic.
    # one_cell disables the noise in the coding regime (no error model exists for coding).
    "pred_declared_s0": lambda ev: PredictedReuseDrop("declared", noise=DeclaredNoise(0), tag="s0"),
    "pred_declared_s1": lambda ev: PredictedReuseDrop("declared", noise=DeclaredNoise(1), tag="s1"),
    "pred_declared_s2": lambda ev: PredictedReuseDrop("declared", noise=DeclaredNoise(2), tag="s2"),
    "pred_declared_m10": lambda ev: PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=-0.10), tag="m10"),
    "pred_declared_p10": lambda ev: PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=+0.10), tag="p10"),
    # 2026-10-19: Masih's return-aware policy (branch mahmed/simulation-code), ported verbatim.
    "return_aware_drop": lambda ev: ReturnAwareLeaf(demote_local=False),
    "return_aware_local": lambda ev: ReturnAwareLeaf(demote_local=True),
}
# Policies that need the true stall duration (oracle ablation). Recorded per row.
ORACLE_POLICIES = {"stall_offload_60", "stall_offload_300", "stall_offload_amort",
                   "stall_offload_amort_nopf", "pred_known", "return_aware_drop", "return_aware_local",
                   "pred_declared_s0", "pred_declared_s1", "pred_declared_s2",
                   "pred_declared_m10", "pred_declared_p10"}

# The committed grid of 2026-09-30 ran with these three; the default sweep keeps them
# so `--policies` unset still means "the baseline comparison".
DEFAULT_POLICIES = ["lru_drop", "lru_demote", "belady"]

# Cell fields that identify a cell for resume/merge purposes. Anything that changes
# the simulated system must be here, or a resumed run will skip cells it should run.
CELL_KEY = ("topology", "device", "link", "regime", "policy", "sessions", "seed",
            "cost_model", "edge_prefill_slowdown", "kv_bytes_scale", "arrival_window_s",
            "edge_nvme_bytes", "server_hbm_bytes", "server_dram_bytes",
            "data_footprint", "device_kv_budget_from", "data_footprint_sha",
            "gpu_model", "gpu_calib", "trace", "duration_source")

# Edge local storage behind the device. Until 2026-10-12 this was a literal 1 TB, which
# happens to equal the 40-session working set (1.08 TB unique KV), so "offload never
# crosses the link at 40 sessions" was an artefact of the constant. Now a sweep axis;
# the default keeps every earlier row's identity.
DEFAULT_EDGE_NVME_BYTES = 1e12

# Server-side capacity available to THIS edge's spilled KV. The server is otherwise
# modelled as idle and dedicated; shrinking these is the one proxy the engine offers for
# a cloud that is busy serving many other streams (it captures the capacity contention,
# not the server GPU's compute queue). Defaults are the literals every earlier row used.
DEFAULT_SERVER_HBM_BYTES = 64e9
DEFAULT_SERVER_DRAM_BYTES = 512e9

# T4 (2026-10-16): GPU occupancy. "none" is the Engine as before (every request alone on
# an idle GPU). "fifo"/"sjf" queue the per-request service times through one GPU after the
# run (sim/gpu_queue.py) and add throughput fields to the row; the cache arithmetic and
# the existing TTFT fields are unchanged. `gpu_calib` names the calibration file whose
# prefill fit and TTFT context term price the GPU (pace_gpu = L40S, the historical
# default; pace_gpu_a100 = the A100 the executed runs land on).
GPU_MODELS = ("none", "fifo", "sjf")
GPU_CALIBS = ("pace_gpu", "pace_gpu_a100")


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


_UNSET = object()   # argparse runs `type` over a string default; an object sentinel avoids that


def _arrival_window(value: str):
    """`--arrival-window none` keeps a trace's own arrival process.

    rescale_arrivals() gives every session a uniform-random start in [0, window), which
    for the E7 LabGen trace discards its generated exponential arrival stream. That is a
    sensitivity axis worth having, but it must be opt-in rather than silently applied to
    every run, so --trace defaults it off.
    """
    if str(value).strip().lower() in {"none", "null", ""}:
        return None
    return float(value)


def one_cell(cell: dict, _policy=None) -> dict:
    """Run a single sweep cell. Module-level so it pickles for a process pool.
    `_policy` (diagnostics only) replaces the registry instance, e.g. one with an eviction log."""
    calib, _sha = load_calibration(cell.get("gpu_calib", "pace_gpu"))
    gpu_model = cell.get("gpu_model", "none")
    # kv_bytes_scale < 1 models a quantised KV (0.5 = int8, 0.25 = int4) against the
    # measured fp16 geometry. It is a sensitivity axis, not a measurement.
    kvb = int(round(calib["models"][cell["model"]]["kv_bytes_per_token"]
                    * cell.get("kv_bytes_scale", 1.0)))
    legacy = cell.get("cost_model", "v2") == "legacy"

    if cell.get("trace"):
        base, bs = load_malhar_events(
            cell["trace"], n_sessions=cell["sessions"],
            arrival_window_s=cell["arrival_window_s"], seed=cell["seed"])
    else:
        base, bs = load_events(cell["sessions"], cell["arrival_window_s"], cell["seed"])
    if cell["regime"] == "native":
        # The trace's own durations, unretimed. Only meaningful with --trace.
        ev = base
    elif cell["regime"] == "coding" and cell.get("trace"):
        # Guard, not a fallback. The coding branch passes `base` through unretimed, so this
        # combination would file a lab-timescale run under the label "coding" -- the
        # mislabelling class of error that CLAUDE.md rule 3 exists for. Use --regimes native.
        raise ValueError("--regimes coding is not valid with --trace: the trace's gaps are "
                         "already lab-scale and would be recorded under the wrong regime "
                         "label. Use 'native' to replay them as generated.")
    elif cell["regime"] == "coding":
        ev = base
    elif cell.get("trace"):
        # The Malhar trace labels its tool waits directly; its gaps do not need the
        # AgentX human-pause threshold.
        ev = retime_events(base, cell["regime"], seed=cell["seed"],
                           human_pause_threshold_s=None)
    else:
        ev = retime_events(base, cell["regime"], seed=cell["seed"])

    fast = "server_hbm" if cell["topology"] == "server_only" else (
        "edge_hbm" if cell["topology"] == "edge_gpu" else "edge_dram")
    caps = {fast: cell["device_bytes"],
            "server_hbm": float(cell.get("server_hbm_bytes", DEFAULT_SERVER_HBM_BYTES)),
            "server_dram": float(cell.get("server_dram_bytes", DEFAULT_SERVER_DRAM_BYTES)),
            "server_nvme": 4e12,
            "edge_dram": cell["device_bytes"] if fast == "edge_dram" else 16e9,
            "edge_nvme": float(cell.get("edge_nvme_bytes", DEFAULT_EDGE_NVME_BYTES))}
    # T4 bounds: nocache's zero-byte fast tier makes every request infeasible (full
    # prefill, nothing retained); lru_infinite's never evicts. The device budget is
    # recorded in the row either way.
    caps[fast] = {"nocache": 0.0, "lru_infinite": INFINITE_BYTES}.get(cell["policy"], cell["device_bytes"])

    # v3: non-KV reservations per tier (instrument buffers, feature store, analysis,
    # serving non-KV). "none" reproduces v2 exactly. Sessions play the role of channels.
    fp = load_footprint(cell.get("data_footprint", "none"))

    stack = load_stack(
        cell["topology"], ["thinkpad_cpu_edge", "pace_gpu"],
        link_profile=None if cell["topology"] == "server_only" else cell["link"],
        capacity_overrides=caps,
        allow_uncalibrated=["server_hbm", "server_nvme", "edge_hbm"],
        link_model="fifo" if cell.get("cost_model", "v2") == "v2" else "unconstrained",
        legacy_link_units=legacy,
    )
    if fp.components:
        t0 = ev[0][0] if ev else 0.0
        stack.reserved = fp.reserved_map([t.name for t in stack.tiers], cell["sessions"], t0)

    # Prefill is calibrated on an L40S only. In an edge topology the edge GPU does the
    # prefill; `edge_prefill_slowdown` scales the fit (1.0 = "as fast as the L40S",
    # which flatters every edge device). Recorded in the row and in the provenance.
    slow = float(cell.get("edge_prefill_slowdown", 1.0))
    scale = slow if cell["topology"] != "server_only" else 1.0
    if scale != 1.0:
        stack.uncalibrated_tiers = list(stack.uncalibrated_tiers) + [f"edge_prefill_x{slow:g}"]

    t0 = time.time()
    if _policy is not None:
        pol = _policy
    elif cell["policy"] == "trace_return_drop":
        pol = TraceProfileReturnDrop()
    else:
        pol = POLICIES[cell["policy"]](ev)
    if cell["regime"] == "coding" and getattr(pol, "noise", None) is not None:
        # No literature error model exists for coding tool calls: the declared arm declares
        # exactly there, so its coding cell equals pred_known's (that equality is a check).
        pol.noise = None
    duration_source = cell.get("duration_source", "auto")
    oracle_stalls = (
        duration_source == "oracle"
        or (duration_source == "auto" and cell["policy"] in ORACLE_POLICIES)
    )
    r = Engine(ev, stack, pol, bs, kvb, calib,
               occupancy_every=0, legacy=legacy,
               oracle_stalls=oracle_stalls,
               recompute_scale=scale,
               record_requests=gpu_model != "none").run()
    gpu = {}
    if gpu_model != "none":
        floor_s, b_tok = context_fit(calib)
        gpu = gpu_summarize(r.per_request, r.sim_span_s, bs, floor_s, b_tok, sched=gpu_model)
        gpu.update({"ctx_floor_s": floor_s, "ctx_b_per_token": b_tok})
    # a policy's own counters (e.g. the CacheScout proxy's learned-prefetch early/late tallies)
    pstats = pol.summary() if hasattr(pol, "summary") else None
    out = {**cell, **r.summary(),
           "policy_stats": pstats,
           "block_size": bs, "kv_bytes_per_token": kvb,
           "device_blocks": int(cell["device_bytes"] / (bs * kvb)),
           "oracle_stalls": oracle_stalls,
           "declared_noise": (pstats or {}).get("declared_noise") if isinstance(pstats, dict) else None,
           "data_footprint_sha": fp.sha256,
           **gpu,
           "wall_s": round(time.time() - t0, 1)}
    return out


def build_grid(a) -> list[dict]:
    cells = []
    topos = a.topologies.split(",")
    for topo, dev, regime, pol, sess in itertools.product(
            topos, a.devices.split(","), a.regimes.split(","),
            a.policies.split(","), [int(x) for x in a.sessions.split(",")]):
        links = ["none"] if topo == "server_only" else a.links.split(",")
        dev_bytes = DEVICES[dev] if a.device_kv_budget_from == "spec" else vllm_kv_budget(dev)
        fp_sha = load_footprint(a.data_footprint).sha256     # a regenerated footprint is a new cell
        for link in links:
            cell = {
                "topology": topo, "device": dev, "device_bytes": dev_bytes,
                "link": link, "regime": regime, "policy": pol,
                "sessions": sess, "seed": a.seed,
                "arrival_window_s": a.arrival_window,
                "model": a.model,
                "cost_model": a.cost_model,
                "edge_prefill_slowdown": a.edge_prefill_slowdown,
                "kv_bytes_scale": a.kv_bytes_scale,
                "edge_nvme_bytes": a.edge_nvme_bytes,
                "server_hbm_bytes": a.server_hbm_bytes,
                "server_dram_bytes": a.server_dram_bytes,
                "data_footprint": a.data_footprint,
                "device_kv_budget_from": a.device_kv_budget_from,
                "data_footprint_sha": fp_sha,
                "gpu_model": a.gpu_model,
                "gpu_calib": a.gpu_calib,
            "duration_source": getattr(a, "duration_source", "auto"),
            }
            if getattr(a, "trace", None):
                cell["trace"] = str(a.trace)
            cells.append(cell)
    # server_only is the control and does not vary with link, so it appears once per
    # (device, regime, policy, sessions) -- dedupe rather than running it N times.
    seen, uniq = set(), []
    for c in cells:
        key = tuple(sorted((k, v) for k, v in c.items() if k != "device_bytes"))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def cell_key(row: dict) -> tuple:
    """Identity of a cell for resume purposes. Rows written before 2026-10-11 lack the
    newer fields; they default to the legacy values those rows were produced under."""
    defaults = {"cost_model": "legacy", "edge_prefill_slowdown": 1.0, "kv_bytes_scale": 1.0,
                "arrival_window_s": 7200.0, "edge_nvme_bytes": DEFAULT_EDGE_NVME_BYTES,
                "server_hbm_bytes": DEFAULT_SERVER_HBM_BYTES,
                "server_dram_bytes": DEFAULT_SERVER_DRAM_BYTES,
                "data_footprint": "none", "device_kv_budget_from": "spec", "data_footprint_sha": "",
                "gpu_model": "none", "gpu_calib": "pace_gpu", "trace": None,
                "duration_source": "auto"}
    key = []
    for k in CELL_KEY:
        v = row.get(k, defaults.get(k))
        if k == "policy":
            # rows record the class name; cells record the registry key
            v = POLICY_NAMES.get(v, v)
        key.append(v)
    return tuple(key)


# registry key -> row 'policy' string, so resume can match rows to cells
POLICY_NAMES = {}
for _k, _mk in POLICIES.items():
    try:
        POLICY_NAMES[getattr(_mk([]), "name")] = _k
    except Exception:  # Belady needs events; its name is a class attribute
        POLICY_NAMES[BeladyLeaf.name] = "belady"


def existing_keys(outdir: pathlib.Path, seed: int) -> set:
    keys = set()
    for p in sorted(outdir.glob(f"sweep_*_seed{seed}*.jsonl*")):
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    keys.add(cell_key(json.loads(line)))
                except json.JSONDecodeError:
                    continue   # a row cut off by preemption; it will be rerun
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/e2")
    ap.add_argument("--out-tag", default=None,
                    help="filename tag; default = git sha. Resume matches on seed, not tag")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--topologies", default="server_only,edge_gpu,edge_cpu")
    ap.add_argument("--devices", default=",".join(DEVICES))
    ap.add_argument("--links", default=",".join(LINKS))
    ap.add_argument("--regimes", default=None,
                    help=f"default {','.join(REGIMES)}; with --trace the default is 'native'")
    ap.add_argument("--policies", default=",".join(DEFAULT_POLICIES),
                    help=f"any of {','.join(POLICIES)}")
    ap.add_argument("--sessions", default="120")
    ap.add_argument("--trace", type=pathlib.Path, default=None,
                    help="optional named-tool trace JSON (Malhar format); default uses AgentX")
    ap.add_argument("--duration-source", choices=["auto", "planned", "oracle"],
                    default="auto",
                    help="auto preserves policy-specific oracle arms; planned passes each "
                         "trace's planned_duration_s; oracle gives every policy the true gap")
    ap.add_argument("--arrival-window", type=_arrival_window, default=_UNSET,
                    help="seconds to spread session starts over, or 'none' to keep the "
                         "trace's own arrivals (default for --trace; AgentX has none to keep)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="qwen2.5-7b")
    ap.add_argument("--cost-model", choices=["v2", "v2_unconstrained", "legacy"], default="v2",
                    help="v2: bytes/bits fixed, FIFO link, write-back charged. v2_unconstrained: "
                         "same prices but every transfer alone on the link (ablation of the "
                         "queue). legacy: reproduces the 2026-09-30 grid's arithmetic exactly")
    ap.add_argument("--edge-prefill-slowdown", type=float, default=1.0,
                    help="multiply prefill time in edge topologies (sensitivity axis)")
    ap.add_argument("--kv-bytes-scale", type=float, default=1.0,
                    help="scale KV bytes/token (0.5 ~ int8, 0.25 ~ int4); sensitivity axis")
    ap.add_argument("--edge-nvme-bytes", type=float, default=DEFAULT_EDGE_NVME_BYTES,
                    help="edge NVMe capacity behind the device (edge topologies). An "
                         "ASSUMPTION, not a measurement: sweep it. Default 1e12")
    ap.add_argument("--server-hbm-bytes", type=float, default=DEFAULT_SERVER_HBM_BYTES,
                    help="server HBM available to this edge's spilled KV (proxy for a busy cloud)")
    ap.add_argument("--server-dram-bytes", type=float, default=DEFAULT_SERVER_DRAM_BYTES,
                    help="server DRAM available to this edge's spilled KV (proxy for a busy cloud)")
    ap.add_argument("--data-footprint", default="none",
                    help="v3: name in calibration/footprints/ (or a path) of the non-KV memory "
                         "footprint reserved per tier over time; 'none' = v2 (all memory is KV)")
    ap.add_argument("--device-kv-budget-from", choices=["spec", "vllm"], default="spec",
                    help="spec: DEVICES table (HBM minus weights); vllm: the KV bytes vLLM "
                         "reports as available on that GPU (calibration/vllm_kv_budget.yaml)")
    ap.add_argument("--gpu-model", choices=GPU_MODELS, default="none",
                    help="T4: queue per-request prefill work through one GPU after the run "
                         "(fifo = vLLM's FCFS; sjf = shortest service first) and add "
                         "throughput fields. none = the Engine alone (default)")
    ap.add_argument("--gpu-calib", choices=GPU_CALIBS, default="pace_gpu",
                    help="calibration file for the prefill fit and TTFT context term "
                         "(pace_gpu = L40S, pace_gpu_a100 = A100)")
    ap.add_argument("--no-resume", action="store_true",
                    help="run every cell even if a row for it already exists in --out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    # --trace changes two defaults, because the E7 LabGen trace carries its own durations
    # and its own arrival process and both would otherwise be overwritten. An explicit flag
    # always wins, so an AgentX sweep with no --trace behaves exactly as before.
    if a.arrival_window is _UNSET:
        a.arrival_window = None if a.trace else 7200.0
    if a.regimes is None:
        a.regimes = "native" if a.trace else ",".join(REGIMES)
    for reg in a.regimes.split(","):
        if reg not in ALL_REGIMES:
            raise SystemExit(f"unknown regime {reg!r}; have {ALL_REGIMES}")
    if "native" in a.regimes.split(",") and not a.trace:
        raise SystemExit("--regimes native needs --trace: AgentX has no native lab timescale")

    for pol in a.policies.split(","):
        if pol not in POLICIES:
            raise SystemExit(f"unknown policy {pol!r}; have {list(POLICIES)}")
    grid = build_grid(a)
    outdir = pathlib.Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    skipped = 0
    if not a.no_resume:
        have = existing_keys(outdir, a.seed)
        before = len(grid)
        grid = [c for c in grid if cell_key(c) not in have]
        skipped = before - len(grid)
    print(f"{len(grid)} cells to run ({skipped} already in {outdir}), {a.jobs} workers")
    if a.dry_run:
        for c in grid[:10]:
            print("  ", {k: c[k] for k in ("topology", "device", "link", "regime", "policy")})
        print(f"  ... ({len(grid)} total)")
        return
    if not grid:
        print("nothing to do")
        return

    # Expensive cells first so the tail of the run is short ones, not one straggler.
    cost_rank = {"lru_drop": 0, "belady": 0, "nocache": 0, "lru_infinite": 0,
                 "ttl_2s": 1, "ttl_300s": 1, "ttl_learned": 2, "pred_cond": 1, "pred_ewma": 1, "pred_known": 1,
                 "pred_declared_s0": 1, "pred_declared_s1": 1, "pred_declared_s2": 1, "pred_declared_m10": 1, "pred_declared_p10": 1,
                 "return_aware_drop": 1, "return_aware_local": 2, "stall_offload_60": 1, "stall_offload_300": 1,
                 "stall_offload_amort": 1, "stall_offload_amort_nopf": 1,
                 "lru_demote_local": 2, "lru_cost_aware": 2, "lru_demote": 3,
                 "survival_drop": 1, "survival_local_pf": 2, "survival_local_nopf": 2, "survival_demote_pf": 3,
                 "trace_return_drop": 1, "trace_return_by_tool_drop": 1,
                 "residual_life_estimator": 1}
    grid.sort(key=lambda c: (-c["sessions"], -cost_rank.get(c["policy"], 1)))

    sha = git_sha()
    path = outdir / f"sweep_{a.out_tag or sha}_seed{a.seed}.jsonl"
    done = 0
    t0 = time.time()
    # Append, never truncate: a requeued job continues where the preempted one stopped.
    with path.open("a") as f, cf.ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for row in pool.map(one_cell, grid):
            row["git_sha"] = sha
            f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            el = time.time() - t0
            print(f"  [{done}/{len(grid)}] {row['topology']:<11} {row['device']:<15} "
                  f"{row['link']:<19} {row['regime']:<10} {row['policy']:<22} "
                  f"hit={100*row['hit_rate']:>6.2f}% ttft_mean={row['ttft_mean']:>8.2f}s "
                  f"blocked={row['blocked']:<5} wall={row['wall_s']:>6.0f}s | {el/60:.1f}m",
                  flush=True)
    print(f"\nwrote {path}  ({done} rows, {(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
