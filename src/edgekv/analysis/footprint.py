"""Analytical model v3: the instrument data and the analysis occupy memory too.

E2/E2b gave every tier to KV: device budget = HBM minus weights (spec sheet), edge DRAM
and NVMe were pure KV spill, the server idle. On a real lab host the same memory holds the
acquisition buffers, the per-cell feature store, the analysis working set and the serving
stack's own non-KV memory. A footprint file names those components; this module turns it
into a per-tier `reserved(t)` callable that `TieredCache.cap_at()` subtracts from the
nominal capacity, so the "minimum sessions for contention" is read off the capacity KV
actually has.

A footprint YAML:

    name: battery_measured
    cycle_s: 3300            # physical seconds between a channel's observations
    sessions_are: channels   # documentation: one simulated session = one cycler channel
    components:
      - name: raw_acquisition_buffer
        tier: edge_dram
        per_session_per_cycle_bytes: 35856     # measured: samples x fields x 8 B
        retention_cycles: 2                    # assumption: keep the last two cycles raw
        status: measured|assumed|literature
        source: ...
      - name: analysis_working_set
        tier: edge_dram
        fixed_bytes: 2.0e9
      ...

reserved_tier(t) = sum over components in that tier of
    fixed_bytes + per_session_bytes * S + per_session_per_cycle_bytes * S * min(cycles(t), retention)
with S = sessions and cycles(t) = (t - t0) / cycle_s. Every parameter is a byte count or a
duration read from files or papers -- never a quantity fitted to a hit rate.

`none` is the v2 model (no reservation) and keeps every earlier row's identity.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass, field
from typing import Callable

import yaml

FOOTPRINT_DIR = pathlib.Path(__file__).resolve().parents[3] / "calibration" / "footprints"


@dataclass(frozen=True)
class Component:
    name: str
    tier: str
    fixed_bytes: float = 0.0
    per_session_bytes: float = 0.0
    per_session_per_cycle_bytes: float = 0.0
    retention_cycles: float | None = None     # None = grows for the whole run
    status: str = "assumed"                   # measured | assumed | literature
    source: str = ""

    def bytes_at(self, sessions: int, cycles: float) -> float:
        c = cycles if self.retention_cycles is None else min(cycles, self.retention_cycles)
        return (self.fixed_bytes + self.per_session_bytes * sessions
                + self.per_session_per_cycle_bytes * sessions * max(0.0, c))


@dataclass
class Footprint:
    name: str
    cycle_s: float
    components: list[Component] = field(default_factory=list)
    sessions_are: str = "channels"
    notes: str = ""
    path: str = ""
    sha256: str = ""

    def tiers(self) -> list[str]:
        return sorted({c.tier for c in self.components})

    def reserved_fn(self, tier: str, sessions: int, t0: float = 0.0) -> Callable[[float], float]:
        comps = [c for c in self.components if c.tier == tier]
        cycle_s = float(self.cycle_s)

        def reserved(t: float) -> float:
            cycles = (t - t0) / cycle_s if cycle_s > 0 else 0.0
            return sum(c.bytes_at(sessions, cycles) for c in comps)
        return reserved

    def reserved_map(self, tier_names, sessions: int, t0: float = 0.0) -> dict:
        return {tn: self.reserved_fn(tn, sessions, t0) for tn in tier_names if tn in self.tiers()}

    def table(self, sessions: int, cycles: float) -> list[dict]:
        return [{"component": c.name, "tier": c.tier, "status": c.status,
                 "bytes": c.bytes_at(sessions, cycles)} for c in self.components]

    def describe(self) -> dict:
        return {"name": self.name, "cycle_s": self.cycle_s, "sessions_are": self.sessions_are,
                "path": self.path, "sha256": self.sha256,
                "components": [dataclasses.asdict(c) for c in self.components]}


NONE = Footprint(name="none", cycle_s=0.0, notes="v2 model: every tier is all-KV")


def load_footprint(name_or_path: str) -> Footprint:
    if name_or_path in ("none", "", None):
        return NONE
    p = pathlib.Path(name_or_path)
    if not p.exists():
        p = FOOTPRINT_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"footprint {name_or_path!r}: not a path and not in {FOOTPRINT_DIR}")
    raw = p.read_bytes()
    import hashlib
    doc = yaml.safe_load(raw) or {}
    comps = []
    for c in doc.get("components") or []:
        known = {f.name for f in dataclasses.fields(Component)}
        bad = set(c) - known
        if bad:
            raise KeyError(f"{p}: component {c.get('name')!r} has unknown keys {sorted(bad)}")
        comps.append(Component(**{k: (float(v) if k.endswith("bytes") or k == "retention_cycles"
                                       else v) for k, v in c.items() if v is not None}))
    return Footprint(name=doc.get("name", p.stem), cycle_s=float(doc.get("cycle_s", 0.0)),
                     components=comps, sessions_are=doc.get("sessions_are", "channels"),
                     notes=doc.get("notes", ""), path=str(p),
                     sha256=hashlib.sha256(raw).hexdigest()[:12])


CAMPAIGN_CYCLES = 100.0   # Attia 2020: a cell is cycled 100 times, then the channel takes a new cell. The
                          # per-cell feature/observation stores stay in DRAM for that cell and are archived
                          # afterwards; without this cap the AgentX lab_slow span (160 days = 5,100 cycles)
                          # grew the DRAM footprint to 18-25 GB (first E2c pass, 2026-10-13, superseded).


def footprint_from_battery_stats(stats: dict, *, name: str, rich: bool = False,
                                 retention_cycles: float = 2.0, qdlin_points: int = 1000,
                                 analysis_working_set_bytes: float = 2.0e9,
                                 serving_nonkv_bytes: float | None = None,
                                 stats_path: str = "") -> dict:
    """Build a footprint document from `edgekv.runner.datasets.battery stats` output, so the
    measured part is generated, not typed. Status is per component."""
    samples = float(stats["samples_per_cycle"]["p50"])
    fields = 6                                   # t, V, I, T, Qc, Qd as logged (float64)
    raw_pc = samples * fields * 8
    # Severson's uniform-voltage vectors are 1,000 points (verified on batch 2019-01-24 cell 0,
    # 2026-10-13); `stats --summary-only` cannot see the vectors, so 0 means "not read".
    qdlin = int(stats.get("qdlin_points") or qdlin_points)
    # per-cycle feature record: Qdlin (float64) + Tdlin + dQdV + ~20 scalars
    feat_pc = qdlin * 8 * 3 + 20 * 8
    obs_pc = 2_000 if not rich else 6_000       # JSON observation kept per cycle (bytes)
    cycle_s = float(stats["cycle_duration_min"]["p50"]) * 60.0
    comps = [
        {"name": "raw_acquisition_buffer", "tier": "edge_dram",
         "per_session_per_cycle_bytes": raw_pc, "retention_cycles": retention_cycles,
         "status": "measured", "source": f"{stats_path}: p50 samples/cycle = {samples:.0f} x {fields} fields x 8 B; retention assumed"},
        {"name": "feature_store", "tier": "edge_dram",
         "per_session_per_cycle_bytes": feat_pc, "retention_cycles": CAMPAIGN_CYCLES,
         "status": "measured", "source": f"Qdlin/Tdlin/dQdV {qdlin} pts x 8 B x 3 + 20 scalars per cycle, kept in DRAM for the current cell (100 cycles), archived afterwards"},
        {"name": "observation_store", "tier": "edge_dram",
         "per_session_per_cycle_bytes": obs_pc, "retention_cycles": CAMPAIGN_CYCLES,
         "status": "assumed", "source": "JSON observation per cycle as fed to the agent (summary / rich); current cell only"},
        {"name": "analysis_working_set", "tier": "edge_dram",
         "fixed_bytes": analysis_working_set_bytes,
         "status": "assumed", "source": "numpy/scipy process RSS for feature extraction + early-prediction fit; to be replaced by measured RSS from the M1 run"},
        {"name": "raw_archive", "tier": "edge_nvme",
         "per_session_per_cycle_bytes": raw_pc, "retention_cycles": None,
         "status": "measured", "source": "every raw cycle archived on the edge NVMe"},
    ]
    if serving_nonkv_bytes is not None:
        comps.append({"name": "serving_nonkv", "tier": "edge_hbm", "fixed_bytes": serving_nonkv_bytes,
                      "status": "measured", "source": "GPU memory minus vLLM-reported available KV (server.log)"})
    return {"name": name, "cycle_s": cycle_s, "sessions_are": "channels",
            "notes": ("Battery closed-loop campaign (Attia 2020 design) replayed from the MATR batches. "
                      "One simulated session = one cycler channel; cycles(t) = t / cycle_s with the "
                      "measured median cycle duration."),
            "components": comps}


GPU_DEVICE_KEYS = {"NVIDIA L40S": "l40s_48g", "NVIDIA A100-SXM4-80GB": "a100_80g", "NVIDIA A100 80GB PCIe": "a100_80g",
                   "NVIDIA H100 80GB HBM3": "h100_80g", "NVIDIA H200": "h200_141g"}
VLLM_KV_BUDGET_FILE = pathlib.Path(__file__).resolve().parents[3] / "calibration" / "vllm_kv_budget.yaml"


def vllm_budget_from_run(run_dir: str | pathlib.Path) -> dict:
    """Read what vLLM reported as its KV budget in an executed run. Only a PROFILED run
    (`KV=auto`: no --kv-cache-memory-bytes) measures what is available; a run that passed the
    flag merely confirms the flag, and is refused here so the table never holds an assumption
    dressed as a measurement."""
    import re
    run_dir = pathlib.Path(run_dir)
    runj = json.loads((run_dir / "run.json").read_text())
    if runj.get("kv_budget_source") != "profiled":
        raise ValueError(f"{run_dir}: kv_budget_source={runj.get('kv_budget_source')!r}; only a profiled run "
                         f"(KV=auto) measures the available KV budget")
    log = (run_dir / "server.log").read_text(errors="replace")
    m = re.search(r"GPU KV cache size: ([0-9,]+) tokens", log)
    if not m:
        raise ValueError(f"{run_dir}/server.log has no 'GPU KV cache size' line")
    tokens = int(m.group(1).replace(",", ""))
    kvb = 57_344
    avail = re.search(r"Available KV cache memory: ([0-9.]+) GiB", log)
    free = re.search(r"Initial free memory ([0-9.]+) GiB", log)
    load = re.search(r"Model loading took ([0-9.]+) GiB", log)
    gpu = runj.get("gpu", "")
    return {"device": GPU_DEVICE_KEYS.get(gpu, gpu.lower().replace(" ", "_")),
            "gpu": gpu, "available_kv_bytes": tokens * kvb, "kv_cache_size_tokens": tokens,
            "available_kv_gib_logged": float(avail.group(1)) if avail else None,
            "initial_free_gib": float(free.group(1)) if free else None,
            "model_weights_gib": float(load.group(1)) if load else None,
            "gpu_memory_utilization": runj.get("gpu_memory_utilization"), "max_model_len": runj.get("max_model_len"),
            "max_num_seqs": runj.get("max_num_seqs"), "model": runj.get("model"), "vllm": runj.get("vllm"),
            "block_size": runj.get("block_size"), "kv_bytes_per_token": kvb,
            "source_run": str(run_dir), "slurm_job": runj.get("slurm_job"), "measured": True,
            "method": "vLLM profiling at start-up (no --kv-cache-memory-bytes); tokens x 57,344 B/token"}


def record_vllm_budget(entry: dict, path: pathlib.Path = VLLM_KV_BUDGET_FILE) -> pathlib.Path:
    doc = yaml.safe_load(path.read_text()) if path.exists() else None
    doc = doc or {"_note": ("KV budget vLLM itself reports per GPU class, from profiled runs; written by "
                            "edgekv.analysis.footprint from-server-log. Never hand-edit (CLAUDE.md rule 7)."),
                  "devices": {}}
    doc["devices"][entry["device"]] = {k: v for k, v in entry.items() if k != "device"}
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("from-server-log", help="record the KV budget a profiled run's vLLM reported")
    v.add_argument("--run", required=True)
    g = sub.add_parser("from-battery-stats", help="write calibration/footprints/<name>.yaml from stats JSON")
    g.add_argument("--stats", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--rich", action="store_true")
    g.add_argument("--retention-cycles", type=float, default=2.0)
    g.add_argument("--analysis-working-set-bytes", type=float, default=2.0e9)
    g.add_argument("--serving-nonkv-bytes", type=float, default=None)
    g.add_argument("--qdlin-points", type=int, default=1000)
    g.add_argument("--out", default=None)
    s = sub.add_parser("show", help="print the reservation table at a session count and time")
    s.add_argument("name")
    s.add_argument("--sessions", type=int, default=48)
    s.add_argument("--t", type=float, default=100 * 3300.0)
    a = ap.parse_args()
    if a.cmd == "from-server-log":
        e = vllm_budget_from_run(a.run)
        p = record_vllm_budget(e)
        print(f"{e['device']}: {e['available_kv_bytes']/1e9:.2f} GB ({e['kv_cache_size_tokens']:,} tokens) -> {p}")
        return
    if a.cmd == "from-battery-stats":
        stats = json.loads(pathlib.Path(a.stats).read_text())
        doc = footprint_from_battery_stats(stats, name=a.name, rich=a.rich,
                                           retention_cycles=a.retention_cycles,
                                           analysis_working_set_bytes=a.analysis_working_set_bytes,
                                           serving_nonkv_bytes=a.serving_nonkv_bytes,
                                           qdlin_points=a.qdlin_points, stats_path=a.stats)
        out = pathlib.Path(a.out or FOOTPRINT_DIR / f"{a.name}.yaml")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("# GENERATED by edgekv.analysis.footprint from-battery-stats -- do not hand-edit measured rows\n"
                       + yaml.safe_dump(doc, sort_keys=False))
        print(f"wrote {out}")
    else:
        fp = load_footprint(a.name)
        cycles = a.t / fp.cycle_s if fp.cycle_s else 0.0
        tot: dict = {}
        for row in fp.table(a.sessions, cycles):
            tot[row["tier"]] = tot.get(row["tier"], 0.0) + row["bytes"]
            print(f"{row['tier']:<10} {row['component']:<24} {row['status']:<10} {row['bytes']/1e9:9.3f} GB")
        for tier, b in tot.items():
            print(f"TOTAL {tier:<10} {b/1e9:9.3f} GB  (sessions={a.sessions}, cycles={cycles:.0f})")


if __name__ == "__main__":
    main()
