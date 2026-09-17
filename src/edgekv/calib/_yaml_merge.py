"""Shared helpers for the GPU calibration benchmarks.

Three benchmarks (kv_bench, prefill_bench, hbm_bench) each own one top-level section
of `calibration/pace_gpu.yaml` (`models`, `prefill`, `tiers`). They run as separate
Slurm steps, possibly on different days, so each must merge its section into the
file without clobbering the others. This is the one place that logic lives.
"""
from __future__ import annotations

import os
import platform
import subprocess
import time

import yaml


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_meta(tool: str, **extra) -> dict:
    """Per-run provenance. `meta.measured` flips to true so check.sh reports it."""
    m = {
        "measured": True,
        "machine": "pace_gpu",
        "measured_by": os.environ.get("USER", ""),
        "measured_on": time.strftime("%Y-%m-%d"),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "node": platform.node(),
        "git_sha": git_sha(),
    }
    m["runs"] = {tool: dict(measured_on=m["measured_on"], **extra)}
    return m


def _plain(x):
    """PyYAML refuses str subclasses (torch's TorchVersion) and numpy scalars; coerce."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, str):
        return str(x)
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        return float(x)
    if hasattr(x, "item"):
        return _plain(x.item())
    return str(x)


def merge_into_yaml(path: str, doc: dict, section_comment: str = "") -> None:
    """Merge `doc` into the YAML at `path`; '-' prints it.

    Top-level `meta` is merged key-wise with `meta.runs` accumulated per tool; every
    other top-level key in `doc` REPLACES the same key in the file (a benchmark owns
    its section outright, so a re-run does not leave stale sub-keys behind).
    """
    doc = _plain(doc)
    text = _render(doc, section_comment)
    if path == "-":
        print(text, end="")
        return
    existing: dict = {}
    if os.path.exists(path):
        with open(path) as f:
            existing = yaml.safe_load(f) or {}
    meta = dict(existing.get("meta") or {})
    new_meta = doc.get("meta") or {}
    runs = dict(meta.get("runs") or {})
    runs.update(new_meta.get("runs") or {})
    meta.update({k: v for k, v in new_meta.items() if k != "runs"})
    meta["runs"] = runs
    merged = dict(existing)
    merged["meta"] = meta
    for k, v in doc.items():
        if k == "meta":
            continue
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            # section-level merge: models.<name>, tiers.<name>, prefill.<device>
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    header = ("# MEASURED on PACE Phoenix by edgekv.calib.{kv_bench,prefill_bench,hbm_bench}.\n"
              "# Do not hand-edit; re-run the benchmark (scripts/remote/pace/calib_gpu.sbatch).\n"
              "# meta.runs records which benchmark wrote which section, and when.\n")
    with open(path, "w") as f:
        f.write(header)
        yaml.safe_dump(merged, f, sort_keys=False, default_flow_style=False, width=100)
    print(f"merged into {path}")


def _render(doc: dict, comment: str) -> str:
    return (comment + "\n" if comment else "") + yaml.safe_dump(
        doc, sort_keys=False, default_flow_style=False, width=100)
