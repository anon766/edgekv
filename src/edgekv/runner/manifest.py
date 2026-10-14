"""What a run must record about itself. Rule 3 of CLAUDE.md: every result file records its
own parameters; provenance in a filename is not provenance. The manifest is written at run
start (so a preempted run still has one) and finalised at the end.

`calibration` SHAs are frozen here. `analysis.runner_compare` refuses to compare a run whose
calibration files have changed since the recording -- that is the mechanism that stops anyone
fitting a constant to the outcome it is later claimed to predict.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[3]
CALIB_DIR = REPO / "calibration"


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def git_branch() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "branch", "--show-current"],
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def sha256_file(p: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibration_shas() -> dict[str, str]:
    return {p.stem: sha256_file(p)[:12] for p in sorted(CALIB_DIR.glob("*.yaml"))}


@dataclass
class RunManifest:
    run: str
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    git_sha: str = field(default_factory=git_sha)
    branch: str = field(default_factory=git_branch)
    host: str = field(default_factory=platform.node)
    slurm_job: str | None = field(default_factory=lambda: os.environ.get("SLURM_JOB_ID"))
    gpu: str | None = None
    partition: str | None = field(default_factory=lambda: os.environ.get("SLURM_JOB_PARTITION"))
    engine: str = "vllm"                    # vllm | tokencake | continuum | none
    model: str | None = None
    served_model_name: str | None = None
    vllm_version: str | None = None
    vllm_flags: list[str] = field(default_factory=list)
    kv_cache_memory_bytes: int | None = None
    kv_cache_size_tokens: int | None = None  # parsed from the server log once known
    block_size: int = 16
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    hf_overrides: dict[str, Any] | None = None
    dataset: dict[str, Any] = field(default_factory=dict)      # name, source_url, sha256, licence, cells_used
    campaign: dict[str, Any] = field(default_factory=dict)     # n_channels, n_cycles, rounds, seed, K, cadence, observation_mode
    calibration: dict[str, str] = field(default_factory=calibration_shas)
    link: dict[str, Any] | None = None       # profile, proxy rates, owd, selftest
    lmcache: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    finished: str | None = None
    status: str = "running"

    def write(self, run_dir: str | pathlib.Path) -> pathlib.Path:
        d = pathlib.Path(run_dir)
        d.mkdir(parents=True, exist_ok=True)
        p = d / "manifest.json"
        p.write_text(json.dumps(dataclasses.asdict(self), indent=1))
        return p

    def finish(self, run_dir: str | pathlib.Path, status: str = "completed") -> pathlib.Path:
        self.finished = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.status = status
        return self.write(run_dir)

    @classmethod
    def load(cls, run_dir: str | pathlib.Path) -> "RunManifest":
        d = json.loads((pathlib.Path(run_dir) / "manifest.json").read_text())
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})
