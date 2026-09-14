"""Cost model. Every constant comes from a calibration/*.yaml, never a literal.

Rule: if a number appears in this file rather than in a YAML, it is a bug.
Experiments record which calibration file they used and its SHA256, so a result can
always be traced to the hardware it was modelled on.
"""
from __future__ import annotations

import hashlib
import pathlib

import yaml

from .tiers import Link, Tier, TierStack, TOPOLOGIES

CALIB_DIR = pathlib.Path(__file__).resolve().parents[3] / "calibration"


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_calibration(name: str) -> tuple[dict, str]:
    """Load calibration/<name>.yaml, returning (data, sha256)."""
    p = CALIB_DIR / (name if name.endswith(".yaml") else f"{name}.yaml")
    if not p.exists():
        raise FileNotFoundError(f"no calibration file {p}")
    return yaml.safe_load(p.read_text()), _sha256(p)


def load_stack(topology: str, calibration: str, link_profile: str | None = None) -> TierStack:
    """Build a TierStack for one of TOPOLOGIES from a calibration file.

    TODO(dax, W2): implement. Needs to
      - pull each named tier out of calib["tiers"], erroring loudly on a missing one
        rather than silently defaulting;
      - attach the named profile from calibration/link_profiles.yaml for edge_* only;
      - carry calibration_file + sha into the stack so results can cite them.
    """
    raise NotImplementedError("W2 — dax")


def kv_bytes(n_tokens: int, model: str, calib: dict) -> float:
    """KV bytes for n_tokens under `model`.

    MUST come from a value measured against a live engine, not derived from config:
    GQA/MQA grouping and KV quantization both change this by integer factors, and
    getting it wrong rescales every capacity result in the project.
    """
    m = calib["models"][model]
    bpt = m.get("kv_bytes_per_token")
    if bpt is None:
        raise KeyError(f"model {model}: kv_bytes_per_token not calibrated")
    return n_tokens * bpt


def recompute_time(n_tokens: int, device: str, calib: dict) -> float:
    """Prefill time for n_tokens on `device`, from the fitted curve t = a * n^b.

    Deliberately NOT linear. Prefill is superlinear in context length; a linear model
    flatters every cache policy equally and would hide the very effect E2 is looking
    for. The E1 fit keeps its raw points alongside the coefficients so we can check
    the power law actually holds over our range rather than assuming it.
    """
    p = calib["prefill"][device]
    return float(p["a"]) * (max(1, n_tokens) ** float(p["b"]))
