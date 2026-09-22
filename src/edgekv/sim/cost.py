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
    """Prefill time for n_tokens on `device`.

    PREFERS THE QUADRATIC FIT, falling back to the power law only if no quadratic is
    calibrated. Measured on an L40S (E1, 2026-09-22):

        power law   t = a*n^b                 max abs residual 26.6%
        quadratic   t = c0 + c1*n + c2*n^2    max abs residual  4.0%

    The power law's log-log r^2 is 0.9926, which looks excellent and is misleading --
    r^2 in log space tolerates large proportional errors at the ends. Residuals are
    the honest statistic here, and they say the power law is misspecified.

    The quadratic is also the physically right shape: prefill is a linear term (the
    per-token projections and MLP) plus a quadratic one (attention over the context).
    The measured crossover, where attention cost equals the linear cost, is n = 63,460
    -- BELOW AgentX's median input of 88,768 tokens. So our workload sits in the
    regime where the quadratic term dominates, which is exactly where a power law
    fitted across the whole range is least accurate.

    This matters beyond curve-fitting: recompute cost is what "drop it and re-prefill"
    is priced against. Underestimate it and offloading looks worse than it is;
    overestimate it and it looks better. A 26% error is larger than several effects
    E2 intends to resolve.
    """
    p = calib["prefill"][device]
    n = max(1, n_tokens)

    q = p.get("fit_quadratic")
    if q is not None:
        t = float(q["c0"]) + float(q["c1"]) * n + float(q["c2"]) * n * n
        # c0 is a small negative intercept (engine overhead absorbed by the fit), so
        # the polynomial can go negative for tiny n well below the fitted range.
        # Floor at the linear term rather than at zero: a 1-token prefill is not free.
        return max(t, float(q["c1"]) * n)

    return float(p["a"]) * (n ** float(p["b"]))
