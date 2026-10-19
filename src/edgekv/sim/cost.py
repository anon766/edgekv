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


def load_link(profile: str, legacy_units: bool = False) -> Link:
    """Load one named profile from calibration/link_profiles.yaml.

    `legacy_units=True` reproduces the 2026-09-30 grid's bits-as-bytes arithmetic
    (see Link); it exists only so the committed rows can be regenerated exactly.
    """
    doc, _sha = load_calibration("link_profiles")
    for p in doc["profiles"]:
        if p["name"] == profile:
            up = p.get("bandwidth_up_bps")
            return Link(
                bandwidth_bps=float(p["bandwidth_bps"]),
                rtt_s=float(p["rtt_s"]),
                availability=float(p.get("availability", 1.0)),
                outage_mean_s=p.get("outage_mean_s"),
                measured=bool(p.get("measured", False)),
                name=p["name"],
                bandwidth_up_bps=float(up) if up is not None else None,
                legacy_units=legacy_units,
            )
    have = ", ".join(p["name"] for p in doc["profiles"])
    raise KeyError(f"no link profile {profile!r}; have: {have}")


def load_stack(topology: str,
               calibration: str | list[str],
               link_profile: str | None = None,
               capacity_overrides: dict[str, float] | None = None,
               allow_uncalibrated: list[str] | None = None,
               link_model: str = "fifo",
               legacy_link_units: bool = False) -> TierStack:
    """Build a TierStack for one of TOPOLOGIES from one or more calibration files.

    `calibration` may be a list, because no single machine supplies every tier: edge
    tiers are measured on the laptop (`thinkpad_cpu_edge`), server tiers on PACE
    (`pace_gpu`). Later files win on conflict. Every file's name and SHA is recorded
    on the stack so a result can cite exactly what it was modelled on.

    `capacity_overrides` sets a tier's capacity_bytes directly. **Capacity is an E2
    sweep axis, not a calibration constant** -- how much HBM a deployment gives to KV
    is a configuration choice, and F-2 showed the answer depends on the model's KV
    geometry. Calibration supplies bandwidth and latency; the sweep supplies capacity.

    `allow_uncalibrated` names tiers permitted to fall back to literature_defaults.
    It must be passed EXPLICITLY -- a sweep that quietly substituted a placeholder for
    a measured tier would be plausible, wrong, and unattributable. Whatever falls back
    is recorded in `stack.uncalibrated_tiers`, which makes `is_calibrated` False and
    every figure from it watermarked.

    `link_model` is "fifo" (the link is a shared per-direction queue) or
    "unconstrained" (each transfer priced alone). `legacy_link_units` reproduces the
    2026-09-30 grid's 8x-too-cheap link; both exist for the regression guard only.
    """
    if topology not in TOPOLOGIES:
        raise KeyError(f"unknown topology {topology!r}; have {list(TOPOLOGIES)}")

    files = [calibration] if isinstance(calibration, str) else list(calibration)
    merged: dict = {}
    names, shas = [], []
    for f in files:
        doc, sha = load_calibration(f)
        for tname, tdef in (doc.get("tiers") or {}).items():
            merged[tname] = {**merged.get(tname, {}), **tdef}
        names.append(f)
        shas.append(sha[:12])

    allowed = set(allow_uncalibrated or ())
    fallback: dict = {}
    if allowed:
        fdoc, fsha = load_calibration("literature_defaults")
        fallback = fdoc.get("tiers") or {}
        names.append("literature_defaults")
        shas.append(fsha[:12])

    caps = capacity_overrides or {}
    tiers, uncal = [], []
    for tname in TOPOLOGIES[topology]:
        d = merged.get(tname)
        if d is None:
            if tname not in allowed:
                raise KeyError(
                    f"topology {topology!r} needs tier {tname!r}, absent from {names}.\n"
                    f"  measured tiers available: {sorted(merged)}\n"
                    f"  to proceed on published constants instead, pass "
                    f"allow_uncalibrated=[{tname!r}] -- which marks the result UNCALIBRATED")
            d = fallback.get(tname)
            if d is None:
                raise KeyError(f"tier {tname!r} is in neither {names[:-1]} nor "
                               f"literature_defaults")
            uncal.append(tname)

        cap = caps.get(tname, d.get("capacity_bytes"))
        if cap is None:
            raise KeyError(
                f"tier {tname!r} has no capacity_bytes and none was supplied.\n"
                f"  Capacity is a sweep axis: pass capacity_overrides={{{tname!r}: <bytes>}}")
        for k in ("read_bw", "write_bw"):
            if d.get(k) is None:
                raise KeyError(f"tier {tname!r} in {names} is missing {k} -- measure it")

        tiers.append(Tier(
            name=tname,
            side="edge" if tname.startswith("edge_") else "server",
            capacity_bytes=float(cap),
            read_bw=float(d["read_bw"]),
            write_bw=float(d["write_bw"]),
            latency_s=float(d.get("latency_s") or 0.0),
        ))

    link = None
    if topology != "server_only":
        if link_profile is None:
            raise ValueError(f"topology {topology!r} spans hosts and needs a link_profile")
        link = load_link(link_profile, legacy_units=legacy_link_units)
    elif link_profile is not None:
        raise ValueError("server_only has no link; passing a link_profile is a config error")

    # Measured end-to-end path rates, preferred over summing tier rates. E1's
    # HBM<->DRAM number is a PCIe round figure that already includes both sides.
    path_bw: dict[tuple[str, str], float] = {}
    sd = merged.get("server_dram") or {}
    if sd.get("read_bw") and "server_hbm" in TOPOLOGIES[topology]:
        path_bw[("server_hbm", "server_dram")] = float(sd["read_bw"])

    return TierStack(name=topology, tiers=tiers, link=link,
                     calibration_file="+".join(names),
                     calibration_sha="+".join(shas),
                     path_bw=path_bw,
                     uncalibrated_tiers=uncal,
                     link_model=link_model)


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
