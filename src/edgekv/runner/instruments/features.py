"""From a cycle's recorded data to the observation the agent reads.

This is the "analysis" stage of the lab loop and it is EXECUTED software (numpy): it decides
what enters the prompt (so it sets context growth), when the agent is called (an anomaly can
trigger an immediate call), and it carries the early-prediction features of Severson et al.
2019 / Attia et al. 2020 (differences between the discharge-capacity-vs-voltage curves of two
cycles). Raw bytes, observation bytes and prompt tokens are kept distinct and reported.

Feature definitions (Severson 2019, Supplementary; Attia 2020 Methods):
    dQ(V) = Qdlin[cycle k] - Qdlin[cycle ref]        (1,000 points, 3.5 -> 2.0 V)
    log10(|var dQ|), log10(|min dQ|), mean, skewness, kurtosis, value at 2.0 V
The "variance model" uses only log10(|var dQ_{100-10}|); we expose the features and let the
elastic-net in bo.py weigh them.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from edgekv.runner.datasets.battery import CycleRecord

# Anomaly rules a lab would actually configure. Sources in the docstrings of each rule.
T_MAX_LIMIT_C = 43.0        # chamber is 30 C, but the MATR cells run hot under 4C charging: per-cycle Tmax over
                            # all 185 cells is p50 38.0 / p90 40.8 / p99 42.7 / max 44.7 C (measured 2026-10-13);
                            # 36 C fired on 72 % of cycles in the smoke run. 43 C = above p99: a genuine excursion
QD_DROP_FRAC = 0.03         # single-cycle capacity drop > 3 % of previous cycle
IR_JUMP_FRAC = 0.10         # internal resistance jump > 10 % cycle-to-cycle
QD_EOL_FRAC = 0.80          # end of life: 80 % of nominal (1.1 Ah) -- Severson/Attia definition
NOMINAL_AH = 1.1


@dataclass
class Observation:
    data: dict
    bytes_raw: int          # what the cycler streamed for this cycle
    bytes_processed: int    # the JSON the agent receives

    def json(self) -> str:
        return json.dumps(self.data, separators=(",", ":"))


def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan"), float("nan")
    m = x.mean()
    s = x.std()
    if s == 0:
        return 0.0, -3.0
    z = (x - m) / s
    return float((z ** 3).mean()), float((z ** 4).mean() - 3.0)


def dq_features(cur: CycleRecord, ref: CycleRecord) -> dict:
    n = min(cur.qdlin.size, ref.qdlin.size)
    if n == 0:
        return {}
    dq = cur.qdlin[:n].astype(np.float64) - ref.qdlin[:n].astype(np.float64)
    dq = dq[np.isfinite(dq)]
    if dq.size == 0:
        return {}
    sk, ku = _skew_kurt(dq)
    return {
        "dq_log_var": round(float(math.log10(abs(dq.var()) + 1e-12)), 4),
        "dq_log_absmin": round(float(math.log10(abs(dq.min()) + 1e-12)), 4),
        "dq_mean": round(float(dq.mean()), 6),
        "dq_skew": round(sk, 4),
        "dq_kurt": round(ku, 4),
        "dq_at_2v": round(float(dq[-1]), 6),
    }


def anomalies(cycles: list[CycleRecord], k: int) -> list[str]:
    """Rules evaluated at cycle index k (0-based into `cycles`)."""
    c = cycles[k]
    out = []
    if np.isfinite(c.t_max) and c.t_max > T_MAX_LIMIT_C:
        out.append(f"temperature_excursion:{c.t_max:.1f}C")
    if k > 0:
        p = cycles[k - 1]
        if np.isfinite(c.qd) and np.isfinite(p.qd) and p.qd > 0 and (p.qd - c.qd) / p.qd > QD_DROP_FRAC:
            out.append(f"capacity_drop:{100 * (p.qd - c.qd) / p.qd:.1f}%")
        if np.isfinite(c.ir) and np.isfinite(p.ir) and p.ir > 0 and (c.ir - p.ir) / p.ir > IR_JUMP_FRAC:
            out.append(f"ir_jump:{100 * (c.ir - p.ir) / p.ir:.1f}%")
    if np.isfinite(c.qd) and c.qd < QD_EOL_FRAC * NOMINAL_AH:
        out.append("end_of_life_reached")
    return out


def charge_step_observation(cycles: list[CycleRecord], k: int) -> Observation:
    """cadence=step: what the host can report when the fast-charge step of cycle k has ended
    (80 % SOC checkpoint): charge time and the IR pulse taken there. Capacity, temperature
    maxima and the discharge-curve features belong to the end of the cycle. The MATR per-cycle
    record has no within-step temperature trace, so none is claimed."""
    c = cycles[k]
    d = {"cycle": c.cycle, "phase": "charge_step_complete",
         "charge_time_min": round(c.charge_time_min, 2) if np.isfinite(c.charge_time_min) else None,
         "ir_mohm": round(1000 * c.ir, 3) if np.isfinite(c.ir) else None}
    an = []
    if k > 0:
        p = cycles[k - 1]
        if np.isfinite(c.ir) and np.isfinite(p.ir) and p.ir > 0 and (c.ir - p.ir) / p.ir > IR_JUMP_FRAC:
            an.append(f"ir_jump:{100 * (c.ir - p.ir) / p.ir:.1f}%")
    d["anomalies"] = an
    obs = Observation(data=d, bytes_raw=int(c.raw_bytes * (c.charge_time_min / c.duration_min)) if (np.isfinite(c.charge_time_min) and c.duration_min > 0) else 0, bytes_processed=0)
    obs.bytes_processed = len(obs.json().encode())
    return obs


def observation(cycles: list[CycleRecord], k: int, ref_cycle: int = 10, mode: str = "summary", phase: str = "cycle") -> Observation:
    """Observation for cycle index k. `mode`:
       summary  - per-cycle scalars + dQ features (ordinary condition, ~150 tokens)
       rich     - adds a 20-point dQ/dV sketch and the temperature trace sketch (~400 tokens)
       phase="charge" returns the charge-step observation instead (cadence=step)."""
    if phase == "charge":
        return charge_step_observation(cycles, k)
    c = cycles[k]
    d = {
        "cycle": c.cycle,
        "qd_ah": round(c.qd, 4) if np.isfinite(c.qd) else None,
        "qc_ah": round(c.qc, 4) if np.isfinite(c.qc) else None,
        "soh_pct": round(100 * c.qd / NOMINAL_AH, 2) if np.isfinite(c.qd) else None,
        "ir_mohm": round(1000 * c.ir, 3) if np.isfinite(c.ir) else None,
        "t_max_c": round(c.t_max, 2) if np.isfinite(c.t_max) else None,
        "t_avg_c": round(c.t_avg, 2) if np.isfinite(c.t_avg) else None,
        "charge_time_min": round(c.charge_time_min, 2) if np.isfinite(c.charge_time_min) else None,
        "cycle_duration_min": round(c.duration_min, 1),
        "samples_logged": c.n_samples,
    }
    if k > 0 and np.isfinite(cycles[k - 1].qd) and np.isfinite(c.qd) and cycles[k - 1].qd > 0:
        d["qd_fade_vs_prev_pct"] = round(100 * (cycles[k - 1].qd - c.qd) / cycles[k - 1].qd, 3)
    ref_idx = ref_cycle - 1
    if k > ref_idx and ref_idx >= 0 and ref_idx < len(cycles):
        d["dq_vs_cycle"] = ref_cycle
        d.update(dq_features(c, cycles[ref_idx]))
    an = anomalies(cycles, k)
    d["anomalies"] = an
    if mode == "rich":
        n = c.dqdv.size
        if n >= 20:
            idx = np.linspace(0, n - 1, 20).astype(int)
            d["dqdv_sketch"] = [round(float(v), 3) for v in c.dqdv[idx]]
        m = c.tdlin.size
        if m >= 10:
            idx = np.linspace(0, m - 1, 10).astype(int)
            d["t_trace_sketch_c"] = [round(float(v), 2) for v in c.tdlin[idx]]
    obs = Observation(data=d, bytes_raw=c.raw_bytes, bytes_processed=0)
    obs.bytes_processed = len(obs.json().encode())
    return obs


def early_prediction_features(cycles: list[CycleRecord], k_last: int = 100, ref_cycle: int = 10) -> dict | None:
    """Severson-style features available once cycle k_last has been observed."""
    if len(cycles) < k_last:
        return None
    f = dq_features(cycles[k_last - 1], cycles[ref_cycle - 1])
    qd = np.array([c.qd for c in cycles[1:k_last]])
    cyc = np.arange(2, k_last + 1, dtype=float)
    ok = np.isfinite(qd)
    if ok.sum() >= 5:
        slope, intercept = np.polyfit(cyc[ok], qd[ok], 1)
        f["qd_slope_2_to_100"] = round(float(slope), 8)
        f["qd_intercept_2_to_100"] = round(float(intercept), 6)
    f["qd_cycle_2"] = round(float(cycles[1].qd), 5) if len(cycles) > 1 and np.isfinite(cycles[1].qd) else None
    f["qd_max_minus_2"] = round(float(np.nanmax(qd) - cycles[1].qd), 5) if ok.any() else None
    f["ir_cycle_2"] = round(float(cycles[1].ir), 6) if len(cycles) > 1 and np.isfinite(cycles[1].ir) else None
    f["ir_100_minus_2"] = (round(float(cycles[k_last - 1].ir - cycles[1].ir), 6)
                           if np.isfinite(cycles[k_last - 1].ir) and np.isfinite(cycles[1].ir) else None)
    return f
