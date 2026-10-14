"""Numeric side of the campaign planner: Severson-style early prediction and a
Thompson-sampling helper over the protocol space. These are tools whose outputs the campaign
agent is shown; the LLM selects and justifies, the arithmetic is done here (as in Attia 2020,
where the BO is code and the human reads its recommendations)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EarlyPredictor:
    """log10(cycle life) ~ a + b * dq_log_var (the Severson 'variance model'), fit on cells
    from batches OTHER than the one being replayed (set by the caller)."""
    a: float = 3.5
    b: float = -0.1
    fitted_on: list[str] = field(default_factory=list)

    def fit(self, dq_log_var: np.ndarray, cycle_life: np.ndarray, names: list[str]) -> "EarlyPredictor":
        ok = np.isfinite(dq_log_var) & np.isfinite(cycle_life) & (cycle_life > 0)
        if ok.sum() >= 3:
            b, a = np.polyfit(dq_log_var[ok], np.log10(cycle_life[ok]), 1)
            self.a, self.b = float(a), float(b)
        self.fitted_on = list(names)
        return self

    def predict(self, dq_log_var: float) -> float:
        return float(10 ** (self.a + self.b * dq_log_var))


@dataclass
class ProtocolBelief:
    mean_log10: float = 2.9      # ~800 cycles
    var: float = 0.25
    n: int = 0


class ThompsonPlanner:
    """Gaussian beliefs per protocol updated with early-predicted log10 lifetimes."""

    def __init__(self, protocols: list[str], seed: int = 0, obs_var: float = 0.04):
        self.beliefs = {p: ProtocolBelief() for p in protocols}
        self.rng = random.Random(seed)
        self.obs_var = obs_var

    def update(self, protocol: str, predicted_life: float) -> None:
        b = self.beliefs.setdefault(protocol, ProtocolBelief())
        y = math.log10(max(predicted_life, 1.0))
        prec = 1 / b.var + 1 / self.obs_var
        b.mean_log10 = (b.mean_log10 / b.var + y / self.obs_var) / prec
        b.var = 1 / prec
        b.n += 1

    def suggest(self, n: int, exclude: set[str] | None = None) -> list[dict]:
        draws = []
        for p, b in self.beliefs.items():
            if exclude and p in exclude:
                continue
            draws.append((self.rng.gauss(b.mean_log10, math.sqrt(b.var)), p, b))
        draws.sort(reverse=True)
        return [{"protocol": p, "sampled_life": round(10 ** d, 0), "mean_life": round(10 ** b.mean_log10, 0),
                 "n_tested": b.n} for d, p, b in draws[:n]]
