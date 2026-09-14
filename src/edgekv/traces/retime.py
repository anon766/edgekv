"""Rescale tool-call durations from the coding-agent regime onto autolab timescales.

This is Phase I's autolab workload test and the axis prediction P2 rests on
(docs/00-hypothesis.md).

WHY THIS AND NOT A HAND-WRITTEN SYNTHETIC TRACE: the agent structure -- branching,
context growth per round, output/input ratio, tool-call arity, prefix-reuse depth --
stays exactly as measured in a real trace. Only the timing moves. We change one
variable, which is the difference between an instrument and a story.

LIMITATION, to be stated in the writeup: real autolab agents likely also differ
STRUCTURALLY (more branching per instrument, human-in-the-loop gates, different
context growth). Phase I does not model that. labgen (Phase II) does, and the week-1
outreach in docs/05-outreach.md is the attempt to get real traces to check it against.

Duration ranges below are sourced from the autolab literature, not invented. Update
the citation next to any number you change.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Regime:
    """A log-normal tool-duration distribution, specified by its 10th/90th percentile
    so the numbers in the table are the ones you can check against a paper."""
    name: str
    p10_s: float
    p90_s: float
    source: str

    def sample(self, rng: random.Random) -> float:
        lo, hi = math.log(self.p10_s), math.log(self.p90_s)
        mu = (lo + hi) / 2.0
        sigma = (hi - lo) / 2.563103  # z(0.9) - z(0.1) = 2.563103
        return math.exp(rng.gauss(mu, sigma))


REGIMES: dict[str, Regime] = {
    "lab_fast": Regime(
        "lab_fast", 30.0, 120.0,
        "Liquid handling / plate transfer. UniLabOS (2512.21766) liquid-handling "
        "workstation deployment; LIRA (s42004-025-01770-1) per-step loop."),
    "lab_mid": Regime(
        "lab_mid", 120.0, 1_200.0,
        "Characterization, imaging, chromatography. UniLabOS electrolyte foundry."),
    "lab_slow": Regime(
        "lab_slow", 1_200.0, 14_400.0,
        "Synthesis step / reaction / overnight run. UniLabOS modular organic "
        "synthesis platform."),
}

# A realistic multi-instrument workflow mixes timescales; a single-regime trace would
# be an easier target than reality and could manufacture our own result.
MIXED_WEIGHTS = {"lab_fast": 0.55, "lab_mid": 0.35, "lab_slow": 0.10}


def retime(duration_s: float, regime: str, rng: random.Random) -> float:
    """Map one as-collected tool-call duration onto `regime`.

    `coding` returns the input unchanged -- the as-collected baseline, and the
    control for every retimed run.
    """
    if regime == "coding":
        return duration_s
    if regime == "lab_mixed":
        r = rng.random()
        acc = 0.0
        for name, w in MIXED_WEIGHTS.items():
            acc += w
            if r <= acc:
                return REGIMES[name].sample(rng)
        return REGIMES["lab_fast"].sample(rng)
    return REGIMES[regime].sample(rng)


def retime_events(events, regime: str, seed: int = 0):
    """Retime upstream-format events `(t, session_id, chain, input_tokens, api_s)`.

    Rescaling a stall shifts every later arrival in that session, so arrival times are
    rebuilt per session rather than patched in place. Getting this wrong would silently
    compress the very gaps the experiment is about.

    TODO(P3, W2): the current sketch retimes `api` only. Decide and DOCUMENT whether
    downstream arrivals shift by the same delta (agent blocks on the instrument --
    almost certainly right for an autolab) or whether sessions interleave differently
    once stalls are hours long. That choice materially changes cache pressure, so it
    belongs in docs/03-workloads.md with a justification, not in a code comment.
    """
    raise NotImplementedError("W2 — P3")
