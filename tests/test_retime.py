"""Tests for tool-duration retiming — the axis prediction P2 rests on."""
import random
import statistics

import pytest

from edgekv.traces.retime import REGIMES, retime


def test_coding_regime_is_identity():
    """The as-collected baseline must pass through untouched; it is the control."""
    rng = random.Random(0)
    assert retime(1.7, "coding", rng) == 1.7


@pytest.mark.parametrize("name", ["lab_fast", "lab_mid", "lab_slow"])
def test_regime_percentiles_match_declaration(name):
    """The p10/p90 in the table must be what the sampler actually produces —
    otherwise the citations next to them describe something we aren't simulating."""
    rng = random.Random(1234)
    xs = sorted(REGIMES[name].sample(rng) for _ in range(20000))
    p10, p90 = xs[len(xs) // 10], xs[9 * len(xs) // 10]
    assert p10 == pytest.approx(REGIMES[name].p10_s, rel=0.10)
    assert p90 == pytest.approx(REGIMES[name].p90_s, rel=0.10)


def test_lab_regimes_are_orders_of_magnitude_above_coding():
    """P2 is only a meaningful prediction if the regimes are genuinely separated."""
    rng = random.Random(7)
    med = {n: statistics.median([REGIMES[n].sample(rng) for _ in range(5000)])
           for n in REGIMES}
    assert med["lab_fast"] > 10        # vs. ~1s coding tool calls
    assert med["lab_mid"] > med["lab_fast"]
    assert med["lab_slow"] > med["lab_mid"]


def test_retime_is_deterministic_given_seed():
    a = [retime(1.0, "lab_mixed", random.Random(42)) for _ in range(5)]
    b = [retime(1.0, "lab_mixed", random.Random(42)) for _ in range(5)]
    assert a == b
