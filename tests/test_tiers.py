"""Tests for the tier/link cost model.

These guard the arithmetic the whole hypothesis rests on: if move_time() is wrong,
every conclusion about when offload beats recompute is wrong in the same direction.
"""
import pytest

from edgekv.sim.tiers import Link, Tier, TierStack


def _stack():
    return TierStack(
        name="edge_gpu",
        tiers=[
            Tier("edge_hbm", "edge", 16e9, 2e11, 2e11, 0.0),
            Tier("edge_dram", "edge", 16e9, 1e10, 1e10, 1e-6),
            Tier("server_hbm", "server", 80e9, 2e12, 2e12, 0.0),
        ],
        link=Link(bandwidth_bps=1e8, rtt_s=0.03, name="cloud_wan"),
    )


def test_local_move_does_not_charge_link():
    s = _stack()
    assert not s.crosses_link("edge_hbm", "edge_dram")
    t = s.move_time(1e9, "edge_hbm", "edge_dram")
    assert t == pytest.approx(1e9 / 2e11 + 1e-6 + 1e9 / 1e10)


def test_cross_host_move_charges_link():
    s = _stack()
    assert s.crosses_link("edge_hbm", "server_hbm")
    local = s.move_time(1e9, "edge_hbm", "edge_dram")
    remote = s.move_time(1e9, "edge_hbm", "server_hbm")
    # The whole hypothesis needs this to be a large gap, not a rounding difference.
    assert remote > 10 * local


def test_link_transfer_includes_rtt():
    link = Link(bandwidth_bps=1e8, rtt_s=0.03)
    assert link.transfer_time(0) == pytest.approx(0.03)
    # 1e8 bits/s carries 1.25e7 BYTES per second
    assert link.transfer_time(1.25e7) == pytest.approx(1.03)


def test_link_bandwidth_is_bits_and_payload_is_bytes():
    """The 2026-09-30 grid divided bytes by bits/s and priced every link transfer 8x
    too cheap. This pins the units: 1e8 bytes over 1e8 bit/s is 8 s, not 1 s."""
    link = Link(bandwidth_bps=1e8, rtt_s=0.0)
    assert link.transfer_time(1e8) == pytest.approx(8.0)
    legacy = Link(bandwidth_bps=1e8, rtt_s=0.0, legacy_units=True)
    assert legacy.transfer_time(1e8) == pytest.approx(1.0)


def test_link_directions_use_their_own_bandwidth():
    link = Link(bandwidth_bps=1e8, rtt_s=0.0, bandwidth_up_bps=2e8)
    assert link.transfer_time(1e8, "down") == pytest.approx(8.0)
    assert link.transfer_time(1e8, "up") == pytest.approx(4.0)
    # no up figure -> symmetric
    assert Link(bandwidth_bps=1e8, rtt_s=0.0).transfer_time(1e8, "up") == pytest.approx(8.0)


def test_fifo_link_serialises_transfers():
    """Two 8-second transfers issued at t=0 on a shared link finish at 8 and 16, not
    both at 8. The queue, not the per-transfer price, is what makes an oversubscribed
    link hurt."""
    s = _stack()
    s.link_model = "fifo"
    s.__post_init__()
    dt1, end1 = s.move(1e8, "edge_hbm", "server_hbm", 0.0)
    dt2, end2 = s.move(1e8, "edge_hbm", "server_hbm", 0.0)
    local = s.local_move_time(1e8, "edge_hbm", "server_hbm")
    assert end1 == pytest.approx(8.0 + 0.03 + local)
    assert end2 == pytest.approx(16.0 + 0.03 + local)
    assert s.link_backlog("up", 0.0) == pytest.approx(16.0)
    # the other direction is idle
    assert s.link_backlog("down", 0.0) == 0.0
    # a transfer may not start before its data is available
    _dt3, end3 = s.move(1e8, "server_hbm", "edge_hbm", 0.0, not_before=100.0)
    assert end3 == pytest.approx(108.0 + 0.03 + local)


def test_unconstrained_link_prices_each_transfer_alone():
    s = _stack()
    s.link_model = "unconstrained"
    s.__post_init__()
    dt1, _ = s.move(1e8, "edge_hbm", "server_hbm", 0.0)
    dt2, _ = s.move(1e8, "edge_hbm", "server_hbm", 0.0)
    assert dt1 == pytest.approx(dt2) == pytest.approx(s.move_time(1e8, "edge_hbm", "server_hbm"))


def test_missing_link_is_an_error_not_a_free_move():
    """A stack without a link must refuse a cross-host move. Silently treating it as
    free is exactly the server-only assumption we are trying to measure."""
    s = TierStack(
        name="broken",
        tiers=[Tier("edge_hbm", "edge", 1e9, 1e11, 1e11),
               Tier("server_hbm", "server", 1e9, 1e12, 1e12)],
        link=None,
    )
    with pytest.raises(ValueError):
        s.move_time(1e6, "edge_hbm", "server_hbm")


def test_literature_defaults_are_marked_uncalibrated():
    s = _stack()
    s.calibration_file = "calibration/literature_defaults.yaml"
    assert not s.is_calibrated
    s.calibration_file = "calibration/rtx3090.yaml"
    assert s.is_calibrated


# --- calibration file hygiene ------------------------------------------------

def test_calibration_numerics_are_numbers_not_strings():
    """YAML 1.1 requires a sign in the exponent: `1.0e9` parses as a STRING, `1.0e+9`
    as a float. Every placeholder bandwidth in link_profiles.yaml was silently a
    string until 2026-09-22, which would have thrown the first time E2 did arithmetic
    on a link profile. Cheap to assert, expensive to debug at sweep time."""
    import pathlib
    import re

    import yaml

    numeric_like = re.compile(r"[-+]?\d*\.?\d+[eE][-+]?\d+")

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                yield from walk(v, f"{path}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from walk(v, f"{path}[{i}]")
        elif isinstance(o, str) and numeric_like.fullmatch(o.strip()):
            yield path, o

    root = pathlib.Path(__file__).resolve().parents[1] / "calibration"
    offenders = []
    for f in sorted(root.glob("*.yaml")):
        doc = yaml.safe_load(f.read_text()) or {}
        offenders += [f"{f.name}{p} = {v!r}" for p, v in walk(doc)]

    assert not offenders, (
        "scientific notation parsed as strings (YAML 1.1 needs a signed exponent, "
        "e.g. 1.0e+9 not 1.0e9):\n  " + "\n  ".join(offenders))


def test_measured_link_profiles_have_provenance():
    """A measured profile without provenance cannot be cited later."""
    import pathlib

    import yaml

    root = pathlib.Path(__file__).resolve().parents[1]
    doc = yaml.safe_load((root / "calibration" / "link_profiles.yaml").read_text())
    for p in doc["profiles"]:
        if not p.get("measured"):
            continue
        for field in ("measured_on", "measured_by", "endpoint_a", "endpoint_b", "method"):
            assert p.get(field), f"{p['name']} is measured but has no {field}"
        assert "over_vpn" in p, f"{p['name']}: over_vpn must be recorded either way"


def test_recompute_prefers_the_quadratic_fit():
    """E1 measured max abs residual 26.6% for the power law vs 4.0% for the quadratic.
    cost.recompute_time must use the better one when both are calibrated."""
    from edgekv.sim.cost import recompute_time

    calib = {"prefill": {"dev": {
        "a": 9.278e-06, "b": 1.259,
        "fit_quadratic": {"c0": -0.0004367, "c1": 7.156e-05, "c2": 1.128e-09},
    }}}
    n = 204288
    quad = -0.0004367 + 7.156e-05 * n + 1.128e-09 * n * n
    assert recompute_time(n, "dev", calib) == pytest.approx(quad, rel=1e-9)


def test_recompute_falls_back_to_power_law_when_no_quadratic():
    from edgekv.sim.cost import recompute_time

    calib = {"prefill": {"dev": {"a": 9.278e-06, "b": 1.259}}}
    assert recompute_time(1024, "dev", calib) == pytest.approx(9.278e-06 * 1024 ** 1.259)


def test_recompute_never_returns_a_negative_time():
    """c0 is a small negative intercept, so the polynomial goes negative for tiny n
    below the fitted range. A negative recompute cost would make dropping a block
    look profitable, which would quietly corrupt every placement decision."""
    from edgekv.sim.cost import recompute_time

    calib = {"prefill": {"dev": {
        "a": 9.278e-06, "b": 1.259,
        "fit_quadratic": {"c0": -0.0004367, "c1": 7.156e-05, "c2": 1.128e-09},
    }}}
    for n in (0, 1, 2, 5, 10, 100):
        assert recompute_time(n, "dev", calib) > 0
