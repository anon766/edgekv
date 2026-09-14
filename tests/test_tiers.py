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
    assert link.transfer_time(1e8) == pytest.approx(1.03)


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
