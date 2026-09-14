"""Mark figures built from uncalibrated constants.

calibration/literature_defaults.yaml holds numbers copied from published papers so
the simulator runs before anyone has cluster access. That is a real convenience and a
real hazard: an uncalibrated figure looks exactly like a calibrated one in a slide
deck three weeks later. This makes the difference visible in the artifact itself.
"""
from __future__ import annotations


def apply(fig, calibration_file: str) -> None:
    """Stamp UNCALIBRATED across `fig` if it was built from literature defaults."""
    if "literature_defaults" not in calibration_file:
        return
    fig.text(
        0.5, 0.5, "UNCALIBRATED",
        fontsize=52, color="red", alpha=0.18,
        ha="center", va="center", rotation=30,
        transform=fig.transFigure, zorder=1000,
    )
    fig.text(
        0.5, 0.005,
        "Built from calibration/literature_defaults.yaml — published constants, not measured. "
        "Do not cite these numbers.",
        fontsize=7, color="red", ha="center", va="bottom", transform=fig.transFigure,
    )
