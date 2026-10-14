"""Repository-anchored paths. The runner jobs import from a source snapshot copied into the run
directory (so edits cannot change a queued job), which breaks `Path(__file__).parents[...]`
lookups of calibration/ and friends: set EDGEKV_ROOT=<repo> in that case (the sbatch scripts do).
Found the hard way: job 14041907's link proxy could not load the link profile, and the snapshot
runs' manifests recorded no calibration SHAs."""
from __future__ import annotations

import os
import pathlib

REPO = pathlib.Path(os.environ["EDGEKV_ROOT"]).resolve() if os.environ.get("EDGEKV_ROOT") else pathlib.Path(__file__).resolve().parents[2]
CALIB_DIR = REPO / "calibration"
