# Scratch runner (2026-11-22): runs the integrate-masih branch's tier_sweep (checked out at the path
# below) on a LabGen trace. See docs/04-experiment-log.md 2026-11-22 "integrate-masih on LabGen".
# integrate-masih tier_sweep on LabGen: keep LabGen's own times (no retime, no arrival squeeze)
# WITHOUT using regime "coding", which switches the declared-time error off.
import sys
sys.path.insert(0, "/home/claude/im/src")
import edgekv.traces.malhar_bridge as mb
mb.rescale_arrivals = lambda ev, *a, **k: ev
from edgekv.analysis import tier_sweep as ts
ts.retime_events = lambda ev, *a, **k: ev          # regime lab_mid becomes "as recorded"
sys.argv = ["tier_sweep"] + sys.argv[1:]
ts.main()
