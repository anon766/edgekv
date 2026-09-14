# E2 — Tier sweep

**Owner: dax + P4. Week 4. Runs entirely on a CPU laptop** — discrete-event over
68k requests, parallel across 8 cores.

## Question

Where in the edge-server parameter space does each SOTA policy lose to LRU-leaf?

## Entry requirements — check both before running

1. Every policy is `control-PASS` in `docs/02-sota-matrix.md`: it reproduces its own
   paper's headline number in `server_only`. A policy that fails this tells us
   nothing about the edge.
2. `docs/00-hypothesis.md` is **frozen** — predictions written down before the sweep,
   not after.

## Axes

`server_only` is the control condition in every run.

| Axis | Values | Tests |
|---|---|---|
| edge capacity | 0 / 8 / 16 / 24 / 64 / 80 GB | A1, A3 — really the ratio `working_set / capacity` |
| link bandwidth × RTT | `calibration/link_profiles.yaml` | A1 |
| edge DRAM contention | tool executor takes 0–80% | A1 — SOTA assumes the DRAM it offloads into is idle |
| **tool-call duration** | `coding` / `lab_fast` / `lab_mid` / `lab_slow` / `lab_mixed` | **A2 — the autolab axis, and what P2 rests on** |
| link availability | continuous → intermittent | untested by anything in the matrix |

## Deliverable

**A phase diagram**: for each policy, the region where its TTFT is worse than
LRU-leaf. That is the falsifiable claim, drawn.

Also report **gap-to-Belady** — it bounds how much Phase II can actually win, and
F3 in `docs/00-hypothesis.md` turns on it.

## What the upstream E0 numbers imply for this design

From `experiments/E0-replication` (upstream's own results, on the *coding* trace in
`server_only`):

- LRU-leaf at 20k blocks hits **93.9%**; every agentic variant is at or below it,
  the best alternative being −4.5%. So the sweep must be run at capacities where
  something is actually contended — at 50k blocks LRU is at 95.8% and there is
  almost nothing left to win. **Pick capacities from the measured working set**, not
  round numbers, or the sweep will spend most of its cells in a regime where no
  policy can differ.
- Recompute attribution by idle gap: `<10s` accounts for **33.1%** of recompute
  while `>1h` accounts for **5.8%** — on the coding trace. Our retiming moves the
  bulk of tool calls from the first bucket into the last. **Regenerating this exact
  table under each retimed regime is the cleanest single test of P2**, and it is
  nearly free: `experiments/03_recompute_by_gap.py` upstream already produces it.
  Do that before the full sweep; if the distribution doesn't move, F2 applies and
  we have saved ourselves three weeks.
