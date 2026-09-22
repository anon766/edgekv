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
| edge capacity × **session count** | see below | A1, A3 |
| link bandwidth × RTT | `calibration/link_profiles.yaml` | A1 |
| edge DRAM contention | tool executor takes 0–80% | A1 — SOTA assumes the DRAM it offloads into is idle |
| **tool-call duration** | `coding` / `lab_fast` / `lab_mid` / `lab_slow` / `lab_mixed` | **A2 — the autolab axis, and what P2 rests on** |
| link availability | continuous → intermittent | untested by anything in the matrix |

### Capacity is a ratio, not a number — F-2's requirement

F-2 measured the miss-ratio curve and found the knee moves with concurrency: ~20,000
blocks at 40 sessions, ~30,000 at 120. "Contended" is `working_set / capacity`, and
working set grows with the number of live sessions.

This matters directly for the hypothesis. An edge node serving one laboratory has
**fewer** concurrent sessions than a multi-tenant server, but **far less** memory.
Which effect dominates is the question, not an assumption — so capacity and session
count must be swept **jointly**, as `(device capacity, n_sessions)` pairs. Fixing
session count at a convenient value would quietly decide the thing we are trying to
measure.

State capacities as **real devices**, and **always name the model** — E1 measured
Qwen2.5-7B at 57,344 B/token against Llama-3.1-8B's config-derived 131,072, a 2.3×
spread across two comparable 7–8B models. A capacity without a model is ambiguous.

| device | KV budget after weights | Qwen2.5-7B (measured) | Llama-3.1-8B (config) |
|---|---|---|---|
| Jetson Orin 8 GB (shared) | ~4 GB | ~1,090 blocks → 22% | ~477 → 21% |
| RTX 3090, 24 GB | ~8 GB | ~2,180 → 35% | ~954 → 21% |
| Jetson AGX Orin 64 GB | ~40 GB | ~10,899 → 67% | ~4,768 → 50% |
| A100 / H100, 80 GB | ~64 GB | ~17,439 → 77% | ~7,629 → 60% |
| 8×A100, 640 GB | ~560 GB | ~152,588 → 94% | ~66,757 → 94% |

The small edge devices sit well below F-2's knee under either model, so the contended
regime is where edge hardware lives regardless — but the *server* end is not as
contended as an earlier draft claimed (77%, not 60%, at the measured geometry). The
edge-to-server gap is therefore **wider** than first stated, not narrower.

**Treat the model as a sweep dimension, not a footnote.** Two papers reporting
"80 GB of KV cache" may describe working sets differing by 2.3×.

### Request rate must be an explicit axis — F-3's requirement

F-3 found that retiming changes system-wide request rate as a side effect of holding
request count fixed while stretching wall-clock. `match_concurrency` only partly
controls this: it equalises *live* sessions, but a session inside a four-hour gap is
live without competing for cache.

**Make request rate a first-class axis here** rather than something inherited from
trace construction. Until that is done, no E2 conclusion may be stated over
"tool-call duration" as such.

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
