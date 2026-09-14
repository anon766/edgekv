# F-3 result — retimed gap attribution

- 2026-09-14, 120 sessions / 17,622 requests, cap 20,000 blocks (1.3M tokens), seed 0
- `coding` row reproduces upstream's published table exactly at cap 40,000 — the
  correctness check on the retiming path.

## Headline: P2's mass-movement claim is strongly supported

| regime | `<10s` | `>1h` | past a 5-min TTL | hit rate | live@req p50 |
|---|---|---|---|---|---|
| coding | **51.8%** | 2.9% | **9.6%** | 80.13% | 42 |
| lab_fast | 0.0% | 0.0% | 0.2% | 32.72% | 35 |
| lab_mid | 0.0% | 0.8% | **62.5%** | 40.62% | 42 |
| lab_slow | 0.0% | **59.6%** | **92.8%** | 43.18% | 45 |
| lab_mixed | 0.0% | 12.6% | **56.9%** | 69.88% | 51 |

The recompute mass moves completely out of the short buckets. **F2 does not apply** —
this is not a bandwidth-only story.

### The single most quotable consequence

Upstream found a 5-minute TTL **never fires** under capacity pressure, producing
byte-identical results to LRU. Under lab timescales that same TTL governs **62.5%
(lab_mid), 92.8% (lab_slow), 56.9% (lab_mixed)** of all recompute.

CacheTTL's core mechanism goes from provably irrelevant to dominant purely by moving
the tool-call timescale. That is a concrete, defensible instance of *"a server-only
assumption that inverts at autolab timescales"* — and we have it before writing a
single line of the tier model.

## The complication: hit rate is NOT monotonic in gap length

`lab_fast` (30 s–2 min gaps) has the **worst** hit rate at 32.72%, worse than
`lab_slow` (20 min–4 h) at 43.18%. Longer gaps are not uniformly worse.

Concurrency does not explain it — `live@req p50` moves only 35→51 while hit rate
moves 2.4×, and it is *anti*-correlated (lab_mixed has the most concurrency and the
best lab hit rate).

**Leading explanation — interference per gap.** What should matter is not gap length
but how many competing requests land during a gap, i.e. `gap x request_rate`:

| regime | wallclock | req/h | typical gap | interfering req/gap | hit% |
|---|---|---|---|---|---|
| coding | 153.9 h | 114.5 | 2 s | **0.07** | 80.1% |
| lab_mixed | 511.7 h | 34.4 | 300 s | 2.87 | 69.9% |
| lab_slow | 3819.0 h | 4.6 | 3600 s | 4.61 | 43.2% |
| lab_fast | 45.1 h | 391.0 | 60 s | 6.52 | 32.7% |
| lab_mid | 330.8 h | 53.3 | 600 s | 8.88 | 40.6% |

Near-monotonic in the interference column (lab_fast/lab_mid invert, so it is not the
whole story). It also explains `coding` cleanly: a coding session fires ~70 requests
in tight succession and its own prefix stays hot because almost nothing else runs in
a 2-second gap.

## ⚠ Methodological problem that must be settled before F-5

The `req/h` column above is **an artifact of how we retime, not physics.** We hold
the request *count* fixed and stretch wall-clock, so the request rate falls
mechanically as gaps lengthen. A real laboratory has a fixed number of instruments
and agents; its request rate is set by those, not by our trace length.

So the comparison above confounds two things:

1. gap length (what we mean to vary), and
2. system-wide request rate (which our design changes as a side effect).

**This must be resolved before writing F-5 thresholds**, because a prediction stated
over "tool-call duration" would be partly a prediction about a design artifact.

Two candidate fixes, to decide in week 2 and record in `docs/03-workloads.md`:

- **Hold request rate fixed** by scaling session count with gap length (more
  concurrent lab agents when each is slower) — arguably the physical case: a lab runs
  many instruments in parallel precisely because each is slow.
- **Report both**, and make request rate an explicit E2 axis rather than a
  consequence. More work, but it separates the two effects instead of assuming one.

The second is more defensible and probably what we should do.

## Second limitation: human pauses are being retimed as if they were tool calls

`retime_events` currently rescales **every** gap. In the coding trace some gaps are
human pauses (max observed: 5.7 days). Under `lab_fast` those become 30–120 s, which
is not just unrealistic — it *erases* the idle structure that A2 is about, and is the
likely reason `lab_fast` looks anomalous.

`third_party/cachewise-coding-traces/tool_duration_prediction/insert_human_pauses.py`
exists precisely because this distinction is real. Read it before the W2 fix.

Fix: classify gaps as tool vs. human (threshold, or TraceLab's tool-call records
which give actual tool latencies), and retime only the tool ones.

## Verdict

- **P2 mass-movement: SUPPORTED, strongly.** Proceed.
- **P2 as a statement about hit rate: NOT YET ESTABLISHED** — non-monotonic, and
  confounded by request rate.
- **Two fixes before F-5:** separate request rate from gap length; separate human
  pauses from tool calls.

Neither fix is large. Both are much cheaper now than after the hypothesis is frozen —
which is exactly what F-3 was for.
