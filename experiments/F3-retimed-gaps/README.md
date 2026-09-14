# F-3 — Retimed gap attribution: the cheap test of P2

**Blocks the hypothesis freeze.** Local, CPU-only, policy-independent.
**This experiment can refute P2 before we build anything.**

## Question

When tool calls move from coding-agent timescales to laboratory timescales, does
recompute actually move out of the short-gap buckets?

## Why it blocks the freeze

Upstream measured, on real Claude Code traces, that gaps under 10 s cause **33.1%**
of all recompute while gaps over an hour cause **5.8%**. That is the single strongest
piece of evidence *against* our thesis, and it is in the data we are building on.

Our counter-argument is that this is a property of the coding regime, and that the
autolab regime moves the mass. F-3 tests exactly that, for about a day of work
instead of three weeks.

**If the distribution barely moves, F2 in `docs/00-hypothesis.md` applies**: the
result is about bandwidth, not about the autolab timescale, and H1 must be rewritten
*before* freezing rather than defended afterwards.

## What retiming does — read before interpreting

`api` in the trace is the **LLM call duration**, not the tool call. The tool call is
the gap between one response finishing and the next request arriving. `retime_events`
therefore keeps `api` fixed, rescales the gap, and shifts every later request in that
session by the cumulative delta — the agent blocks on the instrument, which is right
for a lab.

Two consequences pull in opposite directions and **must not be asserted, only
measured**:

- Longer gaps → more chance a session's KV is evicted before it returns → hit rate down.
- Session lifetime grows while arrival rate is held fixed → by Little's law
  (L = λW) more sessions are concurrently live → cache pressure up.

`session_stats()` reports `mean_live_sessions` and `peak_live_sessions` so the second
effect is visible rather than assumed.

## Run

```bash
.venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 20000 \
  --json-out gaps_cap20000.json > gaps_cap20000.txt
```

Use a capacity from F-2's contended region. Running this above the knee would show
little movement for a reason that has nothing to do with retiming.

## Correctness check

The `coding` row must reproduce upstream's published table. Verified at `--cap 40000`:
33.1 / 7.0 / 20.5 / 8.6 / 3.0 / 5.8 %, 17.5% past a 5-min TTL, 0.157 Gtok — exact.
If that row ever drifts, the retiming path has broken something and no other row is
trustworthy.

## What each outcome means

| Outcome | Reading |
|---|---|
| Mass moves sharply into `>1h`, hit rate drops | P2 supported. Set the F-5 threshold from the size of the shift |
| Mass moves but hit rate holds | Longer gaps are survivable at this capacity. Probably means the interesting axis is capacity × link, not duration alone. Narrow P2 |
| Mass barely moves | **F2 applies.** Rewrite H1 before freezing |
| Hit rate drops but `mean_live_sessions` also rises sharply | Confounded — concurrency, not gap length, may be doing the work. Re-run holding concurrency fixed before concluding anything |
