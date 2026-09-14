# F-3 — Does the autonomous-lab timescale change where cache misses come from?

**Run:** 2026-09-14 · dax · `daxarch` (Intel TigerLake-LP, 8 cores, 15 GB, no GPU)
**Verdict:** the core claim holds and survived both fixes. Details in §9.

**Revision history** — this experiment was run three times; all three are reported
because the differences between them are the finding.

| | what it was | why superseded |
|---|---|---|
| v1 | every gap retimed; concurrency uncontrolled | two confounds, found in §7 of v1 |
| v2 | human pauses split off at a **guessed** 50 s; concurrency matched | the 50 s came from a histogram that gave no clean boundary |
| **v3** | threshold **measured** at 188.4 s from TraceLab; concurrency matched | **current** (`gaps_v3_thr188.json`) |

> **⚠ Correction, 2026-09-14.** Figures were briefly published under the label
> "measured 188.4 s" while actually generated at the **50 s** guess. They are now
> correctly filed as v2 (`gaps_v2_thr50.json`, which records
> `human_pause_threshold_s: 50.0`), and §5 below is the genuine v3 run.
>
> The sensitivity sweep caught it: its 50 s row came back byte-identical to the
> numbers filed as 188.4 s, which is only possible if they were the same run. A
> single configuration would never have exposed it. Every result file records its own
> parameters — check them against the claim before citing.

New to the project? Read `docs/09-glossary.md` first — it defines every term used
here. Unexplained shorthand in this file is a bug; please fix it or file it.

---

## 1. Why we ran this

**The project.** When an AI agent uses a large language model, the server keeps a
"KV cache" of the conversation so each turn does not have to reprocess everything
that came before. That cache is big — roughly 128 KB per token — so servers
constantly decide what to keep and what to throw away. Several recent research
systems make those decisions *agent-aware*: they use knowledge of what the agent is
doing (that it is stalled on a tool call, say) to cache better than a simple
least-recently-used rule.

Every one of those systems was designed for a datacenter: one big GPU, fast local
memory to spill into, and tool calls that finish in seconds. We are asking what
happens in an **autonomous laboratory** instead — where the agent runs on small
hardware next to the robots, the big GPU is across a network link, and a "tool call"
is a physical experiment taking minutes to hours. Our hypothesis is that these
systems do not merely lose their advantage there; their mechanisms become actively
counterproductive.

**The specific question.** Our prediction **P2** says the thing that breaks these
systems is the *laboratory timescale*, not merely a slow network. That matters: if
only the network matters, we have a generic "caching over a slow link" result and the
autonomous-lab framing is decoration. We wrote that down in advance as falsification
criterion **F2**.

There is strong published evidence *against* us. The repository we build on
(`third_party/agentic-kv-cache`) measured, on real Claude Code traces, that requests
arriving after a gap under 10 seconds cause **33.1%** of all wasted recomputation,
while gaps over an hour cause only **5.8%**. In other words: in coding agents, idle
time is *not* where the waste is. If that holds at laboratory timescales too, our
thesis is wrong.

**What this experiment decides.** If the distribution barely moves, F2 applies and we
rewrite the hypothesis. If it moves sharply, we proceed and use the size of the shift
to set concrete thresholds. Roughly one day of work to test a claim that would
otherwise take three weeks to discover.

**Where it sits.** Phase I, item **F-3** of the five that block freezing
`docs/00-hypothesis.md`. Blocks F-5 (writing the predictions). Unblocks nothing else —
the simulator work proceeds in parallel.

## 2. Inputs

**Data**

| Source | What it is | Size | License | Integrity |
|---|---|---|---|---|
| AgentX (`agentx.pkl`) | 393 real Claude Code sessions, 68,266 requests, released by SemiAnalysis. 64-token blocks, session-local hashing | 434 MB | Apache-2.0 | `a62e72a2…b42b4ac`, pinned and verified |
| TraceLab v0.0.2 (`syfi_coding_trace.duckdb`) | 665,453 rounds / 743,819 tool calls from Claude Code and Codex (UW SyFI). **Used only to set the human-pause threshold**, not replayed | 160 MB | CC BY 4.0 | `a7bab286…ec9be744`, pinned and verified |

We used the first **120 sessions** (17,622 requests) — enough for stable statistics,
small enough to iterate.

*Known limitation, relevant here:* AgentX is a **coding**-agent trace. It has no
laboratory data in it at all. This experiment exists precisely because no public
autonomous-lab agent trace is available; see `docs/05-outreach.md` for our attempts
to obtain one. Everything below is a coding trace with its timing rescaled, never a
recording of a real lab.

**Code**

| Path | Role | Version |
|---|---|---|
| `src/edgekv/analysis/retimed_gaps.py` | this experiment | repo `1c0bb66`+ |
| `src/edgekv/traces/retime.py` | rescales tool-call durations | same |
| `src/edgekv/traces/agentx_bridge.py` | loads the trace via the upstream loader | same |
| `third_party/agentic-kv-cache` | cache simulator (`Cache`, `LRULeaf`), unmodified | pinned `73e7e468` |

**Configuration** — 120 sessions · cache capacity 20,000 blocks (1.28M tokens) ·
seed 0 · policy LRU-leaf only · **human-pause threshold 188.4 s** (from
`calibration/tool_latency.yaml`) · **concurrency matched to `live@req` p50 = 42** in
every regime.

Capacity comes from **F-2**, which measured where this workload is actually
contended. Running above that range would show little movement for reasons unrelated
to retiming.

`calibration/tool_latency.yaml` supplies the human-pause threshold and is **measured**
(from TraceLab), not from `literature_defaults.yaml`. No *hardware* constants enter —
this experiment counts tokens, not wall-clock time — so nothing here is UNCALIBRATED.

## 3. What we did

**This is characterization, not policy evaluation** — LRU-leaf only, no policies
compared. Under the freeze rule in `docs/00-hypothesis.md` it is therefore permitted
to run before the hypothesis is frozen, and indeed must, since it is how we choose
what to predict.

1. **Load** the trace as events `(t, session_id, block_chain, input_tokens, api)`.

2. **Identify the tool call.** This is the step most easily got wrong. `api` is the
   **LLM call duration** (upstream reads it from the trace field `api_time`), *not*
   the tool call. The tool call is the **gap** between one response finishing and the
   next request arriving:

   ```
   gap_i = t_i − (t_{i−1} + api_{i−1})
   ```

   which is exactly what upstream's `03_recompute_by_gap.py` measures. Retiming `api`
   instead would rescale *inference* time while leaving *tool* time at coding speed —
   the opposite of the intended experiment, and it would still produce plausible
   output. An earlier draft of `retime.py` had this backwards.

3. **Retime.** For each regime, rebuild every session's timeline: keep `api`, replace
   each gap with a draw from that regime's distribution, and shift all later requests
   in the session by the cumulative delta.

   *Modelling choice:* the agent **blocks on the instrument** — a longer experiment
   delays everything after it. Clearly right for a lab; a synthesis step does not let
   the agent run ahead. Stated here so it can be disagreed with.

   *Which gaps get retimed (fix 2).* Not all of them. Some gaps are a person reading
   output and deciding what to say next — the longest in AgentX is 5.7 days. Retiming
   those as instruments would compress human idle time to seconds, erasing the very
   idle structure assumption A2 is about.

   CacheWise splits these **semantically**: a gap is a human pause if the preceding
   LLM call made no tool call. AgentX's released fields are
   `(t, model, in, out, hash_ids, api_time, type, ttft)` — no tool metadata — so that
   rule cannot be applied and we split on **duration** instead.

   The threshold is **measured, not guessed**. `edgekv.calib.tool_latency` asks
   TraceLab's 734,105 real tool calls how long a tool call actually takes. The
   comparable quantity is *per-round* total tool time, because a gap between two LLM
   requests spans every tool call in that round (mean 1.30) — per-call latency would
   set the threshold too low.

   | per-round tool time | p50 | p90 | p95 | **p99** | p99.9 | max |
   |---|---|---|---|---|---|---|
   | seconds | 0.30 | 15 | 30 | **188.4** | 1299 | 440,698 |

   At 188.4 s only **1.0%** of real tool rounds are misclassified as human pauses,
   while ~5.8% of AgentX gaps exceed it — so a gap that long is several times more
   likely to be a person than an instrument.

   *An earlier version used 50 s*, read off the AgentX gap histogram. That histogram
   is not cleanly bimodal — one dominant mode near 2 s decaying into a long tail, a
   shallow minimum near 50 s — so the number was a guess wearing a measurement's
   clothes, and it would have misclassified 3.9% of real tool rounds. It is still a
   threshold on overlapping distributions, so §7 reports a sensitivity sweep.

4b. **Match concurrency across regimes (fix 1).** Retiming stretches session lifetimes
   while the request count stays fixed, so system-wide request rate falls
   mechanically — 391/h at `lab_fast` down to 4.6/h at `lab_slow`. That is an artifact
   of trace construction, not physics: a real lab's request rate is set by how many
   instruments it has. `match_concurrency()` binary-searches the arrival window so
   every regime is compared at the same request-weighted concurrency (42), making
   crowding a controlled variable rather than a side effect.

   | regime | gap p10–p90 | stands for |
   |---|---|---|
   | `coding` | as collected | control — the trace untouched |
   | `lab_fast` | 30 s – 2 min | liquid handling, plate transfer |
   | `lab_mid` | 2 – 20 min | characterization, imaging, chromatography |
   | `lab_slow` | 20 min – 4 h | synthesis step, reaction |
   | `lab_mixed` | sampled 55/35/10 | a realistic multi-instrument workflow |

   Distributions are log-normal, specified by their 10th/90th percentiles so the
   numbers in `retime.py` are the ones you can check against the lab literature. Each
   session draws from its own RNG stream, so adding or removing a session does not
   perturb another's draws.

4. **Replay** each retimed trace through a 20,000-block LRU-leaf prefix cache,
   bucketing every request's recomputed tokens by the gap that preceded it —
   reproducing upstream's method exactly so the `coding` row is directly comparable.

5. **Check the control.** The `coding` row must match upstream's published table. At
   capacity 40,000 it reproduces it exactly: 33.1 / 7.0 / 20.5 / 8.6 / 3.0 / 5.8 %,
   17.5% past a 5-minute TTL, 0.157 Gtok. If that row ever drifts, retiming has
   broken something and no other row is trustworthy.

## 4. Metrics — and what they mean here

**Recompute attribution by gap bucket** (% of recomputed tokens). For each request we
count tokens that had to be reprocessed because their cache blocks were gone, and
attribute them to the length of the idle gap before that request. *Why it matters:*
this localizes the waste in **time**. If waste sits in sub-10-second gaps, no
idle-aware policy can help — you cannot evict smarter over two seconds. If it sits in
hour-long gaps, idle-aware policies have something to work with. This single
distribution is what decides whether our thesis has a mechanism.

**Fraction of recompute past a 5-minute TTL** (%). The share of recomputed tokens
from requests arriving after more than 5 minutes idle. *Why it matters:* 5 minutes is
the commercial TTL setting, and upstream showed it **never fires** under capacity
pressure — LRU always evicts first, making the TTL byte-identical to no TTL. This
number says whether that remains true at lab timescales. It is the most direct
available test of a real system's real parameter.

**Prefix cache hit rate** (% of referenced blocks found resident). *Why it matters:*
the efficiency headline. A miss means re-prefilling, and prefill is superlinear in
context length, so with a median input of 88,768 tokens a miss is expensive.
Caveat: hit rate counts blocks, and because hits must be prefix-contiguous, the same
hit rate can correspond to different costs. Recomputed tokens is the stricter measure.

**Request-weighted live sessions** (`live@req`). How many sessions are active at the
moment each request arrives. *Why it matters:* it is the competition for cache space.
If retiming changed this a lot, any hit-rate change could be attributed to crowding
rather than to gap length — so we measure it to rule that out rather than assuming.
See §7 for a defect we found and fixed in the first version of this metric.

**Interfering requests per gap** (`gap × request_rate`, dimensionless). Derived, not
measured: roughly how many other requests land while a session is idle. *Why it
matters:* it is our candidate explanation for a non-monotonicity in the results.

## 5. Results

All figures below are **v3**: human pauses split off at the measured 188.4 s, every
regime compared at `live@req` p50 = 42.

### Recompute moves completely out of the short buckets

| regime | `<10s` | `>1h` | past a 5-min TTL | hit rate | live@req p50 |
|---|---|---|---|---|---|
| **coding** | **53.0%** | 2.8% | **9.0%** | 79.19% | 42 |
| `lab_fast` | 0.0% | 1.3% | 4.5% | 54.56% | 42 |
| `lab_mid` | 0.0% | 2.1% | **64.7%** | 48.45% | 42 |
| `lab_slow` | 0.0% | **59.4%** | **92.6%** | 45.02% | 42 |
| `lab_mixed` | 0.0% | 16.5% | **65.0%** | 75.28% | 42 |

### The headline number

A 5-minute TTL governs **9.0%** of recompute in the coding regime — and upstream
showed that in practice it never fires at all, because LRU evicts first, making it
byte-identical to no TTL. At laboratory timescales the same TTL governs **64.7%**
(`lab_mid`), **92.6%** (`lab_slow`), **65.0%** (`lab_mixed`).

A published, commercially deployed mechanism goes from provably inert to governing
most of the waste, purely by changing how long a tool call takes. The network is not
involved: **this experiment contains no network model at all.**

### What the two fixes changed

| regime | v1 hit% (confounded) | v2 hit% (fixed, 50 s) | Δ |
|---|---|---|---|
| coding | 80.13% | 79.19% | −0.9 |
| `lab_fast` | 32.72% | **54.45%** | **+21.7** |
| `lab_mid` | 40.62% | 49.50% | +8.9 |
| `lab_slow` | 43.18% | 48.68% | +5.5 |
| `lab_mixed` | 69.88% | 75.88% | +6.0 |

**The `lab_fast` anomaly was largely an artifact of our own construction.** In v1 it
looked like the worst regime by a wide margin.

The sensitivity sweep lets us attribute that to each fix separately — threshold 0
with concurrency matched isolates fix 1, and the change from there to 188.4 s
isolates fix 2:

| regime | v1 | + fix 1 (concurrency) | + fix 2 (@ 50 s) | **fix 1** | **fix 2** |
|---|---|---|---|---|---|
| coding | 80.13 | 79.19 | 79.19 | −0.94 | 0.00 |
| `lab_fast` | 32.72 | 32.96 | **54.45** | +0.24 | **+21.49** |
| `lab_mid` | 40.62 | 41.18 | 49.50 | +0.56 | +8.32 |
| `lab_slow` | 43.18 | 43.62 | 48.68 | +0.44 | +5.06 |
| `lab_mixed` | 69.88 | 73.54 | 75.88 | **+3.66** | +2.34 |

**It is almost entirely fix 2.** Compressing human pauses to instrument speed was
worth −21.5 points on `lab_fast` on its own; equalising concurrency was worth +0.24.
(Fix 2 measured here at the 50 s threshold; the 188.4 s figure will differ, and a
large difference would itself be a finding about threshold sensitivity.)
An earlier draft of this document attributed the correction to "the two confounds"
jointly, which overstated fix 1 — the decomposition says otherwise.

Two things follow. First, the *semantic* question (which gaps are even tool calls?)
mattered far more than the *statistical* one (how crowded is the cache?), which is an
argument for prioritising the CacheWise-style semantic split over further concurrency
control. Second, `lab_mixed` is the **only** regime where fix 1 dominated (+3.66 vs
+2.34) — and it is also the unexplained outlier. That is a lead worth following.

Sanity check embedded in the table: the `coding` row is identical at both thresholds,
which it must be, since the control regime is returned unmodified and the threshold
cannot touch it.

With the confounds removed, `lab_fast` (54.45%) > `lab_mid` (49.50%) > `lab_slow`
(48.68%) decreases monotonically with gap length — which it did **not** do before.
Longer tool calls do cost hit rate, once you stop measuring your own artifacts.

`lab_mixed` (75.88%) remains out of order: better than its mean gap length implies.
We do not have an explanation and are not offering one. A plausible lead is that a
mixture of timescales desynchronises sessions where a single timescale makes them
cycle in lockstep, but that is untested.

### Sensitivity to the human-pause threshold

Five settings, all at matched concurrency. `DISABLED` retimes every gap; 1299 s
(p99.9) classifies almost nothing as human, so it should behave like `DISABLED`.

**% of recompute past a 5-minute TTL — robust**

| regime | DISABLED | 50 s | **188.4 s** | 300 s | 1299 s | spread |
|---|---|---|---|---|---|---|
| coding | 9.0 | 9.0 | **9.0** | 9.0 | 9.0 | **0.0** |
| `lab_fast` | 0.2 | 4.6 | **4.5** | 4.6 | 2.5 | 4.4 |
| `lab_mid` | 63.1 | 61.4 | **64.7** | 65.8 | 65.6 | 4.4 |
| `lab_slow` | 92.7 | 92.0 | **92.6** | 92.8 | 92.8 | **0.8** |
| `lab_mixed` | 62.0 | 61.4 | **65.0** | 66.8 | 66.3 | 5.4 |

The headline claim is threshold-independent. `lab_slow` moves 0.8 points across the
entire sweep including the disabled case, and the coding baseline is *exactly* 9.0%
at every setting.

**Hit rate — not robust, and the failure is informative**

| regime | DISABLED | 50 s | **188.4 s** | 300 s | 1299 s | spread among the four real thresholds | vs DISABLED |
|---|---|---|---|---|---|---|---|
| coding | 79.19 | 79.19 | **79.19** | 79.19 | 79.19 | 0.00 | 0.00 |
| `lab_fast` | 32.96 | 54.45 | **54.56** | 54.79 | 54.40 | **0.39** | **21.83** |
| `lab_mid` | 41.18 | 49.50 | **48.45** | 48.11 | 48.66 | 1.39 | 8.32 |
| `lab_slow` | 43.62 | 48.68 | **45.02** | 44.06 | 43.43 | **5.25** | 5.06 |
| `lab_mixed` | 73.54 | 75.88 | **75.28** | 75.53 | 76.38 | 1.10 | 2.84 |

Two distinct sensitivities, and they are not the same thing:

1. **Whether the split exists at all** dominates. For `lab_fast`, *not* splitting
   costs 21.8 points; *where* you put the threshold, across four defensible choices,
   costs 0.39. The modelling decision matters enormously; the parameter barely does.
   That is the good case — a conclusion that depends on a defensible choice rather
   than on a tuned number.

2. **`lab_slow` is the exception**, moving 5.25 points across the four real
   thresholds and monotonically downward as the threshold rises. That direction makes
   sense: a higher threshold means fewer gaps called human, so more get stretched to
   `lab_slow`'s 20 min–4 h, which is *longer* than most human pauses. More retiming,
   lower hit rate. Consistent, but it means **`lab_slow`'s hit rate is not a
   citeable number.**

### The 1299 s row bounds the residual confound

1299 s should behave like `DISABLED` — it reclassifies only ~1% of gaps. For
`lab_slow` it does almost exactly that (43.43 vs 43.62, a 0.19-point gap).

For `lab_fast` it does **not**: 54.40 vs 32.96, a **21.4-point gap** produced by
reclassifying about 1% of gaps.

That is a measurement of the residual confound named in §7(a), not a new puzzle.
Those ~1% are the longest human pauses. Compressing them to instrument speed
collapses total wall-clock, which raises system-wide request rate, which raises
interference per gap. Concurrency matching cannot absorb it because it equalises
*live* sessions, and a session inside a multi-day pause is live without competing.

**So the request-rate confound is worth up to ~21 points of hit rate.** Section 7(a)
previously called it a limitation; it is now a quantified one, and it is larger than
most of the effects we would want to claim.

## 6. What this means

**P2's mass-movement claim is supported and survived both fixes.** Where cache waste
sits in time is transformed by the tool-call timescale alone. **F2 does not apply** —
this is not a generic "caching over a slow link" result, because there is no link here.

**P2 as a hit-rate claim is now materially stronger than in v1.** The ordering across
`lab_fast` → `lab_mid` → `lab_slow` is monotonic, and the confound that made v1
uninterpretable is gone. It is not yet *established*: one unexplained outlier remains,
and the residual limitation in §7(a) still applies.

**The most useful thing for F-5** is the TTL number, because it is a threshold on a
real parameter of a deployed system rather than on a quantity we invented. "The share
of recompute falling past a 5-minute TTL rises from 9% to 61–92%" is checkable by
anyone with these traces, and does not depend on our tier model existing.

## 7. Limitations and threats to validity

**(a) Concurrency matching is not request-rate matching — the fix is partial, and
the gap is worth up to ~21 points.**
`match_concurrency` equalises how many sessions are *live*, but a session sitting
inside a four-hour gap is live and not competing for cache. So the number of sessions
*actively issuing requests* still differs between regimes, and system-wide request
rate is not fully controlled. The 1299 s sweep row measures this directly: reclassifying ~1% of gaps moves
`lab_fast`'s hit rate by 21.4 points, because those gaps are the multi-day ones whose
compression collapses wall-clock and inflates system-wide request rate.

**Consequence: hit-rate magnitudes from this experiment are not usable in F-5.** The
residual confound is larger than the effects we would want to claim. Closing it means
making request rate an explicit axis — see `experiments/E2-tier-sweep/README.md` —
not holding it approximately still.

**(b) The human-pause split is a threshold on overlapping distributions.** The
threshold is now measured (p99 of per-round tool time = 188.4 s) rather than guessed,
and misclassifies only 1.0% of real tool rounds. But real tool calls and human pauses
genuinely overlap in duration, so no threshold separates them cleanly, and AgentX
lacks the metadata for the semantic split CacheWise uses.

`experiments/F3-retimed-gaps/threshold_sensitivity.txt` sweeps 0 (disabled) / 50
(the old guess) / 188.4 (measured p99) / 300 (p99.5) / 1299 (p99.9).
**Any conclusion that moves across that sweep is unsupported and must not enter F-5.**

**(c) Retimed coding traces are not laboratory traces.** We preserve structure —
branching, context growth, tool-call arity, prefix-reuse depth — and change only
timing. That makes this an instrument rather than a story, but a real lab agent
likely also differs structurally. `labgen` (Phase II) models that; only a real trace
would settle it (`docs/05-outreach.md`).

**(d) One capacity, one seed, one trace.** Everything above is at 20,000 blocks,
seed 0, on AgentX. Before citing these numbers, repeat across capacities, seeds, and
at least the Mooncake traces.

**(e) A metric defect we found and fixed.** The first version reported concurrency
averaged over wall-clock. For `lab_slow` that gave **6.0** against a peak of 120 —
because the 3,819-hour span is dominated by a tail in which one straggler session is
alive alone. It would have supported the confident and wrong conclusion that
"concurrency is controlled." Replaced with request-weighted concurrency, which is what
the cache experiences. The broken field is kept and labelled in `session_stats()`
rather than deleted, so the defect stays visible. Worth internalizing: nothing about
the original number looked wrong.

## 8. Reproduce

```bash
./scripts/bootstrap.sh
cd third_party/agentic-kv-cache && ./fetch_data.sh && cd ../..   # ~1.1 GB, once
gh release download v0.0.2 --repo uw-syfi/TraceLab --dir data/tracelab   # 260 MB, once
./scripts/verify_data.sh                                          # expect 0/0/0

# the measured human-pause threshold
.venv/bin/python -m edgekv.calib.tool_latency --out calibration/tool_latency.yaml

# v2, the figures currently in section 5 (note: 50, not 188.4)
.venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 20000 \
  --human-pause-threshold 50 --match-concurrency 42 \
  --json-out experiments/F3-retimed-gaps/gaps_v2_thr50.json

# v3, the measured threshold
.venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 20000 \
  --human-pause-threshold 188.4 --match-concurrency 42 \
  --json-out experiments/F3-retimed-gaps/gaps_v3_thr188.json

# the control: must match upstream's committed results/03_gap.txt exactly
.venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 40000 --regimes coding

# v1, for comparison: both confounds present
.venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 20000 \
  --human-pause-threshold 0
```

~25 minutes per configuration on 8 CPU cores. No GPU, no network once data is
fetched.

## 9. Verdict and next step

| claim | status |
|---|---|
| **P2, mass movement** (waste relocates in time with the tool-call timescale) | **SUPPORTED.** Survived both fixes. F2 does not apply |
| **P2, as a hit-rate claim** | **NOT USABLE YET.** The ordering `lab_fast`>`lab_mid`>`lab_slow` holds at every real threshold, but only *because* human pauses are split off — at `DISABLED` the ordering inverts. Magnitudes are contaminated by a residual request-rate confound worth up to 21 points |
| The `lab_fast` anomaly in v1 | **EXPLAINED** — largely our own artifacts, worth +21.7 pt |

**Safe to carry into F-5:** the TTL result, in magnitude and direction. It is a
threshold on a real parameter of a deployed system; it moves from 9.0% to 64.7–92.6%;
it varies by at most 5.4 points across the entire threshold sweep including the
disabled case; and it does not require our tier model to exist.

**Safe with its dependency stated:** the ordering `lab_fast` > `lab_mid` > `lab_slow`,
*conditional on splitting human pauses from tool calls*. Without the split it inverts.
That is a defensible modelling choice, not a tuned parameter — across four thresholds
spanning 50–1299 s the ordering never changes — but the condition must be stated.

**Not safe:** hit-rate magnitudes, and any threshold phrased over "tool-call duration"
as such. The residual request-rate confound is worth up to 21 points, which exceeds
most effects we would want to claim. Close §7(a) first.

**Next (owner: dax):**
1. Read `threshold_sensitivity.txt` when it finishes; discard anything that moves.
2. Make request rate an explicit E2 axis (closes §7(a)).
3. Repeat at other capacities and seeds, and on Mooncake, before citing numbers.

Summary mirrored into `docs/04-experiment-log.md`.
