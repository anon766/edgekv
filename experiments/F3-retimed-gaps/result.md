# F-3 — Does the autonomous-lab timescale change where cache misses come from?

**Run:** 2026-09-14 · dax · `daxarch` (Intel TigerLake-LP, 8 cores, 15 GB, no GPU)
**Verdict:** the core claim holds; two confounds found that must be fixed before we
write predictions. Details in §9.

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
| AgentX (`agentx.pkl`) | 393 real Claude Code sessions, 68,266 requests, released by SemiAnalysis. 64-token blocks, session-local hashing | 434 MB | Apache-2.0 | `a62e72a2…b42b4ac`, pinned in `data/manifest.yaml`, verified |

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
arrival window 7200 s · seed 0 · policy LRU-leaf only.

Capacity comes from **F-2**, which measured where this workload is actually
contended. Running above that range would show little movement for reasons unrelated
to retiming.

No `calibration/*.yaml` is used: this experiment counts tokens, not wall-clock time,
so no hardware constants enter. Nothing here is UNCALIBRATED.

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

### Recompute moves completely out of the short buckets

| regime | `<10s` | `10–60s` | `1–5min` | `5–30min` | `30–60min` | `>1h` | past 5-min TTL | hit rate | live@req p50 |
|---|---|---|---|---|---|---|---|---|---|
| **coding** | **51.8%** | 8.3% | 14.9% | 5.3% | 1.4% | 2.9% | **9.6%** | 80.13% | 42 |
| `lab_fast` | 0.0% | 44.0% | 48.1% | 0.2% | 0.0% | 0.0% | 0.2% | 32.72% | 35 |
| `lab_mid` | 0.0% | 0.4% | 30.0% | **57.5%** | 4.2% | 0.8% | **62.5%** | 40.62% | 42 |
| `lab_slow` | 0.0% | 0.0% | 0.0% | 10.3% | 22.9% | **59.6%** | **92.8%** | 43.18% | 45 |
| `lab_mixed` | 0.0% | 6.1% | 27.3% | 35.6% | 8.7% | 12.6% | **56.9%** | 69.88% | 51 |

### The headline number

A 5-minute TTL governs **9.6%** of recompute in the coding regime — and upstream
showed that in practice it never fires at all, because LRU evicts first. At
laboratory timescales the same TTL governs **62.5%** (`lab_mid`), **92.8%**
(`lab_slow`), **56.9%** (`lab_mixed`).

### Hit rate is not monotonic in gap length

`lab_fast` (30 s–2 min) is the **worst** at 32.72%; `lab_slow` (20 min–4 h) is
**better** at 43.18%. Longer gaps are not uniformly worse.

Crowding does not explain it: `live@req` moves only 35→51 while hit rate moves 2.4×,
and it is *anti*-correlated (`lab_mixed` has the most competition and the best lab
hit rate).

Candidate explanation — how many requests interfere during a typical gap:

| regime | wall-clock | req/h | typical gap | interfering req/gap | hit rate |
|---|---|---|---|---|---|
| `coding` | 153.9 h | 114.5 | 2 s | **0.07** | 80.1% |
| `lab_mixed` | 511.7 h | 34.4 | 300 s | 2.87 | 69.9% |
| `lab_slow` | 3819.0 h | 4.6 | 3600 s | 4.61 | 43.2% |
| `lab_fast` | 45.1 h | 391.0 | 60 s | 6.52 | 32.7% |
| `lab_mid` | 330.8 h | 53.3 | 600 s | 8.88 | 40.6% |

Near-monotonic, and it explains `coding` cleanly: a coding session fires ~70 requests
in quick succession, and almost nothing else runs during a 2-second gap, so its own
prefix stays hot. But `lab_fast` and `lab_mid` invert, so this is a lead, not a
conclusion.

## 6. What this means

**P2's mass-movement claim is strongly supported. F2 does not apply.** The location
of cache waste in time is transformed by the tool-call timescale alone, with the
network untouched — this experiment contains no network model whatsoever. Whatever
else is true, this is not a generic "caching over a slow link" result.

**The TTL finding is the most concrete thing we have.** A published, commercially
deployed mechanism goes from provably inert (byte-identical to no TTL) to governing
most of the waste, purely by changing how long a tool call takes. That is a specific,
checkable instance of *"a server-only assumption that inverts at autolab timescales"*
— and we have it before writing a line of the tier model.

**P2 as a statement about hit rate is not established.** The non-monotonicity is real
and unexplained, and §7 describes a confound serious enough that we should not write
thresholds over "tool-call duration" until it is resolved.

## 7. Limitations and threats to validity

**(a) The request rate is an artifact of our design, not physics.** We hold the
request *count* fixed and stretch wall-clock, so requests per hour fall mechanically
as gaps lengthen — 391/h at `lab_fast` down to 4.6/h at `lab_slow`. A real laboratory
has a fixed number of instruments and agents; its request rate is set by those, not
by our trace length. So the regime comparison confounds gap length (what we mean to
vary) with system-wide request rate (which we change as a side effect). **A threshold
stated over "tool-call duration" would be partly a prediction about our own trace
construction.** Must be fixed before F-5.

**(b) Human pauses are being retimed as if they were tool calls.** `retime_events`
currently rescales *every* gap. Some gaps in a coding trace are humans going to lunch
— the observed maximum is 5.7 days. Under `lab_fast` those become 30–120 s, which not
only is unrealistic but *erases* the idle structure our assumption A2 is about, and
is the most likely cause of `lab_fast` looking anomalous.
`third_party/cachewise-coding-traces/tool_duration_prediction/insert_human_pauses.py`
exists because this distinction is real; read it before fixing.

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
./scripts/verify_data.sh

.venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 20000 \
  --json-out experiments/F3-retimed-gaps/gaps_cap20000.json \
  > experiments/F3-retimed-gaps/gaps_cap20000.txt

# control check — this must match upstream's published results/03_gap.txt
.venv/bin/python -m edgekv.analysis.retimed_gaps --sessions 120 --cap 40000 --regimes coding
```

~25 minutes on 8 CPU cores. No GPU.

## 9. Verdict and next step

| | |
|---|---|
| P2, mass movement | **SUPPORTED, strongly.** F2 does not apply |
| P2, as a hit-rate claim | **NOT ESTABLISHED** — non-monotonic and confounded |

**Next, before F-5 (owner: dax):** fix (a) by making request rate an explicit axis
and reporting both; fix (b) by classifying gaps as tool vs. human and retiming only
the tool ones. Then re-run and revisit §5. Neither fix is large — and both are far
cheaper now than after the hypothesis is frozen, which is what F-3 was for.

Summary mirrored into `docs/04-experiment-log.md`.
