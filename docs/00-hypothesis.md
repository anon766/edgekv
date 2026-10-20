# Hypothesis and falsification criteria

**Status: FROZEN 2026-09-29.** Append-only from here: add to "Result", never edit a
prediction. Frozen **before** any policy comparison has been run, which is the point.

**Frozen deliberately without numeric thresholds on P1 and P4.** Those thresholds
would have come from F-1 (the SOTA matrix), which is still outstanding, and waiting on
it was blocking the simulator work. The predictions below are therefore *directional*
where a magnitude is not yet available, and that costs something — see "What freezing
without numbers costs" below. It is not a licence to grade our own homework later.

---

# FREEZE CHECKLIST — CLOSED 2026-09-29

| # | status |
|---|---|
| F-1 SOTA matrix | **FILLED 2026-10-13** from each paper's own evaluation setup — `docs/02-sota-matrix.md`, reasoning in `docs/15-sota-assumptions.html`. This closes the attribution block *by argument*, not by measurement: no named system has been reimplemented or passed its control gate, so a failure we observe still may not be reported as that system's failure. See cost #3 |
| F-2 capacity axis | DONE — `experiments/F2-working-set/` |
| F-3 tool-duration axis | DONE, with sensitivity sweep — `experiments/F3-retimed-gaps/` |
| F-4 link axis | DONE — Phoenix + ICE in `calibration/link_profiles.yaml` |
| F-5 numeric thresholds | **DELIBERATELY SKIPPED.** Predictions frozen directionally with M4's 0.1-pt detectability floor in place of paper-derived magnitudes |

Retained below for the reasoning, which still applies to anyone re-opening a
prediction or adding one.

---

Five items blocked the freeze. None of them require the tier model, the policy
implementations, or GPU access — **you can freeze while the simulator is still being
built**, and you should, because freezing after it works is not preregistration.

## The rule that governs what may run first

**Characterization before the freeze. Policy evaluation after.**

Measuring the *workload* — working set, gap distributions, how retiming moves them —
is descriptive and is exactly how you decide what parameter space to predict over.
Running a *policy comparison* in the edge regime and then writing predictions is not
preregistration, it is fitting.

Upstream's `experiments/03_recompute_by_gap.py` is labelled, in its own docstring,
`POLICY-INDEPENDENT: where does recompute actually come from?` — it uses LRU only to
size the prize, never to rank policies. That is the line. Anything on the LRU-only,
workload-describing side of it may run before the freeze; record in F-3 below that it
did.

| # | Item | Why it blocks | Effort | Needs |
|---|---|---|---|---|
| **F-1** | Fill the three "assumed" columns of `docs/02-sota-matrix.md` for TokenCake, CacheScout, CacheTTL | A1/A2/A3 are currently **our guess** about what these papers assume. Until the matrix is filled they are not claims about anything | ~1.5 d | the 3 papers + `vllm-continuum` source. Local |
| **F-2** | Measure AgentX's working set over time → set the **capacity axis** | E0 proved this: SLICE[H]'s deficit shrank from −4.5% (20k) to −1.0% (50k) purely because the cache stopped being contended. Round-number capacities would spend most sweep cells showing "no difference" for reasons unrelated to the edge | ~0.5 d | traces already downloaded. Local |
| **F-3** | Implement `retime_events()` and regenerate the gap-attribution table per regime → set the **tool-duration axis** | This is the axis P2 rests on, and the cheapest possible test of the whole thesis. **It can refute P2 before we build anything** | ~1.5 d | local |
| **F-4** | Bound the **link axis** with at least one real measurement | Predicting "a region of bandwidth×RTT space" requires knowing which region is physical | ~0.5 d | `iperf3` laptop↔PACE today; Jetson↔Azure later refines it |
| **F-5** | Write concrete numbers into P1–P4 and thresholds into F1–F4 | A prediction without a number cannot be wrong, and one that cannot be wrong is not preregistration | ~0.5 d | F-1…F-4 |

## F-3 in detail — the one with a real design decision

`retime_events()` cannot just rescale `api`. In upstream's event tuple
`(t, session_id, chain, in_tokens, api)`, `t` already encodes the real within-session
timeline, and `03_recompute_by_gap.py` computes `gap = t - (t_prev + api_prev)` — the
*residual* idle beyond the tool call.

So retiming must rebuild each session's timeline: keep the residual idle gaps, replace
`api` with the retimed draw, and shift every later request in that session by the
cumulative delta. That is the "agent blocks on the instrument" model, which is almost
certainly right for an autolab — a synthesis step does not let the agent run ahead.

**Write that choice and its justification into `docs/03-workloads.md` before running
it.** It materially changes cache pressure: under `lab_slow`, sessions stretch from
hours to days and far fewer are concurrently live, which *reduces* contention even as
it lengthens gaps. Those two effects push in opposite directions, and which wins is
precisely what F-3 measures.

**If F-3 shows the gap distribution barely moves, F2 applies and the hypothesis must
be rewritten before freezing — not after.** That is the system working, and it costs
1.5 days instead of 3 weeks.

## What does NOT block the freeze

`tiers.py`, `radix.py`, `engine.py`, any policy implementation, every GPU calibration
in E1, and the fork's own extension work. All of it can proceed in parallel; none of
it may inform the predictions.

---

---

## H1 — the main claim

> SOTA agent-aware KV-cache management is designed around a *server-only* system model.
> In an edge-server regime its core mechanisms do not merely lose their advantage —
> they become actively harmful, performing **worse than plain LRU-leaf eviction**
> over an identifiable region of the parameter space.

The three server-only assumptions we believe are load-bearing, and what breaks each:

| # | Assumption | Held by | Edge reality |
|---|---|---|---|
| A1 | The offload target (CPU DRAM) is local, fast, and effectively free | TokenCake's opportunistic offload during tool stalls; LMCache-style tiering | On a CPU-only edge node DRAM is 8–16 GB and shared with the tool executor; on an edge-GPU node the *server*-side target is across a link costing 10–100 ms and 10–1000 Mb/s |
| A2 | Tool-call stalls are seconds-scale, so offload-then-prefetch round-trips amortize | TokenCake, CacheScout prefetch, CacheTTL's 5-min TTL | Autolab tool calls run minutes (liquid handling) to hours (synthesis). Round-trip amortization inverts: it becomes cheaper to discard and recompute |
| A3 | There is one global cache with uniform access cost | Radix/prefix caches generally; CacheScout's learned transitions | Two tiers with a link between them; residency location, not just residency, determines cost |

## Already established by measurement — NOT predictions

Listed first so nothing below gets mistaken for a finding, or vice versa. These come
from F-2, F-3, F-4 and E1, all of which are workload characterization or hardware
calibration, none of which is a policy comparison.

| # | established | where |
|---|---|---|
| M1 | Moving a median agent context (88,768 tok, 5.09 GB at the measured 57,344 B/token) across the measured PACE link takes **9.1 min**; prefilling it takes **15.2 s**. At p90 it is 20.9 min against 61.7 s. | F-4 + E1 |
| M2 | The share of recompute falling past a 5-minute TTL rises from **9.0%** (coding) to **64.7–92.6%** (lab regimes), varying ≤5.4 pt across a five-point threshold sweep. No network model involved. | F-3 |
| M3 | LRU's miss-ratio curve knee is ~30,000 blocks at 120 sessions; small edge devices sit far below it (Jetson Orin 8 GB ≈ 22% hit, RTX 3090 ≈ 35%), an A100 reaches ≈77%. Knee moves with session count. | F-2 + E1 |
| M4 | Our simulator's model of vLLM's prefix cache matches the server to **0.002 pt** uncontended and **0.03 pt** with four sessions in flight. | E1 gate |

**M1 is the strongest single result the project has**, and it is about A1: a 40×
cost gap between fetching KV over the link and recomputing it, both sides measured.

## Predictions, frozen 2026-09-29

**Minimum detectable effect.** M4 gives us this without needing F-1: the simulator
tracks vLLM to 0.03 points. So **any difference above ~0.1 points of hit rate is real
signal, not modelling error.** That is what keeps the directional predictions below
testable — a "worse than LRU" claim cannot be rescued by calling a 2-point deficit
noise.

- **P1 (directional).** For each of TokenCake, CacheScout and CacheTTL there exists a
  non-empty region of (link bandwidth × RTT × edge capacity × tool-duration) space
  where its TTFT is **worse than LRU-leaf** — not merely equal to it — under
  `edge_gpu` or `edge_cpu`, by more than the 0.1-point detectability floor.
  *No magnitude predicted: that needed F-1.*

- **P2 (partially established by M2; the rest directional).** The region in P1 is
  reached by crossing a **tool-call duration** threshold, not only a bandwidth
  threshold. M2 already shows the *workload* mass moves with duration alone and with
  no network in the model. What remains predicted is that **policy ranking** follows
  it: at fixed bandwidth and capacity, increasing tool-call duration alone flips at
  least one policy from beating LRU to losing to it.

- **P3 (control, pass/fail).** All three policies reproduce their published headline
  numbers in `server_only` on the paper's own workload shape, to whatever tolerance
  each paper's reporting allows. **This is not a finding.** If it fails, our
  reimplementation is wrong and nothing downstream is interpretable — see the control
  gate in `docs/02-sota-matrix.md`.

- **P4 (directional).** Gap-to-Belady in the edge regime is **larger** than in
  `server_only`, i.e. there is headroom for a Phase II design rather than a saturated
  problem. *No magnitude predicted.* If the gap is small in both, Phase II should be
  redirected away from eviction policy — see F3 below.

- **P5 (new, 2026-09-29; directional).** Given M1's 40× gap, we predict that in the
  `edge_gpu` and `edge_cpu` topologies a policy allowed to **discard and recompute**
  will beat every policy restricted to offloading across the link, at every
  tool-call duration we sweep. This is the mechanism Phase II would be built on, and
  it is the one prediction M1 makes almost unavoidable — which is exactly why it
  should be written down *before* the sweep rather than claimed after.

## What freezing without numbers costs

Stated plainly so we hold ourselves to it:

1. **Directional predictions are weaker preregistration than numeric ones.** The
   failure mode they permit is arguing about magnitude after the fact — "it is worse,
   just not by much." The 0.1-point floor from M4 is the guard; cite it, and do not
   relitigate it.
2. **P1 and P4 cannot be *partially* satisfied.** Either a region exists where a
   policy is worse than LRU by >0.1 pt, or it does not. Do not report "approaching
   LRU" as support.
3. **F-1 is still owed.** Without the SOTA matrix filled we do not yet know which
   published assumption each policy actually depends on, so a failure we observe
   cannot yet be attributed to A1, A2 or A3 with confidence. **Attribution claims
   wait for F-1.** Observing the failure does not.
4. **A3 is untested by anything so far.** M1–M4 speak to A1 and A2. A3 needs the tier
   model, which does not exist yet.

## What would falsify H1

Any of the following, honestly reported, refutes or substantially weakens the claim:

- **F1.** No policy is ever worse than LRU-leaf anywhere in the swept space by more
  than the 0.1-point detectability floor — they merely converge toward it. Then SOTA
  *degrades gracefully* and the interesting claim is gone; H1 is wrong as stated.
  **"Approaching LRU" is not support for P1.**
- **F2.** The failure region is driven entirely by link bandwidth and is insensitive
  to tool-call duration. Then this is a generic "caching over a slow link" result,
  not an agent- or autolab-specific one, and P2 is refuted.
- **F3.** Gap-to-Belady in the edge regime is small. **Threshold, from M4 rather than
  from a paper:** the simulator tracks vLLM to 0.03 points, so a gap-to-Belady under
  ~1 point of hit rate leaves no room for any policy to win meaningfully. If that is
  what we find, Phase II should be redirected — toward compression, placement or
  admission rather than eviction.
- **F4.** LRU-leaf is not a meaningful baseline because the edge regime is capacity-
  bound to the point where *all* policies collapse to the same recompute-dominated
  behavior. Then the framing must change from "policy choice" to "capacity".
  *(F-2's measured numbers make this a live risk, not a formality: a Jetson Orin 8 GB
  sits at ~22% hit rate, which is deep enough that capacity may dominate everything.
  Sweep at least one capacity where LRU is comfortable, or F4 cannot be distinguished
  from P1.)*

- **F5 (new, for P5).** A policy allowed to discard-and-recompute does **not** beat
  offload-restricted policies in the edge topologies. Given M1's 40× measured gap that
  would be surprising, and would most likely mean our link cost model is being applied
  somewhere it should not be — check the model before believing the result.

## Prior — read this before getting excited

`third_party/agentic-kv-cache` already reports, on real AgentX traces
(68k requests, 393 Claude Code sessions) in a **server-only** regime:

- LRU-leaf beat every agentic policy variant tested, including hazard-based liveness
  prediction and session-granular coherent eviction.
- A 5-minute TTL **never fired** under capacity pressure — byte-identical results to LRU.
- Recompute concentrated in tight ~2-second tool loops (33% of tokens), with only
  17.5% attributable to gaps over 5 minutes.

Two consequences we must hold ourselves to:

1. "SOTA fails at the edge" is a weak claim if SOTA already fails on the server.
   The claim worth making is about the *phase boundary* and the *mechanism*: where
   and why the edge regime makes these mechanisms actively counterproductive.
2. That prior directly challenges P2 — it found idle-gap length was *not* where the
   waste lived. Our counter-argument is that at seconds-scale gaps it isn't, and the
   whole point of the autolab regime is gaps three to four orders of magnitude
   longer. E2's tool-duration axis is what settles this. If it doesn't, F2 applies.

## Result

*(Empty until the week-4 go/no-go. Fill in against each prediction above, including
the ones that failed. A documented negative result closes Phase I successfully and
redirects Phase II; it does not mean the project failed.)*

### Result entry 1 — 2026-10-12, from E2 (v1) and E2b (v2 cost model)

Full write-up: `experiments/E2-tier-sweep/result.md`; synthesis `docs/12-problem-statement.md`.
Appended, not edited. Three seeds; "in every seed" rule for loses/beats.

- **P1 — untested.** No named SOTA system has passed the control gate. What was tested
  is the *mechanism class* each depends on (offload-by-default; offload-during-stalls
  with fixed thresholds, with amortisation, with oracle just-in-time prefetch).
- **P2 — not supported for the offload mechanism as stated.** At fixed bandwidth, the
  ranking does flip with tool-call regime, but in the opposite direction: at 1 Gb/s and
  120 sessions offload loses in `coding` (262×) and wins in `lab_slow` (0.51×), because
  longer stalls thin the request rate and let the link drain. F2's concern (bandwidth-
  driven, not duration-driven) is half right: the boundary is in session count × link
  × request rate. Tool-call duration enters through request rate, which is exactly the
  confound F-3 flagged. A duration effect at *fixed* request rate is still open.
- **P3 — not applicable yet** (no named reimplementation).
- **P4 — directionally supported on feasible devices; F3 met on infeasible ones.**
  Oracle − LRU-leaf hit rate grows 8.3 → 18.4 pt (A100) and 11.4 → 15.6 pt (Jetson AGX)
  from `coding` to lab regimes; ≤ 1.5 pt on RTX 3090 / Jetson Orin 8 GB, where 24–57 %
  of requests do not fit at all. Phase II eviction work applies only to the large
  device class.
- **P5 — supported at the measured link; F5 not triggered, and the cost model WAS
  checked first, as this file instructed.** At 75 Mb/s and 120 sessions, every
  offload-restricted policy loses to discard-and-recompute in every seed, on every
  device and regime; the same policies beat it in `server_only`. The magnitude
  (10³–10⁴× under a FIFO link where eviction waits for write-back; ~0.5× i.e. offload
  *wins* under per-transfer pricing without a queue) is model-dependent and is
  reported as such. The *direction* at the measured link is robust to the queue
  model only below ~75 Mb/s; at the measured link itself it depends on treating the
  link as a finite shared resource — which it is.
- **New, not predicted:** spilling locally and never crossing the link by default
  beats LRU-leaf by 4–5× in all 120 three-seed edge cells with zero link traffic.
  Candidate Phase II baseline.
- **Model corrections made before reading any of the above:** link priced in bytes
  against bits/s (was 8× too cheap), per-direction FIFO link, write-back charged,
  pipelined fetch, chain pinned during fetch, infeasible requests charged full
  prefill. `--cost-model legacy` regenerates the 2026-09-30 rows to 1e-9.

### Result entry 2 — 2026-10-12, request rate as an explicit axis (E2b, seed 0)

Arrival window 7,200 → 28,800 → 115,200 s at 120 sessions, A100 + Jetson AGX. LRU-leaf
hit rate in `lab_mid` / `lab_slow` is unchanged (0.44 → 0.50 / 0.42 → 0.43) while
`coding` recovers (0.78 → 0.94): **the baseline's autolab-regime degradation is a
tool-call-duration effect at fixed request rate**, which is the part of P2 that M2
could not establish. For the offload *mechanism* P2 remains unsupported (entry 1):
offload at the measured link loses at every window; at 1 Gb/s a wider window makes
it win in the lab regimes. Full table: `experiments/E2-tier-sweep/result.md` §5b.7.
