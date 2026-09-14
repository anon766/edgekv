# Hypothesis and falsification criteria

**Status: DRAFT — must be finalized and frozen before the first E2 run (target: end of week 2).**
Once frozen, this file is append-only: add a "Result" section, never edit the predictions.

---

# FREEZE CHECKLIST

Five items block the freeze. None of them require the tier model, the policy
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

## Predictions (fill in concrete numbers before freezing)

- **P1.** For each of TokenCake, CacheScout, CacheTTL there exists a non-empty
  region of (link bandwidth × RTT × edge capacity × tool-duration) space where its
  TTFT is *worse* than LRU-leaf under `edge_gpu` or `edge_cpu`.
- **P2.** That region is reached by crossing a **tool-call duration** threshold,
  not only a bandwidth threshold — i.e. the autolab timescale, not just the network,
  is what breaks them. *(This is the prediction most specific to our project. If
  only bandwidth matters, our autolab angle is decoration.)*
- **P3.** All three policies behave essentially as published in the `server_only`
  control. *(This is the control, not a finding. If it fails, our reimplementation
  is wrong and nothing downstream is interpretable.)*
- **P4.** The gap-to-Belady in the edge regime is **larger** than in `server_only`,
  i.e. there is real headroom for a Phase II design rather than a saturated problem.

## What would falsify H1

Any of the following, honestly reported, refutes or substantially weakens the claim:

- **F1.** No policy is ever worse than LRU-leaf anywhere in the swept space — they
  merely converge toward it. Then SOTA *degrades gracefully* and the interesting
  claim is gone; H1 is wrong as stated.
- **F2.** The failure region is driven entirely by link bandwidth and is insensitive
  to tool-call duration. Then this is a generic "caching over a slow link" result,
  not an agent- or autolab-specific one, and P2 is refuted.
- **F3.** Gap-to-Belady in the edge regime is small (say <5% of TTFT). Then no policy
  can help much and Phase II should be redirected (e.g. toward compression,
  placement, or admission rather than eviction).
- **F4.** LRU-leaf is not a meaningful baseline because the edge regime is capacity-
  bound to the point where *all* policies collapse to the same recompute-dominated
  behavior. Then the framing must change from "policy choice" to "capacity".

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
