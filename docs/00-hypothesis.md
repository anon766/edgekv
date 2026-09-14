# Hypothesis and falsification criteria

**Status: DRAFT — must be finalized and frozen before the first E2 run (target: end of week 2).**
Once frozen, this file is append-only: add a "Result" section, never edit the predictions.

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
