# E0 — Replication of `agentic-kv-cache`

**Runs entirely on a CPU laptop.** No GPU, no cluster, no blockers. Week 1.

## Question

Does the upstream simulator reproduce on our machine, and do we reproduce its
**negative** result?

Upstream reports, on real AgentX traces (68,266 requests / 393 Claude Code sessions)
in a **server-only** regime:

1. LRU-leaf beat every agentic policy variant tested — including hazard-based
   liveness prediction (+H), physically-modelled recompute cost (+HC), and
   session-granular coherent eviction (+HCG).
2. A 5-minute TTL **never fired** under capacity pressure — byte-identical to LRU.
3. Recompute concentrated in tight ~2-second tool loops (33% of tokens); only 17.5%
   came from gaps over 5 minutes.

## Why this is the first thing we run

- **It validates the simulator before we modify it.** Upstream commits its own
  `results/`, so this is a direct diff, not a judgement call.
- **It establishes the baseline we must beat.** LRU-leaf, not a strawman.
- **It is an honest prior that constrains our claim.** If agentic policies already
  lose to LRU in the server regime, then "they fail at the edge" is weak. The claim
  worth making is about the *phase boundary* and the *mechanism*.
- **It directly challenges our P2.** Upstream found idle-gap length was *not* where
  the waste lived. Our counter-argument is that at seconds-scale gaps it isn't, and
  the whole point of the autolab regime is gaps three to four orders of magnitude
  longer. E2's tool-duration axis settles it. If it doesn't, F2 in
  `docs/00-hypothesis.md` applies and we say so.

## Run

```bash
./run.sh
```

~1.1 GB download (AgentX is 569 MB). Uses the submodule's own venv and Makefile —
we deliberately do not reimplement its pipeline here, so that "does it reproduce"
means what it says.

## Reading the result

`result.md` records our four outputs next to upstream's committed `results/*.txt`.

- **Match** → simulator trusted; proceed to W2 tier extension.
- **Differ** → stop. Understand why before building anything on top. A discrepancy
  here would silently contaminate every number in Phase I.

Record the outcome in `docs/04-experiment-log.md` either way.
