# The edge-server system model

## Topologies

We simulate three configurations. The third is the **control**: it is SOTA's native
regime, and every claim about edge failure is relative to a run in it.

### `server_only` (control)
```
  [ HBM ] -- [ DRAM ] -- [ NVMe ]        all local, all cheap to reach
```
What TokenCake, CacheScout, CacheWise, CacheTTL were designed and evaluated for.

### `edge_gpu` — small edge GPU + remote server GPU
```
  EDGE                                    SERVER
  [ HBM 8-24GB ] -- [ DRAM ] -- [ NVMe ]  ===LINK===  [ HBM 80GB ] -- [ DRAM ]
       Jetson Orin / RTX-class                          A100/H100 class
```
Agent runs at the edge next to the instruments. The server is a *capacity* tier
(and possibly a compute tier). Failure axis: cross-tier KV migration cost, link
bandwidth and RTT.

### `edge_cpu` — CPU-only edge + server GPU
```
  EDGE                                    SERVER
  [ DRAM 8-16GB ] -- [ NVMe ]             ===LINK===  [ HBM 80GB ] -- [ DRAM ]
   cache tier + tool executor only                       all compute here
```
The lab node has no GPU. It is a KV cache tier and the thing that actually drives the
instruments. Failure axis: SOTA assumes every agent shares one GPU's HBM, and assumes
the DRAM it offloads into is not simultaneously running the tool calls.

## Tier model (`src/edgekv/sim/tiers.py`)

Each tier: `{name, capacity_bytes, read_bw, write_bw, latency, side: edge|server}`.
Each link: `{bandwidth, rtt, availability}`.

A KV block's cost to reach depends on *where it currently lives*, which is the single
structural difference from the flat radix cache in `agentic-kv-cache`. Three costs
compete for every block, and the whole project is about when the ranking flips:

1. **keep** it resident in a fast tier (pay capacity)
2. **demote** it down or across the link (pay bandwidth now, less later)
3. **drop** it and recompute on next use (pay prefill)

In `server_only`, (2) is nearly free, so SOTA offloads aggressively. In `edge_*` with
a slow link and hour-long stalls, (3) can beat (2) — that inversion is H1's mechanism.

## Cost model (`src/edgekv/sim/cost.py`)

- `recompute_cost(n_tokens, device)` — from the measured prefill curve, not a linear
  fit. Prefill is superlinear in context length; a linear model will flatter every
  cache policy equally and hide the effect we're looking for.
- `transfer_cost(bytes, src_tier, dst_tier)` — `rtt + bytes/bandwidth`, with the link
  crossing charged explicitly.
- `kv_bytes(n_tokens, model)` — measured from a live engine, not derived from config.

All constants come from a `calibration/*.yaml`, named in each experiment's config.

## Metrics

Per run: prefix hit rate · TTFT p50/p95 · recomputed tokens · **bytes over link** ·
tier occupancy over time · tool-stall idle-HBM-seconds · **gap-to-Belady**.

`bytes over link` and `gap-to-Belady` are the two that don't exist in the server-only
literature and that we should lead with.

## What runs where

### Local (this laptop: 8 cores, 15 GB RAM, no CUDA) — no external dependency
- Repo, docs, the SOTA matrix
- **E0 replication** — `agentic-kv-cache` is pure-stdlib and CPU-only by design
- Trace loading and characterization (DuckDB over ~350k rows fits in 15 GB)
- `tiers.py`, `cost.py`, the Policy ABC, **and every policy reimplementation** —
  this is the bulk of Phase I's intellectual work and none of it needs a GPU
- **All E2 sweeps** — discrete-event over 68k requests, parallel across 8 cores
- `retime.py`, `labgen`, all analysis and figures
- **CPU-only-edge calibration**: this laptop *is* a valid `edge_cpu` node. Measure its
  DRAM bandwidth and NVMe 4K-random/sequential here — real data, not a stand-in.

### Requires other systems
| Work | Where | When |
|---|---|---|
| Prefill throughput vs. context length | PACE GPU nodes, 3090/5090, Jetson | W2 |
| KV bytes/token from a live engine | any GPU node | W2 |
| HBM↔DRAM copy bandwidth (pinned + pageable) | PACE, 3090, Jetson | W2 |
| Real WAN link measurement (`iperf3`) | Jetson ↔ Azure VM, Jetson ↔ PACE | W2 |
| vLLM APC hit-rate ground truth (the sim validation gate) | 3090 or PACE | W2–3 |
| `tc netem` link profiles | Jetson + one GPU host | W3 |
| E4 end-to-end (vLLM + LMCache, edge↔server) | Jetson edge, 3090/Azure server | W4 sanity; Phase II proper |

### Compute assignment
- **Azure credits → one persistent GPU VM as the "server" tier**, Jetson at home as
  "edge". This gives a *genuine* WAN link, far more defensible than `netem` alone.
  Best use of the credits. Do not spend them on sweeps the laptop can simulate.
- **PACE → batch sweeps only.** Prefill curves are embarrassingly parallel and
  restartable, which suits a queue. Anything interactive does not.
- **3090/5090 → the always-available server GPU** for iteration and the APC gate.
- **Jetson → the edge GPU** for `edge_gpu` constants.
- **Week 1 action:** confirm which PACE allocation we can charge. Phoenix is the
  research cluster; course projects are usually on PACE-ICE.

### Unblocking rule
`calibration/literature_defaults.yaml` ships published constants so the simulator runs
on day 1. Every figure built from it is watermarked `UNCALIBRATED`. Local work never
waits on cluster access.
