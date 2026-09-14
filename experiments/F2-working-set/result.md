# F-2 result — working set and the capacity axis

2026-09-14, 120 sessions / 17,622 requests, LRU-leaf, block size 64 tokens.

Infinite-cache footprint: **1,036,657 distinct blocks = 66.3M tokens.**

## Miss-ratio curve

| capacity (blocks) | tokens | hit rate | d(hit)/doubling |
|---|---|---|---|
| 1,000 | 0.1M | 20.52% | — |
| 2,000 | 0.1M | 33.31% | +12.78 pt |
| 4,000 | 0.3M | 46.58% | +13.27 pt |
| 6,000 | 0.4M | 54.88% | +14.19 pt |
| 8,000 | 0.5M | 60.75% | +14.15 pt |
| 12,000 | 0.8M | 69.16% | +14.38 pt |
| 16,000 | 1.0M | 75.59% | +15.48 pt |
| 20,000 | 1.3M | 80.13% | +14.11 pt |
| 30,000 | 1.9M | 87.22% | +12.11 pt |
| 50,000 | 3.2M | 92.28% | +6.87 pt |
| 80,000 | 5.1M | 94.36% | +3.07 pt |

**The knee is at ~30,000 blocks.** Below it the curve is close to linear in
log-capacity at +12–15 pt per doubling: the entire range 1k–30k is contended, and a
policy has room to matter throughout.

## The finding that matters: every real device sits in the steep region

At 128 KB/token (Llama-3.1-8B, GQA, fp16 — config-derived, E1 will measure it):

| device | KV budget | ≈ blocks | LRU hit rate |
|---|---|---|---|
| Jetson Orin 8 GB (shared) | ~4 GB | ~500 | <20% |
| RTX 3090 24 GB − 16 GB weights | ~8 GB | ~950 | ~20% |
| Jetson AGX Orin 64 GB (shared) | ~40 GB | ~4,800 | ~50% |
| A100/H100 80 GB − 16 GB weights | ~64 GB | ~7,600 | ~60% |
| 8×A100 640 GB | ~560 GB | ~67,000 | ~94% |

**Even a full A100 reaches only ~60%.** The contended region is not a modelling
choice; it is where edge hardware structurally lives. State the E2 capacity axis in
**real device sizes converted to blocks**, not round numbers — more defensible, and
it pre-answers "does this regime actually occur?"

## Caveat that changes how the axis must be specified

At 40 sessions the knee was at ~20,000 blocks (`20k→50k` was only +1.39 pt/doubling);
at 120 sessions it is at ~30,000 with `20k→30k` still at +12.11 pt. **"Contended" is
a ratio, not a capacity.**

This matters directly for us: an edge node serving one lab has *fewer* concurrent
sessions than a multi-tenant server, but also far less memory. Which effect dominates
is an E2 question, not an assumption — so the capacity axis must be specified as
**(device capacity, concurrent sessions)** pairs, and session count must appear in
the E2 sweep rather than being fixed at a convenient value.

## Reproduce

```bash
.venv/bin/python -m edgekv.analysis.working_set --sessions 120 \
  --caps 1000,2000,4000,6000,8000,12000,16000,20000,30000,50000,80000 \
  --json-out mrc.json > mrc.txt
```
