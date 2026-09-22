# F-2 — Working set, to place the E2 capacity axis

**Blocks the hypothesis freeze.** Local, CPU-only, policy-independent.

## Question

At what cache capacities can an eviction policy actually express itself?

## Why it blocks the freeze

E0 showed the failure mode directly: SLICE[H]'s deficit versus LRU shrank from −4.5%
at 20k blocks to −1.0% at 50k — not because the policy improved, but because the
cache stopped being contended. A sweep whose capacity points sit above the knee
spends most of its cells reporting "no difference" for reasons unrelated to the edge.

You cannot preregister "policy X loses to LRU at capacity C" without knowing which C
is even capable of showing a difference.

## Run

```bash
.venv/bin/python -m edgekv.analysis.working_set --sessions 120 \
  --caps 1000,2000,4000,6000,8000,12000,16000,20000,30000,50000,80000 \
  --json-out mrc.json > mrc.txt
```

LRU-leaf only. No policy comparison happens here, which is why it may run before
`docs/00-hypothesis.md` is frozen — see the freeze rule in that file.

## Reading it

- **`d(hit)/doubling`** is the discriminating column. Where it is large, policy choice
  can matter; where it approaches zero, every policy converges and the cell is wasted.
- **The byte conversion matters more than the block counts — and it depends on the
  model.** E1 measured Qwen2.5-7B at 57,344 B/token; Llama-3.1-8B is 131,072
  (config-derived). At Qwen's geometry 8,000 blocks is ~29 GB; at Llama's, ~67 GB.
  So the E2 capacity axis must be stated in **real device sizes, naming the model** —
  see `result.md` for the current table. A capacity without a model is ambiguous by
  a factor of 2.3.
- KV bytes/token is currently config-derived. E1 replaces it with a measured value
  (P2, W2). That rescales the byte axis, not the block axis, so a correction there
  does not invalidate this measurement.
