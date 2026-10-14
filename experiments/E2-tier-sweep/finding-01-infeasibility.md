# E2 interim finding — at small edge capacities the request does not fit at all

**2026-09-29, found in the first cell of the first sweep. Not yet a swept result;
it is a property of the workload against the measured KV geometry.**

## What we found

AgentX chain lengths, 40 sessions / 4,751 requests, 64-token blocks, at the
**measured** 57,344 B/token (Qwen2.5-7B, `calibration/pace_gpu.yaml`):

| percentile | blocks | KV size |
|---|---|---|
| p50 | 1,552 (whole trace: 1,387 = 88,768 tokens) | **5.70 GB** |
| p90 | 3,332 | 12.23 GB |
| p100 | 3,992 | 14.65 GB |

Against each device's KV budget after weights:

| device | KV budget | blocks | **requests that cannot fit at all** |
|---|---|---|---|
| Jetson Orin 8 GB | ~4 GB | 1,090 | **68.8%** |
| RTX 3090 24 GB | ~8 GB | 2,180 | **31.4%** |
| Jetson AGX Orin 64 GB | ~40 GB | 10,899 | 0.0% |
| A100 / H100 80 GB | ~64 GB | 17,439 | 0.0% |

The simulator reports these as `blocked`, and the first sweep cell confirmed it
independently: `blocked = 3270` of 4,751, which is 68.8%.

## Why this is more than F4

Falsification criterion **F4** anticipated that the edge regime might be so
capacity-bound that all policies collapse to the same recompute-dominated behaviour,
in which case "the framing must change from policy choice to capacity."

This is a stronger version of that. It is not that the cache is too small to hold the
*working set* — it is that **a single request's KV exceeds the entire device budget**.
No eviction policy can help, because there is nothing to evict that would make room:
the one chain being served is already too big. Every such request pays full prefill,
every time, forever.

So for the two smallest devices the question is not "which eviction policy" but
"can this device serve this workload at all", and the answer is no.

## What it changes

**For E2.** Cells at `jetson_orin_8g` and `rtx3090_24g` are measuring a regime where
policy comparison is close to meaningless. They must still be **reported** — the
infeasibility is the finding — but a "no policy beats LRU here" result from those
cells is **not** evidence for or against P1. Read P1 off the two feasible devices, and
report `blocked` in every cell so the distinction is visible rather than buried.

**For Phase II, and this is the bigger consequence.** Our design directions in
`docs/06-design.md` are all about *eviction and placement*. For the small-device case
they address the wrong problem. What would actually make a Jetson Orin 8 GB usable is
something that reduces the per-request footprint or splits it:

- KV quantisation (fp16 → int8/int4 would cut 5.70 GB to 2.85/1.43 GB)
- chunked prefill with intra-request eviction, accepting recompute within one request
- offloading *within* a request rather than between requests
- a smaller model, or one with more aggressive GQA/MQA

None of those is an eviction policy. If Phase II is going to claim it serves the edge
case, it has to say which device class it serves, and for the small ones it needs at
least one of the above.

## Caveats

- **Qwen2.5-7B specific.** At an int8 KV this halves; at Llama-3.1-8B's 131,072 B/token
  it roughly doubles and even the A100 starts blocking. The infeasibility threshold is
  a property of (model, device), not of the edge as such.
- **AgentX is a coding-agent trace** with a median 88,768-token input. A lab agent's
  context may be shorter — `labgen`'s traces will tell us, and this is now a specific
  reason to finish validating them.
- **Device budgets are estimates** ("80 GB minus ~16 GB of weights"); real usable KV is
  somewhat lower, so these figures are mildly optimistic.
- The simulator charges full prefill for a blocked request and caches nothing, which is
  the right cost but not the only possible engine behaviour — real vLLM might reject
  the request outright, or chunk it.
