# E0 result — replication of `agentic-kv-cache`

- **Run:** 2026-09-14, dax, on `daxarch` (Intel TigerLake-LP, 8 cores, 15 GB, no CUDA)
- **Upstream pinned at:** `73e7e46807d007726e69c636deb2792439850757`
- **Verdict: REPRODUCES EXACTLY.** All four result files are identical to upstream's
  committed `results/` once the wall-clock `sec` column is excluded. Every `hit%`,
  `eff cost Gtok` and `vs LRU` figure matches to the printed precision. Our `sec`
  values run 1.5–2.7× upstream's, which is this CPU, not a correctness signal.

  Verified mechanically:

  ```
  IDENTICAL  results/01_validate.txt
  IDENTICAL  results/02_characterize.txt
  IDENTICAL  results/03_gap.txt
  IDENTICAL  results/04_ablation.txt
  ```

  Our copies are archived in `ours/`.

## 1. Validation gate — PASS (byte-identical)

Upstream's radix-leaf simulator vs. Mooncake's published hit rates:

| cache | published | radix-leaf | flat LRU | delta |
|---|---|---|---|---|
| 1000 | 0.30 | 0.3408 | 0.3404 | +0.041 |
| 10000 | 0.40 | 0.4605 | 0.4605 | +0.061 |
| 30000 | 0.48 | 0.5373 | 0.5370 | +0.057 |
| 50000 | 0.50 | 0.5510 | 0.5510 | +0.051 |
| inf | 0.51 | 0.5526 | 0.5526 | +0.043 |

Reproduced identically on all three Mooncake traces (`mooncake_arxiv`,
`toolagent_trace`, `conversation_trace`).

**Note for our own design:** radix-leaf and flat LRU differ by ≤0.0005 here. On the
Mooncake traces the radix structure buys almost nothing over flat LRU — the
structure matters on AgentX, not universally. Don't assume it carries.

## 2. AgentX characterization — PASS (byte-identical)

393 sessions / 68,266 requests.

```
session span (h):   p50=1.84  p90=28.36  max=254.8
inter-req gap (s):  p50=2.1   p90=51.1   p99=3426.3  max=491922
   gaps >  60s:  9.5%      gaps > 300s: 3.3%      gaps > 3600s: 1.0%
input tokens:       p50=88,768  p90=204,288  max=255,808
output tokens:      p50=376     p90=1,845
requests/session:   p50=70      max=3,551
DUTY CYCLE:         p25=3.4%  p50=13.9%  p75=33.9%
   sessions executing <50% of their lifetime: 85.5%
```

**Three things here matter to us directly:**

1. **Duty cycle p50 = 13.9%.** A coding-agent session is idle ~86% of its lifetime
   *already*, in the server regime. Our autolab retiming pushes this toward
   99%+. This is the strongest quantitative support for A2 in the trace itself —
   and it is upstream's own number, not ours.
2. **Input p50 = 88.7k tokens, output p50 = 376.** A ~236:1 ratio. Prefill
   dominates utterly, so recompute cost is the right thing to model and
   `recompute_time()` being superlinear is not a detail.
3. **Only 1.0% of gaps exceed an hour** — in the coding regime. Under `lab_slow`
   that becomes most of them. That inversion is precisely what E2 must test.

## 3. Recompute attribution by idle gap — PASS (byte-identical)

120 sessions, 40,000-block cache (2.6M tokens), total recompute 0.157 Gtok.

| gap bucket | requests | recompute Gtok | % of recompute |
|---|---|---|---|
| <10s | 10,069 | 0.0520 | **33.1%** |
| 10–60s | 912 | 0.0109 | 7.0% |
| 1–5min | 701 | 0.0322 | 20.5% |
| 5–30min | 236 | 0.0135 | 8.6% |
| 30–60min | 50 | 0.0048 | 3.0% |
| >1h | 123 | 0.0091 | **5.8%** |

Requests after a gap >5 min cause **17.5%** of all recompute tokens.

**This is the table that challenges P2**, and regenerating it under each retimed
regime is the cheapest possible first test of our thesis. See
`experiments/E2-tier-sweep/README.md`.

## 4. Policy ablation — PASS (identical modulo wall-clock)

40 sessions / 4,751 requests / 8.3M block-refs, 2.0h window.

| cache | LRU-leaf | TTL-300s | LFU-leaf | SLICE[H] | SLICE[HC] | SLICE[HCG] |
|---|---|---|---|---|---|---|
| **8,000** | **83.48%** | 83.48% | 63.61% | 82.89% | 71.77% | 68.63% |
| | +0.0% | +0.0% | −129.7% | −3.2% | −38.9% | −81.0% |
| **20,000** | **93.92%** | 93.92% | 69.96% | 93.61% | 84.86% | 78.89% |
| | +0.0% | +0.0% | −434.3% | −4.5% | −90.4% | −207.8% |
| **50,000** | **95.76%** | 95.76% | 79.58% | 95.68% | 94.45% | 91.40% |
| | +0.0% | +0.0% | −447.1% | −1.0% | −15.4% | −66.8% |

*(hit% on the first row of each pair, eff-cost delta vs. LRU on the second)*

**Nothing beats LRU-leaf at any capacity.** The best alternative is SLICE[H] at
−1.0%. Adding mechanism makes it monotonically worse: H → HC → HCG loses more at
every capacity.

**TTL-300s is identical to LRU-leaf in every cell** — the TTL genuinely never fires
under capacity pressure, exactly as upstream claims.

### Two things here that shape E2's design

1. **Pick capacities from the working set, not round numbers.** By 50k blocks LRU is
   at 95.76% and there is almost nothing left for any policy to win — SLICE[H]'s
   deficit shrinks from −4.5% at 20k to −1.0% at 50k purely because the cache stopped
   being contended. A sweep that spends most of its cells there will show "no
   difference" for reasons that have nothing to do with the edge.
2. **The mechanism-cost gradient is the thing to watch.** HCG is 255s upstream vs.
   6s for LRU — a 40× cost for a 81% *worse* result at 8k. Under an edge-server link
   the calculus gets worse still, because the elaborate policies are precisely the
   ones that move the most data. `bytes over link` should expose this directly.

## What this means for our claim

The simulator is trustworthy and the baseline is real: **LRU-leaf, not a strawman.**

It also constrains what we may claim. "SOTA fails at the edge" is weak when agentic
policies already lose to LRU on the server. The claim worth making is about the
**phase boundary and the mechanism** — where the edge regime makes these mechanisms
actively counterproductive rather than merely unhelpful.

Two numbers above are genuine support for that, and both are upstream's:
**duty cycle p50 = 13.9%** and the fact that only **1.0% of gaps exceed an hour**
in the coding regime. The autolab regime moves both hard. Whether that changes policy
ranking is E2's job, and if it doesn't, F2 in `docs/00-hypothesis.md` applies.

## Verdict

**PASS** — proceed to W2 tier extension. Logged in `docs/04-experiment-log.md`.
