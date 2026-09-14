# E0 result — replication of `agentic-kv-cache`

- **Run:** 2026-09-14, dax, on `daxarch` (Intel TigerLake-LP, 8 cores, 15 GB, no CUDA)
- **Upstream pinned at:** `73e7e46807d007726e69c636deb2792439850757`
- **Verdict so far: REPRODUCES.** Steps 1–3 are byte-identical to upstream's
  committed `results/`. Step 4 matches on every row completed at the time of writing;
  the only differing column is `sec` (wall-clock), which is our slower CPU and not a
  correctness signal.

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

## 4. Policy ablation — matching so far

| cache | policy | hit% | eff cost Gtok | vs LRU | ours matches upstream? |
|---|---|---|---|---|---|
| 8000 | LRU-leaf | 83.48 | 1.869 | +0.0% | yes |
| 8000 | TTL-300s | 83.48 | 1.869 | +0.0% | yes |
| 8000 | LFU-leaf | 63.61 | 4.293 | −129.7% | yes |
| 8000 | SLICE[H] | 82.89 | 1.929 | −3.2% | yes |
| 8000 | SLICE[HC] | 71.77 | 2.595 | −38.9% | yes |

*(remaining rows pending — SLICE[HCG] and the 20k/50k capacity groups)*

**TTL-300s is byte-identical to LRU-leaf**, confirming upstream's claim that the TTL
never fires under capacity pressure. Every agentic variant is at or below LRU-leaf.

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
