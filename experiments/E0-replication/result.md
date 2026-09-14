# E0 — Does the simulator we're building on actually reproduce?

**Run:** 2026-09-14 · dax · `daxarch` (Intel TigerLake-LP, 8 cores, 15 GB, no GPU)
**Verdict:** PASS. Exact reproduction across all four result files.

New to the project? `docs/09-glossary.md` defines every term used here.

---

## 1. Why we ran this

**The project.** Serving an LLM agent means keeping a large cache of intermediate
state (the "KV cache") and constantly deciding what to evict. Several recent research
systems make those decisions *agent-aware*. All were designed for datacenters. We are
testing whether they still work when the agent runs on small hardware in a laboratory,
with a slow network link to a remote GPU and tool calls that take hours.

**Why we start by reproducing someone else's work.** Two of the systems we must
compare against — TokenCake and CacheScout — have **no public code**, and CacheWise
released only its traces. We therefore cannot run them; we have to reimplement their
policies inside one simulator so they can be compared on identical traces. That makes
the simulator the foundation of everything, and it is not ours: we build on
`gauravapiscean/agentic-kv-cache` (MIT), a discrete-event prefix-cache simulator that
ships the traces and the baseline policies.

**The specific question.** Before modifying that simulator, does it reproduce its own
published results on our machine? If not, every number we produce afterwards inherits
an unknown defect.

**And a second purpose, equally important.** That repository reports a **negative**
result: on real Claude Code traces, plain least-recently-used eviction beats every
agent-aware policy the author tried. We need to confront that before claiming
anything, because it constrains what our thesis can honestly be. Reproducing it puts
the strongest counter-evidence to our own project in front of us in week 1.

**Where it sits.** Phase I, week 1. Blocks all simulator work. Runs entirely on a CPU
laptop.

## 2. Inputs

**Data** — all fetched by the submodule's own `fetch_data.sh`, checksummed and pinned
in `data/manifest.yaml` (verified 2026-09-14):

| Source | What it is | Size | License |
|---|---|---|---|
| AgentX | 393 real Claude Code sessions, 68,266 requests (SemiAnalysis). 64-token blocks, session-local hashing | 569 MB | Apache-2.0 |
| `mooncake_arxiv` | 23,608 requests, 512-token blocks, global hashing | 4.4 MB | Apache-2.0 |
| `toolagent_trace` | 23,608 requests | 4.4 MB | Apache-2.0 |
| `conversation_trace` | 12,031 requests — non-agentic control | 3.0 MB | Apache-2.0 |

**Code** — `third_party/agentic-kv-cache` at pinned SHA `73e7e468`, **run entirely
unmodified**. That is the point of a replication: we deliberately do not reimplement
its pipeline, so "does it reproduce" means what it says.

**Configuration** — the submodule's own Makefile defaults, recorded in
`config.yaml`: gap analysis at 120 sessions / 40,000 blocks / 7200 s window; ablation
at 40 sessions / 7200 s / capacities 8k, 20k, 50k.

## 3. What we did

Ran `make setup && make data && make repro`, then compared all four output files
against the `results/` the upstream author committed — **mechanically, not by eye**,
excluding only the wall-clock `sec` column (our CPU is slower, which is not a
correctness signal).

## 4. Metrics — and what they mean here

**Hit rate** (% of referenced blocks resident). A miss means re-running prefill over
that text. With a median input of 88,768 tokens against a median output of 376, prefill
dominates cost, so hit rate is the efficiency headline.

**Effective cost (Gtok)** — recomputed tokens weighted by a quadratic term for
attention cost. *Why weighted:* prefill is superlinear in context length, so 1,000
tokens recomputed at the end of a 200k-token context cost far more than the same 1,000
at the start. A plain token count would understate exactly the case agents produce.

**vs LRU (%)** — effective cost relative to the LRU-leaf baseline. *Why this framing:*
LRU is what vLLM, SGLang, LMCache and Mooncake all actually ship. It is the number any
new policy has to beat, and a policy that does not beat it has no deployment argument
regardless of what it beats in a paper.

**Duty cycle** — the fraction of a session's lifetime spent actually executing.
*Why it matters:* it measures how idle agent sessions are, which is the premise behind
every idle-aware caching policy — and behind our own assumption **A2**.

**Recompute attribution by idle gap** — recomputed tokens bucketed by the gap
preceding the request. *Why it matters:* it localizes waste in **time**, which decides
whether idle-aware policies have anything to work with.

## 5. Results

All four files reproduced **identically**, verified mechanically:

```
IDENTICAL  results/01_validate.txt
IDENTICAL  results/02_characterize.txt
IDENTICAL  results/03_gap.txt
IDENTICAL  results/04_ablation.txt
```

Our copies are archived in `ours/`. Wall-clock ran 1.5–2.7× upstream's.

### 5.1 Simulator validation against Mooncake's published numbers

| cache | published | radix-leaf | flat LRU | delta |
|---|---|---|---|---|
| 1,000 | 0.30 | 0.3408 | 0.3404 | +0.041 |
| 10,000 | 0.40 | 0.4605 | 0.4605 | +0.061 |
| 50,000 | 0.50 | 0.5510 | 0.5510 | +0.051 |
| inf | 0.51 | 0.5526 | 0.5526 | +0.043 |

*Note for our design:* radix-leaf and flat LRU differ by ≤0.0005 here. The radix tree
structure buys essentially nothing over flat LRU **on Mooncake**. It matters on
AgentX. Don't assume it carries to a new trace.

### 5.2 AgentX characterization

```
session span (h):   p50=1.84   p90=28.36   max=254.8
inter-req gap (s):  p50=2.1    p90=51.1    p99=3426.3   max=491922
   gaps > 60s: 9.5%    > 300s: 3.3%    > 3600s: 1.0%
input tokens:       p50=88,768   p90=204,288
output tokens:      p50=376      p90=1,845
DUTY CYCLE:         p25=3.4%   p50=13.9%   p75=33.9%
   sessions executing <50% of their lifetime: 85.5%
```

### 5.3 Recompute attribution by idle gap

| gap bucket | requests | recompute Gtok | % of recompute |
|---|---|---|---|
| <10s | 10,069 | 0.0520 | **33.1%** |
| 10–60s | 912 | 0.0109 | 7.0% |
| 1–5min | 701 | 0.0322 | 20.5% |
| 5–30min | 236 | 0.0135 | 8.6% |
| 30–60min | 50 | 0.0048 | 3.0% |
| >1h | 123 | 0.0091 | **5.8%** |

Requests after a gap >5 min cause **17.5%** of all recompute.

### 5.4 Policy ablation — nothing beats LRU

| cache | LRU-leaf | TTL-300s | LFU-leaf | SLICE[H] | SLICE[HC] | SLICE[HCG] |
|---|---|---|---|---|---|---|
| 8,000 | **83.48%** | 83.48% | 63.61% | 82.89% | 71.77% | 68.63% |
| | +0.0% | +0.0% | −129.7% | −3.2% | −38.9% | −81.0% |
| 20,000 | **93.92%** | 93.92% | 69.96% | 93.61% | 84.86% | 78.89% |
| | +0.0% | +0.0% | −434.3% | −4.5% | −90.4% | −207.8% |
| 50,000 | **95.76%** | 95.76% | 79.58% | 95.68% | 94.45% | 91.40% |
| | +0.0% | +0.0% | −447.1% | −1.0% | −15.4% | −66.8% |

(hit rate on the first row of each pair, effective-cost delta vs LRU on the second)

The best alternative is −1.0%. Adding mechanism makes it monotonically worse.
**TTL-300s is identical to LRU-leaf in every cell** — under capacity pressure LRU
always evicts first, so the TTL never fires at all.

## 6. What this means

**The simulator is trustworthy**, and the baseline we must beat is real: LRU-leaf at
93.92%, not a strawman.

**It also constrains what we may claim.** "These systems fail at the edge" is a weak
claim when agent-aware policies already lose to LRU on the server. The claim worth
making is about the **phase boundary and the mechanism** — where the edge regime makes
these mechanisms actively counterproductive rather than merely unhelpful.

**Three numbers to carry forward, all upstream's own:**

1. **Duty cycle p50 = 13.9%**; 85.5% of sessions execute under half their lifetime.
   Sessions are *already* mostly idle in the server regime — evidence for our
   assumption A2 from the data rather than from intuition.
2. **236:1 input/output ratio.** Prefill dominates, so a superlinear recompute model
   is load-bearing, not a nicety.
3. **Only 5.8% of recompute comes from gaps over an hour, versus 33.1% from gaps under
   10 seconds.** This is the sharpest available challenge to our prediction P2, and it
   is in the data we build on. Our counter-argument is that this is a property of the
   *coding* regime — which is exactly what F-3 went on to test.

**Two consequences for E2's design:**

- **Pick capacities from the measured working set.** SLICE[H]'s deficit shrank from
  −4.5% at 20k to −1.0% at 50k purely because the cache stopped being contended. This
  motivated F-2.
- **The elaborate policies move the most data.** SLICE[HCG] costs 40× LRU's runtime to
  be 81% worse at 8k. Over a slow edge-server link they should be punished further,
  and `bytes over link` is the metric that would show it.

## 7. Limitations and threats to validity

**(a) Reproducing is not validating.** We showed the code does what its author says.
Whether the *simulator* matches real vLLM is a separate question — that is E1's
validation gate (±5 points of hit rate against a live server).

**(b) The ablation is 40 sessions.** Small. The policy ordering is consistent across
three capacities, but treat the magnitudes as indicative.

**(c) SLICE is not one of the systems we actually target.** It is the upstream
author's own construction. Its failure is evidence that beating LRU is hard on this
workload — not evidence about TokenCake or CacheScout, which we must reimplement and
test separately under the control gate.

**(d) Coding agents only.** Every trace here is a software agent. Nothing in E0
speaks to laboratory timescales; that is precisely the gap F-3 addresses.

## 8. Reproduce

```bash
./experiments/E0-replication/run.sh
```

Downloads ~1.1 GB on first run. ~70 minutes on 8 CPU cores, dominated by the
SLICE[HCG] ablation. No GPU.

```bash
# confirm no drift from upstream's committed results
git -C third_party/agentic-kv-cache diff -- results/
```

## 9. Verdict and next step

**PASS.** Simulator trusted; proceed to the multi-tier extension.

**Next:** F-2 (capacity axis, done), F-3 (retimed gap attribution, done), then the
`tiers.py` extension.

Summary mirrored into `docs/04-experiment-log.md`.
