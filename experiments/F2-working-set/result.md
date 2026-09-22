# F-2 — How much cache does this workload want, and where can a policy matter?

**Run:** 2026-09-14 · dax · `daxarch` (Intel TigerLake-LP, 8 cores, 15 GB, no GPU)
**Verdict:** PASS. Knee at ~30,000 blocks; every realistic device sits below it.

New to the project? `docs/09-glossary.md` defines every term used here.

---

## 1. Why we ran this

**The project.** Serving an LLM agent means keeping a large cache of the
conversation's intermediate state (the "KV cache") and constantly deciding what to
evict. We are testing whether recent *agent-aware* eviction systems, all designed for
datacenters, still work when the agent runs on small hardware in a laboratory with a
slow link to a remote GPU.

**The specific question.** To compare eviction policies we have to choose cache sizes
to compare them *at*. That choice is not cosmetic. A cache large enough to hold
everything makes every policy identical; a cache far too small makes every policy
equally hopeless. Only in between can a policy's decisions show up at all.

We learned this the hard way in **E0**. Replaying published results, one policy's
deficit against plain LRU shrank from −4.5% at 20,000 blocks to −1.0% at 50,000 — not
because the policy improved, but because at 50,000 the cache had stopped being
contended and there was nothing left to win. Had we not noticed, a sweep across
round-number capacities would have spent most of its cells reporting "no difference"
for reasons having nothing to do with the edge.

**What this decides.** The capacity axis of our main experiment (E2). And it blocks
freezing the hypothesis: you cannot preregister "policy X loses to LRU at capacity C"
without knowing which C can even show a difference.

**Where it sits.** Phase I, item **F-2** of five blocking the freeze of
`docs/00-hypothesis.md`. Feeds F-3 (which needs a contended capacity) and F-5.

## 2. Inputs

**Data**

| Source | What it is | Size | License | Integrity |
|---|---|---|---|---|
| AgentX (`agentx.pkl`) | 393 real Claude Code sessions, 68,266 requests (SemiAnalysis). 64-token blocks, session-local hashing | 434 MB | Apache-2.0 | `a62e72a2…b42b4ac`, pinned and verified |

First **120 sessions** = 17,622 requests.

*Session-local hashing* means blocks are namespaced per session, modelling **zero
cross-session sharing**. That is the conservative choice: real deployments with a
shared system prompt would see higher hit rates than we report.

**Code**

| Path | Role | Version |
|---|---|---|
| `src/edgekv/analysis/working_set.py` | this experiment | repo `1c0bb66`+ |
| `src/edgekv/traces/agentx_bridge.py` | trace loader | same |
| `third_party/agentic-kv-cache` | cache simulator (`Cache`, `LRULeaf`), unmodified | pinned `73e7e468` |

**Configuration** — 120 sessions · arrival window 7200 s · seed 0 · LRU-leaf ·
capacities 1k…80k blocks.

No `calibration/*.yaml`: block counts are hardware-independent. The **byte** column in
§5 uses a config-derived KV size (128 KB/token for Llama-3.1-8B) which E1 will replace
with a measured value — that rescales the byte axis only, never the block axis.

## 3. What we did

**Characterization, not policy evaluation** — LRU-leaf only. Permitted before the
hypothesis freeze under the rule in `docs/00-hypothesis.md`.

1. Count **distinct blocks** referenced across the whole trace: the footprint an
   infinite cache would hold.
2. For each capacity, replay all 17,622 requests through an LRU-leaf prefix cache and
   record the hit rate — a **miss-ratio curve**. One full replay per point.
3. Compute **marginal hit rate per doubling of capacity**, which is what actually
   locates the knee. Absolute hit rate does not: 95% could be a plateau or a steep
   climb, and only the derivative distinguishes them.
4. Convert capacities to **bytes for real GPUs**, so the axis can be stated in
   hardware rather than in arbitrary block counts.

Validation: at 40 sessions this reproduces E0's published hit rates exactly (83.48% at
8,000 blocks, 93.92% at 20,000, 95.76% at 50,000), confirming the loader and cache
wiring.

## 4. Metrics — and what they mean here

**Distinct blocks (infinite-cache footprint).** Every unique block the workload ever
touches. *Why it matters:* the ceiling. No cache larger than this helps, and the ratio
of available capacity to this number is the real measure of pressure.

**Hit rate** (% of referenced blocks resident). *Why it matters:* a miss means
re-running prefill over that text, and prefill is superlinear in context length — with
a median input of 88,768 tokens, misses are expensive. Note hits must be
*prefix-contiguous*: only the prefix up to the first missing block is usable.

**d(hit)/doubling — marginal hit rate per capacity doubling** (percentage points).
*Why it matters:* **the discriminating metric, and the reason this experiment exists.**
Where it is large, the cache is contended and an eviction policy's choices change the
outcome. Where it approaches zero, every policy converges and a sweep cell there
teaches us nothing. This is what defines "the knee."

**Evictions** (count). *Why it matters:* a sanity check. Evictions should fall
monotonically as capacity rises; if they do not, the cache or the replay is wrong.

**Capacity in bytes.** Blocks × 64 tokens × KV bytes/token. *Why it matters:* it
converts an abstract axis into the question that decides whether this project is about
anything — *do real devices actually operate in the contended region?*

## 5. Results

Footprint: **1,036,657 distinct blocks = 66.3M tokens.**

| capacity (blocks) | tokens | hit rate | evictions | d(hit)/doubling |
|---|---|---|---|---|
| 1,000 | 0.06M | 20.52% | 9,043,937 | — |
| 2,000 | 0.13M | 33.31% | 13,177,814 | +12.78 pt |
| 4,000 | 0.26M | 46.58% | 13,934,426 | +13.27 pt |
| 6,000 | 0.38M | 54.88% | 11,766,095 | +14.19 pt |
| 8,000 | 0.51M | 60.75% | 10,231,968 | +14.15 pt |
| 12,000 | 0.77M | 69.16% | 8,033,480 | +14.38 pt |
| 16,000 | 1.02M | 75.59% | 6,353,670 | +15.48 pt |
| 20,000 | 1.28M | 80.13% | 5,164,347 | +14.11 pt |
| 30,000 | 1.92M | 87.22% | 3,305,463 | +12.11 pt |
| 50,000 | 3.20M | 92.28% | 1,964,511 | +6.87 pt |
| 80,000 | 5.12M | 94.36% | 1,391,648 | +3.07 pt |

**The knee is at ~30,000 blocks.** Below it the curve is close to linear in
log-capacity at +12–15 pt per doubling: the whole range 1k–30k is contended, and a
policy has room to matter throughout it.

### The finding: small edge devices sit deep in the steep region

> **Revised 2026-09-22.** The original table used 131,072 B/token (Llama-3.1-8B,
> config-derived). E1 then **measured** Qwen2.5-7B at **57,344 B/token** — 2.3× less.
> The miss-ratio curve above is in blocks and is unaffected; only this byte table
> changes. **No re-run was needed.** The original claim *"even a full A100 reaches
> only ~60%"* was wrong at the measured geometry and is corrected below.

| device | KV budget after weights | Qwen2.5-7B (57,344 B/tok, **measured**) | Llama-3.1-8B (131,072 B/tok, config) |
|---|---|---|---|
| | | ≈ blocks → hit | ≈ blocks → hit |
| Jetson Orin 8 GB (shared) | ~4 GB | 1,090 → **22%** | 477 → 21% |
| RTX 3090, 24 GB | ~8 GB | 2,180 → **35%** | 954 → 21% |
| Jetson AGX Orin 64 GB | ~40 GB | 10,899 → **67%** | 4,768 → 50% |
| A100 / H100, 80 GB | ~64 GB | 17,439 → **77%** | 7,629 → 60% |
| 8×A100, 640 GB | ~560 GB | 152,588 → **94%** | 66,757 → 94% |

The knee moves from ~252 GB (Llama) to ~110 GB (Qwen).

**What survives the correction, and what does not.**

- **Does not:** "even a full A100 reaches only ~60%." At the measured geometry it
  reaches **77%**. That sentence was wrong by 17 points and should not be repeated.
- **Survives, and strengthens:** the small edge devices are still deep in the steep
  region — a Jetson Orin 8 GB at 22%, a 3090 at 35% — and the **edge-to-server gap
  widens**, from 20%→60% under the old assumption to 22%→77% measured. The thing the
  project is about is a larger effect than we thought, not a smaller one.
- **New, and it belongs in E2's design:** KV geometry varies **2.3× across comparable
  7–8B models**. Where a device sits on this curve depends on which model it runs, so
  **every capacity in E2 must name its model.** Two papers reporting "80 GB of KV
  cache" may be describing very different working sets.

Both columns are correct for their own model. `src/edgekv/analysis/working_set.py`
now reads geometry from `calibration/*.yaml`, preferring entries marked `measured`,
so this table regenerates from whatever has been measured rather than from a constant
in the source.

## 6. What this means

**State the E2 capacity axis in real device sizes, not round numbers.** It is more
defensible, and it pre-answers the reviewer question "does this regime actually
occur?" — the answer is that it is the only regime edge hardware can be in.

This also strengthens the project's premise independently of anything about networks.
The contended region is not a modelling convenience chosen to make policies look
interesting; it is where the hardware lives.

For F-3 we chose 20,000 blocks: comfortably inside the contended range (+14.11
pt/doubling) while leaving hit rates high enough (80% in the control) that changes are
readable rather than swamped by noise.

## 7. Limitations and threats to validity

**(a) "Contended" is a ratio, not a capacity.** At 40 sessions the knee was ~20,000
blocks (20k→50k gave only +1.39 pt/doubling); at 120 sessions it is ~30,000 with
20k→30k still at +12.11. More concurrent sessions means a larger working set.

This bears directly on our question: an edge node serving one laboratory has **fewer**
concurrent sessions than a multi-tenant server, but also **far less** memory. Which
effect dominates is an E2 question, not an assumption. **Session count must therefore
be an E2 axis, and the capacity axis specified as (capacity, n_sessions) pairs** —
not fixed at a convenient value.

**(b) KV bytes/token — now measured for one model, config-derived for the other.**
E1 measured Qwen2.5-7B at 57,344 B/token on an L40S. Llama-3.1-8B's 131,072 remains
config-derived because HF gating blocked the download; re-run
`scripts/remote/pace/calib_gpu.sbatch` with a token to measure it. As predicted, the
correction rescaled the byte table and left the block table untouched — but it moved
the headline claim by 17 points, which is a reminder that "only the byte axis"
is not the same as "only cosmetic".

**(c) Device budgets are estimates.** "80 GB minus ~16 GB of weights" ignores
activation memory, fragmentation, and the CUDA context; real usable KV space is
somewhat lower, making the finding slightly conservative.

**(d) Session-local hashing understates sharing.** Deployments with a shared system
prompt would see higher hit rates. Conservative in our favour, but worth stating.

**(e) One trace, one seed.** AgentX only, seed 0. Mooncake has a different block size
(512) and global hashing; repeat there before treating the knee as general.

## 8. Reproduce

```bash
./scripts/bootstrap.sh
cd third_party/agentic-kv-cache && ./fetch_data.sh && cd ../..   # ~1.1 GB, once

.venv/bin/python -m edgekv.analysis.working_set --sessions 120 \
  --caps 1000,2000,4000,6000,8000,12000,16000,20000,30000,50000,80000 \
  --json-out experiments/F2-working-set/mrc.json \
  > experiments/F2-working-set/mrc.txt
```

~6 minutes on 8 CPU cores. No GPU.

## 9. Verdict and next step

**PASS.** The E2 capacity axis is 1k–30k blocks at this session count, specified as
`(device capacity, n_sessions)` pairs.

**Next:** (i) repeat on Mooncake to check the knee generalizes; (ii) once E1 measures
KV bytes/token, regenerate the byte table; (iii) carry the `(capacity, n_sessions)`
requirement into `experiments/E2-tier-sweep/README.md`.

Summary mirrored into `docs/04-experiment-log.md`.
