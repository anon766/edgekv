# SOTA matrix

**This table is the hypothesis.** The columns that matter are the three "assumed"
ones — they are where H1 lives. Fill them from the paper's *evaluation setup*
section, not its abstract: what hardware did they actually run on, what was the
offload target, how long were the tool calls in their workload.

**Week-1 reading assignment: split these four ways.** Owner column = who fills the row.

## Legend

- **Code?** — `public` / `traces only` / `none`. Determines whether we can validate
  against a reference implementation or must reimplement from prose.
- **Reimpl status** — `todo` → `drafted` → `control-PASS`/`control-FAIL` → `swept`.
  A policy may not enter the E2 edge sweep until `control-PASS`: it must reproduce
  its own paper's headline number in `server_only` on the paper's workload shape.
  Without that gate, "SOTA fails at the edge" is indistinguishable from "we
  implemented it wrong" — the single confound that would sink Phase I.

## Primary systems — we reimplement these

**F-1 filled 2026-10-13** from each paper's own evaluation setup. The reasoning, the
arithmetic and the per-paper citations are in `docs/15-sota-assumptions.html`; this table
is the index. `KVFlow` added as a primary row — its mechanism violates A2 more directly
than any other system's.

| System | arXiv | Code? | Optimizes | Mechanism | Assumed hierarchy | Assumed tool latency | Assumed topology | Headline claim (+ its regime) | Reimpl status |
|---|---|---|---|---|---|---|---|---|---|
| **TokenCake** | 2510.18586 | none | E2E latency, GPU mem util | Temporal scheduler: event-driven opportunistic offload of idle KV during function calls + predictive upload, gated on `T_stall > T_transfer` (Alg. 1). Spatial scheduler: dynamic partitioning by graph structure + runtime-state priority | **HBM → 100 GB reserved host DRAM over PCIe, ~25 GB/s implied.** §7.6 *validates* the assumption: 63.7 ms round trip at 4,096 tok vs 1,815 ms recompute → recompute 26.8–37.5× dearer | Forecast per function type (EWMA, seeded by a user estimate). Validated over contexts of 1,024–5,120 tok / round trips of 15.8–79.8 ms. Gate rejects stalls shorter than the transfer | Single A100 80 GB or H20 96 GB; Discussion notes single-GPU scope and suggests NVLink to a neighbour as a *faster* destination — the hierarchy extends toward lower latency, never across a network | −47.06% E2E latency, +16.9% effective GPU mem vs vLLM | todo |
| **CacheScout** | 2608.14624 | none (authors state it will be released) | hit rate, TTFT | Learns agent execution transitions **online** (no workflow graph, no offline training); drives eviction + proactive warmup. On vLLM | **Warmup is a *recomputation*, not a transfer** — the coordinator sends a warmup request through the normal prefill path; also reloads from external KV pools when present (LMCache / CPU offload). **The one system that does not depend on A1** | Not reported. Only timing constant in the paper: it sets Continuum's TTL to **0.3 s**, following observed AutoGen inter-turn latency. Warmup runs "during idle periods between requests" | 8× RTX PRO 6000 Blackwell 96 GB (Llama-3.1-8B); 4× H200 141 GB over NVLink (Qwen3-235B-A22B-FP8). No network, WAN or edge anywhere in the evaluation | +10–18 pt hit rate (to 81–85%), −18–45% mean TTFT, −29–38% per-turn latency, +19–57% peak throughput | **control-N/A** (proxy; 2026-10-15): mechanism proxy `cachescout_proxy.py` (survival×recency×size, learned JIT prefetch) run in `server_only` gives −0.2 pt hit / 1.03× TTFT vs LRU-leaf, not the paper's +10–18 pt — its headline needs multi-agent handoffs the trace lacks. Swept as a labelled **approximation**: E2 §5b.12, fig14. |
| **Continuum** (our "CacheTTL") | 2511.02230 | **public preview** ([vllm-continuum](https://github.com/Hanchenli/vllm-continuum)) | job completion time | **Pins** a tool-calling request's KV in GPU memory and assigns a TTL from reload cost + ordering benefit; TTL expiry evicts, bounding unbounded waiting. Program-level FCFS | Pin-in-HBM or evict. The TTL exists *because* reload/recompute cost is nontrivial | **The premise, stated by the paper: many tool calls finish faster than a human reply in a chatbot.** The TTL is the guard for when that is false | Single engine; SWE-Bench / BFCL / OpenHands; Llama-3.1 8B/70B, Gemma-3 12B, GLM-4.5 355B | >8× average JCT | todo — **cheapest named-system test we have, owed since 7 Oct** |
| **CacheWise** | 2606.16824 | traces only, **no LICENSE** ([repo](https://github.com/cachewise-project/cachewise-coding-traces)) | KVCache evictions, session completion | Prefix-aware scheduling + reuse-aware eviction. Predicts each session's *remaining* time to next reuse from tool name + TF-IDF'd args (KMeans C20/C50/C100), trained offline on 80% of sessions; heap keyed by predicted reuse, evict furthest — **an explicit Belady approximation**. Refresh every 3 engine iterations | **Main experiments evict and recompute**; offload to CPU DRAM over PCIe is a separate experiment (Fig. 18). Weak A1 dependence; its load-bearing assumption is **A3** — one serving instance per node, prefix-match routing keeps a session on one node, residency is binary | **Measured, and this is the most useful number in the literature for us:** `bash` P50 0.1–22 s, P99 97–182 s by command pattern; longest single example 83 s (`pytest`). Sessions median ~36 min. **Their 182 s P99 is within 3% of our measured 188.4 s human-pause threshold** | 2× H200 (282 GB total), AMD EPYC 9534, Qwen2.5-Coder-32B-Instruct. Distributed only as a load balancer in front; CacheWise itself is per-node | 2–2.6× fewer evictions, up to ~3.5× better session completion time | todo (Phase II if time-short) |
| **KVFlow** | 2507.07400 (NeurIPS 2025) | — | multi-agent prefix caching | Agent Step Graph; each agent gets a **steps-to-execution** value propagated across the graph; evict agents with large steps-to-execution, at KV-node granularity. Fully overlapped CPU→GPU prefetch in background threads | CPU→GPU over PCIe (A1) | **A2 in its purest form: proximity is counted in *steps*, not seconds.** Valid only when step durations are near-uniform. Our own coding trace spans 620× (P50 0.304 s → P99 188.4 s) within one workload | Single host, SGLang hierarchical radix cache as baseline | up to 1.83× (single workflow, large prompts), 2.19× (many concurrent workflows) vs SGLang | todo (Phase II if time-short) |
| **LRU-leaf** | — | **public** (vLLM APC, SGLang RadixAttention) | — | Recency, leaf-only eviction | flat | n/a | server | **the baseline everything must beat** | ported |
| **Belady** | — | **public** (agentic-kv-cache) | — | Offline oracle | flat | n/a | server | **upper bound; also CacheWise's rule with a perfect predictor** | ported |

**The clusters, now that the table is full.** They did collapse into three mechanisms, as
predicted, but not quite the ones we guessed:

1. **Spill-to-a-fast-local-target** (TokenCake, KVFlow; CacheWise secondarily). Breaks on
   A1: the destination is 1,800–2,700× slower here. *Parametric* — a 10 GbE path restores it.
2. **Per-request reasoning about a shared link** (TokenCake's gate, and any
   cost-aware variant we tried). Breaks structurally: priced transfer-by-transfer,
   offload-by-default *wins* at ≥ 75 Mb/s; with a per-direction FIFO it loses by ~10⁴×.
   **No re-tuning fixes this** — see `experiments/E2-tier-sweep/result.md` §5b.4.
3. **A duration proxy that is not a duration** (Continuum's single TTL, KVFlow's step
   count, CacheWise's call-string regression). Breaks on A2 — and the fix is identifiable:
   the lab orchestrator already knows the next step and its expected duration.

**What survives and transfers:** CacheWise's eviction *ordering* (the prize grows at lab
timescales — oracle margin over LRU widens 8.3 → 15.2–18.4 pt) and CacheScout's
*recompute-rather-than-move* warmup (which is the direction P5 predicts). Neither is
tested: the first has only its perfect-predictor ceiling, and the second is **not
expressible** in our engine until prefill placement exists.

> CacheTTL is the highest-value first reimplementation despite not being the most
> relevant: it is the only agent-aware policy with readable source, so it validates
> our *reimplementation methodology* before we apply that methodology to TokenCake
> and CacheScout, where we have no ground truth at all.

## Cost-model sources — we borrow constants, not policies

| Work | arXiv | What we take |
|---|---|---|
| DUAL-BLADE | 2604.26557 | Edge NVMe cost model: page-cache vs NVMe-direct paths, thrashing under memory pressure. Directly relevant to the `edge_cpu` NVMe tier |
| Tutti | 2605.03375 | SSD-backed KV placement, GPU-friendly retrieval layout |
| NEO | — ([repo](https://github.com/NEO-MLSys25/NEO)) | CPU-offload of attention — relevant if `edge_cpu` does partial compute |
| Mooncake | — ([repo](https://github.com/kvcache-ai/Mooncake)) | Distributed KV store; its vLLM integration is the closest existing thing to our two-tier setup |
| LMCache | — ([repo](https://github.com/LMCache/LMCache)) | Real GPU→CPU→SSD tiering; our E1 measurement harness and E4 baseline |

## Context and workload sources

| Work | arXiv / repo | Role |
|---|---|---|
| TraceLab | 2606.30560 / [uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab) | Primary trace + tool-latency ground truth |
| agentic-kv-cache | [gauravapiscean/agentic-kv-cache](https://github.com/gauravapiscean/agentic-kv-cache) | Simulator seed, AgentX + Mooncake traces, and our prior (see `00-hypothesis.md`) |
| UniLabOS | 2512.21766 / [deepmodeling/Uni-Lab-OS](https://github.com/deepmodeling/Uni-Lab-OS) | Autolab semantics: A/R/A&R model, dual topology, CRUTD, edge-cloud architecture |
| LIRA | s42004-025-01770-1 | Autolab perception/reasoning loop — the shape of a real SDL agent step |
| MARS / FATE / Nalar / workflow-aware serving | team PDFs | Agent scheduling context; check each for KV assumptions |
| Agentic AI Workload Characteristics | 2605.26297 | Workload statistics to sanity-check `labgen` against |
| Hybrid Edge-HPC | 2605.20532 | Prior art on the edge↔HPC split we are assuming |
| Awesome-KV-Cache-Optimization | [repo](https://github.com/jjiantong/Awesome-KV-Cache-Optimization) | ACL'26 survey. **Adopt its temporal / spatial / structural taxonomy for this table** |
| Awesome-Agentic-Labs | [repo](https://github.com/wu-yc/Awesome-Agentic-Labs) | Autolab landscape |

## Submodule kinds

Per `CONTRIBUTING.md`, each submodule is read-only / patched / forked. Record it here
when adding.

| Submodule | Kind | Why |
|---|---|---|
| `third_party/agentic-kv-cache` | **forked** (planned) | We extend the engine substantially; seeds `src/edgekv/sim/` |
| `third_party/TraceLab` | read-only | Data + analysis reference |
| `third_party/cachewise-coding-traces` | read-only | Data |
| `third_party/LMCache` | patched → forked if needed | Policy shim for E4 / Phase II |
| `third_party/Uni-Lab-OS` | **read-only, GPL-3.0** | Reference only. Never copy code into `src/` |

## After the table is full

Cluster the failure modes. The expectation (to be confirmed, not assumed) is that
they collapse into ~3 mechanisms: *offload-to-local-DRAM*, *prefetch timed to
seconds-scale stalls*, *single-global-cache*. Those clusters become the E2 sweep axes
and, in Phase II, the specific things our design has to replace.
