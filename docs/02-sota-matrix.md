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

| System | arXiv | Code? | Optimizes | Mechanism | Assumed hierarchy | Assumed tool latency | Assumed topology | Knobs | Headline claim (+ its regime) | Owner | Reimpl status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **TokenCake** | 2510.18586 | none | E2E latency, GPU mem util | Temporal scheduler: event-driven opportunistic offload of idle KV during function calls + predictive upload. Spatial scheduler: dynamic partitioning by graph-structure + runtime-state priority | | | | | −47% E2E latency, +16.9% effective GPU mem vs vLLM | | todo |
| **CacheScout** | 2608.14624 | none | hit rate, TTFT | Learns agent execution transitions online (no workflow graph, no offline training); drives eviction + proactive prefetch; off the critical path. On vLLM | | | | | +10–18 pt hit rate, −18–45% mean TTFT, +57% peak throughput | | claude | **control-N/A** (proxy; 2026-10-15): mechanism proxy `cachescout_proxy.py` (survival×recency×size, learned JIT prefetch) run in `server_only` gives −0.2 pt hit / 1.03× TTFT vs LRU-leaf, not the paper's +10–18 pt — its headline needs multi-agent handoffs the trace lacks. Swept as a labelled **approximation**: E2 §5b.12, fig14. |
| **CacheTTL / Continuum** | 2511.02230 | **public** ([vllm-continuum](https://github.com/Hanchenli/vllm-continuum)) | eviction overhead | KV retention with a tool-call-aware time-to-live | | | | | — | | todo |
| **CacheWise** | 2606.16824 | traces only ([repo](https://github.com/cachewise-project/cachewise-coding-traces)) | KVCache evictions | Prefix-aware scheduling + predictive eviction, on vLLM | | | | | 2.6× fewer evictions vs vLLM | | todo (Phase II if time-short) |
| **KVFlow** | — | none | multi-agent prefix caching | Importance-aware caching for agent workflows | | | | | — | | todo (Phase II if time-short) |
| **LRU-leaf** | — | **public** (vLLM APC, SGLang RadixAttention) | — | Recency, leaf-only eviction | flat | n/a | server | — | **the baseline everything must beat** | dax | todo |
| **Belady** | — | **public** (agentic-kv-cache) | — | Offline oracle | flat | n/a | server | — | **upper bound; bounds Phase II's headroom** | dax | todo |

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
