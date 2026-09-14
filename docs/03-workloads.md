# Workloads

Every trace we use, with provenance and license. **Fill the statistics columns in
week 2** (P3) — these numbers are what `labgen` must later match structurally.

## Real traces

| Name | Source | Size | Block size | Hashing | License | Notes |
|---|---|---|---|---|---|---|
| **AgentX** | SemiAnalysis, via `agentic-kv-cache` | 68,266 requests / 393 Claude Code sessions | 64 tok | session-local | Apache-2.0 | Our E0 replication target |
| **Mooncake** | via `agentic-kv-cache` | 35,639 requests (2 traces) | 512 tok | global | Apache-2.0 | Different block size and hashing — good robustness check |
| **TraceLab** | [uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab) | 357,161 LLM rounds / 432,510 tool calls, 43 developers | — | — | code Apache-2.0, data CC-BY-4.0 | **Primary source of tool-latency distributions.** Has per-round cache-prefix token splits |
| **CacheWise traces** | [cachewise-project](https://github.com/cachewise-project/cachewise-coding-traces) | 12 projects, 20 MB raw | — | — | **NONE — see warning below** | Third independent coding-agent trace. Ships `tool_duration_prediction/` — see below |
| **lmcache-agentic-traces** | [HF](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces) | — | — | — | *check* | Replayable against an inference API without an agent harness |

Three independent coding-agent traces is the point: a result that holds on one is a
result about that trace.

## ⚠ CacheWise has no license file

Checked on clone (2026-09-14): `third_party/cachewise-coding-traces` contains **no
LICENSE file** and the README states no terms. Absent an explicit grant, we have no
right to redistribute or build published results on it.

**Action (P3, week 1):** ask the authors to add a license — this is item 8 in
`docs/05-outreach.md`, and it is a one-line ask that is usually granted. Until they
do:

- do not include CacheWise-derived numbers in anything we publish or submit;
- keep it as a submodule (linking is fine) but do not vendor its data;
- if no answer by week 6, drop it and report on two traces, noting why.

Do not let this slide to week 12. Discovering it then would mean pulling a result.

## Tooling already in the submodules — reuse before rebuilding

Two things we would otherwise have written ourselves:

### `TraceLab/replay/` — `session_runner` (Rust)
A **session-aware closed-loop workload runner** for OpenAI-compatible servers (vLLM
today, SGLang via a pluggable backend). It replays trace-derived sessions as ordered
chains of rounds, preserving `prefix_len`, appended input length, decode length,
session order and arrival — and crucially `tool_wait_after_ms`, the inter-round sleep.
It builds prompts from a synthetic corpus, so no private prompt text is replayed.

This is the harness for **both** the E1 validation gate and E4, and it means our
retiming knob maps onto real hardware trivially: scaling `tool_wait_after_ms` in its
input CSV *is* `retime.py` applied to a live serving stack. Use it; do not write a
replay client.

Its `examples/multi_session_large.csv` is built so each round's `prefix_len` equals
the prior round's full context, making the planned hit rate the true achievable rate
— i.e. a ready-made ground-truth fixture for the E1 gate.

### `TraceLab/artifacts/` — analyses that overlap ours directly

Code-only in the repo (the data is the DuckDB release asset — see `data/manifest.yaml`).
Read these before building the equivalent:

| Artifact | Why it matters to us |
|---|---|
| `tool_calls/tool_latency_distribution` | Per-tool, per-provider latency with an explicit effective-latency precedence (`tool_internal_latency_ms` else `tool_wall_latency_ms`). **This is the empirical baseline `retime.py` rescales from** — adopt their precedence rule so our `coding` regime is their measured distribution, not our reading of it |
| `tool_calls/claude_long_tool_calls` | The existing long-tail analysis. Our lab regimes are an extrapolation of this tail; check how far |
| `prefix_cache/cache_hit_idle_relationship` | Hit rate vs. idle gap — the coding-regime version of exactly what P2 claims changes at lab timescales |
| `prefix_cache/human_idle_cache_counterfactual` | A counterfactual on idle-driven cache loss. Closest published thing to our question |
| `prefix_cache/eviction_tradeoff` | Eviction tradeoff analysis on real traces |
| `prefix_cache/cache_replay`, `cache_hit_ratio` | Ground truth for the E1 validation gate |
| `trace_facts/csv_export` | Emits the canonical CSV that `replay/session_runner` consumes |

`prefix_cache/cache_hit_idle_relationship` and `human_idle_cache_counterfactual`
deserve a careful read in week 1: if they already answer part of P2 in the coding
regime, our contribution narrows to the lab timescale and the edge topology — which
is fine, but we should know it before writing an abstract, not after.

### `cachewise-coding-traces/tool_duration_prediction/`
Includes `extract_tool_calls.py`, `insert_human_pauses.py`, `plot_tool_aging.py`,
and a training pipeline. Someone has already modelled tool-duration distributions and
human pauses on coding traces. Read it before writing `retime.py`'s W2 half: it is
the closest existing prior art to our tool-duration axis, and if their distributions
disagree with ours that disagreement is worth understanding rather than ignoring.
(Blocked on the license question above for anything published.)

## Canonical schema (`src/edgekv/traces/schema.py`)

Every loader normalizes to the same records, so policies never see trace-specific
fields:

```
Session(session_id, start_time)
Request(session_id, round_idx, arrival_time,
        prompt_token_ids_or_block_hashes,  # prefix structure
        input_tokens, output_tokens, cached_prefix_tokens,
        tool_calls: [ToolCall(name, start_time, duration_s, status)])
```

`cached_prefix_tokens` is what the E1 validation gate compares against real vLLM APC.

## The tool-duration axis (`src/edgekv/traces/retime.py`)

This is Phase I's autolab workload test and the axis prediction **P2** rests on.

Coding-agent traces have tool calls in the seconds range. Autolab tool calls do not.
`retime.py` rescales the `duration_s` of tool calls onto lab-physics distributions
while leaving every other structural property of the trace untouched:

| Regime | Tool duration | Example |
|---|---|---|
| `coding` (as-collected) | ~0.1 s – 10 s | file read, grep, test run |
| `lab_fast` | ~30 s – 2 min | liquid handling, plate transfer |
| `lab_mid` | ~2 – 20 min | characterization, imaging, chromatography |
| `lab_slow` | ~20 min – hours | synthesis step, reaction, overnight run |
| `lab_mixed` | sampled across the above | a realistic multi-instrument workflow |

**Why this is defensible and a hand-written synthetic trace is not:** the agent
structure — branching, context growth per round, output/input ratio, tool-call arity,
prefix-reuse depth — stays exactly as measured in a real trace. Only the timing moves,
and it moves to values sourced from the autolab literature (UniLabOS, LIRA) and
recorded in `retime.py` with citations. We change one variable.

**Limitation to state in the writeup:** real autolab agents may also differ
structurally (more branching per instrument, human-in-the-loop gates, different
context growth). Phase I does not model that; `labgen` in Phase II does, and week-1
outreach (`05-outreach.md`) is the attempt to get real traces to validate it against.

## Synthetic — `labgen` (Phase II)

Full generator: A/R/A&R action graph from UniLabOS, instrument occupancy and
contention, human-in-the-loop gates, multi-instrument fan-out, lab-physics latencies.

**Acceptance criterion:** the generator's *structural* statistics must fall within
tolerance of TraceLab's measured distributions before any result built on it is
reported. A generator that matches real agent structure and differs only in timescale
is an instrument; one that doesn't is a story.

## Fetching

`data/` is gitignored. `data/manifest.yaml` records URL + SHA256 for every artifact;
`scripts/fetch_traces.sh` downloads and `scripts/verify_data.sh` checks. Total ~1.1 GB.
Never commit trace data — commit the manifest.
