# Workloads

Every trace we use, with provenance and license. **Fill the statistics columns in
week 2** (P3) — these numbers are what `labgen` must later match structurally.

## Real traces

| Name | Source | Size | Block size | Hashing | License | Notes |
|---|---|---|---|---|---|---|
| **AgentX** | SemiAnalysis, via `agentic-kv-cache` | 68,266 requests / 393 Claude Code sessions | 64 tok | session-local | Apache-2.0 | Our E0 replication target |
| **Mooncake** | via `agentic-kv-cache` | 35,639 requests (2 traces) | 512 tok | global | Apache-2.0 | Different block size and hashing — good robustness check |
| **TraceLab** | [uw-syfi/TraceLab](https://github.com/uw-syfi/TraceLab) | 357,161 LLM rounds / 432,510 tool calls, 43 developers | — | — | code Apache-2.0, data CC-BY-4.0 | **Primary source of tool-latency distributions.** Has per-round cache-prefix token splits |
| **CacheWise traces** | [cachewise-project](https://github.com/cachewise-project/cachewise-coding-traces) | — | — | — | *check on clone* | Third independent coding-agent trace |
| **lmcache-agentic-traces** | [HF](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces) | — | — | — | *check* | Replayable against an inference API without an agent harness |

Three independent coding-agent traces is the point: a result that holds on one is a
result about that trace.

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
