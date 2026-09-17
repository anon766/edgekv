# CLAUDE.md — durable project context for any Claude Code session

Read this first. It is loaded automatically. For where things stand *right now*,
read `docs/10-handoff.md` next — it is the point-in-time state and is updated at
every handoff.

## What this project is

Four-person CS 6222 research project (owner: dax, GitHub `daxdelvira`). We are
testing whether agent-aware KV-cache management systems (TokenCake, CacheScout,
CacheWise, CacheTTL) — all designed for datacenters — break in an **edge-server
autonomous-lab** regime: agent on small hardware next to the instruments, big GPU
across a network link, tool calls lasting minutes to hours.

- **Phase I (4 weeks, go/no-go 2026-10-12):** falsify or confirm that. Deliverable is
  a phase diagram of where each system loses to plain LRU.
- **Phase II (to week 14):** design our own system for the autolab case.

Two facts shape everything: TokenCake and CacheScout have **no public code**, so we
reimplement policies in one simulator behind a common `Policy` ABC; and compute is
fragmented (PACE Phoenix + ICE, Azure credits, a Jetson, a 3090/5090, a CPU laptop),
so **we simulate the sweep and use real hardware to calibrate and spot-check.**

## Where things are

| Path | What |
|---|---|
| `docs/00-hypothesis.md` | Preregistered claims + falsification criteria + **the freeze checklist**. Read before any experiment |
| `docs/09-glossary.md` | Every term. Link it rather than re-explaining |
| `docs/04-experiment-log.md` | Append-only. Every run, including failures |
| `docs/02-sota-matrix.md` | One row per SOTA system; the "assumed" columns *are* the hypothesis |
| `experiments/TEMPLATE.md` | Required structure for every `result.md` |
| `src/edgekv/sim/policies/base.py` | The Policy ABC everything implements |
| `src/edgekv/traces/retime.py` | Rescales tool-call gaps onto lab timescales |
| `calibration/` | Measured constants, one file per machine. `literature_defaults.yaml` = UNCALIBRATED |
| `third_party/` | Submodules. `agentic-kv-cache` is our fork (push OK); the rest are read-only pins. `Uni-Lab-OS` is GPL — never copy into `src/` |

## Rules — not preferences

1. **The freeze rule.** Workload *characterization* (LRU-only, describing the trace)
   may run before `docs/00-hypothesis.md` is frozen. Policy *comparison* may not.
   Running policies in the edge regime and then writing predictions is fitting, not
   preregistration.
2. **The control gate.** A reimplemented policy may not enter the edge sweep until it
   reproduces its own paper's headline number in `server_only`. Record pass/fail in
   the matrix.
3. **Every result file records its own parameters** (`--json-out` does this). Check
   them against the claim before citing. Provenance in a filename is not provenance.
4. **Sensitivity sweeps for every modelling threshold.** Anything that moves across
   the sweep is unsupported and does not enter F-5.
5. **Write-ups follow `experiments/TEMPLATE.md`** and are written for someone who
   joined this morning. Expand every internal label on first use. Limitations section
   is mandatory.
6. **`docs/04-experiment-log.md` is append-only** and records failed and mislabelled
   runs. The most useful entries are the ones that went wrong.
7. **Never hand-edit a measured calibration file.** Re-run the benchmark.
8. **Commit format:** imperative subject, body explains *why*, ends with the
   attribution lines. Branch + PR for anything non-trivial. `main` is honour-system
   until the Student Pack enables protection.

## Gotchas this project has already paid for — do not pay twice

- **`pgrep -f <pattern>` matches the shell that runs it.** A waiter written as
  `until ! pgrep -f foo` deadlocks forever. Use `kill -0 <pid>` or a bracket pattern
  (`[f]oo`). This silently stalled a 2-hour sweep.
- **`/tmp` is tmpfs on this laptop.** An NVMe benchmark there reported DRAM speed
  under an NVMe label, with no error. `nvme_bench` now refuses RAM filesystems.
- **`/usr/bin/time` is not installed on Arch.** Time with bash `date +%s%N`.
- **PACE blocks ICMP and is unreachable off-campus without the GT VPN.** `ping`
  reports 100% loss; measure RTT with a TCP handshake to :22.
- **`api` in AgentX is the LLM call duration, not the tool call.** The tool call is
  the *gap* `t_i − (t_{i−1} + api_{i−1})`. Retiming `api` would rescale inference
  time and still produce plausible output.
- **Not every gap is a tool call.** Some are humans at lunch (max 5.7 days). Retiming
  those to instrument speed was worth 21 points of hit rate on `lab_fast`. The split
  threshold is *measured* (`calibration/tool_latency.yaml`, p99 of per-round tool
  time = 188.4 s from TraceLab) — do not replace it with a guess.
- **Concurrency matching ≠ request-rate matching.** A session inside a 4-hour gap is
  live without competing. Residual confound measured at ~21 points; hit-rate
  magnitudes are not citeable until request rate is an explicit axis.
- **A result labelled "measured 188.4 s" was actually the 50 s run.** Caught only
  because the sensitivity sweep's 50 s row came back byte-identical. Rule 3 exists
  because of this.
- **TraceLab v0.0.2 is larger than the paper** (665k rounds vs 357k). Cite the tag.
- **cachewise-coding-traces has no LICENSE.** Do not publish anything derived from it
  until the authors add one (outreach item 8).

## Health check

```bash
./scripts/check.sh      # submodule drift, script syntax, tests, calibration status, data integrity
```

Should print `PASS`. If it does not, fix that before anything else.
