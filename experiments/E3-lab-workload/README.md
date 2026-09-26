# E3-lab-workload

## 1. Why this exists

The project's cache-timing simulator needs realistic multi-agent lab traces to run
against. Before this, no lab-shaped workload generator existed at all: `src/edgekv/labgen/`
was a 0-byte placeholder, and `docs/03-workloads.md` only specified what it should
eventually produce (a real action graph, instrument contention, human-in-the-loop
gates, lab-physics timing) without anything built.

This directory holds the first working piece of that: an LLM-agent-driven generator
that actually executes a lab protocol against simulated instruments and records the
run as real trace data, rather than sampling a workload from a statistical model.

**This is not yet a policy-evaluation experiment** (no `sim/engine.py`/`radix.py` to
compare policies with exists yet), so there is no `config.yaml`/`run.sh` sweep here.
It's characterization/infrastructure: does a real agent, on a real protocol, with
real contention and gates, produce something worth feeding to that simulator once it
exists.

## 2. What was built

`src/edgekv/labgen/`:
- `devices.py` — simulated lab instruments with real `asyncio.Lock`-based contention
  (reimplements the pattern in `third_party/Uni-Lab-OS`'s `workbench.py` arm lock,
  original code, not copied — UniLabOS is GPL, this repo is MIT) and a human-in-the-loop
  gate (reimplements `manual_confirm`'s semantics: doesn't hold an instrument while
  waiting, has its own timeout).
- `workflow.py` — an original protocol/action graph, with a concrete example: a
  Grignard-reaction workup (quench → extract/wash → heat-chill → filter → dry → human
  sign-off), grounded in the real reagents in UniLabOS's own example lab config.
- `agent_runner.py` — a real LLM Planner (picks which ready action to run next,
  when there's a genuine choice) and Safety Checker (approves risky steps), running
  locally against Qwen2.5-1.5B via `llama-server`. Every round is recorded as a
  `Session`/`Request`/`ToolCall` matching `src/edgekv/traces/schema.py` exactly.

All durations are drawn from the same literature-cited regimes already in
`src/edgekv/traces/retime.py` (`lab_fast`/`lab_mid`/`lab_slow`) — nothing here
invents new timing numbers.

`tests/test_labgen.py` — 4 passing tests: graph readiness/completion logic, real
lock-based contention (timing-based, not just a status flag check), the human gate,
and the trace block-hash helper.

## 3. Data collected

`grignard_2session_trace.json` — a real run of 2 concurrent sessions through the
Grignard workup protocol, sharing one device pool (so they genuinely contend for
`heatchill` etc.), serialized as a list of `Session` objects (schema.py's
`Session`/`Request`/`ToolCall` dataclasses, via `dataclasses.asdict`). Durations in
the file are the true, uncompressed values; the run itself used a 200x demo
speed-up (see `devices.py`'s `speed_factor`) so it finished in real wall-clock
seconds rather than the ~2 hours per session the recorded numbers represent.

Headline from this run: session-0 finished 7 rounds / 7,148.7s of protocol time,
session-1 finished 7 rounds / 5,835.3s — both real, both genuinely contended for
the same simulated instruments.

## 4. Limitations and threats to validity

**Mandatory section — do not skip.**

- **Not yet checked against the project's own acceptance criterion.**
  `docs/03-workloads.md` requires a `labgen` output's *structural* statistics to be
  checked against TraceLab's measured distributions before any downstream result is
  reported. That comparison has not been run. Treat this as a working demo, not a
  validated workload generator, until it has.
- **Safety Checker FLAG doesn't block execution.** A flagged step is logged but still
  runs — there's no remediation path yet for what should happen on a real objection.
- **Only one protocol implemented** (the Grignard workup). No branching/looping
  decision points yet (the Planner only orders independent ready steps, it doesn't
  choose between different *paths*).
- **Tool-call idle windows are so long here that reactive and predictive caching
  policies would likely perform almost identically on most of this workflow** — the
  gap only shows up at the fast human-sign-off step and in multi-session contention.
  Any future policy comparison run on this trace should target those specifically,
  not the whole workflow, or it risks concluding "prediction doesn't matter" for the
  wrong reason (the workload doesn't stress it, not that it's untrue).

## 5. Reproduce

```bash
# from repo root, with llama-server running on :8080 (Qwen2.5-1.5B or similar)
PYTHONPATH=src python3 src/edgekv/labgen/agent_runner.py 2
```

## 6. Next step

Owner: whoever picks up `src/edgekv/sim/engine.py`/`radix.py` (currently
unimplemented) — once those exist, replay `grignard_2session_trace.json` through a
reactive vs. a predictive policy and compare, focused on the two tight spots named
above. Separately: check this generator's structural stats against TraceLab per the
acceptance criterion before citing any result built on it.
