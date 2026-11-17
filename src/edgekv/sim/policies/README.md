# Policies

One file per policy, all implementing `base.Policy`.

## The control gate — read before you start

A reimplemented policy may **not** enter the E2 edge sweep until it is
`control-PASS` in `docs/02-sota-matrix.md`: it must reproduce its own paper's
headline number in the `server_only` topology on the paper's workload shape.

Without that gate, "SOTA fails at the edge" is indistinguishable from "we
implemented it wrong." That single confound is the one thing that would make all of
Phase I uninterpretable. No exceptions, no "close enough" — record the number you
got next to the number they published, and if it doesn't match, say so.

## Order of work (W3)

1. `lru_leaf.py`, `belady.py` — port from upstream. Baseline and upper bound.
2. `cachettl.py` — **do this first among the SOTA three.** It is the only agent-aware
   policy with readable source (`third_party/`… see `vllm-continuum` in the matrix),
   so it validates our *reimplementation methodology* while we still have ground
   truth to check against. Everything after this is from prose alone.
3. `tokencake.py` — closest to the hypothesis: opportunistic offload during tool
   stalls (A2) + spatial partitioning by graph priority.
4. `cachescout.py` — online-learned execution transitions driving eviction + prefetch.
5. `edgekv.py` — Phase II. Do not start before the week-4 go/no-go.

## Writing one

- Deterministic given (trace, config, seed).
- Cite the paper section each mechanism comes from in a docstring. When the paper is
  ambiguous, write down the interpretation you chose and why — that note is what
  makes a disagreement with published numbers debuggable instead of mysterious.
- If a mechanism doesn't fit the ABC, record the mismatch in the matrix rather than
  bending the policy.

## Trace-profile return policy

`trace_profile.py` provides `TraceProfileReturnDrop`, a non-oracle policy updated by
completed stalls during replay. `trace_return_drop` starts cold and learns only from the
current replay; it does not load a separate history trace or use the current call's expected
duration. This original policy keeps its global and session-specific histories; the separate
tool-aware variant below adds named profiles.

`trace_profile_by_tool.py` provides `TraceProfileByToolDrop` for traces that include tool
metadata. It learns completed stalls during replay and selects histories in this order:
`(protocol, tool name)`, tool name across protocols, then all observed gaps. Each level needs
three prior observations by default. The dedicated runner is
`python -m edgekv.analysis.malhar_tool_profile`; it accepts the regular tier sweep's options,
with the trace source defaulted to `data/malhar-trace/trace.json`.

`residual_life_estimator.py` provides `ResidualLifeEstimatorDrop`, registered as
`residual_life_estimator`. It uses synthetic 20/40/60-minute global priors until completed
calls provide enough data, then estimates remaining time from the durations still consistent
with a call having lasted as long as it has. Actual observations use a rolling window of 100
per tool, protocol/tool pair, and globally; prior values are kept separate in policy stats.
When a trace has no tool labels (AgentX), the policy uses the global prior and global observed
history. The default prior reflects the stated 20–60 minute workflow range and is an explicit
assumption, not a measurement or an oracle duration.
