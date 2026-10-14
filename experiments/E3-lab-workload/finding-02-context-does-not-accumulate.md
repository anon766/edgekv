# E3 finding — the lab trace has the right timescale and the wrong context shape

**2026-09-30. Found by profiling the committed trace, not by running anything new.**
Figure: `figures/grignard-profile.png` · code: `edgekv.analysis.grignard_profile`

## What the trace actually contains

One session of the Grignard workup, 7 steps, 1.99 hours of wall clock.

**Where the time goes** — it is one instrument:

| step | seconds | share of the experiment |
|---|---|---|
| quench | 124.8 | 1.7% |
| extract_dcm | 90.8 | 1.3% |
| wash_acetone | 92.6 | 1.3% |
| **heatchill** | **6,067.5** | **84.9%** |
| filter | 371.4 | 5.2% |
| dry | 397.1 | 5.6% |
| human_signoff | 4.4 | 0.1% |

**Where the model is used** — barely, and not at all in four steps:

| | |
|---|---|
| total input tokens over the whole 2-hour run | **266** |
| steps with no model call at all | **4 of 7** |
| largest single round's KV cache | 7.6 MB |
| AgentX coding agent, median input **per request** | 88,768 tokens = 5.09 GB |
| ratio | **334x smaller** |

## The part that matters, and it is not the timescale

Blocks per step, this trace: **2, 3, 0, 2, 0, 0, 0.**

A real coding-agent session of the same length (AgentX session 38): **7, 656, 46,
700, 727, 726, 175** — and steps 3, 4 and 5 at 700/727/726 share nearly all of their
prefix with each other.

**A prefix cache earns its keep because step N contains step N−1.** In this trace it
does not. Each step's context is built fresh. There is nothing to reuse and nothing
to evict, so **the trace cannot exercise a cache-management policy at all** — not
because the policies fail on it, but because no policy has anything to decide.

## What this does and does not undermine

**Malhar got the hard part right.** Instrument durations, contention on a shared
heater-chiller, the human gate, the 85%-on-one-step shape — that is a genuinely
lab-like workload and it is the piece nobody else has. Nothing here says otherwise.

**What is missing is context accumulation**, which is a property of how the agent is
prompted rather than of the laboratory. A lab agent that carries its protocol state,
prior observations and instrument readings forward would accumulate like any other
agent. This one re-prompts per step.

**Two readings, and we cannot yet tell them apart:**

1. *Artifact.* The planner builds each prompt fresh, so context never grows. Fixable
   in `labgen` by carrying history forward, and then the trace becomes usable.
2. *Real.* Lab agents genuinely do work this way — short, stateless instrument
   commands — in which case **KV-cache management is close to irrelevant for this
   workload**, and the project's premise applies to a different kind of lab agent than
   the one we built.

Reading 2 would be a substantial result, not a failure — but it is a claim about
laboratory agents in general and one synthetic trace cannot support it.

## Consequence for the current plan

- **The infeasibility finding does not transfer to this workload.** 7.6 MB fits
  anywhere; the 69%-of-requests-do-not-fit result was about coding agents.
- **The fetch-versus-recompute gap does not either.** Moving 7.6 MB over the measured
  link is about 0.8 s against roughly 0.02 s to recompute — recompute still wins, but
  both are small enough that nothing is at stake.
- **So the deck's design directions are aimed at the coding-agent-shaped workload**,
  and we should say which workload each claim is about.

## Settled 2026-10-14 (E4, M1)

The executed battery campaign (`experiments/E4-real-system/`, run `bat8_k48_14033798`) answers
this: a lab agent that carries its observations forward accumulates **+200 tokens per cycle**
with a byte-stable prefix on 191/191 consecutive requests, 0.27 GB of KV per channel by cycle
43 and ≈ 1.2 GB by cycle 100. **Reading 1** — the 266-token trace was a prompting artifact,
not a property of laboratories. The timing conclusion stands: 46-minute tool calls.

## What would settle it — cheap, and worth doing before 7 October (historical)

Re-run `labgen` with the planner carrying conversation history forward, and compare
blocks-per-step against this run. If context then accumulates, reading 1 was right and
the trace becomes usable for cache work. If it still does not, that is evidence for
reading 2 and the project's target needs restating.

This is the measurement the structural acceptance check would have caught. It was
dropped on 30 September on the judgement that the trace is realistic — which it is,
in its timing. The dimension it is not realistic in is the one our research question
lives on.
