# Glossary

For anyone reading an experiment write-up without having been in the room. Terms are
grouped by where they come from: standard LLM-serving vocabulary first, then things
this project made up.

---

## LLM serving

**KV cache** — When a transformer processes a prompt, each token produces key and
value tensors at every layer. Keeping them lets the model continue a sequence without
recomputing the prompt. It is large: for Llama-3.1-8B at fp16, about **128 KB per
token**, so a 100k-token context is ~13 GB. Managing this memory is the entire
subject of the project.

**Prefill** — Processing the input prompt to produce its KV cache, before any output
token is generated. Cost grows *superlinearly* with context length (attention is
quadratic), so prefill dominates cost for agents: in our trace, median input is
88,768 tokens against a median output of 376 — a 236:1 ratio.

**Decode** — Generating output tokens one at a time, reusing the cached KV.

**TTFT (time to first token)** — Latency from request arrival to the first output
token. Mostly prefill time plus queueing. The user-visible number, and our headline
end-to-end metric.

**Prefix cache / APC (automatic prefix caching)** — Because an agent's turn *n+1*
usually begins with everything from turn *n*, servers cache KV across requests and
reuse any shared prefix. vLLM calls it automatic prefix caching, SGLang calls it
RadixAttention. **All of them evict with LRU by default** — which is the baseline
every policy in this project must beat.

**Block** — The unit of KV cache allocation and reuse: a fixed run of tokens (64 in
the AgentX trace, 512 in Mooncake) hashed to an ID. Caches store and evict whole
blocks, not tokens.

**Prefix-contiguous hit** — You can only reuse a prefix up to the first *missing*
block. If blocks 1–50 and 52–100 are resident but 51 is not, your usable prefix is 50
blocks; the rest must be recomputed even though it is in memory. This is why a cache
policy that evicts scattered blocks is much worse than its raw hit count suggests.

**Radix structure** — Prefix caches are trees: shared prefixes are shared nodes. A
block with resident children **cannot** be evicted, because removing it would break
every descendant chain. Any simulator that gets this wrong reports plausible numbers
that are wrong.

**Eviction policies** — *LRU-leaf*: evict the least-recently-used block that is a
leaf (has no resident children). The production default and our baseline. *LFU-leaf*:
least-frequently-used instead. *Belady*: the offline optimum, which evicts whatever
is needed furthest in the future. Belady is unimplementable in practice; we use it as
an upper bound, because it says how much any policy could possibly win.

**TTL (time to live)** — Evict a cache entry after a fixed idle period, regardless of
pressure. Providers commonly use ~5 minutes. Central to this project: see
`experiments/F3-retimed-gaps/`.

**Offloading / tiering** — Moving KV out of GPU HBM to a slower, larger tier (CPU
DRAM, NVMe, another machine) instead of discarding it. Cheap when the tier is local;
the question this project asks is what happens when it is not.

---

## Systems we compare against

**vLLM, SGLang** — Open-source LLM serving engines. Our baselines.

**LMCache** — A KV-cache layer providing real tiered offload (GPU→CPU→SSD→remote).
Our measurement harness and real-system baseline.

**TokenCake, CacheScout, CacheWise, CacheTTL, KVFlow** — Recent *agent-aware*
KV-cache systems: they use knowledge of agent behaviour (tool calls, workflow graphs,
session structure) to schedule cache better than plain LRU. **TokenCake and
CacheScout have no public code**, and CacheWise released only its traces, which is
why we reimplement their policies rather than running them. See
`docs/02-sota-matrix.md`.

---

## Workloads

**Agent / agentic workload** — An LLM called repeatedly in a loop, where each turn
may invoke a *tool* (run a command, read a file, move a robot) and feed the result
back. Context grows each turn, which is what makes prefix caching so valuable.

**Tool call** — One such external action. **Its duration is the project's pivot.** In
coding agents it is seconds; in an autonomous laboratory it is minutes to hours.

**Session** — One agent conversation from start to finish: an ordered chain of
requests sharing a growing prefix.

**AgentX** — Our primary trace: 68,266 requests across 393 real Claude Code sessions,
released by SemiAnalysis (Apache-2.0), 64-token blocks with session-local hashing.

**Mooncake traces** — Three traces from the Mooncake FAST'25 release (Apache-2.0),
512-token blocks, global hashing. Different shape from AgentX — useful precisely
because a result that holds on only one trace is a result about that trace.

**TraceLab** — 357,161 LLM rounds and 432,510 tool calls from Claude Code and Codex
(UW SyFI; code Apache-2.0, data CC BY 4.0). Our source of real tool-latency
distributions, and its `replay/session_runner` is our closed-loop harness.

**Autonomous laboratory / self-driving lab (SDL)** — A lab where an AI agent plans
and runs physical experiments via robotic instruments. Our target deployment.
**UniLabOS** is an operating system for these; **LIRA** is a perception/reasoning
module for them.

---

## This project's own vocabulary

**Edge-server regime** — Our target: the agent runs on constrained hardware *in the
lab*, next to the instruments; the large GPU is elsewhere, across a network link.
Contrast **server-only**, which is what every system in `docs/02-sota-matrix.md`
assumes. See `docs/01-system-model.md`.

**Topologies** — `server_only` (the control), `edge_gpu` (small GPU at the edge,
large GPU across the link), `edge_cpu` (no GPU at the edge at all; it is a cache tier
and tool executor).

**Tier / link** — A level of the memory hierarchy (`edge_hbm`, `edge_dram`,
`edge_nvme`, `server_hbm`, …) and the network between edge and server. Our
contribution to the simulator is making a block's cost depend on *where it lives*.

**Retiming** — Rescaling tool-call durations in a real coding-agent trace onto
laboratory timescales while holding every structural property fixed. Lets us study
the lab timescale without a lab trace. Regimes: `coding` (as collected),
`lab_fast` (30 s–2 min), `lab_mid` (2–20 min), `lab_slow` (20 min–4 h), `lab_mixed`.
See `src/edgekv/traces/retime.py`.

**Working set / knee** — How much cache the workload wants, and the capacity above
which adding more stops helping. Below the knee a policy has room to matter; above
it, all policies converge and the comparison is uninformative.

**Gap-to-Belady** — Distance between a policy and the offline optimum. Bounds how
much any new design could possibly win; checking it stops us promising a number the
workload cannot supply.

**A1 / A2 / A3** — The three server-only assumptions we claim break at the edge:
**A1** the offload target is local, fast and effectively free; **A2** tool stalls are
seconds-scale so offload round-trips amortize; **A3** there is one global cache with
uniform access cost. Stated in `docs/00-hypothesis.md`.

**P1–P4** — Our preregistered predictions. **P2** is the one most specific to this
project: that the *autolab timescale*, not just network bandwidth, is what breaks
existing systems.

**F1–F4** — Preregistered *falsification* criteria: results that would mean the
hypothesis is wrong. **F2**: if failures are driven entirely by link bandwidth and
are insensitive to tool-call duration, this is a generic "caching over a slow link"
result and P2 is refuted.

**The control gate** — A reimplemented policy may not enter the edge sweep until it
reproduces its own paper's headline number in `server_only`. Without it, "the system
fails at the edge" cannot be distinguished from "we implemented it wrong."

**The freeze rule** — Workload characterization may run before `docs/00-hypothesis.md`
is frozen; policy evaluation may not. Measuring the workload is how you choose what
to predict over. Running a policy comparison and *then* writing predictions is
fitting, not preregistration.

**UNCALIBRATED** — A figure built from `calibration/literature_defaults.yaml`
(published constants, not measured on our hardware). Watermarked automatically. Do
not cite those numbers.
