# Survey — where to get long-context agentic traces for an autolab workload

**Written 2026-09-30 by the PACE session, for dax.** Prompted by
`experiments/E3-lab-workload/finding-02-context-does-not-accumulate.md`: the labgen
trace has the right timescale and the wrong context shape, and one synthetic trace
cannot tell "the planner was stateless" from "lab agents are stateless". This asks:
does anyone publish traces of an LLM agent that carries a long context while driving
a laboratory, or anything close enough to calibrate against?

**Short answer: no.** Nothing public is a long-context LLM agent driving instruments
with recorded per-request context. What exists falls into five bins, from closest to
farthest, and the most useful data is probably the runs already happening on this
account. Availability notes below marked *(unverified)* come from abstracts or repo
front pages read this morning, not from the artifacts themselves.

## 1. What we already have (coding agents; real prefix structure, wrong domain)

| source | shape | why it is not enough |
|---|---|---|
| TraceLab v0.0.2 (`data/tracelab/`) | 8,058 sessions, 665k rounds, per-round `prefix_len`/append/output, tool latency; median context 132k | coding; tool calls are seconds, not hours; prefix trimmed by a median 240 tok per round (compaction) |
| AgentX (`third_party/agentic-kv-cache/data`) | 393 real Claude Code sessions, 64-tok block hashes, real gaps | hash-only (no content), coding |
| Mooncake `toolagent` | 512-tok global hashes | not agentic in our sense; short |

These carry the property finding-02 is missing (step N contains step N−1) and are the
distributions `docs/03-workloads.md` says `labgen` must match. Retiming them is Phase I.

## 2. Open agent-trajectory corpora with full content (coding; huge)

| corpus | size | notes |
|---|---|---|
| [nvidia/SWE-Zero-openhands-trajectories](https://huggingface.co/datasets/nvidia/SWE-Zero-openhands-trajectories) | 318k trajectories, OpenHands, Qwen3-Coder | full messages incl. tool outputs; tokenizable into real block chains |
| [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) | 200k+, SWE-agent + OpenHands | same |
| [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories), [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) | tens of thousands | same |
| [SWE-Gym OpenHands trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories) | thousands | same |
| [TOUCAN](https://arxiv.org/pdf/2510.01179) | 1.5M tool-agentic trajectories from real MCP environments | synthetic tasks; executed tool responses; multi-step + parallel tool calls |

What these add over AgentX: *content*, so tokens and block hashes can be computed
with a real tokenizer rather than trusting a trace's own accounting, and tool
*outputs* of realistic size. What they lack: wall-clock (no tool durations to speak
of), humans, instruments. Useful as a second, content-level check of the E1 gate or
of `labgen`'s growth-per-round, not as a lab workload. Check each card's licence.

## 3. Scientific-agent trajectory corpora (computational science; long; closest in spirit)

| source | what | availability |
|---|---|---|
| [BixBench](https://arxiv.org/html/2503.00096v2) (FutureHouse) | 50+ real biological data-analysis scenarios, ~300 questions; **1,220 trajectories** (GPT-4o, Claude, ± images) in an Aviary notebook environment | trajectories reported as collected; check the repo for release |
| [BixBench3](https://arxiv.org/pdf/2608.25286) | research-study-scale tasks: **6.8 h, 102 M tokens, $43 per task on average; up to 24 h and 1.07 B tokens** | the only thing found whose *scale* matches an autolab session; trajectory release *(unverified)* |
| [ScienceAgentBench](https://github.com/OSU-NLP-Group/ScienceAgentBench) (ICLR'25) | physics/chemistry/materials/life-science tasks, 79% long-horizon (4+ steps) | code + tasks; trajectories from their runs may be in the repo |
| [SciAgentGym / SciForge](https://arxiv.org/pdf/2602.12984) | 1,780 scientific tools, long-horizon workflows, generated training trajectories | release *(unverified)* |
| [Locating Hidden Failures in Long-Horizon Agents](https://arxiv.org/pdf/2609.17930) | assembles a **2,518-trajectory corpus** across backbones and harnesses, incl. 102 BixBench runs | worth reading for what it aggregates and under what licence |
| [Process-Reward Tactic Evolution for Bioinformatics Workflows](https://arxiv.org/pdf/2606.20839) | Galaxy workflow agents; BioWorkflow Bench / BioAgent Bench | release *(unverified)* |
| [Biomni](https://github.com/snap-stanford/biomni) (Stanford) | general biomedical agent, 150 tools / 105 packages / 59 databases; "detailed message histories for audit" | no public trajectory dataset found. **But this account runs Biomni jobs on PACE** — see §6 |
| [Kosmos](https://arxiv.org/html/2511.02824v2) (Edison) | 12-hour runs, ~200 agent rollouts, 1,500 papers and 42k lines of code per run, "tens of millions of tokens" | commercial; trajectories not released *(unverified)* |
| [ToolUniverse](https://arxiv.org/pdf/2509.23426) | 2,700+ scientific tools, platform for AI scientists | platform, no traces |

These are long, tool-heavy, context-accumulating sessions with real tool outputs
(datasets, code, figures). They are the best available evidence for "what does a
science agent's context look like at hour 6", which is the number labgen's tool
results need. They have no instruments and no hour-long physical waits: the tool
calls are compute, not chemistry.

## 4. LLM agents that drive wet labs (the right setting; no traces)

| system | what is public | context handling |
|---|---|---|
| [Coscientist](https://www.nature.com/articles/s41586-023-06792-0) — [repo](https://github.com/gomesgroup/coscientist) | figure data, planning outputs, a sample implementation; **Apache-2.0 + Commons Clause** (no commercial use) | GPT-4 planner with tool modules; the repo does not appear to contain full run transcripts |
| [The Virtual Lab](https://www.nature.com/articles/s41586-025-09442-9) — [repo](https://github.com/zou-group/virtual-lab) | `nanobody_design/discussions/` holds the outputs of every team and individual meeting; **MIT** | multi-agent *meetings*; context carried across meetings by summaries; computational (no instruments). The one place a real multi-agent science context is readable end to end |
| [ORGANA](https://www.cell.com/matter/fulltext/S2590-2385(24)00542-3) (Matter 2024) | paper, user study (80% time saved) | LLM derives goals, disambiguates, writes logs; no trace release found |
| ChemCrow, [ChemAgents](https://arxiv.org/pdf/2508.14111), CACTUS, [ChemAgent](https://arxiv.org/html/2506.07551v1) | code and papers | ReAct-style tool loops; no run logs published |
| [LabEvolver](https://arxiv.org/pdf/2607.27690) (2026) | robotic solution-preparation (pH regulation); episodic memory distilled from trajectories | the closest to "a lab agent that carries state", but memory is distilled experience, not a growing transcript; trace release *(unverified)* |
| [ChemAutoAgent](https://www.mdpi.com/2076-3417/16/16/8291) | instrument-driver generation from manuals | agents write the drivers; not runtime traces |
| Uni-Lab-OS (`third_party/`) | the platform, GPL | could *emit* traces if an LLM agent were put on it; none published |

Reading across them: every wet-lab agent above is prompted per task or per step with
retrieval or summaries, not with a growing raw transcript. That is weak evidence for
finding-02's "reading 2" (lab agents genuinely are stateless per command), but none of
them was built with serving cost in mind and none publishes what its context looked
like, so it is not evidence that could be cited.

## 5. Serving papers that use agent workloads — SOTA-matrix candidates

Found while looking, and important enough to flag: three 2026 papers sit exactly on
this project's mechanism and are not in `docs/02-sota-matrix.md`.

| paper | mechanism | workload | assumption we test |
|---|---|---|---|
| [MORI](https://arxiv.org/pdf/2606.00866) — *Idleness is Relative: exploiting tool-call idle windows for offloading* | ranks programs by idleness, HBM vs DRAM tiers, moving partition boundary; 20–71% throughput | **real Claude Code workloads** | A1 (server DRAM one PCIe hop away), A2 (idle windows of seconds–minutes) |
| [Ask the Tool, Don't Guess](https://arxiv.org/pdf/2609.18849) (Sept 2026) | tools report progress while running; serving system reads it; p90 TTFT after a tool call −20.7% vs LRU, near oracle | four public agent corpora | A2: assumes the tool can signal; in a lab the "tool" is an instrument — an idea to borrow for Phase II as much as a baseline |
| [Leyline](https://arxiv.org/pdf/2606.01065) | KV cache *directives*: remove or replace a cached span without re-prefilling what follows (retries, dropped stale outputs) | agentic editing patterns | orthogonal to tiers; relevant to compaction |
| [Stateful Inference for Multi-Agent Tool Calling](https://arxiv.org/pdf/2605.26289) | persistent KV across turns, radix cache for interleaved agents, speculative decoding; 2.1–4.2× per turn | generated workloads | single-server |

MORI in particular is a direct competitor to `lru_demote`'s premise and should be
added to the matrix before F-1 closes. TraceLab's paper ([2606.30560](https://arxiv.org/pdf/2606.30560))
is the workload characterization these build on and the one we already use.

## 6. What to do with this

1. **Instrument the runs this account already makes.** The Biomni and ChemGraph jobs
   in this user's own queue are long, tool-heavy, context-accumulating science-agent
   sessions on real infrastructure. Logging per-request prompt length, cached-prefix
   tokens (vLLM reports it; so does llama-server) and tool wall-time from those runs
   would give a *real* science-agent context trace in a week, with a licence we
   control. It answers finding-02's question for at least one kind of science agent.
2. **Fix labgen's prompting** (branch `labgen-stateful-context`, done) and then set
   its tool-result size from §3's numbers rather than by feel.
3. **Ask for BixBench3 / Virtual Lab trajectories** via the existing outreach route,
   and read the 2,518-trajectory corpus paper for licences.
4. **Name the workload in every claim**, as finding-02 already says: the
   infeasibility finding and the 40× fetch-vs-recompute gap are coding-agent-shaped.
5. **Add MORI, Ask-the-Tool and Leyline to the SOTA matrix.**

## Sources consulted

Search and page reads on 2026-09-30; links inline above. Summaries of abstracts were
machine-generated from the arXiv pages and checked for the specific claims quoted;
anything about *data release* that could not be confirmed from the page is marked
unverified.
