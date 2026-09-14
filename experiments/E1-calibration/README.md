# E1 — Calibration

**Owner: P2. Weeks 2–3. Requires GPU access** (see `docs/01-system-model.md`),
except the CPU-edge part, which runs on any laptop.

## Question

What are the real constants, and does the simulator predict reality?

Measure, never assume. Every number the simulator uses comes from here.

## Outputs

One `calibration/<machine>.yaml` per machine, plus `calibration/link_profiles.yaml`.
Produce them with `python -m edgekv.calib.<benchmark>`; never hand-edit a measured
file. Log each run in `docs/04-experiment-log.md`.

| Measurement | Where | Notes |
|---|---|---|
| Prefill throughput vs. context length | PACE GPU, 3090/5090, Jetson | **Fit the curve, keep the raw points.** Prefill is superlinear; a single tok/s number would flatter every policy equally and hide the effect E2 looks for |
| KV bytes/token | any GPU node | From a **live engine**. GQA/MQA grouping and KV quantization change this by integer factors; getting it wrong rescales every capacity result |
| HBM↔DRAM bandwidth, pinned + pageable | PACE, 3090, Jetson | Measure through LMCache's own backends so the numbers include real software overhead |
| DRAM↔NVMe, sequential + 4K random | all, **including this laptop** | The laptop is a genuine `edge_cpu` node — this is real data, not a stand-in. See DUAL-BLADE (2604.26557) on page-cache thrashing under memory pressure |
| Link: `iperf3` Jetson↔Azure, Jetson↔PACE | needs both endpoints | Set `measured: true` on those profiles. Our most defensible edge-server link |
| `tc netem` profiles | Jetson + one GPU host | Fills the rest of the sweep space; keep them marked `measured: false` |

## The validation gate — the reason this experiment exists

Replay a TraceLab slice through **real vLLM with APC on**, and through our simulator
with the same config. Compare measured vs. simulated prefix hit rate.

**Use `third_party/TraceLab/replay/` (`session_runner`) as the harness** — it is a
closed-loop, session-aware runner for OpenAI-compatible servers that preserves
`prefix_len`, round order, arrival times and `tool_wait_after_ms`. Do not write a
replay client. Its `examples/multi_session_large.csv` is constructed so the planned
hit rate is the true achievable rate, which makes it a ready-made ground-truth
fixture.

**Gate: if simulated hit rate is not within ~5 points of measured, fix the simulator
before week 4.** Record the number in `docs/04-experiment-log.md` whether it passes
or fails. Every E2 result inherits this error bar, so an unvalidated simulator makes
the phase diagram decorative.

## Bootstrap

`calibration/literature_defaults.yaml` lets everyone else work before these land.
Delete each block from it as the measured file replaces it — a stale duplicate is
worse than a missing one.
