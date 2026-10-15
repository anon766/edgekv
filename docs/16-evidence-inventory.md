# 16 — Evidence inventory (living; started 2026-10-13)

Every claim the project currently makes about the baselines and the edge regime, with the label it has earned.
Labels: **AP** analytical prediction (simulator, no trace); **SR** synthetic/replay observation (simulator on a real
trace, E2/E2b); **SM** actual serving measurement (vLLM); **MEAS** hardware measurement. Nothing is promoted beyond
its label until the artifact that earns the next one exists. Sources: `experiments/E2-tier-sweep/result.md` §5–§7,
`docs/12-problem-statement.md`, `docs/00-hypothesis.md` Result entries 1–2, E0/E1/F2/F3 results, E3 finding-02.

Update rule: when an E4 run lands, add an **SM** row (or upgrade a row) and cite the run directory and `compare.json`;
when a fork runs (M5), the TokenCake / Continuum rows stop being proxies and say so.


## 1 Baseline-mechanism shortcomings observed so far (all SR unless noted)

| Baseline | Mechanism / assumption (from its paper, verified 2026-10-13) | What we observed | Status | Artifact |
|---|---|---|---|---|
| **TokenCake** (2510.18586; vLLM v0.22 fork, Apache-2) | Offload idle KV to CPU DRAM at `call_start` if predicted stall > round-trip transfer and GPU pressure > 0.6; EWMA per-tool duration (α=0.5); gradual predictive upload before predicted return; tool latencies in its eval 0.1–30 s; ~24 GB/s PCIe implied | Mechanism proxies (`stall-offload(T)`, amortised, amortised+JIT prefetch with *oracle* durations) lose to LRU-leaf in every edge cell at 120 sessions on the measured link (300 s: 60/60, 3 seeds; others seed 0); same proxies win in `server_only` (0.13–0.83×). Break-even needs 32–128× the measured link. Amortised rule is non-monotonic in link speed; never beats LRU by >6 % anywhere swept | 300 s variant established (3 seeds); others seed 0; **all are proxies, not TokenCake** | fig3_phase_stall-offload*, fig9, fig12, §5b.5, §5b.10 |
| **Continuum / "CacheTTL"** (2511.02230; `vllm-continuum` fork "without the estimation") | Pin finished request's KV in GPU for a TTL = argmax over empirical per-tool duration CDF of benefit − memory-time cost; tool-call means 0.9–1.9 s (SWE-Bench/BFCL); evict on expiry; LMCache DRAM/SSD offload optional | **Not tested.** E0 showed TTL-300 identical to LRU on the coding trace; F-3/M2 showed 65–93 % of recompute falls past a 5-min TTL at lab timescales (mass movement only). E2 idle-KV: LRU already frees ¾ of stalled KV; 15–23 % of device byte-seconds retained through stalls | SR (E0, F-3), characterisation only | E0 result, F3 result, fig6 |
| **CacheWise** (2606.16824; code not released despite paper claim; traces repo only, no LICENSE) | Belady-approximating eviction using predicted time-to-next-reuse from tool metadata (TF-IDF+KMeans clusters of tool name/args, per-cluster duration distributions); prefix-aware SJF scheduling; GPU-only in main results, CPU offload variant 1.19× | **Not tested.** Its ceiling is bounded: offline Belady (sampled) gains 8–18 pt hit rate / 35–83 % TTFT over LRU on feasible devices, ≤1.5 pt on infeasible ones | SR, 3 seeds | fig2, §5.2 |
| **CacheScout** (2608.14624; not released) | Online-learned agent-transition graph → survival×recency×size eviction score; prefetch next agent's anchor with a 1-token request; CPU tier via LMCache; AutoGen inter-turn 0.3 s | **Mechanism proxy swept (2026-10-14/15, seed 0, 40 sessions complete, 120 partial).** Score alone keeps 0.6–1.2 pt *fewer* hits than LRU-leaf and is 3–7 % slower on A100/AGX; with local or cross-link tiers the hit rate equals the matched LRU variant in every cell and TTFT is 1–5 % worse; learned JIT prefetch changes 1 of 99 cells. Across the link at 120 sessions it collapses exactly like LRU+demote (3.1 TB, 10⁵–10⁶ s). Control gate N/A: no multi-agent transitions in the trace | SR, proxy (approximation, labelled) | §5b.12, fig14, `cachescout_proxy_v2.csv` |
| **LRU-leaf** (vLLM/SGLang default) | recency | Hit 79→42 %, TTFT 4.3→12.9 s coding→lab_slow on A100 (3 seeds); unchanged at 16× wider arrival window in lab regimes (seed 0); 24–57 % of requests infeasible on 8/4 GB devices | established / seed 0 | fig1, fig5, §5b.7 |

## 2 Problem-characterisation insights and supporting artifacts

| # | Insight | Label | Artifact / config |
|---|---|---|---|
| I1 | Tool-call duration alone halves hit rate and triples TTFT (same trace, same capacity) | SR, 3 seeds; duration-at-fixed-rate part seed 0 | fig1_baseline_regime_v2, baseline_v2.csv; §5b.7 aw sweep |
| I2 | Headroom above LRU grows 8→18 pt with lab timescale on feasible devices; ≤1.5 pt on infeasible devices | SR, 3 seeds | fig2, verdicts_v2.csv |
| I3 | Offload-by-default is link-oblivious (3.1–3.5 TB/run at every link) and collapses under a FIFO link at 120 sessions (10³–10⁴×); magnitude depends on eviction waiting for write-back | SR direction 3 seeds; magnitude MD | fig3_phase_LRU-leaf_demote_edge_gpu_120s_v2, ablation_cost_model_a100_80g_v2.csv |
| I4 | Local spill never crossing the link beats LRU 4–5× in all 120 edge cells; worst 0.6× at 128 GB NVMe | SR 3 seeds; NVMe axis seed 0 | fig9, fig10, candidates_summary_edge_gpu_v2.csv |
| I5 | Whether offload touches the link is working-set ÷ local storage, not session count (40-session set = 1.08 TB) | SR seed 0 | fig10, §5b.8 |
| I6 | Below ~20 edge sessions the device is uncontended (LRU 95–96 %); shipping KV during stalls loses even with one session on per-transfer price alone | SR seed 0 | fig11, §5b.9 |
| I10 | **v3 revision of I6:** on a 1–120-session grid the GPU edge's first eviction is at 4 sessions (A100 64 GB), 2 (AGX 40 GB), 1 (L40S); TTFT is 1.5× by 10 / 4 / 4 and the hit rate sustainably 3 pt down by 15 / 6–10 / 4. The vLLM-profiled L40S budget (27.08 GB vs 32 GB spec) costs 3–5 pt of hits between 4 and 20 sessions. The instrument-data footprint (2.3–6.4 GB DRAM) does not move the GPU edge's line and barely moves local spill; it decides everything on ≤ 8 GB DRAM-serving hosts | SR seed 0 (budget SM; footprint MEAS + assumptions) | fig13, §5b.11, `contention_threshold_v3.csv` |
| I7 | RTT irrelevant (1 vs 14 ms identical); offload break-even at 8–16× measured link; link-crossing policies lose 10⁴–10⁵× on cellular/satellite/business lines | SR seed 0 | fig12, link_speed_v2.csv, docs/14 |
| I8 | Simulator tracks vLLM prefix cache to 0.002 pt (1 session) / 0.03 pt (4 sessions) | **SM** | results/e2/apc_rounds, E1 |
| I9 | Measured constants: 57,344 B/token (Qwen2.5-7B); L40S prefill quadratic (4 % residual); HBM↔DRAM 27 GB/s; campus link 74.7/121 Mb/s 14 ms over VPN; TraceLab p99 tool round 188 s | MEAS | calibration/*.yaml |

## 3 Mechanistic explanations still tentative

- The offload collapse magnitude (eviction waits for write-back; 2 h arrival burst; local moves asynchronous and free; no GPU queueing). Ablation bounds it, serving measurement does not exist.
- "Recency evicts exactly the sessions about to return" (I2's interpretation): inferred from Belady headroom, not from an online policy.
- Idle-KV retained through stalls (15–23 %) as the resource stall-aware policies target: byte-second accounting in the simulator only.
- ~~Whether lab agents accumulate context like coding agents (E3 finding-02: artifact vs real)~~ **Resolved 2026-10-14 (M1):** reading 1 — the executed battery agent accumulates +200 tokens per cycle with a byte-stable prefix (191/191 pairs); labgen's 266-token trace was a prompting artifact.
- Cloud-side load modelled only as spill capacity; prefill placement not expressible.

## 4 Negative results and conditions where the baselines' mechanisms work

- `server_only` (27 GB/s local DRAM): offload 0.55×, stall-offload 0.83/0.20/0.13×, demote-local 0.08× vs LRU — the mechanisms are fine where designed.
- Link ≥ 1 Gb/s symmetric (class A wired LAN): offload-by-default at/near break-even; local spill still 4–5× better.
- ≤ 5 edge sessions: nothing to win for any policy (LRU 95–96 %).
- 1 TB edge NVMe at 40 sessions: offload never touches the link (= local spill).
- Amortised stall-offload on cellular/VSAT links: ≈ LRU (its own rule rarely fires).
- Cost-aware per-block pricing: identical to local spill by default; queues behind itself at ×10 prefill — a negative result that defines component 2's requirement.

## 5 Inconsistencies to fix in the inventory pass (found 2026-10-13)

Duration-at-fixed-rate stated as both established and not; upstream utilisation 36 % vs ~40 %; offload bytes 3.1–3.5 / 3.2 / 3.3 TB; simulated span "~52 h" (v1) vs "154 h" (v2); stall-offload bytes 10→104 TB (60 s) vs 3.2→98 TB (300 s); median chain 1,552 blocks (finding-01) vs 1,387 (`tier_sweep` docstring) vs 88,768 tokens (M1). The experiment log lacks entries for the §5b.7–§5b.10 runs.

## 6 Insight → mechanism → lab behaviour → runner experiment

| Insight | Baseline mechanism/assumption | Plausible lab behaviour | Confirming / falsifying runner experiment |
|---|---|---|---|
| I3, I7 | TokenCake A1: offload target local & cheap | KV of a cycling channel parked on a server across a campus/lab link | **R1** (lead-time test): TokenCake fork with real stall-event durations at 8 and 48 channels; measured TTFT vs LRU at emulated 75 Mb/s and 1 Gb/s |
| I1, I2 | Continuum A2: TTL from seconds-scale tool CDF | Tool CDF has a ~50-min mode (cycle) and 10-min mode (charge step) | **R2**: Continuum fork learns the real per-tool CDF; does its TTL pin through a cycle? measure pinned-KV residency and preemptions under the 8 GB class |
| I2, 1.3 | CacheWise/CacheScout: predicted next reuse from metadata | Next reuse is *known* from the protocol (cycle length, step boundaries) | **R3**: oracle-return-time retention (our approximation) vs recency in simulator replay of the recorded trace; measured upper bound via scripted prefetch in vLLM |
| I6, I5 | A3 single global cache | 48 channels × growing contexts exceed 8/40 GB classes | **R4**: residency/preemption/recompute vs KV budget class with real vLLM |
| E3 finding-02 | all: context accumulates | Per-cycle observation growth tens vs hundreds of tokens | **R5**: measured tokens/round, prefix-reuse depth, context growth vs TraceLab/AgentX statistics (structural check finally run) |
| I3 magnitude | FIFO write-back on critical path | Many channels finishing cycles together (round starts) | **R6**: closed-loop burst: do serving delays shift later arrivals; open- vs closed-loop difference |
| 1.3 | analysis competes with serving | per-cycle feature extraction and early-prediction fit on the edge host | **R7**: TTFT with/without co-located processing |
| I8 | model fidelity | — | **R8**: simulator replay of the recorded trace vs measured TTFT/hit per request, policy ranking, crossover location |

---


## 7. Executed-run rows (SM) — none yet

| Run | What it measured | Status | Artifact |
|---|---|---|---|
| smoke 14031185 (2026-10-13) | vLLM 0.29 on L40S: model 14.32 GiB, 24.1 GB KV = 421,088 tokens, start-up 19 min under degraded scratch | SM (start-up only; 0 requests) | `docs/04-experiment-log.md` 2026-10-13 |
| smoke 14032055 (2026-10-13) | L40S profiled KV budget 27.08 GB (spec sheet said 32 GB); recorder = `/metrics` exactly; Engine server_only reproduces the server's hit rate (86.47 %) and per-request hits (38/38); `apc_sim` misses cross-session system-prompt sharing (92 % within a block); context grows ~165 tokens/cycle; hit TTFT 38–54 ms at 2k tokens | SM (4 channels × 12 cycles, K = 300) | `results/raw/pace/runner/smoke4_14032055/compare.json` |
| smoke5 14033797 (2026-10-14) | with whitespace-free grammar: 49/49 parsed; every gate passes incl. TTFT (81 % within ±10 % on the L40S fit) | SM | `results/raw/pace/runner/smoke5_14033797/compare.json` |
| M1 14033798 (2026-10-14) | A100 80 GB PCIe profiled KV 58.80 GB; 8 channels, 200 requests (agent flagged every channel at cycles 13–43 on ΔQ(V) features — no rule fired); recorder = `/metrics` exactly; cache model 198/200 exact; Engine 94.35 vs 94.32 %; **context +200 tokens/cycle, 1.2 GB per 100-cycle channel; tool calls 44/46/49 min; KV grows 300× faster than the raw stream**; TTFT ratio 1.31 on the L40S fit (A100 fit pending) | SM (truncated campaign) | `bat8_k48_14033798/{compare,workload_m1_14033798}.json`, F1/F2 |
| **M1b 14035925 (2026-10-14)** | 8 ch × 100 cycles on an A100 (profiled 60.71 GB): 802 requests; recorder = `/metrics` exactly; cache model 800/802 exact; Engine 98.20 = 98.20 %; +233 tokens/cycle, 1.35 GB per channel; tool calls 43/45/49 min; **TTFT rises 33 → 85 ms with 5k → 24k cached tokens at constant uncached tokens (≈ 2.6 ms/1k) — the cost model lacks a context-length term**; 58 ungrounded agent flags caught by the review gate | SM | `bat8_k48_14035925/{compare,workload_m1b_14035925}.json`, F1/F2, `calibration/pace_gpu_a100.yaml` |
| **M3 (2026-10-14)** | 48 channels on 27 GB: first eviction at cycle 43 (predicted 42), then 97 → 2 % hits, TTFT 70 ms → 10–40 s, up to 21 queued; 8 GiB: cycle 16 (pred. 13); 8 ch × 8 GiB: cycle 77 (pred. 79); cache model/Engine within a block on 99.2–100 % of rounds through the cliff; `max_num_seqs` irrelevant; rich observations: 2× growth, agent flags/stops | SM (seed 0) | `executed_runs_m3.csv`, F3, F6, log 2026-10-14 |
| M0b 14033242 (2026-10-14) | vendored UniLabOS host runs offline on PACE; four workbench actions SUCCEEDED over REST, 0.5–2 s overhead | MEAS (interface) | `results/raw/pace/unilab_spike_14033242/spike.json` |
