# Takeaway figures (2026-10-14)

Two figures per takeaway of the Phase-I write-up, regenerated from the existing E2/E2b sweep
rows (`results/e2b`, cost model v2, seed 0), the F3 gap analysis and the calibration files by
`python -m edgekv.analysis.takeaway_figs`. Nothing was re-simulated. Each `.csv` holds exactly
the numbers in its `.png`.

| takeaway | figure | what it shows |
|---|---|---|
| 1. moving KV is not always cheaper than recomputing once a network is in the path | `T1a` | per-transfer physics: unloaded fetch time vs measured prefill time against context length, for host DRAM, 10 GbE, 1 Gb/s, 500 Mb/s, the measured campus link, cellular and VSAT |
| | `T1a_survey` | the same physics with **only measured or surveyed speeds** (no assumed profiles): our campus-VPN and host-DRAM measurements, Xu et al. and Mutter & Shannigrahi campus-vs-DMZ measurements, Ookla medians, Starlink studies, UNOLS vessel trial, McMurdo; bands = published ranges |
| | `T1c` | the crossover itself: break-even bandwidth B*(n) = KV bytes ÷ prefill time vs context, for the measured L40S/A100 fits and 3×/10×/30× slower edge GPUs, with the surveyed paths overlaid; right panel = the prefill slowdown each path needs to break even at 24k and 88.8k tokens |
| | `T1d_crossover_{l40s,a100,edge3x,edge10x,edge30x}` | one figure per GPU: that GPU's recompute curve against each surveyed path's fetch time, every crossing between 2k and 131k tokens marked and tabulated (`T1d_crossover_per_gpu.csv`) |
| | `slide_crossover_edge10x` (.png/.svg) | slide version of the 10× figure: white background, no shading, 50k–500k tokens, only campus VPN, untuned campus host, US fixed broadband and the 1 Gb/s DMZ reference |
| | `T1b` | system outcome: offload / stall-offload / cost-aware mean TTFT ÷ LRU-leaf across the whole link axis at 120 sessions (A100 and AGX), with the no-link datacenter point |
| 2. the link is shared by all sessions (even when private); combined transfers overwhelm it at low session counts | `T2a` | one request's waiting time for the stall-offload policy at the campus link as sessions go 1 → 120: own fetch vs queue behind other transfers; 68 % queueing at ONE session |
| | `T2a_{umass_campus,umass_dmz}` | the two UMass→MGHPCC paths of Xu et al. (job 14073011): the campus path behaves like ours; the 9.4 Gb/s Science-DMZ path is the first where stall-offload never queues and beats LRU-leaf from 20 sessions |
| | `T2a_{lan1g,business,starlink,cellular,vsat}` | the same decomposition over the 1 Gb/s LAN and the four survey-class links (sessions 1–20 from job 14072788) |
| | `T2a_…_noself` | (2026-10-20) the campus T2a with the session's SELF-interference removed: own-queue and own-upload waits subtracted from the stall-offload TTFT and left out of the shares (optimistic bound; the replay is open-loop). Self-wait is the whole queue at 1 session, 73 % at 2, a third at 5–10, 12–17 % at 40–120; removing it leaves the policy 10³–10⁴× LRU-leaf from 5 sessions up. Needed the own-vs-other split, whose attribution was quadratic and had never completed a cell (fixed `eee125c`) |
| | `T2b` | the link as a resource: worst queue backlog (hours) and offered load ÷ window capacity vs sessions; stall-offload saturates from 1 session, plain offload from 10 sessions with 128 GB NVMe or 120 with 1 TB |
| 3. short retention timers expire before experiments finish; step counts do not distinguish a quick instrument action from hours of synthesis | `T3a` | share of recomputed tokens by gap bucket per regime vs the prior systems' timers (2 s, 60 s, 300 s); 65–93 % past a 5-min timer in lab regimes |
| | `T3b` | "one step" spans 0.1 s … 4 h across sources (papers, TraceLab measured, lab regimes, executed battery cycle); the same trace in each regime keeps 17,622 requests while span and stalled-KV byte-hours grow 25× and 22× |
| 4. retention policies that misjudge the timescale lose their throughput (insight C; 2026-10-16, `results/t4`, `throughput_figs.py`) | `T4a_capacity` | **throughput capacity** = requests ÷ GPU-busy seconds, i.e. the rate at which a policy's prefill work keeps one A100 100 % busy, at 120 and 393 resident sessions, per regime: no-cache floor, LRU-leaf, Belady, infinite-memory ceiling, and the mechanism proxies pin-TTL (2 s / 300 s / learned p90) and predicted-reuse (remaining time from the session's gap history; declared duration). GPU time per request = recompute of the missed tokens (A100 fit) + the measured context term for cached tokens. LRU-leaf falls 0.21 → 0.08 req/s coding → lab_mid at 120 sessions (2.6×); the five-minute pin costs 37 % of LRU's capacity already in coding and ≈ LRU in lab_mid; the learned TTL (15 s coding, 1,047 s lab_mid) blocks 15 % / 41 % of inserts on pinned memory |
| | `T4c` | what the proxies misjudge at 120 sessions: share of pinned memory-time that expired before the session returned (pin-TTL 2 s: 72 % coding, 100 % lab_mid); predicted ÷ actual time-to-return for the history predictor (geometric-mean factor 3.0 coding, 2.2 lab_mid; it still reaches 1.17× / 1.04× LRU's capacity); the declared-duration arm is exact and reaches 0.29 / 0.12 req/s. The first predicted-reuse proxy (EWMA keyed on return time) never evicted an overdue session and is superseded (2026-10-19 log entry) |
| | `T4a_capacity_…_declared_s8-32_gruvbox`, `…_declared_vs_known_s8-32_gruvbox`, `T4e_declared_noise_diag` | (2026-10-20) the declared-duration arm with **synthetic** declaration error (95 % of lab gaps ±10 %, 5 % ±20–50 %, uniform; coding exact; three error seeds, seed mean with min–max band) as one extra line on the 8/16/32-session figure: it keeps 90–97 % of the exact arm's gain over LRU at 16 and 32 sessions (0.7–2.4 % capacity lost); the exposure is the overdue step at the declared return (a −10 % declaration evicts the session in its last tenth; 3.4 % capacity at 32 sessions, lab_slow), +10 % is free. §5b.14 |
| | `T4a_peak`, `T4b` | **peak sustainable load** (largest achieved request rate with p95 TTFT incl. GPU queue wait ≤ 10 s; 2 s / 30 s in the CSV) and the load curves behind it. Read only from rows with a ≥ 48 h session-start window (`sweep_t4st-*`, embers, overnight 2026-10-16/17): with E2's 2 h window every session starts inside two hours, the GPU runs at 100 % for the first day and idles for days, and the knee measures that burst rather than the policy. Result: under a 10 s SLO the lab regimes sustain no load with any finite-memory policy (unloaded p95 TTFT is already 37–75 s) and 0.12–0.14 req/s with infinite memory; in coding LRU 0.036, Belady 0.047, declared-duration 0.034 req/s — the knee separates regimes, the capacity figure separates policies |

Context axes of the T1 figures run to 1M tokens; beyond 131k the prefill fit is extrapolated past its measured range and the region is shaded. Workload markers (AgentX median, battery agent) are deliberately left off.

Caveats carried from E2: lab regimes are literature-derived log-normals; links other than the
campus profile and host DRAM are assumed or survey classes; the Engine has no GPU queueing
(T4 adds one as a post-pass over per-request records: one FIFO GPU, prefill only, decode and
batching not modelled, arrivals closed-loop per session); seed 0 only (E2's 3-seed spread is
0.7 pt median). T4's baselines are mechanism proxies of Continuum and CacheWise, not
reimplementations: AgentX carries no tool names, so the predicted-reuse proxy predicts from
a session's own gap history, which is weaker than CacheWise's metadata clusters. Three-policy
slide versions (`*_belady_continuum_cachewise_*`) are regenerated by `scripts/remote/pace/t4_figs.sh`.

T4 is regenerated with `EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src .venv/bin/python -m
edgekv.analysis.throughput_figs --rows results/t4` (run it on a compute node).

**E5 (2026-10-28, closed loop):** `experiments/E5-offload-timing/figures/` — `E5a` arms vs session count (added delay,
makespan, demand queueing, peak queued bytes), `E5b` congestion-vs-objective frontier, `E5c` annotated timelines,
`E5e` launch schedules, `E5_tables.md` every number. Regenerated with `python -m edgekv.analysis.offload_timing_report`
and `… offload_timing_figs --rows results/e5` (compute node). Takeaway: on the measured link no offload timing beats
retention; offloading pays only when reload < recompute (×8 link, or ×10 slower prefill with a staggered launch).
