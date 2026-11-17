# E6 — EdgeKV as an in-process vLLM plugin: first draft and smoke tests

**Status: first grid run (2026-11-10 → 11-14); `result.md` draft 1 written 2026-11-15, §5.2 revised 2026-11-16.** The
`sim` half and the K4 cells are valid; 10 `stagger600` link cells lost their server tier to an embers preemption at
+1 h and await a rerun (result.md §7). Validation cell 15709394 (lazy 40g, fix (f)) reproduced the grid and traced
lazy mode's misses to prefix holes from an eviction-loop cap (fix (g)). The (f)+(g) reruns: proactive 15719911
replicates the grid; lazy 15719910/15732713 close the holes (lazy (g) = 0.187 / 0.474 s; the first cell's TTFT
shift was its node); defects (i)/(j)/(k) in the verdict lifecycle are logged, not fixed. This README is the pre-registration: what exists, what the smoke must show, and what the grid will
compare. Every run is in `docs/04-experiment-log.md` under "E6".

## What this is

The Phase II design — offline-calibrated cost tables B(n), R(n), U(n), F(n); at tool-call start record the declared
return and retain / offload / drop; under memory pressure evict the chunk whose session returns latest, writing it
back only if the loaded round trip beats re-prefill; fetch it back just in time at `t_return − F(n)` — implemented on a
real vLLM (0.33.0) as an out-of-tree offloading spec, without a fork:

| Design box | Where it lives |
|---|---|
| Offline calibration → lookup tables | `src/edgekv/vllm_ext/costs.py` (`CostTables`) over `calibration/pace_gpu*.yaml` + `link_profiles.yaml`; dumped per run as `cost_table.json` |
| Tool call starts: record `t_r = t + d` | `simdrive.py` sends `kv_transfer_params.declared_duration_s`; `sessions.py` keeps `t_return` |
| Retain / offload / drop at stall start | `gates.stall_decision` ← `sim/policies/timing.py::PressureAware(cheapest)`, launch bypass |
| Pressure: latest declared next need | `policy.py::DeclaredNeedCachePolicy` ← `sim/policies/predicted_reuse.py` |
| Server copy valid → release; else write back lazily or drop | `manager.py::_maintain_headroom` + `gates.victim_action` ← `PredictedReuseDemote(cost_aware)` |
| JIT timer `max(now, t_r − F)`; fetch if eligible and admitted | `manager.py::_arm_jit/_fire_timers` + `gates.jit_time/fetch_allowed` ← `PrefetchKnownReturn` |
| Tool returns: resident KV, fetch or recompute | `manager.py::on_new_request` (empty `TierFilter` = recompute when loaded F ≥ R) |
| The link | `link_tier.py::LinkShapedFsTier` (files on node-local disk; completion at the calibrated link's rate, one queue per direction + RTT; `linkproxy.Shaper`) |

Tiers on one PACE GPU node: GPU prefix cache (vLLM's LRU; `--kv-cache-memory-bytes` = the edge budget) → CPU staging
(vLLM's CPU offload tier, `cpu_bytes_to_use`, our eviction policy) → "server" (the link tier). vLLM's own GPU eviction
order is unchanged in this draft (follow-up: `vllm.general_plugins` patch of `BlockPool`).

## Arms (`scripts/remote/pace/edgekv_vllm.sbatch`, `ARM=`)

`lru` stock vLLM · `cpu_lru` native CPU offload, LRU · `tiering_lru` vLLM tiering spec, write-through to the link tier
(= lru_demote across the link) · `edgekv_lazy` · `edgekv_proactive`. Same workload and `kv_transfer_params` to every
arm; only the server flags differ.

## Workload

`simdrive --workload agentx --pool similar` = E5's pool (session prefixes of 10 requests, 20–60k peak tokens), retimed
to `lab_mid` (2–20 min tools), closed loop per session with the tool gap slept ÷K and DECLARED to the server as
`gap/K` (error-free form). Prompts: each AgentX 64-token hash → the same 64 seeded token ids (`vllm_ext/prompts.py`), so
prefix sharing is exact; decode is `--max-tokens fixed:1` (decoded tokens never re-enter the chain). Battery recordings
(`--workload battery`, real Qwen ids) are the second input.

## Smoke (pre-registered checks, job 15408195 edgekv_lazy + 15408196 lru; smoke2 15416255 and smoke3 15431391 (fix (d), lan_40g, H200 tables) in the log — earlier submissions 15378372/15378381 (cancelled unrun) and 15387598/15387599 (snapshot path bug) in the log; 6 sessions × 6 requests, 10 GbE link, 8 GiB GPU KV, 8 GiB staging, K=1)

1. `server.log` shows `Loading out-of-tree offloading spec`, `Created secondary tier #0 (LinkShapedFsTier)` and the EdgeKV
   manager line; the server serves all 36 requests without error.
2. `decisions.jsonl` has `writeback` (lazy write-back under pressure) and `job_done` events; `link_counters.json`
   shows bytes up > 0.
3. At least one `jit_fired` whose download completes before the session's return; that return's
   `server_cached_prompt_tokens` ≥ its `expected_prefix_tokens` − 64 (one partial chunk).
4. Return-TTFT p50 of `edgekv_lazy` ≤ that of `lru` on the same workload (the point of keeping KV); if not, the
   decisions log says why (drops because R < loaded U+F at these sizes is a legitimate outcome, not a bug).
5. Engine idle-spin while a JIT timer is armed: CPU time of the engine-core process over the run (from the Slurm
   epilogue `cput`) — recorded, not gated.

## First grid (after the smoke)

5 arms × links {lan_10g, lan_25g, lan_40g, lan_100g} × schedule {sim, stagger600}, 8 sessions, seed 0,
`fixed:1`, K=1 (+ one K=4 cell per edgekv arm, labelled `link_scaled_by_K`), all pinned to one GPU class (H200,
`CALIB=auto` → `pace_gpu_h200_vllm033`). Table: `python -B -m edgekv.analysis.simdrive_report table
results/raw/pace/runner/ekv_*`; gate agreement: `... gates <run>`.
Link axis revised 2026-11-10 (log entry of that date): the pre-registered set was {campus_wan_phoenix, campus_x16,
lan_1g, lan_10g}, chosen for an edge-class GPU. The grid runs on an H200, which recomputes 38k tokens in 1.4 s, so on
every link ≤ 10 GbE the cost tables say "recompute" and all four would behave identically (everything drops). lan_10g
is kept as that control; lan_25g puts the preserve boundary inside the session-size range; lan_40g/lan_100g are the
regimes where write-back pays. E5's claim transfers as: write-back pays only when the link's loaded round trip beats
recompute on *this* GPU — the boundary moves with GPU class (~1 GbE Jetson/RTX, ~10 GbE L40S, ~25 GbE H200), and the
grid must show the real system on the right side of it in every cell.

## Known limitations of the draft (to carry into result.md §7)

- GPU eviction order is vLLM's LRU; the declared-need order governs the staging tier only.
- The server tier is local disk with emulated link timing: bandwidth, RTT and queueing, no loss/jitter.
- Synthetic prompts: decoded tokens never match the next prompt (`fixed:1` bounds it to one token); the final partial
  64-token chunk is never offloaded (≤ 63 tokens re-prefilled per return).
- Time compression K > 1 scales the link but not prefill (`link_scaled_by_K`); draft runs are K=1.
- Declared durations are exact (error-free form); declaration error is a T4-style sensitivity, not run here.
