# E2 tier-sweep rows — produced on PACE Phoenix, 2026-09-30

**The deliverable:** `sweep_7495112_seed{0,1,2}.jsonl`, one JSON row per cell, **1,080
cells per seed** (3 topologies × 4 devices × 5 regimes × 3 policies × 2 session counts,
× 4 links for the two edge topologies; `server_only` once per device/regime/policy/
sessions). Verified: every seed has exactly the expected cell set, none missing, none
extra. Run `scripts/remote/pace/e2_merge.py` on the pieces below to regenerate them.

Rows carry `git_sha` values 4bc5483, 34b49d7, 8be9dae and 7495112 because commits
landed (docs, scripts, the labgen branch) while the jobs ran. **The simulator is
byte-identical across all of them**: `git diff --stat ca50692 <sha> -- src/edgekv/sim
src/edgekv/analysis/tier_sweep.py src/edgekv/traces calibration` is empty for each.
The filename sha is the one the last jobs ran at.

## How they were produced

`scripts/remote/pace/e2_sweep.sbatch`, 24-core `cpu-small` nodes, `embers` QOS, one
seed per job — then split by topology and device after the first attempt was
preempted. Per-cell cost on these nodes: `lru_drop` 34 s / 140 s, `belady` 36 s /
160 s, `lru_demote` **246 s / 2,100 s** at 40 / 120 sessions. A full seed is ~116
core-hours; the whole grid was 348 core-hours.

| directory | what | why it exists |
|---|---|---|
| `main_partial/` | the first three jobs' rows (server_only complete, edge_gpu 228/480) | preempted at 1 h 55 min; copied out before the requeue could overwrite |
| `edge_gpu/` | edge_gpu by device, per seed; `*.preempted-before-<job>` are earlier attempts' files moved aside | the job script renames any existing output before running |
| `edge_cpu/` | edge_cpu, all devices then A100 remainders | two of the three full-topology jobs were preempted with 444 and 399 of 480 done |
| `apc_rounds/` | the E1 gate's per-round vLLM logs (unrelated to the sweep; see its README) | they existed only on PACE |

Preemption struck four times in the day. Nothing was lost, twice by luck: a Linux
rename keeps the earlier writer's handle, so a later job moving a *live* file aside
gave each job its own file. The durable fix is a resume mode in `tier_sweep.py`
(append, skip cells already present); until then, split runs small.

## Two things the row set makes visible without analysis

Recorded here as observations, not findings — `docs/11-handoff-e2-sweep.md` asks for
the analysis to be a separate step.

- **Seed spread is real.** Across the 270 feasible-device cells at 120 sessions the
  hit-rate range over three seeds has median 0.67 pt, p90 2.1 pt, max 2.4 pt — well
  above the 0.1-pt detectability floor, so one seed is not enough and three is thin.
- **Link bandwidth barely moves `lru_demote`'s TTFT** (2.39 s at 100 Mb/s vs 2.42 s
  at 10 Mb/s, edge_cpu, feasible devices, 120 sessions). A 10× change in the link
  producing a 1% change in latency is worth checking against the cost model before
  it is read as a result: either cross-link transfers are rare in these cells or
  the link is not being charged where expected.
