# E2b rows — cost model v2, produced on PACE 2026-10-11/12

Produced by `scripts/remote/pace/e2b_sweep.sbatch` (one output file per job; job IDs in
`docs/13-progress-2026-10-11.md`). Analyse with

    python -m edgekv.analysis.e2_report --rows results/e2b results/e2b/idle_kv \
        --out experiments/E2-tier-sweep/figures --tag v2 --cost-model v2

| files | what |
|---|---|
| `sweep_e2b-j<JOBID>_seed<N>.jsonl` | main grid: edge_gpu + server_only; rtx3090_24g / jetson_agx_64g / a100_80g; links constrained_10m, campus_wan_phoenix, cloud_wan, lan_1g; 5 regimes; lru_drop, lru_demote, belady, lru_demote_local, lru_cost_aware, stall_offload_300; 40 + 120 sessions; seeds 0–2. 3,120 cells, verified complete |
| `sweep_e2b-so60_seed0.jsonl`, `sweep_e2b-amort_seed0.jsonl` | stall_offload_60; stall_offload_amort (+/- JIT prefetch), a100 + jetson_agx, seed 0 |
| `sweep_e2b-slow3_seed0.jsonl`, `-slow10` | `--edge-prefill-slowdown 3 / 10`, edge_gpu, 120 sessions, seed 0 (UNCALIBRATED factor) |
| `sweep_e2b-kv1.0/0.5/0.25_seed0.jsonl` | `--kv-bytes-scale`, jetson_orin_8g + rtx3090_24g, campus link, seed 0 |
| `sweep_e2b-legacy_seed0.jsonl`, `sweep_e2b-v2unc_seed0.jsonl` | cost-model ablations (`legacy`, `v2_unconstrained`), a100, 120 sessions, edge_gpu |
| `idle_kv/` | lru_drop only, all 4 devices, 3 seeds, with the retained/demand idle-KV metric |
| `corrupt-shared-append/` | quarantined first attempt (see its README); not used |

Every row records its parameters (`cost_model`, `edge_prefill_slowdown`,
`kv_bytes_scale`, `oracle_stalls`, calibration SHAs in `provenance`). Rows from
`idle_kv/` and `-kv1.0` duplicate some main-grid cells with identical values except
the idle-KV columns; `e2_report` de-duplicates (last wins).
