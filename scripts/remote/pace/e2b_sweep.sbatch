#!/usr/bin/env bash
# E2b: the tier sweep under cost model v2 (2026-10-11) with the mechanism-proxy
# policies. One (device x sessions x seed) slice per job; the runner RESUMES (appends,
# skips cells already in $OUT), so a preempted+requeued job just carries on.
#
#   sbatch --export=ALL,SEED=0,DEVICES=a100_80g,SESSIONS=120 scripts/remote/pace/e2b_sweep.sbatch
#
# NB: sbatch splits --export values on commas, so pass ONE device and ONE session
# count per job, or join several with '+' (every list variable here accepts '+'
# and it is translated to ',' below).
#
#SBATCH --job-name=edgekv-e2b
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-medium,cpu-large,cpu-gnr,cpu-amd,cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
SEED=${SEED:-0}
SESSIONS=${SESSIONS:-40}
DEVICES=${DEVICES:-a100_80g}
TOPOS=${TOPOS:-edge_gpu+server_only}
LINKS=${LINKS:-constrained_10m+campus_wan_phoenix+cloud_wan+lan_1g}
REGIMES=${REGIMES:-coding+lab_fast+lab_mid+lab_slow+lab_mixed}
POLICIES=${POLICIES:-lru_drop+lru_demote+belady+lru_demote_local+lru_cost_aware+stall_offload_300}
COST_MODEL=${COST_MODEL:-v2}
SLOWDOWN=${SLOWDOWN:-1.0}
KVSCALE=${KVSCALE:-1.0}
NVME=${NVME:-1e12}                               # edge NVMe bytes (assumed, swept)
SHBM=${SHBM:-64e9}                               # server HBM for this edge's spill (busy-cloud proxy)
SDRAM=${SDRAM:-512e9}                            # server DRAM for this edge's spill
OUT=${OUT:-results/e2b}
# ONE OUTPUT FILE PER JOB. Appends from several nodes to one file are NOT atomic on
# /storage/project (2026-10-11: 49 corrupt lines and spliced-but-parseable rows from
# three jobs sharing a seed file). The resume logic globs every sweep_*_seed<N>*.jsonl.
TAG=${TAG:-e2b}-j${SLURM_JOB_ID}
EXTRA=${EXTRA:-}
JOBS=$(( SLURM_CPUS_PER_TASK - 1 ))
tr_() { echo "$1" | tr '+' ','; }
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK"
echo "== seed=$SEED sessions=$SESSIONS devices=$DEVICES topos=$TOPOS links=$LINKS policies=$POLICIES cost_model=$COST_MODEL slowdown=$SLOWDOWN kvscale=$KVSCALE nvme=$NVME shbm=$SHBM sdram=$SDRAM out=$OUT tag=$TAG extra=$EXTRA"
echo "== git $(git rev-parse --short HEAD) branch $(git branch --show-current); load $(cut -d' ' -f1-3 /proc/loadavg)"
t0=$(date +%s)
.venv/bin/python -m edgekv.analysis.tier_sweep --out "$OUT" --out-tag "$TAG" --jobs "$JOBS" \
    --sessions "$(tr_ "$SESSIONS")" --seed "$SEED" --topologies "$(tr_ "$TOPOS")" --devices "$(tr_ "$DEVICES")" \
    --links "$(tr_ "$LINKS")" --regimes "$(tr_ "$REGIMES")" --policies "$(tr_ "$POLICIES")" \
    --cost-model "$COST_MODEL" --edge-prefill-slowdown "$SLOWDOWN" --kv-bytes-scale "$KVSCALE" --edge-nvme-bytes "$NVME" --server-hbm-bytes "$SHBM" --server-dram-bytes "$SDRAM" $EXTRA
rc=$?
echo "== $(date -Is) done rc=$rc wall=$(( $(date +%s) - t0 ))s"
wc -l "$OUT"/sweep_*_seed"${SEED}".jsonl 2>/dev/null
exit $rc
