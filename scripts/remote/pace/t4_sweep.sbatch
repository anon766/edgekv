#!/usr/bin/env bash
# T4 (2026-10-16): throughput vs tool-call timescale. server_only on an A100 (the papers'
# home hardware), the load axis is the session count, and the GPU is a FIFO queue over the
# Engine's per-request prefill work (sim/gpu_queue.py). One job per (regime x session
# ladder slice); the runner RESUMES (appends, skips cells already in $OUT), so a
# preempted+requeued job carries on.
#
#   sbatch --export=ALL,REGIMES=coding,SESSIONS=30+60+120+240 scripts/remote/pace/t4_sweep.sbatch
#   sbatch --export=ALL,REGIMES=lab_slow,SESSIONS=1572,JOBS=3 --mem=180G scripts/remote/pace/t4_sweep.sbatch
#
# MEMORY: a loaded AgentX session is ~14 MB of block-id tuples (120 sessions = 1.7 GB RSS,
# 2026-10-16), so a 1572-session cell needs ~25 GB before the engine's own structures.
# Size JOBS to --mem: 23 workers up to 240 sessions, 8 at 393-786, 3 at 1572, 1 at 3144.
#
# NB: sbatch splits --export values on commas; join lists with '+'.
#
#SBATCH --job-name=edgekv-t4
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-medium,cpu-large,cpu-gnr,cpu-amd,cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
SEED=${SEED:-0}
SESSIONS=${SESSIONS:-30+60+120+240}
DEVICES=${DEVICES:-a100_80g}
REGIMES=${REGIMES:-coding+lab_fast+lab_mid+lab_slow}
POLICIES=${POLICIES:-nocache+lru_drop+belady}
GPU_MODEL=${GPU_MODEL:-fifo}
GPU_CALIB=${GPU_CALIB:-pace_gpu_a100}
SHBM=${SHBM:-64e9}                               # 1e15 = the infinite-memory ceiling cells
OUT=${OUT:-results/t4}
TAG=${TAG:-t4}-j${SLURM_JOB_ID}
JOBS=${JOBS:-$(( SLURM_CPUS_PER_TASK - 1 ))}
EXTRA=${EXTRA:-}
tr_() { echo "$1" | tr '+' ','; }
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK mem=${SLURM_MEM_PER_NODE:-?}"
echo "== seed=$SEED sessions=$SESSIONS devices=$DEVICES regimes=$REGIMES policies=$POLICIES gpu_model=$GPU_MODEL gpu_calib=$GPU_CALIB shbm=$SHBM out=$OUT tag=$TAG jobs=$JOBS extra=$EXTRA"
echo "== git $(git rev-parse --short HEAD) branch $(git branch --show-current); load $(cut -d' ' -f1-3 /proc/loadavg)"
t0=$(date +%s)
EDGEKV_ROOT=$PWD PYTHONUNBUFFERED=1 .venv/bin/python -m edgekv.analysis.tier_sweep --out "$OUT" --out-tag "$TAG" --jobs "$JOBS" \
    --sessions "$(tr_ "$SESSIONS")" --seed "$SEED" --topologies server_only --devices "$(tr_ "$DEVICES")" \
    --regimes "$(tr_ "$REGIMES")" --policies "$(tr_ "$POLICIES")" \
    --cost-model v2 --server-hbm-bytes "$SHBM" --gpu-model "$GPU_MODEL" --gpu-calib "$GPU_CALIB" $EXTRA
rc=$?
echo "== $(date -Is) done rc=$rc wall=$(( $(date +%s) - t0 ))s"
wc -l "$OUT"/sweep_*_seed"${SEED}".jsonl 2>/dev/null
exit $rc
