#!/usr/bin/env bash
# E5 (2026-10-28): when should KV offload happen when 3-8 sessions share a congestible link?
# Closed-loop engine (sim/closed_loop.py) over small session sets x arrival schedules x timing
# rules (analysis/offload_timing.py). The runner RESUMES (appends rows, skips cells already in
# $OUT/rows_*.jsonl), so a preempted+requeued job carries on.
#
#   sbatch --export=ALL,SET=core scripts/remote/pace/e5_offload_timing.sbatch
#   sbatch --export=ALL,SET=expand scripts/remote/pace/e5_offload_timing.sbatch
#   sbatch --export=ALL,MODE=search,SEARCH="--sessions 3 --schedule sim --max-req 3" scripts/remote/pace/e5_offload_timing.sbatch
#
# NB: sbatch splits --export values on commas; keep SEARCH free of them.
#
#SBATCH --job-name=edgekv-e5
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-medium,cpu-large,cpu-gnr,cpu-amd,cpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
MODE=${MODE:-grid}
SET=${SET:-core}
OUT=${OUT:-results/e5}
TAG=${TAG:-e5${SET}}-j${SLURM_JOB_ID}
JOBS=${JOBS:-$(( SLURM_CPUS_PER_TASK - 1 ))}
SEARCH=${SEARCH:-}
EXTRA=${EXTRA:-}
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK mem=${SLURM_MEM_PER_NODE:-?}"
echo "== mode=$MODE set=$SET out=$OUT tag=$TAG jobs=$JOBS search='$SEARCH' extra='$EXTRA'"
echo "== git $(git rev-parse --short HEAD) branch $(git branch --show-current)"
t0=$(date +%s)
if [ "$MODE" = "search" ]; then
    EDGEKV_ROOT=$PWD PYTHONUNBUFFERED=1 .venv/bin/python -m edgekv.analysis.offload_timing search --out "$OUT" --jobs "$JOBS" $SEARCH $EXTRA
else
    EDGEKV_ROOT=$PWD PYTHONUNBUFFERED=1 .venv/bin/python -m edgekv.analysis.offload_timing grid --set "$SET" --out "$OUT" --tag "$TAG" --jobs "$JOBS" $EXTRA
fi
rc=$?
echo "== $(date -Is) done rc=$rc wall=$(( $(date +%s) - t0 ))s"
wc -l "$OUT"/rows_*.jsonl 2>/dev/null
exit $rc
