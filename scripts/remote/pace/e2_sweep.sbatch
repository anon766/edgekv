#!/usr/bin/env bash
# E2 tier sweep on a PACE CPU node -- one seed per job (docs/11-handoff-e2-sweep.md).
# Pure discrete-event simulation over the AgentX pickle; no GPU. The grid is
# embarrassingly parallel across cells, so --jobs = cores held minus one.
#
#   sbatch --export=ALL,SEED=0 scripts/remote/pace/e2_sweep.sbatch
#   sbatch --export=ALL,SEED=1 scripts/remote/pace/e2_sweep.sbatch   # etc.
#
# Output: results/e2/sweep_<sha>_seed<SEED>.jsonl (NOT gitignored; commit it).
#
#SBATCH --job-name=edgekv-e2
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-medium,cpu-large,cpu-gnr,cpu-amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
SEED=${SEED:-0}
SESSIONS=${SESSIONS:-40,120}
JOBS=$(( SLURM_CPUS_PER_TASK - 1 ))
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK seed=$SEED sessions=$SESSIONS"
echo "== git $(git rev-parse --short HEAD); load $(cut -d' ' -f1-3 /proc/loadavg)"
t0=$(date +%s)
.venv/bin/python -m edgekv.analysis.tier_sweep --out results/e2 --jobs "$JOBS" \
    --sessions "$SESSIONS" --seed "$SEED"
rc=$?
echo "== $(date -Is) done rc=$rc wall=$(( $(date +%s) - t0 ))s"
ls -la results/e2/ | grep "seed${SEED}"
exit $rc
