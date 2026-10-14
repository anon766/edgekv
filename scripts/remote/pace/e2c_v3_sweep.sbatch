#!/usr/bin/env bash
# E2c: analytical model v3 -- the contention threshold with the data-stream footprint
# (docs/17-runner-plan.md M2b; experiments/E2-tier-sweep/result.md 5b.11). Session counts
# 1..120 for one device and one footprint per job; resume-safe (one output file per job).
#
#   sbatch --export=ALL,DEVICE=a100_80g,FOOTPRINT=battery_measured scripts/remote/pace/e2c_v3_sweep.sbatch
#
# FOOTPRINT=none reproduces the v2 model on the same grid (the control). Lists use '+'.
#
#SBATCH --job-name=edgekv-e2c
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-medium,cpu-large,cpu-gnr,cpu-amd,cpu-small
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
DEVICE=${DEVICE:-a100_80g}
FOOTPRINT=${FOOTPRINT:-none}
BUDGET=${BUDGET:-spec}                                  # spec | vllm (needs calibration/vllm_kv_budget.yaml)
SESSIONS=${SESSIONS:-1+2+3+4+5+6+8+10+12+15+20+25+30+40+60+80+120}
TOPOS=${TOPOS:-edge_gpu+edge_cpu}
LINKS=${LINKS:-campus_wan_phoenix}
REGIMES=${REGIMES:-lab_mid+lab_slow}
POLICIES=${POLICIES:-lru_drop+lru_demote_local}
OUT=${OUT:-results/e2c}
TAG=${TAG:-e2c-v3-${FOOTPRINT}-${BUDGET}}-j${SLURM_JOB_ID}
EXTRA=${EXTRA:-}
JOBS=$(( SLURM_CPUS_PER_TASK - 1 ))
tr_() { echo "$1" | tr '+' ','; }
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK"
echo "== seed=$SEED device=$DEVICE footprint=$FOOTPRINT budget=$BUDGET sessions=$SESSIONS topos=$TOPOS links=$LINKS regimes=$REGIMES policies=$POLICIES out=$OUT tag=$TAG extra=$EXTRA"
echo "== git $(git rev-parse --short HEAD) branch $(git branch --show-current)"
t0=$(date +%s)
.venv/bin/python -m edgekv.analysis.tier_sweep --out "$OUT" --out-tag "$TAG" --jobs "$JOBS" \
    --sessions "$(tr_ "$SESSIONS")" --seed "$SEED" --topologies "$(tr_ "$TOPOS")" --devices "$DEVICE" \
    --links "$(tr_ "$LINKS")" --regimes "$(tr_ "$REGIMES")" --policies "$(tr_ "$POLICIES")" \
    --cost-model v2 --data-footprint "$FOOTPRINT" --device-kv-budget-from "$BUDGET" $EXTRA
rc=$?
echo "== $(date -Is) done rc=$rc wall=$(( $(date +%s) - t0 ))s"
wc -l "$OUT"/sweep_*_seed"${SEED}".jsonl 2>/dev/null | tail -1
exit $rc
