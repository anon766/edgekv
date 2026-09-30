#!/usr/bin/env bash
# E2 tier sweep on a PACE CPU node -- one seed per job (docs/11-handoff-e2-sweep.md).
# Pure discrete-event simulation over the AgentX pickle; no GPU. The grid is
# embarrassingly parallel across cells, so --jobs = cores held minus one.
#
#   sbatch --export=ALL,SEED=0 scripts/remote/pace/e2_sweep.sbatch
#   sbatch --export=ALL,SEED=1 scripts/remote/pace/e2_sweep.sbatch   # etc.
#
# Output: $OUT/sweep_<sha>_seed<SEED>.jsonl (NOT gitignored; commit it).
# Measured on cpu-small nodes: lru_demote takes ~35 min per cell at 120 sessions, so a
# full seed is ~6 h on 23 workers. Split by topology across jobs (TOPOS=, OUT=) and
# pass --time=06:00:00 on the sbatch line; embers allows 8 h and admins alone can
# extend a submitted job.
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
TOPOS=${TOPOS:-server_only,edge_gpu,edge_cpu}   # subset to split a seed across jobs
DEVICES=${DEVICES:-jetson_orin_8g,rtx3090_24g,jetson_agx_64g,a100_80g}   # ONE device per job via --export: sbatch splits --export values on commas
OUT=${OUT:-results/e2}                          # separate dir per subset: same filename per seed
JOBS=$(( SLURM_CPUS_PER_TASK - 1 ))
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION cpus=$SLURM_CPUS_PER_TASK seed=$SEED sessions=$SESSIONS topologies=$TOPOS out=$OUT"
echo "== git $(git rev-parse --short HEAD); load $(cut -d' ' -f1-3 /proc/loadavg)"
# The runner opens its output with "w" and has no resume. A requeued (preempted) job
# would wipe the rows the first attempt wrote, so move any existing file aside first;
# e2_merge.py picks up every sweep_*_seed<N>*.jsonl in a directory. (Lost 3 x 1.9 h of
# rows to exactly this on 2026-09-30 before the backup was taken by hand.)
for f in "$OUT"/sweep_*_seed"${SEED}".jsonl; do
    [ -f "$f" ] && mv "$f" "$f.preempted-before-$SLURM_JOB_ID" && echo "== kept previous attempt as $f.preempted-before-$SLURM_JOB_ID"
done
t0=$(date +%s)
.venv/bin/python -m edgekv.analysis.tier_sweep --out "$OUT" --jobs "$JOBS" \
    --sessions "$SESSIONS" --seed "$SEED" --topologies "$TOPOS" --devices "$DEVICES"
rc=$?
echo "== $(date -Is) done rc=$rc wall=$(( $(date +%s) - t0 ))s"
ls -la "$OUT"/ | grep "seed${SEED}"
exit $rc
