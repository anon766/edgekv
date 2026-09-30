#!/usr/bin/env bash
# E2 prep on a compute node: bootstrap, check.sh (includes the ~6 min F-2 bridge
# test), verify data, and the 6-cell smoke test. Exits non-zero on any failure, so
# sweep jobs chained with --dependency=afterok never start on a broken tree.
#
#   P=$(sbatch --parsable scripts/remote/pace/e2_prep.sbatch)
#   for s in 0 1 2; do sbatch --dependency=afterok:$P --export=ALL,SEED=$s scripts/remote/pace/e2_sweep.sbatch; done
#
#SBATCH --job-name=edgekv-e2prep
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-small,cpu-medium,cpu-large,cpu-gnr,cpu-amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION; git $(git rev-parse --short HEAD); load $(cut -d' ' -f1 /proc/loadavg)"
export UV_CACHE_DIR=/storage/scratch1/7/avandevoorde3/uv_cache
echo "== bootstrap";   ./scripts/bootstrap.sh 2>&1 | tail -5            || exit 1
echo "== check.sh";    ./scripts/check.sh 2>&1 | tail -20; [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "check.sh FAILED"; exit 1; }
echo "== smoke test (6 cells)"
t0=$(date +%s)
.venv/bin/python -m edgekv.analysis.tier_sweep --dry-run --devices a100_80g --regimes coding \
    --links campus_wan_phoenix --policies lru_drop --out results/raw/pace/e2_smoke --jobs 7 || exit 1
.venv/bin/python -m edgekv.analysis.tier_sweep --devices a100_80g --regimes coding \
    --links campus_wan_phoenix --policies lru_drop --sessions 40 --seed 0 \
    --out results/raw/pace/e2_smoke --jobs 7 || exit 1
echo "== smoke wall $(( $(date +%s) - t0 ))s"
echo "== $(date -Is) PREP OK"
