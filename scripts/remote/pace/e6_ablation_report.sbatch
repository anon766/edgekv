#!/usr/bin/env bash
# CPU report job, submitted automatically after the pilot array (including failed cells).
#SBATCH --job-name=e6-ablate-report
#SBATCH --account=gts-ag117
#SBATCH --partition=ice-cpu,coc-cpu,pace-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=results/raw/pace/slurm-report-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
export VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
source scripts/remote/pace/env.sh
TAG=${PILOT_TAG:?PILOT_TAG is required}
REPORT_DESIGN=${REPORT_DESIGN:-auto}
OUT=${REPORT_DIR:-results/e6_ablation/$TAG}
GLOB="results/raw/pace/runner/${TAG}_*"
mkdir -p "$OUT"
echo "== report tag=$TAG runs=$GLOB output=$OUT"
EDGEKV_ROOT=$PWD PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  PYTHONUNBUFFERED=1 "$PY" -m edgekv.analysis.e6_ablation_figs --runs-glob "$GLOB" --out "$OUT" --design "$REPORT_DESIGN"
echo "== report written: $OUT"
