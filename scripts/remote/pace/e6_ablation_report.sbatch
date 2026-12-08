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
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
if [ -d "$PWD/src/edgekv" ]; then
    REPO_ROOT=$PWD
elif [ -n "${EDGEKV_ROOT:-}" ] && [ -d "$EDGEKV_ROOT/src/edgekv" ]; then
    REPO_ROOT=$EDGEKV_ROOT
elif [ -d "$SCRIPT_ROOT/src/edgekv" ]; then
    REPO_ROOT=$SCRIPT_ROOT
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/src/edgekv" ]; then
    REPO_ROOT=$SLURM_SUBMIT_DIR
else
    echo "Could not locate EdgeKV repo (cwd=$PWD script=$SCRIPT_ROOT submit=${SLURM_SUBMIT_DIR:-unset})" >&2
    exit 2
fi
cd "$REPO_ROOT"
export VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
source scripts/remote/pace/env.sh
TAG=${PILOT_TAG:?PILOT_TAG is required}
REPORT_DESIGN=${REPORT_DESIGN:-auto}
OUT=${REPORT_DIR:-results/e6_ablation/$TAG}
GLOB="results/raw/pace/runner/${TAG}_*"
set -- --design "$REPORT_DESIGN"
if [[ -n "${REPORT_EDGEKV_MODE:-}" ]]; then
    set -- "$@" --edgekv-mode "$REPORT_EDGEKV_MODE"
fi
mkdir -p "$OUT"
echo "== report tag=$TAG runs=$GLOB output=$OUT"
EDGEKV_ROOT=$PWD PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  PYTHONUNBUFFERED=1 "$PY" -m edgekv.analysis.e6_ablation_figs --runs-glob "$GLOB" --out "$OUT" "$@"
echo "== report written: $OUT"
