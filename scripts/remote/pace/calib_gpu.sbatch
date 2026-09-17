#!/usr/bin/env bash
# E1 GPU calibration on PACE Phoenix: hbm_bench -> kv_bench -> prefill_bench, one GPU.
# Writes calibration/pace_gpu.yaml (merged per section) and a restartable progress
# file, so a preemption on `embers` loses at most one prefill size.
#
#   sbatch scripts/remote/pace/calib_gpu.sbatch                # from the repo root
#   sbatch --partition=gpu-h100 scripts/remote/pace/calib_gpu.sbatch
#
#SBATCH --job-name=edgekv-calib
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"

source scripts/remote/pace/env.sh
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
OUT=calibration/pace_gpu.yaml
PROG=results/raw/pace/prefill_progress_${MODEL//\//_}.json

echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) partition $SLURM_JOB_PARTITION"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"

echo "== hbm_bench"
$PY -m edgekv.calib.hbm_bench --mb 1024 --reps 7 --out "$OUT"

echo "== kv_bench"
$PY -m edgekv.calib.kv_bench --model "$MODEL" --out "$OUT"

echo "== prefill_bench"
$PY -m edgekv.calib.prefill_bench --model "$MODEL" --reps 5 --progress "$PROG" --out "$OUT"

echo "== $(date -Is) done"
