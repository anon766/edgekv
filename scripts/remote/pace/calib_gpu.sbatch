#!/usr/bin/env bash
# ONLY=ttft runs just the TTFT-vs-context bench (2026-10-14).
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
#SBATCH --constraint="H100|H200|A100|L40S"   # PACE silently appends gpu-v100 to the partition list; V100 (sm70) cannot run vLLM 0.29
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
rc=0
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"

source scripts/remote/pace/env.sh
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
OUT=${OUT:-calibration/pace_gpu.yaml}            # one file per GPU class: OUT=calibration/pace_gpu_a100.yaml
PROG=${PROG:-results/raw/pace/prefill_progress_${MODEL//\//_}_$(basename "$OUT" .yaml).json}

echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) partition $SLURM_JOB_PARTITION"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"

ONLY=${ONLY:-}
if [ "$ONLY" = ttft ]; then $PY -m edgekv.calib.ttft_context_bench --model "$MODEL" --out "$OUT"; exit $?; fi
echo "== hbm_bench"
$PY -m edgekv.calib.hbm_bench --mb 1024 --reps 7 --out "$OUT" || rc=1

echo "== kv_bench"
$PY -m edgekv.calib.kv_bench --model "$MODEL" --out "$OUT" || rc=1

echo "== ttft_context_bench"
$PY -m edgekv.calib.ttft_context_bench --model "$MODEL" --out "$OUT" || rc=1
echo "== prefill_bench"
$PY -m edgekv.calib.prefill_bench --model "$MODEL" --reps 5 --progress "$PROG" --out "$OUT" || rc=1

echo "== $(date -Is) done rc=$rc"
exit $rc
