#!/usr/bin/env bash
# Submit the 10-hour single-GPU factorial run and its afterany report job.
# Run on a PACE login node from the repository root:
#   bash scripts/remote/pace/e6_ablation_matrix_submit.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
TAG=${MATRIX_TAG:-e6matrix_$(date +%Y%m%d_%H%M%S)}
PARTITION=${PARTITION:-${PART:-ice-gpu,coc-gpu,coe-gpu,pace-gpu}}
CONSTRAINT=${CONSTRAINT:-H100\|H200\|A100\|A40\|L40S}
QOS=${QOS:-}
SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-gts-ag117}
REPORT_PART=${REPORT_PART:-coc-cpu}
TIME=${TIME:-10:00:00}
SEED=${SEED:-0}
VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}

mkdir -p results/raw/pace/runner/snapshots
SNAP="$PWD/results/raw/pace/runner/snapshots/${TAG}_src"
mkdir -p "$SNAP" && cp -r src/. "$SNAP/"
printf 'git %s (%s) copied %s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    "$(git branch --show-current 2>/dev/null || echo unknown)" "$(date -Is)" > "$SNAP/SNAPSHOT.txt"

QOS_ARGS=(); [ -n "$QOS" ] && QOS_ARGS=(--qos="$QOS")
gpu_out=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --partition="$PARTITION" --constraint="$CONSTRAINT" "${QOS_ARGS[@]}" \
    --time="$TIME" --export="ALL,MATRIX_TAG=$TAG,SEEDS=$SEED,SRC_SNAPSHOT=$SNAP,VLLM_ENV=$VLLM_ENV" \
    scripts/remote/pace/e6_ablation_matrix.sbatch)
gpu_id=${gpu_out%%;*}
report_out=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --partition="$REPORT_PART" "${QOS_ARGS[@]}" \
    --dependency="afterany:$gpu_id" \
    --export="ALL,REPORT_EDGEKV_MODE=proactive,PILOT_TAG=$TAG,VLLM_ENV=$VLLM_ENV" scripts/remote/pace/e6_ablation_report.sbatch)
report_id=${report_out%%;*}
echo "matrix_tag=$TAG"
echo "gpu_job_id=$gpu_id (partition=$PARTITION, qos=$QOS, time=$TIME, seed=$SEED)"
echo "report_job_id=$report_id (partition=$REPORT_PART, afterany:$gpu_id)"
