#!/usr/bin/env bash
# Submit the 10-hour single-GPU factorial run and its afterany report job.
# Run on a PACE login node from the repository root:
#   bash scripts/remote/pace/e6_ablation_matrix_submit.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
TAG=${MATRIX_TAG:-e6matrix_$(date +%Y%m%d_%H%M%S)}
PARTITION=${PARTITION:-gpu-h100,gpu-a100,gpu-h200,gpu-l40s}
CONSTRAINT=${CONSTRAINT:-H100\|A100\|H200\|L40S}
QOS=${QOS:-embers}
TIME=${TIME:-08:00:00}
SEED=${SEED:-0}
if [ "$TIME" = "10:00:00" ] && [ "$QOS" != inferno ]; then
    echo "PACE embers is capped at 8 hours. A 10-hour job requires QOS=inferno (charged); set that explicitly to submit." >&2
    exit 2
fi

mkdir -p results/raw/pace/runner/snapshots
SNAP="$PWD/results/raw/pace/runner/snapshots/${TAG}_src"
mkdir -p "$SNAP" && cp -r src/. "$SNAP/"
printf 'git %s (%s) copied %s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
    "$(git branch --show-current 2>/dev/null || echo unknown)" "$(date -Is)" > "$SNAP/SNAPSHOT.txt"

gpu_out=$(sbatch --parsable --partition="$PARTITION" --constraint="$CONSTRAINT" --qos="$QOS" \
    --time="$TIME" --export="ALL,MATRIX_TAG=$TAG,SEEDS=$SEED,SRC_SNAPSHOT=$SNAP" \
    scripts/remote/pace/e6_ablation_matrix.sbatch)
gpu_id=${gpu_out%%;*}
report_out=$(sbatch --parsable --dependency="afterany:$gpu_id" \
    --export="ALL,PILOT_TAG=$TAG" scripts/remote/pace/e6_ablation_report.sbatch)
report_id=${report_out%%;*}
echo "matrix_tag=$TAG"
echo "gpu_job_id=$gpu_id (partition=$PARTITION, qos=$QOS, time=$TIME, seed=$SEED)"
echo "report_job_id=$report_id (afterany:$gpu_id)"
