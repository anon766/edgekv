#!/usr/bin/env bash
# Submit the 30-cell pilot and always schedule a report, even if some GPU cells fail.
# Usage: bash scripts/remote/pace/e6_ablation_pilot.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
TAG=${PILOT_TAG:-e6pilot_$(date +%Y%m%d_%H%M%S)}
CAP=${ARRAY_CAP:-6}
PART=${PART:-ice-gpu,coc-gpu,coe-gpu,pace-gpu}
CONSTRAINT=${CONSTRAINT:-H100\|H200\|A100\|A40\|L40S}; QOS=${QOS:-}
SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-gts-ag117}
REPORT_PART=${REPORT_PART:-coc-cpu}
VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
LINK=${LINK:-lan_40g}; KV=${KV:-8589934592}; CPU_GB=${CPU_GB:-8}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}; CALIB=${CALIB:-auto}

# Freeze the plugin source at submission time so queued cells all run identical code.
SNAP_DIR=${SNAP_DIR:-results/raw/pace/runner/snapshots}
mkdir -p "$SNAP_DIR"
SNAP="$PWD/$SNAP_DIR/${TAG}_src"
if [ ! -d "$SNAP" ]; then
    mkdir -p "$SNAP" && cp -r src/. "$SNAP/"
    printf 'git %s (%s) taken %s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
        "$(git branch --show-current 2>/dev/null || echo unknown)" "$(date -Is)" > "$SNAP/SNAPSHOT.txt"
fi

QOS_ARGS=(); [ -n "$QOS" ] && QOS_ARGS=(--qos="$QOS")
array_out=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --partition="$PART" --constraint="$CONSTRAINT" "${QOS_ARGS[@]}" \
    --array="0-29%$CAP" --export="ALL,PILOT_TAG=$TAG,VLLM_ENV=$VLLM_ENV,LINK=$LINK,KV=$KV,CPU_GB=$CPU_GB,CALIB=$CALIB,MODEL=$MODEL,SRC_SNAPSHOT=$SNAP" \
    scripts/remote/pace/e6_ablation_array.sbatch)
array_id=${array_out%%;*}
report_out=$(sbatch --parsable --account="$SBATCH_ACCOUNT" --partition="$REPORT_PART" "${QOS_ARGS[@]}" \
    --dependency="afterany:$array_id" \
    --export="ALL,REPORT_EDGEKV_MODE=proactive,PILOT_TAG=$TAG" scripts/remote/pace/e6_ablation_report.sbatch)
report_id=${report_out%%;*}
echo "pilot_tag=$TAG"
echo "array_job_id=$array_id (tasks 0-29, max concurrent $CAP)"
echo "report_job_id=$report_id (afterany:$array_id)"
