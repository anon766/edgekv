#!/usr/bin/env bash
# Submit the compact 30-cell matrix as five parallel arm workers plus a report job.
# Run from the repo root on a PACE login node. Reuse MATRIX_TAG (or --resume TAG)
# to continue an interrupted campaign; successful cells are detected from run artifacts.
set -euo pipefail
cd "$(dirname "$0")/../../.."

if [ "${1:-}" = --resume ]; then
    [ -n "${2:-}" ] || { echo "usage: $0 --resume MATRIX_TAG" >&2; exit 2; }
    [ -z "${MATRIX_TAG:-}" ] || [ "$MATRIX_TAG" = "$2" ] || { echo "MATRIX_TAG conflicts with --resume tag" >&2; exit 2; }
    MATRIX_TAG=$2
    shift 2
fi
[ "$#" -eq 0 ] || { echo "usage: $0 [--resume MATRIX_TAG]" >&2; exit 2; }

TAG=${MATRIX_TAG:-e6matrix30_$(date +%Y%m%d_%H%M%S)}
JOB_STEM="e6ab30_${TAG:0:32}"
ACCOUNT=${SBATCH_ACCOUNT:-coc}
QOS=${QOS:-coc-ice}
PART=${PART:-ice-gpu}
REPORT_PART=${REPORT_PART:-coc-cpu}
GPU_CONSTRAINT=${GPU_CONSTRAINT:-L40S}
TIME=${TIME:-16:00:00}
SEED=${SEED:-0}
MAXREQ=${MAXREQ:-10}
LINK=${LINK:-lan_40g}
KV=${KV:-8589934592}
CPU_GB=${CPU_GB:-8}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
CALIB=${CALIB:-auto}
VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
HF_HOME=${HF_HOME:-$HOME/scratch/edgekv/hf_home}

if [[ ! "$TIME" =~ ^16:00:00$ ]]; then
    echo "This launcher is configured for the requested 16-hour worker allocation; got TIME=$TIME" >&2
    exit 2
fi
[ -f "$VLLM_ENV/.complete" ] || { echo "vLLM environment missing/incomplete: $VLLM_ENV" >&2; exit 2; }
[ -x "$VLLM_ENV/bin/ninja" ] || { echo "ninja missing from $VLLM_ENV/bin; install it into the vLLM environment first" >&2; exit 2; }

mkdir -p results/raw/pace/runner/snapshots results/raw/pace/ablation_progress
SNAP="$PWD/results/raw/pace/runner/snapshots/${TAG}_src"
LOCK="results/raw/pace/ablation_progress/${TAG}_campaign.env"
CONFIG=$(printf '%s\n' \
    "edgekv_mode=proactive" "seed=$SEED" "maxreq=$MAXREQ" "link=$LINK" "kv=$KV" "cpu_gb=$CPU_GB" \
    "model=$MODEL" "calib=$CALIB" "vllm_env=$VLLM_ENV" "hf_home=$HF_HOME" \
    "account=$ACCOUNT" "qos=$QOS" "partition=$PART" "report_partition=$REPORT_PART" \
    "constraint=$GPU_CONSTRAINT" "time=$TIME")
if [ -f "$LOCK" ]; then
    if [ "$(cat "$LOCK")" != "$CONFIG" ]; then
        echo "Campaign settings differ from $LOCK. Use a new MATRIX_TAG for changed settings." >&2
        diff -u "$LOCK" <(printf '%s\n' "$CONFIG") || true
        exit 2
    fi
    [ -d "$SNAP" ] || { echo "campaign snapshot is missing: $SNAP" >&2; exit 2; }
else
    if [ -e "$SNAP" ]; then
        echo "Snapshot exists but campaign lock is missing: $SNAP; refusing ambiguous resume." >&2
        exit 2
    fi
    mkdir -p "$SNAP"
    cp -r src/. "$SNAP/"
    printf 'git %s (%s) copied %s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
        "$(git branch --show-current 2>/dev/null || echo unknown)" "$(date -Is)" > "$SNAP/SNAPSHOT.txt"
    printf '%s\n' "$CONFIG" > "$LOCK"
fi

if squeue -h -u "$USER" -n "$JOB_STEM" -o '%A' | rg -q . || \
   squeue -h -u "$USER" -n "${JOB_STEM}_rpt" -o '%A' | rg -q .; then
    echo "A worker or report job for tag $TAG is still pending/running. Wait for it before resuming." >&2
    exit 2
fi

export_args="ALL,MATRIX_TAG=$TAG,SEED=$SEED,MAXREQ=$MAXREQ,LINK=$LINK,KV=$KV,CPU_GB=$CPU_GB,MODEL=$MODEL,CALIB=$CALIB,VLLM_ENV=$VLLM_ENV,HF_HOME=$HF_HOME,SRC_SNAPSHOT=$SNAP"
array_out=$(sbatch --parsable --job-name="$JOB_STEM" --account="$ACCOUNT" --qos="$QOS" --partition="$PART" \
    --constraint="$GPU_CONSTRAINT" --array='0-4%5' --gres=gpu:1 --cpus-per-task=8 --mem=160G \
    --time="$TIME" --export="$export_args" scripts/remote/pace/e6_ablation_30_worker.sbatch)
array_id=${array_out%%;*}
report_out=$(sbatch --parsable --job-name="${JOB_STEM}_rpt" --account="$ACCOUNT" --qos="$QOS" --partition="$REPORT_PART" \
    --dependency="afterany:$array_id" \
    --export="ALL,REPORT_EDGEKV_MODE=proactive,PILOT_TAG=$TAG,REPORT_DESIGN=compact30,VLLM_ENV=$VLLM_ENV,HF_HOME=$HF_HOME" \
    scripts/remote/pace/e6_ablation_report.sbatch)
report_id=${report_out%%;*}
echo "matrix_tag=$TAG"
echo "worker_array_job_id=$array_id (5 workers, one arm each, 1 GPU and $TIME per worker)"
echo "report_job_id=$report_id (afterany:$array_id)"
echo "resume with: bash scripts/remote/pace/e6_ablation_30_submit.sh --resume $TAG"
