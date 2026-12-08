#!/usr/bin/env bash
# Submit the full 64-session LabGen ablation as five independent per-arm workers,
# followed by a report job. Successful cells are skipped when resuming the same tag.
# Run from the repository root on a PACE login node:
#   bash scripts/remote/pace/e6_ablation_64_submit.sh
# Resume:
#   bash scripts/remote/pace/e6_ablation_64_submit.sh --resume MATRIX_TAG
set -euo pipefail
cd "$(dirname "$0")/../../.."

if [ "${1:-}" = --resume ]; then
    [ -n "${2:-}" ] || { echo "usage: $0 [--resume MATRIX_TAG]" >&2; exit 2; }
    [ -z "${MATRIX_TAG:-}" ] || [ "$MATRIX_TAG" = "$2" ] || {
        echo "MATRIX_TAG conflicts with --resume tag" >&2; exit 2;
    }
    MATRIX_TAG=$2
    shift 2
fi
[ "$#" -eq 0 ] || { echo "usage: $0 [--resume MATRIX_TAG]" >&2; exit 2; }

TAG=${MATRIX_TAG:-e6labgen64_$(date +%Y%m%d_%H%M%S)}
JOB_STEM="e6a64_${TAG:0:24}"
ACCOUNT=${SBATCH_ACCOUNT:-coc}
QOS=${QOS:-coc-ice}
PART=${PART:-ice-gpu}
REPORT_PART=${REPORT_PART:-coc-cpu}
GPU_CONSTRAINT=${GPU_CONSTRAINT:-L40S}
TIME=${TIME:-06:00:00}
GPU_WORKERS=${GPU_WORKERS:-4}
SEED=${SEED:-0}
SESSIONS=${SESSIONS:-64}
MAXREQ=${MAXREQ:-10}
MAXSEQS=${MAXSEQS:-64}
LINK=${LINK:-lan_40g}
KV=${KV:-8589934592}
CPU_GB=${CPU_GB:-8}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
CALIB=${CALIB:-auto}
VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
HF_HOME=${HF_HOME:-$HOME/scratch/edgekv/hf_home}
WORKLOAD=${WORKLOAD:-labgen}
LABGEN_TRACE=${LABGEN_TRACE:-$PWD/results/e7/job_6425462_h100/trace.json}
[ "$WORKLOAD" != labgen ] || [ -s "$LABGEN_TRACE" ] || { echo "LabGen trace missing: $LABGEN_TRACE" >&2; exit 2; }

[[ "$TIME" =~ ^[0-9]+:00:00$ ]] || {
    echo "TIME must be a whole number of hours, e.g. 16:00:00; got $TIME" >&2; exit 2;
}
TIME_HOURS=${TIME%%:*}
TIME_LIMIT_S=$((TIME_HOURS * 3600))
[[ "$GPU_WORKERS" =~ ^[1-5]$ ]] || { echo "GPU_WORKERS must be between 1 and 5; got $GPU_WORKERS" >&2; exit 2; }
[ -f "$VLLM_ENV/.complete" ] || { echo "vLLM environment missing/incomplete: $VLLM_ENV" >&2; exit 2; }
[ -x "$VLLM_ENV/bin/ninja" ] || { echo "ninja missing from $VLLM_ENV/bin" >&2; exit 2; }

mkdir -p results/raw/pace/runner/snapshots results/raw/pace/ablation_progress
SNAP="$PWD/results/raw/pace/runner/snapshots/${TAG}_src"
LOCK="results/raw/pace/ablation_progress/${TAG}_session64_campaign.env"
CONFIG=$(printf '%s\n' \
    "design=session64" "workload=$WORKLOAD" "labgen_trace=$LABGEN_TRACE" "gap=lab_mid" \
    "edgekv_mode=proactive" "seed=$SEED" "sessions=$SESSIONS" "maxreq=$MAXREQ" "maxseqs=$MAXSEQS" \
    "outputs=fixed:1+fixed:64" "link=$LINK" "kv=$KV" "cpu_gb=$CPU_GB" \
    "model=$MODEL" "calib=$CALIB" "vllm_env=$VLLM_ENV" "hf_home=$HF_HOME" \
    "account=$ACCOUNT" "qos=$QOS" "partition=$PART" "report_partition=$REPORT_PART" \
    "constraint=$GPU_CONSTRAINT" "time=$TIME")
if [ -f "$LOCK" ]; then
    if [ "$(cat "$LOCK")" != "$CONFIG" ]; then
        echo "Campaign settings differ from $LOCK. Use a new MATRIX_TAG." >&2
        diff -u "$LOCK" <(printf '%s\n' "$CONFIG") || true
        exit 2
    fi
    [ -d "$SNAP" ] || { echo "campaign source snapshot is missing: $SNAP" >&2; exit 2; }
else
    if [ -e "$SNAP" ]; then
        echo "Snapshot exists but campaign lock is missing: $SNAP; use a new MATRIX_TAG." >&2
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
    echo "A worker or report job for $TAG is pending/running. Wait before resuming." >&2
    exit 2
fi

export_args="ALL,MATRIX_TAG=$TAG,SEED=$SEED,SESSIONS=$SESSIONS,MAXREQ=$MAXREQ,MAXSEQS=$MAXSEQS,LINK=$LINK,KV=$KV,CPU_GB=$CPU_GB,MODEL=$MODEL,CALIB=$CALIB,VLLM_ENV=$VLLM_ENV,HF_HOME=$HF_HOME,WORKLOAD=$WORKLOAD,LABGEN_TRACE=$LABGEN_TRACE,SRC_SNAPSHOT=$SNAP,TIME_LIMIT_S=$TIME_LIMIT_S"
array_out=$(sbatch --parsable --job-name="$JOB_STEM" --account="$ACCOUNT" --qos="$QOS" --partition="$PART" \
    --constraint="$GPU_CONSTRAINT" --array="0-4%${GPU_WORKERS}" --gres=gpu:1 --cpus-per-task=4 --mem=160G \
    --time="$TIME" --export="$export_args" scripts/remote/pace/e6_ablation_64_worker.sbatch)
array_id=${array_out%%;*}
report_out=$(sbatch --parsable --job-name="${JOB_STEM}_rpt" --account="$ACCOUNT" --qos="$QOS" --partition="$REPORT_PART" \
    --dependency="afterany:$array_id" \
    --export="ALL,REPORT_EDGEKV_MODE=proactive,PILOT_TAG=$TAG,REPORT_DESIGN=session64,VLLM_ENV=$VLLM_ENV,HF_HOME=$HF_HOME" \
    scripts/remote/pace/e6_ablation_report.sbatch)
report_id=${report_out%%;*}
echo "matrix_tag=$TAG"
echo "worker_array_job_id=$array_id (5 arms, up to $GPU_WORKERS workers/GPUs at once, 1 GPU and 4 CPUs per worker, workload=$WORKLOAD, sessions=$SESSIONS, maxreq=$MAXREQ, maxseqs=$MAXSEQS, time=$TIME)"
echo "report_job_id=$report_id (afterany:$array_id)"
echo "resume with: bash scripts/remote/pace/e6_ablation_64_submit.sh --resume $TAG"
