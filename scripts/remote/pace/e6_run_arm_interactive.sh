#!/usr/bin/env bash
# Run one or more LabGen ablation arms sequentially on an interactive GPU.
# Usage: bash scripts/remote/pace/e6_run_arm_interactive.sh ARM_INDEX [ARM_INDEX ...] [MATRIX_TAG] [--throughput-only]
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"

if [ "$#" -eq 0 ]; then
    echo "usage: $0 ARM_INDEX [ARM_INDEX ...] [MATRIX_TAG] (arm indexes: 0-4)" >&2
    exit 2
fi
ARM_INDEXES=()
TAG_ARG=
for arg in "$@"; do
    case "$arg" in
        --throughput-only)
            RUN_TTFT=0
            RUN_THROUGHPUT=1
            ;;
        0|1|2|3|4)
            [ -z "$TAG_ARG" ] || { echo "arm indexes must come before MATRIX_TAG" >&2; exit 2; }
            ARM_INDEXES+=("$arg")
            ;;
        *)
            [ -z "$TAG_ARG" ] || { echo "only one MATRIX_TAG may be supplied" >&2; exit 2; }
            TAG_ARG=$arg
            ;;
    esac
done
[ "${#ARM_INDEXES[@]}" -gt 0 ] || { echo "provide at least one arm index from 0 to 4" >&2; exit 2; }
RUN_TTFT=${RUN_TTFT:-1}
RUN_THROUGHPUT=${RUN_THROUGHPUT:-1}

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "No SLURM_JOB_ID found. Start this script inside an interactive Slurm GPU allocation." >&2
    exit 2
fi
command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi is unavailable; run on the allocated GPU node." >&2; exit 2; }

EDGEKV_LOCAL_ROOT=${EDGEKV_LOCAL_ROOT:-/tmp/edgekv-${USER}-${SLURM_JOB_ID}}
VLLM_ENV=${VLLM_ENV:-$EDGEKV_LOCAL_ROOT/uv_envs/edgekv-vllm033}
HF_HOME=${HF_HOME:-$EDGEKV_LOCAL_ROOT/hf_home}
WORKLOAD=${WORKLOAD:-labgen}
LABGEN_TRACE=${LABGEN_TRACE:-$ROOT/results/e7/job_6425462_h100/trace.json}
SESSIONS=${SESSIONS:-64}
MAXREQ=${MAXREQ:-10}
MAXSEQS=${MAXSEQS:-$SESSIONS}
K=${K:-1}
MATRIX_TAG=${TAG_ARG:-${MATRIX_TAG:-e6${WORKLOAD}${SESSIONS}_${USER}_$(date +%Y%m%d_%H%M%S)}}
TIME_LIMIT_S=${TIME_LIMIT_S:-43200}

[ -f "$VLLM_ENV/.complete" ] || { echo "incomplete vLLM environment: $VLLM_ENV; run e6_fresh_account_setup.sh first" >&2; exit 2; }
[ -x "$VLLM_ENV/bin/ninja" ] || { echo "ninja missing from $VLLM_ENV/bin" >&2; exit 2; }
[ "$WORKLOAD" != labgen ] || [ -s "$LABGEN_TRACE" ] || { echo "LabGen trace missing: $LABGEN_TRACE" >&2; exit 2; }
HF_HOME="$HF_HOME" HF_HUB_OFFLINE=1 "$VLLM_ENV/bin/python" -c \
    'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)' \
    >/dev/null 2>&1 || { echo "Qwen model is not cached under HF_HOME=$HF_HOME; run e6_fresh_account_setup.sh first." >&2; exit 2; }

export EDGEKV_LOCAL_ROOT VLLM_ENV HF_HOME MATRIX_TAG SESSIONS MAXREQ MAXSEQS K TIME_LIMIT_S RUN_TTFT RUN_THROUGHPUT WORKLOAD LABGEN_TRACE
mkdir -p results/raw/pace/ablation_progress
LOG="$ROOT/results/raw/pace/ablation_progress/${MATRIX_TAG}_interactive.log"
ARM_NAMES=(lru tiering_lru edgekv_place_stock_fetch edgekv_stock_place_fetch edgekv_proactive)
ARM_LABELS=()
for arm_index in "${ARM_INDEXES[@]}"; do ARM_LABELS+=("${ARM_NAMES[$arm_index]}"); done

echo "== allocation: job=$SLURM_JOB_ID node=$(hostname) arms=${ARM_INDEXES[*]} (${ARM_LABELS[*]})"
echo "== GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "== workload=$WORKLOAD trace=$LABGEN_TRACE sessions=$SESSIONS maxreq=$MAXREQ maxseqs=$MAXSEQS K=$K tag=$MATRIX_TAG ttft=$RUN_TTFT throughput=$RUN_THROUGHPUT"
echo "== run arms sequentially in background; report once at the end; log=$LOG"

nohup bash -c '
cd "$1" || exit 1
set +e
tag=$2
shift 2
worker_failed=0
for arm_index in "$@"; do
    echo "== starting arm $arm_index at $(date -Is)"
    SLURM_SUBMIT_DIR="$PWD" SLURM_ARRAY_TASK_ID="$arm_index" bash scripts/remote/pace/e6_ablation_64_worker.sbatch
    worker_rc=$?
    echo "== finished arm $arm_index at $(date -Is), rc=$worker_rc"
    [ "$worker_rc" -eq 0 ] || worker_failed=1
done
echo "== generating report for tag=$tag"
REPORT_EDGEKV_MODE=proactive PILOT_TAG="$tag" REPORT_DESIGN=session bash scripts/remote/pace/e6_ablation_report.sbatch
report_rc=$?
if [ "$worker_failed" -ne 0 ]; then exit 1; else exit "$report_rc"; fi
' _ "$ROOT" "$MATRIX_TAG" "${ARM_INDEXES[@]}" > "$LOG" 2>&1 < /dev/null &

echo "== background PID $!"
echo "== monitor: tail -f $LOG"
