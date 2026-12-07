#!/usr/bin/env bash
# Run one 64-session AgentX ablation arm on an already allocated interactive GPU.
# Usage: bash scripts/remote/pace/e6_run_arm_interactive.sh ARM_INDEX [MATRIX_TAG]
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"

ARM_INDEX=${1:-}
case "$ARM_INDEX" in
    0) ARM_NAME=lru ;;
    1) ARM_NAME=tiering_lru ;;
    2) ARM_NAME=edgekv_place_stock_fetch ;;
    3) ARM_NAME=edgekv_stock_place_fetch ;;
    4) ARM_NAME=edgekv_proactive ;;
    *) echo "usage: $0 ARM_INDEX [MATRIX_TAG] (arm index must be 0-4)" >&2; exit 2 ;;
esac

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "No SLURM_JOB_ID found. Start this script inside an interactive Slurm GPU allocation." >&2
    exit 2
fi
command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi is unavailable; run on the allocated GPU node." >&2; exit 2; }

EDGEKV_LOCAL_ROOT=${EDGEKV_LOCAL_ROOT:-/tmp/edgekv-${USER}-${SLURM_JOB_ID}}
VLLM_ENV=${VLLM_ENV:-$EDGEKV_LOCAL_ROOT/uv_envs/edgekv-vllm033}
HF_HOME=${HF_HOME:-$EDGEKV_LOCAL_ROOT/hf_home}
MATRIX_TAG=${2:-${MATRIX_TAG:-e6agentx64_${USER}_$(date +%Y%m%d_%H%M%S)}}
SESSIONS=${SESSIONS:-64}
MAXREQ=${MAXREQ:-10}
MAXSEQS=${MAXSEQS:-64}
TIME_LIMIT_S=${TIME_LIMIT_S:-43200}

[ -f "$VLLM_ENV/.complete" ] || { echo "incomplete vLLM environment: $VLLM_ENV; run e6_fresh_account_setup.sh first" >&2; exit 2; }
[ -x "$VLLM_ENV/bin/ninja" ] || { echo "ninja missing from $VLLM_ENV/bin" >&2; exit 2; }
HF_HOME="$HF_HOME" HF_HUB_OFFLINE=1 "$VLLM_ENV/bin/python" -c \
    'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)' \
    >/dev/null 2>&1 || { echo "Qwen model is not cached under HF_HOME=$HF_HOME; run e6_fresh_account_setup.sh first." >&2; exit 2; }

export EDGEKV_LOCAL_ROOT VLLM_ENV HF_HOME MATRIX_TAG SESSIONS MAXREQ MAXSEQS TIME_LIMIT_S
mkdir -p results/raw/pace/ablation_progress
LOG="$ROOT/results/raw/pace/ablation_progress/${MATRIX_TAG}_${ARM_NAME}_interactive.log"

echo "== allocation: job=$SLURM_JOB_ID node=$(hostname) arm=$ARM_NAME ($ARM_INDEX)"
echo "== GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "== sessions=$SESSIONS maxreq=$MAXREQ maxseqs=$MAXSEQS tag=$MATRIX_TAG"
echo "== start in background; log=$LOG"

nohup bash -c '
cd "$1" || exit 1
set +e
SLURM_ARRAY_TASK_ID="$2" bash scripts/remote/pace/e6_ablation_64_worker.sbatch
worker_rc=$?
PILOT_TAG="$MATRIX_TAG" REPORT_DESIGN=session64 bash scripts/remote/pace/e6_ablation_report.sbatch
report_rc=$?
if [ "$worker_rc" -ne 0 ]; then exit "$worker_rc"; else exit "$report_rc"; fi
' _ "$ROOT" "$ARM_INDEX" > "$LOG" 2>&1 < /dev/null &

echo "== background PID $!"
echo "== monitor: tail -f $LOG"
