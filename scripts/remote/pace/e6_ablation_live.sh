#!/usr/bin/env bash
# Build/check the vLLM environment, ensure the model is cached, then run a live smoke
# test or the full serial matrix on an interactive PACE GPU allocation.
#
# Usage:
#   bash scripts/remote/pace/e6_ablation_live.sh          # build if needed + 2-cell smoke
#   bash scripts/remote/pace/e6_ablation_live.sh --matrix # build if needed + full matrix
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO_ROOT"

MODE=${1:---smoke}
case "$MODE" in
    smoke|--smoke) MODE=smoke ;;
    matrix|--matrix) MODE=matrix ;;
    *) echo "usage: $0 [--smoke|--matrix]" >&2; exit 2 ;;
esac

BASE=${EDGEKV_BASE:-$HOME/scratch/edgekv}
SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-coc}
QOS=${QOS:-coc-ice}
CPU_PART=${CPU_PART:-coc-cpu}
GPU_PART=${GPU_PART:-ice-gpu}
GPU_CONSTRAINT=${GPU_CONSTRAINT:-H100|H200|A100-80GB|A100-40GB|A40|L40S}
GPU_CPUS=${GPU_CPUS:-2}
GPU_MEM=${GPU_MEM:-40G}
VLLM_ENV=${VLLM_ENV:-$BASE/uv_envs/edgekv-vllm033}
UV_CACHE_DIR=${UV_CACHE_DIR:-$BASE/uv_cache}
HF_HOME=${HF_HOME:-$BASE/hf_home}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
LINK=${LINK:-lan_40g}
KV=${KV:-8589934592}
CPU_GB=${CPU_GB:-8}
RUN_TAG=${RUN_TAG:-e6${MODE}_$(date +%Y%m%d_%H%M%S)}
BUILD_TIME=${BUILD_TIME:-01:30:00}
GPU_TIME=${GPU_TIME:-$([ "$MODE" = matrix ] && echo 10:00:00 || echo 02:00:00)}

for tool in sbatch srun squeue sacct; do
    command -v "$tool" >/dev/null || { echo "required PACE command not found: $tool" >&2; exit 2; }
done
mkdir -p "$BASE" "$UV_CACHE_DIR" "$(dirname "$VLLM_ENV")" "$HF_HOME" results/raw/pace
[ -w "$BASE" ] && [ -w "$UV_CACHE_DIR" ] && [ -w "$(dirname "$VLLM_ENV")" ] || {
    echo "PACE scratch is not writable: $BASE" >&2; exit 2;
}

export EDGEKV_PACE_SCRATCH="$HOME/scratch"
export HF_HOME VLLM_ENV MODEL LINK KV CPU_GB UV_CACHE_DIR

if [ ! -f "$VLLM_ENV/.complete" ]; then
    [ -x "$HOME/.local/bin/uv" ] || command -v uv >/dev/null || {
        echo "uv is missing; install uv in $HOME/.local/bin before building vLLM" >&2; exit 2;
    }
    echo "== submitting vLLM 0.33 build: env=$VLLM_ENV cache=$UV_CACHE_DIR"
    BUILD_JOB=$(sbatch --parsable --chdir="$REPO_ROOT" --account="$SBATCH_ACCOUNT" \
        --qos="$QOS" --partition="$CPU_PART" \
        --export="ALL,ENV=$VLLM_ENV,UV_CACHE_DIR=$UV_CACHE_DIR" \
        scripts/remote/pace/build_env_vllm033.sbatch)
    BUILD_JOB=${BUILD_JOB%%;*}
    echo "== build job $BUILD_JOB; waiting for completion"
    while squeue -h -j "$BUILD_JOB" | grep -q .; do sleep 15; done
    BUILD_STATE=$(sacct -n -X -j "$BUILD_JOB" --format=State | awk 'NF {print $1; exit}')
    if [[ "$BUILD_STATE" != COMPLETED* ]] || [ ! -f "$VLLM_ENV/.complete" ]; then
        echo "vLLM build failed (state=${BUILD_STATE:-unknown}); log: results/raw/pace/slurm-$BUILD_JOB.out" >&2
        tail -80 "results/raw/pace/slurm-$BUILD_JOB.out" 2>/dev/null || true
        exit 1
    fi
    echo "== vLLM environment built"
else
    echo "== using existing vLLM environment $VLLM_ENV"
fi

# FlashInfer builds its sampling kernels on first vLLM startup and invokes `ninja` from PATH.
if [ ! -x "$VLLM_ENV/bin/ninja" ]; then
    UV_BIN=$(command -v uv || true)
    [ -n "$UV_BIN" ] || [ ! -x "$HOME/.local/bin/uv" ] || UV_BIN="$HOME/.local/bin/uv"
    [ -n "$UV_BIN" ] || { echo "uv is needed to add ninja to $VLLM_ENV" >&2; exit 2; }
    echo "== installing ninja into existing vLLM environment"
    "$UV_BIN" pip install --python "$VLLM_ENV/bin/python" ninja
fi

# Fetch the public model into the user's scratch cache on the login node if it is not cached.
if ! HF_HOME="$HF_HOME" HF_HUB_OFFLINE=1 "$VLLM_ENV/bin/python" -c \
    'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["MODEL"], local_files_only=True)' \
    >/dev/null 2>&1; then
    echo "== downloading $MODEL into $HF_HOME (first run only)"
    HF_HOME="$HF_HOME" HF_HUB_OFFLINE=0 "$VLLM_ENV/bin/python" -c \
        'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["MODEL"])'
fi

export HF_HUB_OFFLINE=1
export PATH="$VLLM_ENV/bin:$PATH"
export REPO_ROOT RUN_TAG MODE GPU_TIME GPU_CONSTRAINT GPU_PART GPU_CPUS GPU_MEM SBATCH_ACCOUNT QOS
export BASE VLLM_ENV HF_HOME MODEL LINK KV CPU_GB
echo "== requesting $GPU_PART GPU allocation ($GPU_TIME), mode=$MODE tag=$RUN_TAG"
srun --account="$SBATCH_ACCOUNT" --qos="$QOS" --partition="$GPU_PART" \
    --gres=gpu:1 --constraint="$GPU_CONSTRAINT" --cpus-per-task="$GPU_CPUS" --mem="$GPU_MEM" \
    --time="$GPU_TIME" --export=ALL bash -s <<'GPU_JOB_SCRIPT'
set -uo pipefail
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1 VLLM_ENABLE_V1_MULTIPROCESSING=1
export EDGEKV_PACE_SCRATCH="$HOME/scratch" HF_HOME HF_HUB_OFFLINE VLLM_ENV
rc=0

if [ "$MODE" = smoke ]; then
    echo "== live smoke: LRU baseline, then full EdgeKV; 2 sessions, 1 request, 1 output token"
    for arm in lru edgekv_proactive; do
        echo "== starting smoke arm=$arm"
        if ! ARM="$arm" REGIME=lab_mid SESSIONS=2 MAXREQ=1 MAXTOK=fixed:1 \
            LINK="$LINK" KV="$KV" CPU_GB="$CPU_GB" KV_TIER=remote KV_SERVER=local \
            CALIB=auto NAME="${RUN_TAG}_${arm}" \
            bash scripts/remote/pace/edgekv_vllm.sbatch; then
            rc=1
            break
        fi
    done
else
    echo "== running full serial 75-cell matrix on this GPU"
    if ! MATRIX_TAG="$RUN_TAG" VLLM_ENV="$VLLM_ENV" TIME_LIMIT_S=36000 \
        bash scripts/remote/pace/e6_ablation_matrix.sbatch; then
        rc=1
    fi
fi

OUT="results/e6_ablation/$RUN_TAG"
mkdir -p "$OUT"
echo "== generating report in $OUT"
if ! EDGEKV_ROOT="$REPO_ROOT" PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$VLLM_ENV/bin/python" -m edgekv.analysis.e6_ablation_figs \
    --runs-glob "results/raw/pace/runner/${RUN_TAG}_*" --out "$OUT" --edgekv-mode proactive; then
    rc=1
fi
echo "== run data: results/raw/pace/runner/${RUN_TAG}_*"
echo "== report: $OUT"
exit "$rc"
GPU_JOB_SCRIPT
