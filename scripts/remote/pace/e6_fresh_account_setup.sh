#!/usr/bin/env bash
# Prepare a fresh PACE account for the 64-session AgentX ablation.
# Run from a cloned edgekv repository. Inside an allocation, all large files go
# under that node's /tmp so the environment and model avoid scratch quota.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"

if [ -n "${SLURM_JOB_ID:-}" ]; then
    EDGEKV_LOCAL_ROOT=${EDGEKV_LOCAL_ROOT:-/tmp/edgekv-${USER}-${SLURM_JOB_ID}}
else
    EDGEKV_LOCAL_ROOT=${EDGEKV_LOCAL_ROOT:-$HOME/scratch/edgekv}
fi
VLLM_ENV=${VLLM_ENV:-$EDGEKV_LOCAL_ROOT/uv_envs/edgekv-vllm033}
ENV=$VLLM_ENV
UV_CACHE_DIR=${UV_CACHE_DIR:-$EDGEKV_LOCAL_ROOT/uv_cache}
HF_HOME=${HF_HOME:-$EDGEKV_LOCAL_ROOT/hf_home}
BUILD_ACCOUNT=${BUILD_ACCOUNT:-coc}
BUILD_QOS=${BUILD_QOS:-coc-ice}
BUILD_PARTITION=${BUILD_PARTITION:-ice-cpu}
BUILD_MODE=${BUILD_MODE:-auto} # auto: inline in an allocation, otherwise submit a CPU job

mkdir -p "$(dirname "$VLLM_ENV")" "$UV_CACHE_DIR" "$HF_HOME" results/raw/pace
export EDGEKV_LOCAL_ROOT VLLM_ENV ENV UV_CACHE_DIR HF_HOME
echo "== local root: $EDGEKV_LOCAL_ROOT"
echo "== vLLM environment: $VLLM_ENV"
echo "== uv package cache: $UV_CACHE_DIR"
echo "== Hugging Face cache: $HF_HOME"

if [ ! -x "${HOME}/.local/bin/uv" ] && ! command -v uv >/dev/null 2>&1; then
    echo "uv is not on PATH. Install/load uv for this account, then rerun." >&2
    exit 2
fi

if [ ! -f "$VLLM_ENV/.complete" ]; then
    case "$BUILD_MODE" in
        auto)
            if [ -n "${SLURM_JOB_ID:-}" ]; then
                BUILD_MODE=inline
            else
                BUILD_MODE=queued
            fi
            ;;
        inline|queued) ;;
        *) echo "BUILD_MODE must be auto, inline, or queued" >&2; exit 2 ;;
    esac

    if [ "$BUILD_MODE" = inline ]; then
        if [ -z "${SLURM_JOB_ID:-}" ]; then
            echo "BUILD_MODE=inline requires an active Slurm allocation." >&2
            exit 2
        fi
        echo "== building vLLM 0.33 inside current allocation $SLURM_JOB_ID: $VLLM_ENV"
        sacct -n -X -j "$SLURM_JOB_ID" --format=ReqMem,AllocTRES 2>/dev/null || true
        SLURM_SUBMIT_DIR="$ROOT" bash scripts/remote/pace/build_env_vllm033.sbatch
    else
        echo "== submitting vLLM 0.33 environment build: $VLLM_ENV"
        BUILD_JOB=$(sbatch --parsable --account="$BUILD_ACCOUNT" --qos="$BUILD_QOS" \
            --partition="$BUILD_PARTITION" --cpus-per-task=1 \
            --export="ALL,ENV=$VLLM_ENV,UV_CACHE_DIR=$UV_CACHE_DIR" \
            scripts/remote/pace/build_env_vllm033.sbatch)
        BUILD_JOB=${BUILD_JOB%%;*}
        echo "== build job $BUILD_JOB; waiting"
        while squeue -h -j "$BUILD_JOB" | grep -q .; do
            sleep 30
        done
        sleep 3
        if [ ! -f "$VLLM_ENV/.complete" ]; then
            echo "vLLM build did not create $VLLM_ENV/.complete. Slurm output:" >&2
            tail -n 100 "results/raw/pace/slurm-${BUILD_JOB}.out" 2>/dev/null || true
            sacct -j "$BUILD_JOB" --format=JobID,State,ExitCode,Elapsed || true
            exit 1
        fi
    fi
else
    echo "== using complete vLLM environment $VLLM_ENV"
fi

if [ ! -x "$VLLM_ENV/bin/ninja" ]; then
    echo "ninja is missing from $VLLM_ENV/bin; the environment build may be incomplete." >&2
    exit 1
fi

echo "== checking model cache at $HF_HOME"
if HF_HOME="$HF_HOME" HF_HUB_OFFLINE=1 "$VLLM_ENV/bin/python" -c \
    'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)' \
    >/dev/null 2>&1; then
    echo "== Qwen/Qwen2.5-7B-Instruct is already cached"
else
    echo "== downloading Qwen/Qwen2.5-7B-Instruct to $HF_HOME"
    HF_HOME="$HF_HOME" HF_HUB_OFFLINE=0 "$VLLM_ENV/bin/python" -c \
        'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen2.5-7B-Instruct"))'
fi

AGENTX_DIR="$ROOT/third_party/agentic-kv-cache"
if [ ! -f "$AGENTX_DIR/data/agentx.pkl" ]; then
    if [ ! -f "$AGENTX_DIR/fetch_data.sh" ]; then
        echo "== initializing AgentX trace submodule"
        git -c url."https://github.com/".insteadOf=git@github.com: \
            submodule update --init third_party/agentic-kv-cache
    fi
    if [ ! -f "$AGENTX_DIR/fetch_data.sh" ]; then
        echo "AgentX trace fetch script is missing: $AGENTX_DIR/fetch_data.sh" >&2
        exit 1
    fi
    echo "== fetching and preparing AgentX trace (may download about 1.1 GB)"
    (cd "$AGENTX_DIR" && ./fetch_data.sh)
    if [ ! -f "$AGENTX_DIR/data/agentx.pkl" ]; then
        echo "AgentX trace preparation finished without creating data/agentx.pkl" >&2
        exit 1
    fi
else
    echo "== AgentX trace is already prepared: $AGENTX_DIR/data/agentx.pkl"
fi

echo "== setup complete"
echo "VLLM_ENV=$VLLM_ENV"
echo "HF_HOME=$HF_HOME"
echo "AGENTX_TRACE=$AGENTX_DIR/data/agentx.pkl"
