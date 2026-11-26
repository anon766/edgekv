#!/usr/bin/env bash
# Milestone 0 of the EdgeKV-on-vLLM draft (2026-11-09): a second uv env on a RECENT vLLM.
# The pinned env (uv_envs/edgekv-vllm) is vllm 0.29.0 (2026-09-09); the plugin is written against
# 0.33.0 (2026-11-02), whose out-of-tree offloading hooks edgekv.vllm_ext.apicheck asserts.
# The env is only marked .complete when apicheck passes, so env.sh/the sbatch files cannot pick
# up a half-built or API-drifted env.
#
#   sbatch scripts/remote/pace/build_env_vllm033.sbatch                 # from the repo root
#   sbatch --export=ALL,VLLM_VERSION=0.32.0 scripts/remote/pace/build_env_vllm033.sbatch   # fallback
#
#SBATCH --job-name=edgekv-env033
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-small
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
VLLM_VERSION=${VLLM_VERSION:-0.33.0}
ENV=${ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
UV_CACHE_DIR=${UV_CACHE_DIR:-$HOME/scratch/edgekv/uv_cache}
export UV_CACHE_DIR
export PATH=$HOME/.local/bin:$PATH
export EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname): vllm==$VLLM_VERSION -> $ENV"
t0=$(date +%s)
rm -f "$ENV/.complete"
if [ ! -x "$ENV/bin/python" ]; then
    uv venv --python 3.12.8 "$ENV" || { echo "uv venv failed"; exit 1; }
fi
uv pip install --python "$ENV/bin/python" "vllm==$VLLM_VERSION" pyyaml numpy httpx matplotlib huggingface_hub ninja || { echo "uv pip install failed"; exit 1; }
echo "== installed in $(( $(date +%s) - t0 )) s"
"$ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
"$ENV/bin/python" -m pip freeze 2>/dev/null > "$ENV/freeze.txt" || "$ENV/bin/python" -m uv pip freeze > "$ENV/freeze.txt" 2>/dev/null || uv pip freeze --python "$ENV/bin/python" > "$ENV/freeze.txt"
echo "== apicheck"
if "$ENV/bin/python" -m edgekv.vllm_ext.apicheck; then
    date -Is > "$ENV/.complete"
    echo "== $(date -Is) env complete"
else
    echo "== $(date -Is) apicheck FAILED: env left without .complete (API drift at vllm $VLLM_VERSION)"
    exit 2
fi
