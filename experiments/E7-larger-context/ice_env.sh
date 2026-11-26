# Source this (setup_ice.sh and run_capacity.sbatch do). PACE-ICE paths for user mjadhav6.
# EVERYTHING heavy goes in scratch: home has only ~30 GB and is already ~16 GB full.
export SCR=${SCR:-$HOME/scratch}                 # /home/hice1/mjadhav6/scratch
export E5_ROOT=$SCR/edgekv_e5
export VLLM_ENV=$E5_ROOT/venv                    # vllm + torch live here
export PY=$VLLM_ENV/bin/python
export HF_HOME=$E5_ROOT/hf_home                  # model weights (Qwen2.5-7B-Instruct is ~15 GB)
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}       # compute nodes never go to the network
export UV_CACHE_DIR=$E5_ROOT/uv_cache            # keep installer caches out of home
export UV_PYTHON_INSTALL_DIR=$E5_ROOT/uv_python
export PIP_CACHE_DIR=$E5_ROOT/pip_cache
export TMPDIR=$E5_ROOT/tmp
export VLLM_ENABLE_V1_MULTIPROCESSING=0          # same setting Dax's PACE env uses
export MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
export VLLM_VERSION=${VLLM_VERSION:-0.29.0}      # same version as calibration/pace_gpu.yaml
# KV bytes per token for the model above, MEASURED in calibration/pace_gpu.yaml (vLLM engine,
# Qwen2.5-7B: 28 layers x 4 KV heads x 128 x 2 (K,V) x 2 bytes). Change it if you change MODEL.
export KV_BYTES_PER_TOKEN=${KV_BYTES_PER_TOKEN:-57344}
mkdir -p "$E5_ROOT" "$TMPDIR" 2>/dev/null
export PATH=$HOME/.local/bin:$PATH
