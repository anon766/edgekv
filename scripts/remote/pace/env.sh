# Source from a Slurm job or a login shell: PACE-specific paths for edgekv.
# Everything heavy lives in scratch (15 TB quota) -- home is 20 GB and the project
# share is group-quota'd. See scripts/remote/pace.md for how these were set up.
SCR=/storage/scratch1/7/avandevoorde3
export HF_HOME=$SCR/hf_home                      # Qwen2.5-7B-Instruct is cached here
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}       # never hit the network from a compute node
# vllm 0.29.0 / torch 2.13.0 / cu13, python 3.12. Two copies with identical pins: the
# original on scratch (Lustre) and, since 2026-10-13, one on project storage (NFS) because
# scratch small-file reads degraded to ~40 ms/file and vLLM took 19 min to import. The
# project copy is preferred once its .complete marker exists; VLLM_ENV=... overrides.
PROJ_ENV=/storage/project/r-ag117-0/avandevoorde3/uv_envs/edgekv-vllm
if [ -z "${VLLM_ENV:-}" ]; then
    if [ -x "$PROJ_ENV/bin/python" ] && [ -f "$PROJ_ENV/.complete" ]; then VLLM_ENV=$PROJ_ENV; else VLLM_ENV=$SCR/uv_envs/edgekv-vllm; fi
fi
export VLLM_ENV
export PY=$VLLM_ENV/bin/python
export PYTHONPATH=${PYTHONPATH:+$PYTHONPATH:}$PWD/src   # edgekv is not installed into the vllm env
export VLLM_ENABLE_V1_MULTIPROCESSING=0          # in-process engine: benchmarks read its internals
export RUSTUP_HOME=$SCR/rustup CARGO_HOME=$SCR/cargo_home
export CARGO_TARGET_DIR=$SCR/cargo_target/tracelab
export PATH=$CARGO_HOME/bin:$PATH
export SESSION_RUNNER=$CARGO_TARGET_DIR/release/session_runner
