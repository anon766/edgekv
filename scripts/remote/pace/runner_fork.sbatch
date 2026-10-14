#!/usr/bin/env bash
# M5: the recorded run replayed through a BASELINE FORK of vLLM (TokenCake or Continuum), each in
# its own env, with the fork's own flags; the same trace, KV bytes and max_num_seqs as the vLLM
# 0.29 replay it is compared with (cross-fork TTFT only as a ratio to that fork's own LRU run).
#
#   ENGINE=tokencake  env edgekv-vllm-tokencake: --kv-offloading-size <GiB> --kv-offloading-backend native
#                     --additional-config '{"tokencake":{}}'; the replay posts lifecycle/stall events
#   ENGINE=tokencake_lru  same fork, TokenCake disabled (its own LRU baseline)
#   ENGINE=continuum  env edgekv-vllm-continuum: --scheduling-policy continuum
#   ENGINE=continuum_lru  same fork, native scheduling (its own LRU baseline)
#
#   sbatch --export=ALL,ENGINE=tokencake,NAME=tc_bat48_kv8g,TRACE=results/raw/pace/runner/bat48_kv8g_<job>,KV=8589934592,OFFLOAD_GIB=16 \
#          --partition=gpu-l40s --constraint=L40S --cpus-per-task=4 scripts/remote/pace/runner_fork.sbatch
#
# Output: results/raw/pace/runner/<NAME>_<jobid>/{manifest.json, requests.jsonl.gz, metrics.jsonl,
#         server.log, replay.log, replay_summary.json, run.json}
#
#SBATCH --job-name=edgekv-fork
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|H200|A100|L40S"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# (no --requeue: a requeued campaign would overwrite its own run directory; 2026-10-14)
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
source scripts/remote/pace/env.sh
# Logs must reach server.log as they happen: with stdout redirected to a file Python
# block-buffers, and a server killed at the startup deadline leaves a 0-byte log
# (jobs 14031184/85, 2026-10-13: 20 min of nothing, then SIGKILL, no evidence).
export PYTHONUNBUFFERED=1
# 2026-10-13: scratch Lustre small-file reads were ~40 ms/file; `import transformers` alone
# took 439 s and the server needed 19 min to come up. STARTUP_WAIT_S is the deadline;
# scripts/remote/pace/env.sh prefers the project-storage copy of the env when it exists.
STARTUP_WAIT_S=${STARTUP_WAIT_S:-2700}

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
ENGINE=${ENGINE:?tokencake|tokencake_lru|continuum|continuum_lru}
FORK=${ENGINE%_lru}
VLLM_ENV=/storage/project/r-ag117-0/avandevoorde3/uv_envs/$FORK; PY=$VLLM_ENV/bin/python; export VLLM_ENV PY
[ -f "$VLLM_ENV/.complete" ] || { echo "fork env $VLLM_ENV not built"; exit 2; }
OFFLOAD_GIB=${OFFLOAD_GIB:-16}        # TokenCake's CPU preservation tier (edge DRAM)
SCALE=${SCALE:-1.0}
NAME=${NAME:-$ENGINE}
TRACE=${TRACE:?recorded run directory}
SCALE=${SCALE:-1.0}
MAXTOK=${MAXTOK:-recorded}
MAXSEQS=${MAXSEQS:-8}
MAXLEN=${MAXLEN:-131072}
WALL_BUDGET=${WALL_BUDGET:-}          # seconds the campaign may run before stopping cleanly (default: job time - 15 min)
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
GiB=$((1024*1024*1024))
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
LARGE=$(( (GPU_MIB * 9 / 10 - 18 * 1024) * 1024 * 1024 ))
[ "$LARGE" -gt $((64 * GiB)) ] && LARGE=$((64 * GiB))
KV=${KV:-$LARGE}                      # bytes, or "auto": let vLLM profile and report what is available
[ "$KV" = auto ] && KV_WAS_AUTO=1
DIR=results/raw/pace/runner/${NAME}_${SLURM_JOB_ID}
mkdir -p "$DIR"
echo "$SLURM_JOB_ID" > "$DIR/owner.job"
# Run from a snapshot of the source tree taken when the job STARTS, so edits made while the
# job is queued or running cannot change what it imports (job 14031185 crashed on exactly that).
cp -r src "$DIR/src_snapshot" && export PYTHONPATH="$PWD/$DIR/src_snapshot:${PYTHONPATH:-}"
export EDGEKV_ROOT="$PWD"      # the snapshot resolves calibration/ etc. against the repo, not the run directory
echo "== source snapshot: $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty') in $DIR/src_snapshot"
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION; engine=$ENGINE name=$NAME trace=$TRACE scale=$SCALE kv=$KV env=$VLLM_ENV"
# The forks derive max_model_len from config.json before --hf-overrides (TokenCake, 14041668); the
# YaRN override is kept so the model computes exactly as in the vLLM 0.29 runs.
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
case "$ENGINE" in
  tokencake)     export VLLM_USE_SIMPLE_KV_OFFLOAD=0; FORKFLAGS=(--kv-offloading-size "$OFFLOAD_GIB" --kv-offloading-backend native --additional-config '{"tokencake":{}}');;
  tokencake_lru) FORKFLAGS=();;
  continuum)     FORKFLAGS=(--scheduling-policy continuum);;
  continuum_lru) FORKFLAGS=();;
  *) echo "unknown ENGINE $ENGINE"; exit 2;;
esac
$PY -c "import vllm; print('fork vllm', vllm.__version__)"
export RUN_OUTPUT_DIR="$PWD/$DIR/continuum_exp"   # the Continuum fork's recorder (pin/unpin timestamps) writes here instead of the cwd
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -z "$WALL_BUDGET" ]; then
    # job time limit in seconds minus 15 min for startup/teardown
    lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
    secs=$(echo "$lim" | awk -F'[-:]' '{ if (NF==4) print $1*86400+$2*3600+$3*60+$4; else if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
    WALL_BUDGET=$(( secs - 900 ))
fi

"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --served-model-name qwen \
    --enable-prefix-caching --enable-prompt-tokens-details --block-size 16 \
    --max-model-len "$MAXLEN" --max-num-seqs "$MAXSEQS" --gpu-memory-utilization 0.9 --seed 0 \
    --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}' \
    "${FORKFLAGS[@]}" $([ "$KV" = auto ] || echo --kv-cache-memory-bytes "$KV") > "$DIR/server.log" 2>&1 &
SERVER_PID=$!
t0=$(date +%s)
for _ in $(seq 1 $(( STARTUP_WAIT_S / 5 ))); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died"; tail -40 "$DIR/server.log"; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "server did not come up in $STARTUP_WAIT_S s"; tail -20 "$DIR/server.log"; kill $SERVER_PID; exit 1; }
echo "== server up after $(( $(date +%s) - t0 )) s; python env $VLLM_ENV"
grep -iE "GPU KV cache size|Available KV cache memory|Model loading took|Initial free memory" "$DIR/server.log" | head -4
kv_tokens=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$DIR/server.log" | head -1 | tr -d ',' | grep -oE "[0-9]+")
if [ "$KV" = auto ]; then KV=$(( ${kv_tokens:-0} * 57344 )); echo "== profiled KV budget: $kv_tokens tokens = $KV bytes"; fi
WALL_BUDGET=$(( WALL_BUDGET - ( $(date +%s) - t0 ) ))

"$PY" -m edgekv.runner.replay --trace "$TRACE" --run-dir "$DIR" --base-url "http://127.0.0.1:$PORT" --model qwen --engine "$ENGINE" \
    --scale "$SCALE" --max-tokens-from "$MAXTOK" --kv-cache-memory-bytes "$KV" --max-num-seqs "$MAXSEQS" \
    --wall-budget-s "$WALL_BUDGET" > "$DIR/replay.log" 2>&1
rc=$?
tail -8 "$DIR/replay.log"
cat > "$DIR/run.json" <<J
{"run": "$NAME", "engine": "$ENGINE", "offload_gib": $OFFLOAD_GIB, "vllm_env": "$VLLM_ENV", "fork_vllm": "$($PY -c 'import vllm;print(vllm.__version__)' 2>/dev/null)", "kv_cache_memory_bytes": $KV, "kv_cache_size_tokens": ${kv_tokens:-null}, "kv_budget_source": "$([ -z "${KV_WAS_AUTO:-}" ] && echo flag || echo profiled)", "block_size": 16,
 "gpu_memory_utilization": 0.9, "server_up_s": $(( $(date +%s) - t0 )),
 "model": "$MODEL", "max_model_len": $MAXLEN, "max_num_seqs": $MAXSEQS, "replay_of": "$TRACE", "scale": $SCALE,
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)", "slurm_job": "$SLURM_JOB_ID",
 "node": "$(hostname)", "vllm": "$($PY -c 'import vllm;print(vllm.__version__)' 2>/dev/null)", "replay_rc": $rc,
 "git_sha": "$(git rev-parse --short HEAD)"}
J
curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prefix_cache_(queries|hits)|num_preemptions|gpu_cache_usage_perc)|tokencake|offload' > "$DIR/metrics_after.txt"
kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
echo "== $(date -Is) done rc=$rc"
exit $rc
