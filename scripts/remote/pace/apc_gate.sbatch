#!/usr/bin/env bash
# E1 task 4 -- the APC validation gate, server side. One GPU.
#
# For each (trace, KV capacity) run: start `vllm serve` with prefix caching and
# prompt-token details on, replay the trace through TraceLab's session_runner with
# ONE active session, scrape vLLM's prefix-cache counters before/after, save the
# per-round JSONL + summary + server log under results/raw/pace/apc/<run>/.
# Restartable: a run whose summary.json exists is skipped (embers preempts).
#
#   sbatch scripts/remote/pace/apc_gate.sbatch                       # all four runs
#   sbatch --export=ALL,RUNS="fixture slice_large" scripts/remote/pace/apc_gate.sbatch
#   then, on a login node:  scripts/remote/pace/apc_gate_sim.sh   (simulator side)
# RUNS selects a subset (fixture slice_large slice_8g slice_small) so two jobs can split
# the work across two GPUs without writing to the same run directory.
#
#SBATCH --job-name=edgekv-apc
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|H200|A100|L40S"   # PACE silently appends gpu-v100 to the partition list; V100 (sm70) cannot run vLLM 0.29
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
source scripts/remote/pace/env.sh

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
SNAP=$(ls -d "$HF_HOME"/hub/models--${MODEL//\//--}/snapshots/* | head -1)
TEXT=/storage/scratch1/7/avandevoorde3/edgekv_data/enwik9
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
MAXLEN=131072
OUTROOT=results/raw/pace/apc
mkdir -p "$OUTROOT"
GiB=$((1024*1024*1024))
# "no pressure" capacity: 32 GiB, or what fits beside ~17 GiB of weights+activations on a
# smaller GPU (L40S 46 GB -> ~22 GiB). The embers queue picks the GPU; run.json records it.
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
LARGE=$(( (GPU_MIB * 9 / 10 - 18 * 1024) * 1024 * 1024 ))
[ "$LARGE" -gt $((32 * GiB)) ] && LARGE=$((32 * GiB))
LARGE_G=$(( LARGE / GiB ))

echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION"
nvidia-smi --query-gpu=name,memory.total --format=csv

serve() {  # $1 = kv-cache bytes, $2 = server log, $3 = max-model-len
    "$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --served-model-name qwen \
        --enable-prefix-caching --enable-prompt-tokens-details --block-size 16 \
        --max-model-len "$3" --max-num-seqs 8 --gpu-memory-utilization 0.9 --seed 0 \
        --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}' \
        --kv-cache-memory-bytes "$1" > "$2" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        kill -0 $SERVER_PID 2>/dev/null || { echo "server died"; tail -30 "$2"; return 1; }
        sleep 5
    done
    echo "server did not come up in 20 min"; return 1
}
metrics() { curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prefix_cache_(queries|hits)|num_preemptions|gpu_cache_usage_perc)' ; }

run_one() {  # $1 = run name, $2 = trace csv, $3 = kv-cache bytes, [$4 = max-model-len], [$5 = active sessions]
    local name=$1 trace=$2 kv=$3 dir=$OUTROOT/$1 maxlen=${4:-$MAXLEN} active=${5:-1}
    if [ -f "$dir/summary.json" ]; then echo "== skip $name (done)"; return 0; fi
    if [ -f "$dir/owner.job" ] && squeue -h -j "$(cat "$dir/owner.job")" 2>/dev/null | grep -q .; then
        # another job is mid-run here; starting a second server would truncate its
        # server.log (it did, once: job 13279242 vs 13280119, slice_kv6.5g_c4)
        echo "== skip $name (job $(cat "$dir/owner.job") is running it)"; return 0
    fi
    mkdir -p "$dir"
    echo "$SLURM_JOB_ID" > "$dir/owner.job"
    echo "== $(date -Is) run $name  trace=$trace  kv_cache_memory_bytes=$kv"
    serve "$kv" "$dir/server.log" "$maxlen" || return 1
    grep -E "GPU KV cache size|Maximum concurrency|num_gpu_blocks|KV cache" "$dir/server.log" | head -5
    metrics > "$dir/metrics_before.txt"
    "$SESSION_RUNNER" --trace "$trace" --text-file "$TEXT" --tokenizer "$SNAP/tokenizer.json" \
        --model qwen --base-url "http://127.0.0.1:$PORT/v1" --max-active-sessions "$active" \
        --max-model-len "$maxlen" --fail-on-context-overflow --stream-idle-timeout-secs 1800 \
        --summary-path "$dir/summary.json" --log-path "$dir/rounds.jsonl" 2> "$dir/runner.stderr"
    local rc=$?
    metrics > "$dir/metrics_after.txt"
    tail -3 "$dir/runner.stderr"
    kv_tokens=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$dir/server.log" | head -1 | tr -d ',' | grep -oE "[0-9]+")
    cat > "$dir/run.json" <<J
{"run": "$name", "trace": "$trace", "kv_cache_memory_bytes": $kv, "kv_cache_size_tokens": ${kv_tokens:-null},
 "block_size": 16, "model": "$MODEL", "max_model_len": $maxlen, "max_active_sessions": $active,
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)", "slurm_job": "$SLURM_JOB_ID",
 "node": "$(hostname)", "vllm": "$($PY -c 'import vllm;print(vllm.__version__)')", "runner_rc": $rc}
J
    kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
    [ $rc -eq 0 ] || { echo "runner failed rc=$rc"; rm -f "$dir/summary.json"; }
    sleep 5
    return $rc
}

FIX=third_party/TraceLab/replay/examples/multi_session_large.csv
SLICE=experiments/E1-calibration/apc_slice.csv

# slice_small: the tightest capacity vLLM accepts. It must hold one max-length request
# (the slice's largest prompt is 100,492 tokens; 4 GiB was refused for a 131k window), so
# the window is cut to 114,688 and the cache to 6.5 GiB = ~113k tokens: one session's
# context, and nothing else survives across sessions.
# *_c4: four sessions in flight. With one session in flight every session's footprint
# fits the cache and LRU never has to choose; with four, sessions compete and the
# eviction ORDER is what gets tested. Request order is then nondeterministic, so the
# simulator side replays the log by timestamp (apc_sim --concurrent).
RUNS=${RUNS:-"fixture slice_large slice_8g slice_small"}
for r in $RUNS; do
    case $r in
        # 1. ground-truth fixture, capacity >> footprint: server must reproduce the planned rate
        fixture)     run_one "fixture_kv${LARGE_G}g" "$FIX"   "$LARGE" ;;
        # 2. TraceLab slice, three capacities: no pressure -> heavy pressure
        slice_large) run_one "slice_kv${LARGE_G}g"   "$SLICE" "$LARGE" ;;
        slice_8g)    run_one slice_kv8g              "$SLICE" $((8*GiB)) ;;
        slice_small) run_one slice_kv6.5g            "$SLICE" $((13*GiB/2)) 114688 ;;
        slice_8g_c4)    run_one slice_kv8g_c4         "$SLICE" $((8*GiB))    "$MAXLEN" 4 ;;
        slice_small_c4) run_one slice_kv6.5g_c4       "$SLICE" $((13*GiB/2)) 114688   4 ;;
        *) echo "unknown run $r" ;;
    esac
done
echo "== $(date -Is) done"
