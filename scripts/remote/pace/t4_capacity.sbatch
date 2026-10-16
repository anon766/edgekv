#!/usr/bin/env bash
# T4 capacity anchor (2026-10-16): the serving stack's all-hit CEILING and no-cache FLOOR in
# requests/s for the battery prompt mix, measured on a real GPU. Replays the M1b trace with
# compressed arrivals at a ladder of scales; APC=1 runs each scale twice (pass 2 is all-hit),
# APC=0 starts the server without prefix caching (every request a full prefill). A capacity
# measurement, not a policy comparison: compressing arrivals is legitimate here.
#
#   sbatch --export=ALL,APC=1,SCALES=0.05+0.02+0.01+0.005 --partition=gpu-l40s --constraint=L40S scripts/remote/pace/t4_capacity.sbatch
#   sbatch --export=ALL,APC=0,SCALES=0.05+0.02+0.01+0.005 --partition=gpu-a100 --constraint=A100 scripts/remote/pace/t4_capacity.sbatch
#
# Output: results/raw/pace/runner/t4cap_<apc|noapc>_<jobid>/scale_<s>/{requests.jsonl.gz, replay_summary.json, ...}
#
#SBATCH --job-name=edgekv-t4cap
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|H200|A100|L40S"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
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
APC=${APC:-1}
NAME=${NAME:-t4cap_$([ "$APC" = 1 ] && echo apc || echo noapc)}
TRACE=${TRACE:-results/raw/pace/runner/bat8_k48_14035925}
SCALES=${SCALES:-0.05+0.02+0.01+0.005+0.002}
PASSES=${PASSES:-$([ "$APC" = 1 ] && echo 2 || echo 1)}
SCALE=first
# vLLM's torch.compile and model-info caches filled the 20 GB home quota on 2026-10-15 and
# killed the fork jobs at start-up; keep them on project storage.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/storage/project/r-ag117-0/avandevoorde3/.vllm_cache}"
mkdir -p "$VLLM_CACHE_ROOT"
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
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION; name=$NAME trace=$TRACE scale=$SCALE kv=$KV"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ -z "$WALL_BUDGET" ]; then
    # job time limit in seconds minus 15 min for startup/teardown
    lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
    secs=$(echo "$lim" | awk -F'[-:]' '{ if (NF==4) print $1*86400+$2*3600+$3*60+$4; else if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
    WALL_BUDGET=$(( secs - 900 ))
fi

"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --served-model-name qwen \
    $([ "$APC" = 1 ] && echo --enable-prefix-caching || echo --no-enable-prefix-caching) --enable-prompt-tokens-details --block-size 16 \
    --max-model-len "$MAXLEN" --max-num-seqs "$MAXSEQS" --gpu-memory-utilization 0.9 --seed 0 \
    --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}' \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
    $([ "$KV" = auto ] || echo --kv-cache-memory-bytes "$KV") > "$DIR/server.log" 2>&1 &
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

rc=0
for SCALE in $(echo "$SCALES" | tr '+' ' '); do
    SUB="$DIR/scale_$SCALE"; mkdir -p "$SUB"
    echo "== $(date -Is) scale=$SCALE passes=$PASSES apc=$APC"
    "$PY" -m edgekv.runner.replay --trace "$TRACE" --run-dir "$SUB" --base-url "http://127.0.0.1:$PORT" --model qwen \
        --scale "$SCALE" --passes "$PASSES" --max-tokens-from "$MAXTOK" --kv-cache-memory-bytes "$KV" --max-num-seqs "$MAXSEQS" \
        --wall-budget-s "$WALL_BUDGET" > "$SUB/replay.log" 2>&1
    r=$?; [ $r -ne 0 ] && rc=$r
    "$PY" - "$SUB/replay_summary.json" <<'J'
import json, sys
s = json.load(open(sys.argv[1]))
for p in s.get("passes", []):
    t = p.get("throughput") or {}
    print(f"   pass {p['pass']}: {p['requests']} req in {p['wall_s']:.0f} s -> {t.get('req_per_s', 0):.3f} req/s, "
          f"ttft p50/p95 {t.get('ttft_p50_ms')}/{t.get('ttft_p95_ms')} ms, cached {t.get('cached_frac')}")
J
    WALL_BUDGET=$(( WALL_BUDGET - 60 ))
done
cat > "$DIR/run.json" <<J
{"run": "$NAME", "kv_cache_memory_bytes": $KV, "kv_cache_size_tokens": ${kv_tokens:-null}, "kv_budget_source": "$([ -z "${KV_WAS_AUTO:-}" ] && echo flag || echo profiled)", "block_size": 16,
 "gpu_memory_utilization": 0.9, "server_up_s": $(( $(date +%s) - t0 )),
 "model": "$MODEL", "max_model_len": $MAXLEN, "max_num_seqs": $MAXSEQS, "replay_of": "$TRACE", "scales": "$SCALES", "passes": $PASSES, "prefix_caching": $APC,
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)", "slurm_job": "$SLURM_JOB_ID",
 "node": "$(hostname)", "vllm": "$($PY -c 'import vllm;print(vllm.__version__)' 2>/dev/null)", "replay_rc": $rc,
 "git_sha": "$(git rev-parse --short HEAD)"}
J
curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prefix_cache_(queries|hits)|num_preemptions|gpu_cache_usage_perc)' > "$DIR/metrics_after.txt"
kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
echo "== $(date -Is) done rc=$rc"
exit $rc
