#!/usr/bin/env bash
# Executed-workload runner, M0 smoke / M1 campaign: one GPU, vLLM 0.29 with prefix caching and
# prompt-token details, the battery closed-loop campaign driven by edgekv.runner.campaign.
#
#   sbatch scripts/remote/pace/runner_smoke.sbatch                                  # M0 smoke
#   sbatch --export=ALL,NAME=bat8_kv64g_k48,CHANNELS=8,CYCLES=100,K=48,KV=$((64<<30)),TIME=04:00:00 \
#          --time=04:00:00 --partition=gpu-a100 scripts/remote/pace/runner_smoke.sbatch   # M1
#
# Output: results/raw/pace/runner/<NAME>_<jobid>/{manifest.json, requests.jsonl.gz, prompts/,
#         metrics.jsonl, server.log, campaign.log, checkpoint.json, decisions.json, run.json}
#
#SBATCH --job-name=edgekv-runner
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|H200|A100|L40S"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
source scripts/remote/pace/env.sh

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
NAME=${NAME:-smoke}
CHANNELS=${CHANNELS:-2}
CYCLES=${CYCLES:-5}
K=${K:-600}
ROUNDS=${ROUNDS:-1}
OBS=${OBS:-summary}
CMODE=${CMODE:-appended}
MAXSEQS=${MAXSEQS:-8}
MAXLEN=${MAXLEN:-131072}
INDEX=${INDEX:-/storage/scratch1/7/avandevoorde3/edgekv_data/battery/npz/index.json}
PREDICTOR_BATCHES=${PREDICTOR_BATCHES:-MATR_batch_20170512,MATR_batch_20170630}   # fit the early predictor here ...
REPLAY_BATCHES=${REPLAY_BATCHES:-MATR_batch_20190124,MATR_batch_20180412}         # ... replay these (Attia's CLO batch first)
WALL_BUDGET=${WALL_BUDGET:-}          # seconds the campaign may run before stopping cleanly (default: job time - 15 min)
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
GiB=$((1024*1024*1024))
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
LARGE=$(( (GPU_MIB * 9 / 10 - 18 * 1024) * 1024 * 1024 ))
[ "$LARGE" -gt $((64 * GiB)) ] && LARGE=$((64 * GiB))
KV=${KV:-$LARGE}
DIR=results/raw/pace/runner/${NAME}_${SLURM_JOB_ID}
mkdir -p "$DIR"
echo "$SLURM_JOB_ID" > "$DIR/owner.job"
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION; name=$NAME channels=$CHANNELS cycles=$CYCLES K=$K kv=$KV"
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
    --kv-cache-memory-bytes "$KV" > "$DIR/server.log" 2>&1 &
SERVER_PID=$!
t0=$(date +%s)
for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died"; tail -40 "$DIR/server.log"; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "server did not come up"; exit 1; }
echo "== server up after $(( $(date +%s) - t0 )) s"
grep -E "GPU KV cache size|Maximum concurrency" "$DIR/server.log" | head -3
WALL_BUDGET=$(( WALL_BUDGET - ( $(date +%s) - t0 ) ))

"$PY" -m edgekv.runner.campaign --run-dir "$DIR" --index "$INDEX" --base-url "http://127.0.0.1:$PORT" --model qwen \
    --channels "$CHANNELS" --cycles "$CYCLES" --rounds "$ROUNDS" --K "$K" --seed "${SEED:-0}" \
    --observation-mode "$OBS" --campaign-mode "$CMODE" --kv-cache-memory-bytes "$KV" --max-num-seqs "$MAXSEQS" \
    --predictor-batches "$PREDICTOR_BATCHES" --replay-batches "$REPLAY_BATCHES" \
    --wall-budget-s "$WALL_BUDGET" > "$DIR/campaign.log" 2>&1
rc=$?
tail -15 "$DIR/campaign.log"
kv_tokens=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$DIR/server.log" | head -1 | tr -d ',' | grep -oE "[0-9]+")
cat > "$DIR/run.json" <<J
{"run": "$NAME", "kv_cache_memory_bytes": $KV, "kv_cache_size_tokens": ${kv_tokens:-null}, "block_size": 16,
 "model": "$MODEL", "max_model_len": $MAXLEN, "max_num_seqs": $MAXSEQS, "channels": $CHANNELS, "cycles": $CYCLES, "K": $K,
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)", "slurm_job": "$SLURM_JOB_ID",
 "node": "$(hostname)", "vllm": "$($PY -c 'import vllm;print(vllm.__version__)' 2>/dev/null)", "campaign_rc": $rc,
 "git_sha": "$(git rev-parse --short HEAD)"}
J
curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prefix_cache_(queries|hits)|num_preemptions|gpu_cache_usage_perc)' > "$DIR/metrics_after.txt"
kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
echo "== $(date -Is) done rc=$rc"
exit $rc
