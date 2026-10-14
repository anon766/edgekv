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
NAME=${NAME:-smoke}
CHANNELS=${CHANNELS:-2}
CYCLES=${CYCLES:-5}
K=${K:-600}
ROUNDS=${ROUNDS:-1}
OBS=${OBS:-summary}
CMODE=${CMODE:-appended}
CADENCE=${CADENCE:-cycle}             # cycle | step (two observations per cycle)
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

"$PY" -m edgekv.runner.campaign --run-dir "$DIR" --index "$INDEX" --base-url "http://127.0.0.1:$PORT" --model qwen \
    --channels "$CHANNELS" --cycles "$CYCLES" --rounds "$ROUNDS" --K "$K" --seed "${SEED:-0}" \
    --observation-mode "$OBS" --campaign-mode "$CMODE" --cadence "$CADENCE" --kv-cache-memory-bytes "$KV" --max-num-seqs "$MAXSEQS" \
    --predictor-batches "$PREDICTOR_BATCHES" --replay-batches "$REPLAY_BATCHES" \
    --wall-budget-s "$WALL_BUDGET" > "$DIR/campaign.log" 2>&1
rc=$?
tail -15 "$DIR/campaign.log"
cat > "$DIR/run.json" <<J
{"run": "$NAME", "kv_cache_memory_bytes": $KV, "kv_cache_size_tokens": ${kv_tokens:-null}, "kv_budget_source": "$([ -z "${KV_WAS_AUTO:-}" ] && echo flag || echo profiled)", "block_size": 16,
 "gpu_memory_utilization": 0.9, "server_up_s": $(( $(date +%s) - t0 )),
 "model": "$MODEL", "max_model_len": $MAXLEN, "max_num_seqs": $MAXSEQS, "channels": $CHANNELS, "cycles": $CYCLES, "K": $K,
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)", "slurm_job": "$SLURM_JOB_ID",
 "node": "$(hostname)", "vllm": "$($PY -c 'import vllm;print(vllm.__version__)' 2>/dev/null)", "campaign_rc": $rc,
 "git_sha": "$(git rev-parse --short HEAD)"}
J
curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prefix_cache_(queries|hits)|num_preemptions|gpu_cache_usage_perc)' > "$DIR/metrics_after.txt"
kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
echo "== $(date -Is) done rc=$rc"
exit $rc
