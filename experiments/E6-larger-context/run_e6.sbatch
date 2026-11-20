#!/usr/bin/env bash
# E6: generate the request-stream LabGen trace (one edge agent, one KV cache per request) with a REAL model (Qwen2.5-7B-Instruct, vLLM, YaRN)
# on ICE.  Needs the E5 environment (vLLM venv + weights in ~/scratch/edgekv_e5), which exists.
#
# Run from ~/experiments/E6-larger-context on ICE (ice_env.sh, copied from E5-ice-capacity, must sit next to it):
#   sbatch --account=coc --qos=coc-ice --partition=ice-gpu --gres=gpu:h100:1 run_e6.sbatch
# Quick test first (a few minutes):  add  --export=ALL,SMOKE=1
# verify-every 1: every prompt is tokenized in full (exact token ids); the smoke test showed the shortcut (tokenize pieces, then join) can differ.
# Other GPU types: swap h100 for a100 or h200. Calls are one at a time, so memory is not the limit.
#
# Settings (pass with --export=ALL,NAME=value,...). Defaults are the 2026-11-20 plan:
#   REQUESTS=120  SEED=0  GAP_MIN=20 (average minutes between request starts; 60/15/3 = slight/moderate/high pressure)
#   PROCESSES=the 4 that share instruments  ARRIVAL_MODE=random|batch|file (ARRIVAL_FILE for file)
#   COPIES=24 (identical copies of every instrument; 1 = old behaviour)  FANOUT=1 (K>1: K parallel calls after each analysis step)  DECLARED_SIGMA=0  CALL_TIME=fixed|measured
# Example, moderate pressure, seed 1, bursty:
#   sbatch --account=coc --qos=coc-ice --partition=ice-gpu --gres=gpu:h100:1 \
#          --export=ALL,GAP_MIN=15,SEED=1,ARRIVAL_MODE=batch run_e6.sbatch
#
#SBATCH --job-name=edgekv-e6
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./ice_env.sh
export VLLM_USE_FLASHINFER_SAMPLER=0   # H100 + FlashInfer sampler failed to start in job 6301846

REQUESTS=${REQUESTS:-120}          # requests in the stream (cycled through PROCESSES)
TRIALS_MAX=${TRIALS_MAX:-4}        # a request repeats its protocol 1..TRIALS_MAX times (bigger context)
MAXCALLS=${MAXCALLS:-8000}         # 120 requests need ~3,500 calls (~4,300 with FANOUT=3); 3,000 cut runs short
SEED=${SEED:-0}
GAP_MIN=${GAP_MIN:-20}
PROCESSES=${PROCESSES:-grignard_workup,recrystallization,two_step_synthesis,electrolyte_foundry}
ARRIVAL_MODE=${ARRIVAL_MODE:-random}
FANOUT=${FANOUT:-1}
COPIES=${COPIES:-24}           # 24: instruments never the bottleneck (queue <= 3% at gaps 60/15/3); 1 = old single queues
DECLARED_SIGMA=${DECLARED_SIGMA:-0}
CALL_TIME=${CALL_TIME:-fixed}
if [ "${SMOKE:-0}" = "1" ]; then REQUESTS=2; TRIALS_MAX=1; MAXCALLS=15; fi
EXTRA=()
[ "$ARRIVAL_MODE" = "file" ] && EXTRA+=(--arrival-file "${ARRIVAL_FILE:?ARRIVAL_MODE=file needs ARRIVAL_FILE}")
[ "$ARRIVAL_MODE" = "batch" ] && EXTRA+=(--batch-min "${BATCH_MIN:-2}" --batch-max "${BATCH_MAX:-6}" --batch-spread-min "${BATCH_SPREAD:-0.5}")
OUT=results/job_${SLURM_JOB_ID:-local}_gap${GAP_MIN}_${ARRIVAL_MODE}_fan${FANOUT}_cp${COPIES}_seed${SEED}$([ "${SMOKE:-0}" = "1" ] && echo _smoke)
mkdir -p "$OUT"
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
SNAP=$(ls -d "$HF_HOME"/hub/models--${MODEL//\//--}/snapshots/* 2>/dev/null | head -1)

echo "== $(date -Is) job ${SLURM_JOB_ID:-local} on $(hostname) requests=$REQUESTS trials_max=$TRIALS_MAX max_calls=$MAXCALLS"
echo "   seed=$SEED gap_min=$GAP_MIN arrival=$ARRIVAL_MODE fanout=$FANOUT copies=$COPIES declared_sigma=$DECLARED_SIGMA call_time=$CALL_TIME"
echo "   processes=$PROCESSES"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -n "$SNAP" ] || { echo "model $MODEL not found in $HF_HOME"; exit 3; }

# same serve flags as E5/apc_gate; no KV cap (this is trace generation, not a capacity test)
"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --served-model-name qwen \
    --enable-prefix-caching --enable-prompt-tokens-details --block-size 16 \
    --max-model-len 131072 --max-num-seqs 8 --gpu-memory-utilization 0.9 --seed 0 \
    --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}' \
    > "$OUT/vllm_server.log" 2>&1 &
SERVER_PID=$!
UP=0
for _ in $(seq 1 240); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { UP=1; break; }
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died:"; tail -25 "$OUT/vllm_server.log"; exit 5; }
    sleep 5
done
[ "$UP" = "1" ] || { echo "server did not come up in 20 min"; kill $SERVER_PID; exit 6; }
echo "== $(date -Is) server up"

"$PY" labgen_large.py --url "http://127.0.0.1:$PORT" --model qwen --requests "$REQUESTS" \
    --trials-max "$TRIALS_MAX" --max-calls "$MAXCALLS" --seed "$SEED" --verify-every 1 \
    --processes "$PROCESSES" --mean-gap-min "$GAP_MIN" --arrival-mode "$ARRIVAL_MODE" --fanout "$FANOUT" --instrument-copies "$COPIES" \
    --declared-sigma "$DECLARED_SIGMA" --call-time "$CALL_TIME" "${EXTRA[@]}" \
    --out "$OUT" 2>&1 | tee "$OUT/generator.log"
echo "== $(date -Is) generator exit ${PIPESTATUS[0]}"
cp "$0" "$OUT/run_e6.sbatch.copy" 2>/dev/null
kill $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
ls -la "$OUT"
