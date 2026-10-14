#!/usr/bin/env bash
# M4: the recorded trace replayed through an edge vLLM whose KV spill tier is reached over an
# emulated link (docs/17 §8.2). One node plays both hosts: the edge vLLM + LMCache connector,
# the shaped proxy (edgekv.runner.linkproxy), and lmcache_server as the "server DRAM" tier.
#
#   ARM=none       no connector (vLLM's own LRU = lru_drop)
#   ARM=local_cpu  LMCache local CPU tier only (= lru_demote_local, edge DRAM)
#   ARM=remote     LMCache remote tier through the proxy (= lru_demote across the link)
#
#   sbatch --export=ALL,ARM=remote,TRACE=results/raw/pace/runner/bat48_kv8g_<job>,KV=8589934592,LINK=campus_wan_phoenix \
#          --partition=gpu-l40s --constraint=L40S --cpus-per-task=4 --mem=160G --time=07:30:00 scripts/remote/pace/runner_link.sbatch
#
# Time: the recorded arrivals are at K=48; SCALE multiplies them (4 -> effective K=12, so 83 physical
# hours become 6.9 h of wall) and the proxy is scaled by 48/SCALE (rates x12, delays /12; self-test
# records what it achieved; the run is labelled link_scaled_by_K). Output: results/raw/pace/runner/<NAME>_<job>/
#SBATCH --job-name=edgekv-link
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s,gpu-a100,gpu-h100,gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --constraint="L40S|A100|H100|H200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=07:30:00
# (no --requeue: a requeued campaign would overwrite its own run directory; 2026-10-14)
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
source scripts/remote/pace/env.sh
export PYTHONUNBUFFERED=1
ARM=${ARM:-none}
TRACE=${TRACE:?recorded run directory}
LINK=${LINK:-campus_wan_phoenix}
SCALE=${SCALE:-4}                     # replay inter-arrival multiplier (recorded K=48 -> K_eff = 48/SCALE)
PSCALE=${PSCALE:-$(python3 -c "print(48/$SCALE)")}
KV=${KV:-auto}
LOCAL_CPU_GB=${LOCAL_CPU_GB:-16}      # edge DRAM tier (E2's 16 GB assumption)
REMOTE_GB=${REMOTE_GB:-120}           # server DRAM tier held by lmcache_server (node RAM permitting)
MAXSEQS=${MAXSEQS:-8}
MAXLEN=${MAXLEN:-131072}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
NAME=${NAME:-link_${ARM}}
STARTUP_WAIT_S=${STARTUP_WAIT_S:-2700}
LMENV=/storage/project/r-ag117-0/avandevoorde3/uv_envs/edgekv-vllm-lmcache
if [ "$ARM" != none ]; then
    [ -f "$LMENV/.complete" ] || { echo "LMCache env not built ($LMENV/.complete missing); ARM=$ARM impossible"; exit 2; }
    VLLM_ENV=$LMENV; PY=$LMENV/bin/python; export VLLM_ENV PY
fi
PORT=$(( 20000 + SLURM_JOB_ID % 20000 )); LMPORT=$(( PORT + 1 )); PPORT=$(( PORT + 2 ))
DIR=results/raw/pace/runner/${NAME}_${SLURM_JOB_ID}
mkdir -p "$DIR"; echo "$SLURM_JOB_ID" > "$DIR/owner.job"
cp -r src "$DIR/src_snapshot" && export PYTHONPATH="$PWD/$DIR/src_snapshot:${PYTHONPATH:-}"
export EDGEKV_ROOT="$PWD"      # the snapshot resolves calibration/ etc. against the repo, not the run directory
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION; arm=$ARM trace=$TRACE link=$LINK scale=$SCALE pscale=$PSCALE kv=$KV env=$VLLM_ENV"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l); secs=$(echo "$lim" | awk -F'[-:]' '{ if (NF==4) print $1*86400+$2*3600+$3*60+$4; else if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
WALL_BUDGET=$(( secs - 1200 ))
t0=$(date +%s)
PIDS=()
if [ "$ARM" = remote ]; then
    # 1. the link: self-test at the scaled profile, then the proxy in front of lmcache_server
    .venv/bin/python -m edgekv.runner.linkproxy --selftest --profile "$LINK" --scale "$PSCALE" --mb 64 --chunk 65536 > "$DIR/link_selftest.json" 2>&1
    echo "== link self-test: $(python3 -c "import json;d=json.load(open('$DIR/link_selftest.json'));print({k:round(v,4) if isinstance(v,float) else v for k,v in d.items() if k in ('down_err_pct','up_err_pct','rtt_err_ms','base_rtt_s','pass')})")"
    BASE_MS=$(python3 -c "import json;print(1000*json.load(open('$DIR/link_selftest.json'))['base_rtt_s'])")
    "$PY" -m lmcache.v1.server 127.0.0.1 "$LMPORT" cpu > "$DIR/lmcache_server.log" 2>&1 & PIDS+=($!)
    .venv/bin/python -m edgekv.runner.linkproxy --listen "127.0.0.1:$PPORT" --target "127.0.0.1:$LMPORT" --profile "$LINK" --scale "$PSCALE" \
        --base-rtt-ms "$BASE_MS" --chunk 65536 --counters "$DIR/proxy_counters.json" > "$DIR/proxy.log" 2>&1 & PIDS+=($!)
    sleep 3
fi
if [ "$ARM" != none ]; then
    cat > "$DIR/lmcache.yaml" <<Y
chunk_size: 256
local_cpu: $([ "$ARM" = local_cpu ] && echo true || echo false)
max_local_cpu_size: $([ "$ARM" = local_cpu ] && echo $LOCAL_CPU_GB || echo 0)
$([ "$ARM" = remote ] && echo "remote_url: \"lm://127.0.0.1:$PPORT\"" && echo "remote_serde: \"naive\"")
save_decode_cache: true
Y
    export LMCACHE_CONFIG_FILE="$PWD/$DIR/lmcache.yaml"
    KVT=(--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}')
    echo "== LMCache config:"; cat "$DIR/lmcache.yaml"
else
    KVT=()
fi
"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --served-model-name qwen \
    --enable-prefix-caching --enable-prompt-tokens-details --block-size 16 \
    --max-model-len "$MAXLEN" --max-num-seqs "$MAXSEQS" --gpu-memory-utilization 0.9 --seed 0 \
    --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}' \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
    "${KVT[@]}" $([ "$KV" = auto ] || echo --kv-cache-memory-bytes "$KV") > "$DIR/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 $(( STARTUP_WAIT_S / 5 ))); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died"; tail -40 "$DIR/server.log"; kill "${PIDS[@]}" 2>/dev/null; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "server did not come up"; tail -20 "$DIR/server.log"; kill $SERVER_PID "${PIDS[@]}" 2>/dev/null; exit 1; }
echo "== server up after $(( $(date +%s) - t0 )) s"
grep -iE "GPU KV cache size|LMCache|lmcache" "$DIR/server.log" | head -6 | cut -c1-200
kv_tokens=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$DIR/server.log" | head -1 | tr -d ',' | grep -oE "[0-9]+")
[ "$KV" = auto ] && KV=$(( ${kv_tokens:-0} * 57344 ))
WALL_BUDGET=$(( WALL_BUDGET - ( $(date +%s) - t0 ) ))
"$PY" -m edgekv.runner.replay --trace "$TRACE" --run-dir "$DIR" --base-url "http://127.0.0.1:$PORT" --model qwen \
    --scale "$SCALE" --max-tokens-from recorded --kv-cache-memory-bytes "$KV" --max-num-seqs "$MAXSEQS" \
    --wall-budget-s "$WALL_BUDGET" > "$DIR/replay.log" 2>&1
rc=$?
tail -6 "$DIR/replay.log"
curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prefix_cache_(queries|hits)|num_preemptions|gpu_cache_usage_perc)|lmcache' > "$DIR/metrics_after.txt"
cat > "$DIR/run.json" <<J
{"run": "$NAME", "arm": "$ARM", "link_profile": "$LINK", "replay_scale": $SCALE, "proxy_scale": $PSCALE, "link_scaled_by_K": true,
 "kv_cache_memory_bytes": $KV, "kv_cache_size_tokens": ${kv_tokens:-null}, "block_size": 16, "gpu_memory_utilization": 0.9,
 "model": "$MODEL", "max_model_len": $MAXLEN, "max_num_seqs": $MAXSEQS, "local_cpu_gb": $LOCAL_CPU_GB, "replay_of": "$TRACE",
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)", "slurm_job": "$SLURM_JOB_ID", "node": "$(hostname)",
 "vllm_env": "$VLLM_ENV", "replay_rc": $rc, "git_sha": "$(git rev-parse --short HEAD)"}
J
kill $SERVER_PID 2>/dev/null; sleep 2; kill "${PIDS[@]}" 2>/dev/null; wait 2>/dev/null
[ -f "$DIR/proxy_counters.json" ] && echo "== proxy counters: $(cat "$DIR/proxy_counters.json" | tr -d '\n ' | cut -c1-300)"
echo "== $(date -Is) done rc=$rc"
exit $rc
