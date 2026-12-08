#!/usr/bin/env bash
# EdgeKV on vLLM (2026-11-09): one edge vLLM (0.33, uv_envs/edgekv-vllm033) with the in-process EdgeKV
# plugin, driven closed-loop by the simulator workload (edgekv.runner.simdrive). One node plays the
# edge GPU (--kv-cache-memory-bytes = the edge KV budget), the edge DRAM staging tier (CPU_GB,
# pinned) and the "server" (files on node-local disk whose transfers finish at the calibrated
# link's rate: edgekv.vllm_ext.link_tier). Nothing crosses a real network.
#
#   ARM=lru               stock vLLM, no connector (= lru_drop)
#   ARM=cpu_lru           vLLM native CPU offload, LRU (= lru_demote to edge DRAM, no link)
#   ARM=tiering_lru       vLLM tiering spec, write-through to the link tier (= lru_demote across the link)
#   ARM=edgekv_lazy       EdgeKV: declared-need eviction, lazy write-back, JIT fetch
#   ARM=edgekv_proactive  EdgeKV: + pressure-gated offload at tool-call start
#
#   sbatch --export=ALL,ARM=edgekv_lazy,SESSIONS=6,MAXREQ=6,LINK=campus_x16,KV=8589934592,CPU_GB=8 \
#          scripts/remote/pace/edgekv_vllm.sbatch
#
# Output: results/raw/pace/runner/<NAME>_<job>/ (manifest.json, requests.jsonl.gz, metrics.jsonl,
# decisions.jsonl + cost_table.json + edgekv_counters.json + link_counters.json from the plugin,
# simdrive_summary.json, server.log, simdrive.log, run.json).
#SBATCH --job-name=edgekv-vllm
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s,gpu-a100,gpu-h100,gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --constraint="L40S|A100|H100|H200"
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
# (no --requeue: a requeued run would overwrite its own run directory)
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
export VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
[ -f "$VLLM_ENV/.complete" ] || { echo "$VLLM_ENV not complete (build_env_vllm033.sbatch)"; exit 2; }
export HF_HOME=${HF_HOME:-$HOME/scratch/edgekv/hf_home}
export PATH="$VLLM_ENV/bin:$PATH"
source scripts/remote/pace/env.sh
export PYTHONUNBUFFERED=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1     # the engine core in its own process: its busy loop is what keeps JIT timers alive
ARM=${ARM:-edgekv_proactive}
WORKLOAD=${WORKLOAD:-agentx}; POOL=${POOL:-similar}; SESSIONS=${SESSIONS:-8}; REGIME=${REGIME:-lab_mid}; SEED=${SEED:-0}
MAXREQ=${MAXREQ:-10}; SCHEDULE=${SCHEDULE:-sim}; K=${K:-1}; LINK=${LINK:-campus_wan_phoenix}
KV=${KV:-8589934592}; CPU_GB=${CPU_GB:-8}; MAXLEN=${MAXLEN:-65536}; MAXSEQS=${MAXSEQS:-8}; MAXTOK=${MAXTOK:-fixed:1}
CALIB=${CALIB:-pace_gpu_vllm033}; RECOMPUTE_SCALE=${RECOMPUTE_SCALE:-1.0}; HEADROOM=${HEADROOM:-64}; JIT=${JIT:-true}
WARM=${WARM:-0}                               # 1 = client-side JIT warm requests as well (fallback)
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
NAME=${NAME:-ekv_${ARM}_${POOL}${SESSIONS}_${REGIME}_${LINK}_k${K}}
STARTUP_WAIT_S=${STARTUP_WAIT_S:-2700}
# CALIB=auto: the 0.33 calibration measured on THIS node's GPU class, so R(n) in the cost tables matches
# the engine that runs; falls back along
# the list and records what it used in run.json.
if [ "$CALIB" = auto ]; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr 'A-Z' 'a-z')
    GPUCLASS=$(printf '%s' "$GPU_NAME" | grep -oE "h200|h100|a100|a40|l40s" | head -1 || true)
    if printf '%s' "$GPU_NAME" | grep -q blackwell; then
        GPUCLASS=blackwell_2g48
    fi
    for c in "pace_gpu_${GPUCLASS}_vllm033" pace_gpu_vllm033 pace_gpu; do
        [ -f "calibration/$c.yaml" ] && { CALIB=$c; break; }
    done
    echo "== CALIB=auto -> $CALIB (gpu class ${GPUCLASS:-unknown})"
fi
[ -f "calibration/$CALIB.yaml" ] || { echo "calibration/$CALIB.yaml missing (calib_gpu.sbatch on $VLLM_ENV); falling back to pace_gpu_vllm033"; CALIB=pace_gpu_vllm033; }
case "$ARM" in
    lru|cpu_lru|tiering_lru|edgekv_lazy|edgekv_proactive|edgekv_place_stock_fetch|edgekv_stock_place_fetch) ;;
    *) echo "unknown ARM=$ARM"; exit 2 ;;
esac
case "$REGIME" in lab_fast|lab_mid|stress_1s) ;; *) echo "unsupported REGIME=$REGIME"; exit 2 ;; esac
MODE=lazy
case "$ARM" in
    edgekv_proactive) MODE=proactive ;;
    edgekv_place_stock_fetch|edgekv_stock_place_fetch) MODE=${ABLATION_MODE:-proactive} ;;
esac
case "$MODE" in lazy|proactive) ;; *) echo "unsupported ablation mode: $MODE"; exit 2 ;; esac
PLACEMENT_PROFILE=edgekv; FETCH_PROFILE=edgekv
case "$ARM" in
    edgekv_place_stock_fetch) FETCH_PROFILE=stock ;;
    edgekv_stock_place_fetch) PLACEMENT_PROFILE=stock ;;
    lru|cpu_lru|tiering_lru) PLACEMENT_PROFILE=stock; FETCH_PROFILE=stock ;;
esac
# Two ports (vLLM API, local kv server = PORT+1) that are free *now* on this node. The old
# 20000 + JOBID % 20000 put consecutive job ids one apart, so two cells of one submission landing on the same
# node collided (15807965: its API port was 15807964's kv server; "Address already in use", 49 s of H200).
PORT=$("$VLLM_ENV/bin/python" - <<'PY'
import random, socket
for _ in range(200):
    p = random.randint(20000, 39000)
    try:
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", p)); b.bind(("127.0.0.1", p + 1))
        print(p); break
    except OSError:
        continue
else:
    raise SystemExit("no free port pair")
PY
) || { echo "no free port pair"; exit 1; }
echo "== ports: api $PORT, kv server $(( PORT + 1 ))"
DIR=results/raw/pace/runner/${NAME}_${SLURM_JOB_ID}
mkdir -p "$DIR"; echo "$SLURM_JOB_ID" > "$DIR/owner.job"
# The code this run executes. SRC_SNAPSHOT (set by e6_grid.sh at SUBMISSION time) is a copy of src/ taken when the
# job was submitted, so edits to the working tree while the job waits in the queue cannot change what it runs;
# without it, src/ is copied now (the pre-2026-11-17 behaviour, which froze src/ for as long as anything was queued).
if [ -n "${SRC_SNAPSHOT:-}" ] && [ -d "$SRC_SNAPSHOT" ]; then
    cp -r "$SRC_SNAPSHOT" "$DIR/src_snapshot"; echo "== src from submit-time snapshot $SRC_SNAPSHOT ($(cat "$SRC_SNAPSHOT/SNAPSHOT.txt" 2>/dev/null))"
else
    cp -r src "$DIR/src_snapshot"; echo "== src copied at job start (no SRC_SNAPSHOT)"
fi
export PYTHONPATH="$PWD/$DIR/src_snapshot"
export EDGEKV_ROOT="$PWD"
# SERVER_ROOT: node-local by default. PACE gives each job a private /tmp that is REMOVED at the embers
# preemption signal (jobs > 1 h: PreemptExemptTime 1 h, then GraceTime 1 h) -- grid cells 15446665-77 lost
# their server tier at +1 h and ran on without it. SERVER_ROOT=... overrides (e.g. /dev/shm/...), and the
# mount is recorded so a run can be checked against this.
SERVER_ROOT=${SERVER_ROOT:-${TMPDIR:-/tmp}/edgekv_server_$SLURM_JOB_ID}
mkdir -p "$SERVER_ROOT"
FSTYPE=$(stat -f -c %T "$SERVER_ROOT")
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname) $SLURM_JOB_PARTITION; arm=$ARM mode=$MODE workload=$WORKLOAD/$POOL x$SESSIONS $REGIME seed=$SEED maxreq=$MAXREQ schedule=$SCHEDULE K=$K link=$LINK kv=$KV cpu=${CPU_GB}G calib=$CALIB env=$VLLM_ENV"
echo "== server tier root $SERVER_ROOT ($FSTYPE): $(df -h "$SERVER_ROOT" | tail -1)"; free -g | head -2
echo "== server root mount: $(findmnt -T "$SERVER_ROOT" -n -o TARGET,SOURCE,FSTYPE,OPTIONS 2>/dev/null | head -1); TMPDIR=${TMPDIR:-unset}; qos=${SLURM_JOB_QOS:-?}"
GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/[[:space:]]*$//')
GPUMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1 | sed 's/[[:space:]]*$//')
echo "== allocated GPU: $GPUNAME ($GPUMEM)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
printf '{"gpu":"%s","gpu_memory_total":"%s","slurm_job":"%s","slurm_partition":"%s","node":"%s","allocated_at":"%s"}\n' \
    "$GPUNAME" "$GPUMEM" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION" "$(hostname)" "$(date -Is)" > "$DIR/allocation.json"
lim=$(squeue -h -j "$SLURM_JOB_ID" -o %l); secs=$(echo "$lim" | awk -F'[-:]' '{ if (NF==4) print $1*86400+$2*3600+$3*60+$4; else if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
WALL_BUDGET=${WALL_BUDGET_OVERRIDE_S:-$(( secs - 900 ))}
t0=$(date +%s)
CPU_BYTES=$(( CPU_GB * 1073741824 ))
# KV_TIER=fs (default): the server tier is files on $SERVER_ROOT behind the emulated link (LinkShapedFsTier).
# KV_TIER=remote: the server tier is the EdgeKV blob service (edgekv.kvserver) reached over TCP (RemoteKVTier),
#   still behind the emulated link. KV_SERVER=local starts the service as a separate process on this node
#   (localhost TCP: real serialisation and process boundary, same machine); KV_SERVER=host:port uses one started
#   elsewhere (kvserver.sbatch on another node); KV_SERVER=/path/to/file reads host:port from that rendezvous file
#   (written by kvserver.sbatch), waiting up to KV_SERVER_WAIT_S for it. 2026-11-17.
KV_TIER=${KV_TIER:-fs}; KV_SERVER=${KV_SERVER:-local}; KV_SERVER_GIB=${KV_SERVER_GIB:-64}; KV_SERVER_WAIT_S=${KV_SERVER_WAIT_S:-600}
KVSERVER_PID=""; KV_HOST=""; KV_PORT=""
if [ "$KV_TIER" = remote ]; then
    if [ "$KV_SERVER" = local ]; then
        KV_HOST=127.0.0.1; KV_PORT=$(( PORT + 1 ))
        "$PY" -m edgekv.kvserver --host 127.0.0.1 --port "$KV_PORT" --capacity-gib "$KV_SERVER_GIB" \
            --stats-path "$PWD/$DIR/kvserver_stats.json" --stats-every 10 > "$DIR/kvserver.log" 2>&1 &
        KVSERVER_PID=$!
    elif [ -f "$KV_SERVER" ] || [[ "$KV_SERVER" == /* ]]; then
        for _ in $(seq 1 $(( KV_SERVER_WAIT_S / 5 ))); do [ -s "$KV_SERVER" ] && break; sleep 5; done
        [ -s "$KV_SERVER" ] || { echo "kv server rendezvous file $KV_SERVER never appeared"; exit 1; }
        KV_HOST=$(cut -d: -f1 "$KV_SERVER"); KV_PORT=$(cut -d: -f2 "$KV_SERVER")
    else
        KV_HOST=${KV_SERVER%:*}; KV_PORT=${KV_SERVER##*:}
    fi
    for _ in $(seq 1 60); do "$PY" -c "import socket,sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 2).close()" "$KV_HOST" "$KV_PORT" 2>/dev/null && break; sleep 2; done
    "$PY" -c "import socket,sys; socket.create_connection((sys.argv[1], int(sys.argv[2])), 2).close()" "$KV_HOST" "$KV_PORT" || { echo "kv server $KV_HOST:$KV_PORT unreachable"; [ -n "$KVSERVER_PID" ] && tail -5 "$DIR/kvserver.log"; exit 1; }
    echo "== kv server tier: $KV_HOST:$KV_PORT (KV_SERVER=$KV_SERVER, capacity ${KV_SERVER_GIB} GiB when local)"
    TIER="{\"type\":\"RemoteKVTier\",\"module_path\":\"edgekv.vllm_ext.remote_tier\",\"host\":\"$KV_HOST\",\"port\":$KV_PORT,\"link_profile\":\"$LINK\",\"K\":$K,\"n_read_threads\":4,\"n_write_threads\":4,\"counters_path\":\"$PWD/$DIR/link_counters.json\"}"
else
    TIER="{\"type\":\"LinkShapedFsTier\",\"module_path\":\"edgekv.vllm_ext.link_tier\",\"root_dir\":\"$SERVER_ROOT\",\"link_profile\":\"$LINK\",\"K\":$K,\"n_read_threads\":4,\"n_write_threads\":4,\"counters_path\":\"$PWD/$DIR/link_counters.json\"}"
fi
case "$ARM" in
    lru)
        KVT=() ;;
    cpu_lru)
        KVT=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$CPU_BYTES,\"block_size\":64}}") ;;
    tiering_lru)
        KVT=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":$CPU_BYTES,\"block_size\":64,\"secondary_tiers\":[$TIER]}}") ;;
    edgekv_*)
        POLICY=DeclaredNeedCachePolicy; [ "$PLACEMENT_PROFILE" = stock ] && POLICY=TrackingLRUCachePolicy
        KVT=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"EdgeKVOffloadingSpec\",\"spec_module_path\":\"edgekv.vllm_ext.spec\",\"cpu_bytes_to_use\":$CPU_BYTES,\"block_size\":64,\"eviction_policy\":\"$POLICY\",\"cache_policy_module_path\":\"edgekv.vllm_ext.policy\",\"secondary_tiers\":[$TIER],\"edgekv\":{\"mode\":\"$MODE\",\"placement_profile\":\"$PLACEMENT_PROFILE\",\"fetch_profile\":\"$FETCH_PROFILE\",\"calibration\":\"$CALIB\",\"model\":\"qwen2.5-7b\",\"device\":\"server_gpu\",\"link_profile\":\"$LINK\",\"K\":$K,\"recompute_scale\":$RECOMPUTE_SCALE,\"amortisation_k\":2.0,\"headroom_chunks\":$HEADROOM,\"jit\":$JIT,\"jit_slack\":1.0,\"sample_pool\":256,\"log_dir\":\"$PWD/$DIR\"}}}") ;;
esac
[ ${#KVT[@]} -gt 0 ] && { echo "== kv-transfer-config:"; echo "${KVT[1]}" | tee "$DIR/kvt.json"; }
ROPE=$(python3 -c "print(max(1.0, $MAXLEN / 32768))")
MAXPOS=$(python3 -c "import math; print(max(32768, int(math.ceil(32768 * $ROPE))))")   # vLLM>=0.33 wants max_position_embeddings pre-scaled by the YaRN factor
"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --served-model-name qwen \
    --enable-prefix-caching --enable-prompt-tokens-details --block-size 16 \
    --max-model-len "$MAXLEN" --max-num-seqs "$MAXSEQS" --gpu-memory-utilization 0.9 --seed 0 \
    --hf-overrides "{\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":$ROPE,\"original_max_position_embeddings\":32768},\"max_position_embeddings\":$MAXPOS}" \
    --kv-cache-memory-bytes "$KV" "${KVT[@]}" > "$DIR/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 $(( STARTUP_WAIT_S / 5 ))); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "server died"; grep -iE "error|Traceback|edgekv" "$DIR/server.log" | tail -30 | cut -c1-300; exit 1; }
    sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "server did not come up"; tail -20 "$DIR/server.log"; kill $SERVER_PID 2>/dev/null; exit 1; }
echo "== server up after $(( $(date +%s) - t0 )) s"
grep -iE "GPU KV cache size|out-of-tree|EdgeKV|secondary tier|Tiering|OffloadingConnector|offload" "$DIR/server.log" | head -12 | cut -c1-220
kv_tokens=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$DIR/server.log" | head -1 | tr -d ',' | grep -oE "[0-9]+")
WALL_BUDGET=$(( WALL_BUDGET - ( $(date +%s) - t0 ) ))
WARMFLAGS=()
[ "$WARM" = 1 ] && WARMFLAGS=(--jit-warm-request --fetch-bps "$(python3 -c "
import yaml;d=yaml.safe_load(open('calibration/link_profiles.yaml'));print([p for p in d['profiles'] if p['name']=='$LINK'][0]['bandwidth_bps']*$K)")")
"$PY" -m edgekv.runner.simdrive --workload "$WORKLOAD" --pool "$POOL" --sessions "$SESSIONS" --regime "$REGIME" --seed "$SEED" \
    --max-req "$MAXREQ" --schedule "$SCHEDULE" --K "$K" --arm "$ARM" --mode "$MODE" \
    --placement-profile "$PLACEMENT_PROFILE" --fetch-profile "$FETCH_PROFILE" --link "$LINK" \
    --labgen-trace "${LABGEN_TRACE:-results/e7/job_6425462_h100/trace.json}" \
    --run-dir "$DIR" --base-url "http://127.0.0.1:$PORT" --model qwen --max-tokens "$MAXTOK" \
    --kv-cache-memory-bytes "$KV" --max-num-seqs "$MAXSEQS" --wall-budget-s "$WALL_BUDGET" "${WARMFLAGS[@]}" > "$DIR/simdrive.log" 2>&1 &
driver_pid=$!
kvserver_exit=null
if [[ -n "$KVSERVER_PID" && "$ARM" != lru && "$ARM" != cpu_lru ]]; then
    while kill -0 "$driver_pid" 2>/dev/null && kill -0 "$KVSERVER_PID" 2>/dev/null; do
        sleep 2
    done
    if ! kill -0 "$KVSERVER_PID" 2>/dev/null; then
        wait "$KVSERVER_PID"
        kvserver_exit=$?
        echo "Local KV server exited during replay (status $kvserver_exit); failing cell." >&2
        KVSERVER_PID=""
        kill "$driver_pid" 2>/dev/null || true
    fi
fi
wait "$driver_pid"
rc=$?
[ "$kvserver_exit" = null ] || rc=1
tail -4 "$DIR/simdrive.log"
curl -s "http://127.0.0.1:$PORT/metrics" | grep -E '^vllm:(prefix_cache_(queries|hits)|num_preemptions|gpu_cache_usage_perc|kv_offload)' > "$DIR/metrics_after.txt"
# printf, not a here-document: bash puts heredocs in a TMPDIR temp file, and after an embers preemption
# signal TMPDIR is gone ("cannot create temp file for here-document" -> 0-byte run.json in 15446663-77).
VLLMVER=$("$PY" -c 'import vllm;print(vllm.__version__)' 2>/dev/null)
GITSHA=$(git rev-parse --short HEAD 2>/dev/null)
SERVER_MOUNT=$(findmnt -T "$SERVER_ROOT" -n -o SOURCE,FSTYPE 2>/dev/null | head -1)
PREEMPTED=$(sacct -j "$SLURM_JOB_ID" -X -n -o State 2>/dev/null | tr -d ' ' | head -1)
printf '%s\n' "{\"run\": \"$NAME\", \"arm\": \"$ARM\", \"mode\": \"$MODE\", \"workload\": \"$WORKLOAD\", \"pool\": \"$POOL\", \"sessions\": $SESSIONS, \"regime\": \"$REGIME\",
 \"seed\": $SEED, \"max_req\": $MAXREQ, \"schedule\": \"$SCHEDULE\", \"K\": $K, \"link_profile\": \"$LINK\", \"link_scaled_by_K\": $([ "$K" = 1 ] && echo false || echo true),
 \"kv_cache_memory_bytes\": $KV, \"kv_cache_size_tokens\": ${kv_tokens:-null}, \"cpu_staging_bytes\": $CPU_BYTES, \"block_size\": 16, \"offload_chunk_tokens\": 64,
 \"gpu_memory_utilization\": 0.9, \"model\": \"$MODEL\", \"max_model_len\": $MAXLEN, \"max_num_seqs\": $MAXSEQS, \"max_tokens\": \"$MAXTOK\",
 \"calibration\": \"$CALIB\", \"recompute_scale\": $RECOMPUTE_SCALE, \"headroom_chunks\": $HEADROOM, \"jit\": $JIT, \"warm_requests\": $WARM,
 \"placement_profile\": \"$PLACEMENT_PROFILE\", \"fetch_profile\": \"$FETCH_PROFILE\", \"timing_mode\": \"$([ \"$REGIME\" = stress_1s ] && echo stress_1s || echo trace)\", \"synthetic_gap_s\": $([ \"$REGIME\" = stress_1s ] && echo 1.0 || echo null),
 \"server_root\": \"$SERVER_ROOT\", \"server_root_fstype\": \"$FSTYPE\", \"server_root_mount\": \"$SERVER_MOUNT\", \"server_root_present_at_end\": $([ -d "$SERVER_ROOT" ] && echo true || echo false),
 \"kv_tier\": \"$KV_TIER\", \"kv_server\": \"${KV_HOST:+$KV_HOST:$KV_PORT}\", \"kv_server_mode\": \"$([ "$KV_TIER" = remote ] && echo "$KV_SERVER" || echo "")\",
 \"gpu\": \"$GPUNAME\", \"slurm_job\": \"$SLURM_JOB_ID\", \"slurm_qos\": \"${SLURM_JOB_QOS:-}\", \"slurm_state_at_end\": \"$PREEMPTED\", \"node\": \"$(hostname)\",
 \"vllm_env\": \"$VLLM_ENV\", \"vllm_version\": \"$VLLMVER\", \"kvserver_unexpected_exit\": $kvserver_exit, \"kv_server_gib\": \"$KV_SERVER_GIB\", \"simdrive_rc\": $rc, \"git_sha\": \"$GITSHA\"}" > "$DIR/run.json"
python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$DIR/run.json" || echo "== WARNING: run.json is not valid JSON"
# wait for the vLLM server only: a bare `wait` also waits for the kv server started below, which is killed only
# after this line -- 15764231/15764356 idled an hour here until embers preempted them
kill $SERVER_PID 2>/dev/null; sleep 5; kill -9 $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null
[ -f "$DIR/edgekv_counters.json" ] && echo "== edgekv counters: $(tr -d '\n ' < "$DIR/edgekv_counters.json" | cut -c1-400)"
[ -f "$DIR/link_counters.json" ] && echo "== link counters: $(tr -d '\n ' < "$DIR/link_counters.json" | cut -c1-300)"
if [ -n "$KVSERVER_PID" ]; then
    kill "$KVSERVER_PID" 2>/dev/null; sleep 2; kill -9 "$KVSERVER_PID" 2>/dev/null
    [ -f "$DIR/kvserver_stats.json" ] && echo "== kv server stats: $(tr -d '\n ' < "$DIR/kvserver_stats.json" | cut -c1-300)"
fi
du -sh "$SERVER_ROOT" 2>/dev/null; rm -rf "$SERVER_ROOT"
echo "== $(date -Is) done rc=$rc"
exit $rc
