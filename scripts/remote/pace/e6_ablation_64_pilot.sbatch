#!/usr/bin/env bash
# 64-session AgentX pilot: Tiering LRU baseline vs full proactive EdgeKV.
# The two arms run concurrently as separate one-GPU array tasks. Each session
# makes two requests, giving one reusable return; fixed:64 exercises decode/KV use.
#
# Submit from the repository root on PACE:
#   sbatch scripts/remote/pace/e6_ablation_64_pilot.sbatch
# Resume with: sbatch --export=ALL,MATRIX_TAG=<tag> this script
# Override GPU class, environment, or workload with sbatch --export=ALL,...
#   e.g. --export=ALL,MATRIX_TAG=e6agentx64_try1,MAXSEQS=64
#
# The pilot intentionally limits each session to two requests. It checks that
# 64-session scheduling and the configured KV capacity work before a full sweep.
# It does not replace the 10-request-per-session ablation.
#SBATCH --job-name=e6-64pilot
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --constraint=L40S
#SBATCH --array=0-1%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=results/raw/pace/slurm-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"

export VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
source scripts/remote/pace/env.sh
export PYTHONUNBUFFERED=1 VLLM_ENABLE_V1_MULTIPROCESSING=1

TAG=${MATRIX_TAG:-e6agentx64pilot_${SLURM_ARRAY_JOB_ID}}
ARMS=(tiering_lru edgekv_proactive)
idx=${SLURM_ARRAY_TASK_ID:?submit as a 0-1 array}
[ "$idx" -ge 0 ] && [ "$idx" -lt "${#ARMS[@]}" ] || { echo "invalid array task: $idx" >&2; exit 2; }
ARM=${ARMS[$idx]}
SESSIONS=${SESSIONS:-64}
MAXREQ=${MAXREQ:-2}
MAXSEQS=${MAXSEQS:-64}
MAXTOK=${MAXTOK:-fixed:64}
LINK=${LINK:-lan_40g}
KV=${KV:-8589934592}
CPU_GB=${CPU_GB:-8}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
CALIB=${CALIB:-auto}
CELL_BUDGET_S=${CELL_BUDGET_S:-18000}
PROGRESS="results/raw/pace/ablation_progress/${TAG}_${ARM}_64pilot.csv"
mkdir -p "$(dirname "$PROGRESS")"
EXPECTED_REQUESTS=$((SESSIONS * MAXREQ))
LOCK="results/raw/pace/ablation_progress/${TAG}_${ARM}_64pilot.env"
CONFIG=$(printf '%s\n' "sessions=$SESSIONS" "maxreq=$MAXREQ" "maxseqs=$MAXSEQS" \
    "max_tokens=$MAXTOK" "link=$LINK" "kv=$KV" "cpu_gb=$CPU_GB" \
    "model=$MODEL" "calib=$CALIB" "constraint=L40S" "cell_budget_s=$CELL_BUDGET_S")
if [ -f "$LOCK" ]; then
    if [ "$(cat "$LOCK")" != "$CONFIG" ]; then
        echo "pilot settings differ from $LOCK; use a new MATRIX_TAG" >&2
        exit 2
    fi
else
    printf '%s\n' "$CONFIG" > "$LOCK"
fi
if [ ! -f "$PROGRESS" ]; then
    printf 'arm,sessions,maxreq,max_tokens,exit_code,started,finished,run_dir\n' > "$PROGRESS"
fi

if [ ! -f "$VLLM_ENV/.complete" ]; then
    echo "incomplete vLLM environment: $VLLM_ENV" >&2
    exit 2
fi
if [ ! -x "$VLLM_ENV/bin/ninja" ]; then
    echo "ninja missing from $VLLM_ENV/bin; install it into the vLLM environment first" >&2
    exit 2
fi

export WORKLOAD=agentx POOL=similar REGIME=lab_mid SEED=0 SCHEDULE=sim K=1
export SESSIONS MAXREQ MAXSEQS MAXTOK LINK KV CPU_GB MODEL CALIB
export KV_TIER=remote KV_SERVER=local

complete_cell() {
    local name=$1 d
    for d in results/raw/pace/runner/"${name}"_*; do
        [ -d "$d" ] || continue
        "$PY" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); m=json.loads((p/"manifest.json").read_text()); s=json.loads((p/"simdrive_summary.json").read_text()); r=json.loads((p/"run.json").read_text()); ok=(m.get("status")=="completed" and s.get("requests")==int(sys.argv[2]) and s.get("errors")==0 and s.get("cancelled_sessions")==0 and r.get("simdrive_rc")==0); raise SystemExit(0 if ok else 1)' "$d" "$EXPECTED_REQUESTS" 2>/dev/null
        if [ "$?" -eq 0 ]; then
            echo "$d"
            return 0
        fi
    done
    return 1
}

echo "== 64-session pilot tag=$TAG arm=$ARM sessions=$SESSIONS maxreq=$MAXREQ expected_requests=$EXPECTED_REQUESTS maxseqs=$MAXSEQS output=$MAXTOK link=$LINK GPU=L40S"
echo "== model=$MODEL KV=$KV CPU_GB=$CPU_GB CALIB=$CALIB vLLM_ENV=$VLLM_ENV"
echo "== one arm per array task; two L40S GPUs requested concurrently"

NAME="${TAG}_${ARM}"
found=$(complete_cell "$NAME" 2>/dev/null) && {
    echo "== resume: already complete arm=$ARM at $found"
    printf '%s,%s,%s,%s,0,skipped,skipped,%s\n' "$ARM" "$SESSIONS" "$MAXREQ" "$MAXTOK" "$found" >> "$PROGRESS"
    exit 0
}

started=$(date -Is)
echo "== starting arm=$ARM; per-cell wall budget ${CELL_BUDGET_S}s"
ARM="$ARM" NAME="$NAME" WALL_BUDGET_OVERRIDE_S="$CELL_BUDGET_S" \
    bash scripts/remote/pace/edgekv_vllm.sbatch
rc=$?
found=$(find results/raw/pace/runner -maxdepth 1 -type d -name "${NAME}_*" -print | sort | tail -1)
if [ "$rc" -ne 0 ] || ! complete_cell "$NAME" >/dev/null 2>&1; then
    [ "$rc" -ne 0 ] || rc=1
    echo "== arm did not complete cleanly: $ARM rc=$rc dir=${found:-missing}" >&2
fi
printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$ARM" "$SESSIONS" "$MAXREQ" "$MAXTOK" "$rc" "$started" "$(date -Is)" "$found" >> "$PROGRESS"
echo "== progress: $PROGRESS"
cat "$PROGRESS"
echo "== run artifacts: results/raw/pace/runner/${TAG}_*"
[ "$rc" -eq 0 ]
