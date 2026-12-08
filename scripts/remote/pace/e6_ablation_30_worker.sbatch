#!/usr/bin/env bash
# One worker per arm. Each worker runs 2 gap profiles x (1 TTFT + 2 throughput cells).
# The submit wrapper requests one GPU and 16 hours for each of the five array tasks.
#SBATCH --job-name=e6-ablate30
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --output=results/raw/pace/slurm-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
export VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
export HF_HOME=${HF_HOME:-$HOME/scratch/edgekv/hf_home}
export PATH="$VLLM_ENV/bin:$PATH"
source scripts/remote/pace/env.sh
export ABLATION_MODE=proactive
export PYTHONUNBUFFERED=1 VLLM_ENABLE_V1_MULTIPROCESSING=1

TAG=${MATRIX_TAG:?MATRIX_TAG is required}
idx=${SLURM_ARRAY_TASK_ID:?submit this worker as a 0-4 array}
ARMS=(lru tiering_lru edgekv_place_stock_fetch edgekv_stock_place_fetch edgekv_proactive)
[ "$idx" -ge 0 ] && [ "$idx" -lt "${#ARMS[@]}" ] || { echo "invalid array index: $idx"; exit 2; }
ARM=${ARMS[$idx]}
SEED=${SEED:-0}; MAXREQ=${MAXREQ:-10}; LINK=${LINK:-lan_40g}; KV=${KV:-8589934592}; CPU_GB=${CPU_GB:-8}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}; CALIB=${CALIB:-auto}
export SEED MAXREQ LINK KV CPU_GB MODEL CALIB
export KV_TIER=remote KV_SERVER=local WORKLOAD=agentx POOL=similar SCHEDULE=sim K=1
export SRC_SNAPSHOT=${SRC_SNAPSHOT:-}

PROGRESS="results/raw/pace/ablation_progress/${TAG}_${ARM}.csv"
mkdir -p "$(dirname "$PROGRESS")"
if [ ! -f "$PROGRESS" ]; then
    printf 'seed,arm,gap,workload_mode,sessions,exit_code,started,finished,run_dir\n' > "$PROGRESS"
fi

# A cell only counts as done if the manifest is finalized and both the runner and
# simulator report success with at least one completed request. Failed/incomplete
# artifacts are retained and the cell is rerun under a fresh Slurm job directory.
cell_is_complete() {
    local name=$1 d
    for d in results/raw/pace/runner/"${name}"_*; do
        [ -d "$d" ] || continue
        "$PY" -c 'import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); run=json.loads((p/"run.json").read_text()); manifest=json.loads((p/"manifest.json").read_text()); summary=json.loads((p/"simdrive_summary.json").read_text()); ok=(run.get("simdrive_rc")==0 and manifest.get("status")=="completed" and summary.get("errors")==0 and summary.get("requests",0)>0 and summary.get("cancelled_sessions",0)==0); raise SystemExit(0 if ok else 1)' "$d" 2>/dev/null
        if [ "$?" -eq 0 ]; then
            echo "$d"
            return 0
        fi
    done
    return 1
}

T0=$(date +%s)
failed=0
attempted=0
stopped=0
run_cell() {
    local gap=$1 mode=$2 sessions=$3 label=$4 name="$TAG" started ended rc cell_rc found elapsed remaining
    name="${name}_s${SEED}_${ARM}_${gap}_${label}"
    # Keep earlier lazy component runs under their original names on resume.
    case "$ARM" in
        edgekv_place_stock_fetch|edgekv_stock_place_fetch) name="${name}_proactive" ;;
    esac
    found=$(cell_is_complete "$name" 2>/dev/null) && {
        echo "== resume: already complete arm=$ARM gap=$gap mode=$mode sessions=$sessions at $found"
        printf '%s,%s,%s,%s,%s,0,skipped,skipped,%s\n' "$SEED" "$ARM" "$gap" "$mode" "$sessions" "$found" >> "$PROGRESS"
        return 0
    }

    elapsed=$(( $(date +%s) - T0 ))
    remaining=$(( 57600 - elapsed - 900 ))
    if [ "$remaining" -lt 300 ]; then
        echo "== stopping arm=$ARM before next cell; only ${remaining}s remain (keeping 15-minute report margin)"
        stopped=1
        return 99
    fi
    attempted=$((attempted + 1))
    started=$(date -Is)
    export ARM REGIME=$gap SESSIONS=$sessions NAME="${name}"
    if [ "$mode" = ttft ]; then MAXTOK=fixed:1; else MAXTOK=fixed:64; fi
    export MAXTOK WALL_BUDGET_OVERRIDE_S=$remaining
    echo "== cell arm=$ARM gap=$gap mode=$mode sessions=$sessions max_tokens=$MAXTOK"
    bash scripts/remote/pace/edgekv_vllm.sbatch
    rc=$?
    ended=$(date -Is)
    found=$(find results/raw/pace/runner -maxdepth 1 -type d -name "${name}_*" -print | sort | tail -1)
    cell_rc=$rc
    if [ "$rc" -ne 0 ] || ! cell_is_complete "$name" >/dev/null 2>&1; then
        failed=$((failed + 1))
        [ "$cell_rc" -ne 0 ] || cell_rc=1
        echo "== cell did not finish cleanly arm=$ARM gap=$gap mode=$mode sessions=$sessions rc=$rc"
    fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$SEED" "$ARM" "$gap" "$mode" "$sessions" "$cell_rc" "$started" "$ended" "$found" >> "$PROGRESS"
    return 0
}

for gap in lab_mid stress_1s; do
    run_cell "$gap" ttft 8 ttft_s8 || { [ "$?" -eq 99 ] && break; }
    run_cell "$gap" throughput 2 throughput_s2 || { [ "$?" -eq 99 ] && break; }
    run_cell "$gap" throughput 8 throughput_s8 || { [ "$?" -eq 99 ] && break; }
done

echo "== arm=$ARM attempted_this_run=$attempted failed_this_run=$failed stopped_for_time=$stopped progress=$PROGRESS"
cat "$PROGRESS"
[ "$failed" -eq 0 ] || exit 1
[ "$stopped" -eq 0 ] || exit 1
