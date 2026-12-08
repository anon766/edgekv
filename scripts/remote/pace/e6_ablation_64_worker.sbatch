#!/usr/bin/env bash
# One per-arm worker for the 64-session LabGen ablation. Each worker runs the
# lab_mid trace in fixed:1 and fixed:64 modes, with successful cells resumable.
# Set RUN_TTFT=0 to run only the fixed:64 throughput cell.
# The submit wrapper supplies the arm array, GPU constraint, time, and campaign tag.
#SBATCH --job-name=e6-ab64
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --output=results/raw/pace/slurm-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"

export VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
source scripts/remote/pace/env.sh
export ABLATION_MODE=proactive
export PYTHONUNBUFFERED=1 VLLM_ENABLE_V1_MULTIPROCESSING=1

TAG=${MATRIX_TAG:?MATRIX_TAG is required}
idx=${SLURM_ARRAY_TASK_ID:?submit as an array 0-4}
ARMS=(lru tiering_lru edgekv_place_stock_fetch edgekv_stock_place_fetch edgekv_proactive)
[ "$idx" -ge 0 ] && [ "$idx" -lt "${#ARMS[@]}" ] || { echo "invalid task index: $idx" >&2; exit 2; }
ARM=${ARMS[$idx]}
SEED=${SEED:-0}; SESSIONS=${SESSIONS:-64}; MAXREQ=${MAXREQ:-10}; MAXSEQS=${MAXSEQS:-64}
LINK=${LINK:-lan_40g}; KV=${KV:-8589934592}; CPU_GB=${CPU_GB:-8}
K=${K:-1}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}; CALIB=${CALIB:-auto}
WORKLOAD=${WORKLOAD:-labgen}; LABGEN_TRACE=${LABGEN_TRACE:-$SLURM_SUBMIT_DIR/results/e7/job_6425462_h100/trace.json}
TIME_LIMIT_S=${TIME_LIMIT_S:-57600}
RUN_TTFT=${RUN_TTFT:-1}
RUN_THROUGHPUT=${RUN_THROUGHPUT:-1}
case "$RUN_TTFT:$RUN_THROUGHPUT" in
    0:0) echo "select at least one cell (RUN_TTFT or RUN_THROUGHPUT)" >&2; exit 2 ;;
    0:1|1:0|1:1) ;;
    *) echo "RUN_TTFT and RUN_THROUGHPUT must be 0 or 1" >&2; exit 2 ;;
esac
CELL_COUNT=$((RUN_TTFT + RUN_THROUGHPUT))
if [ "$WORKLOAD" = labgen ]; then
    [ -s "$LABGEN_TRACE" ] || { echo "LabGen trace missing: $LABGEN_TRACE" >&2; exit 2; }
    EXPECTED_REQUESTS=$(LABGEN_TRACE="$LABGEN_TRACE" SESSIONS="$SESSIONS" MAXREQ="$MAXREQ" "$VLLM_ENV/bin/python" -c \
        'import json,os; d=json.load(open(os.environ["LABGEN_TRACE"])); ss=d if isinstance(d,list) else d["sessions"]; n=int(os.environ["SESSIONS"]); m=int(os.environ["MAXREQ"]); print(sum(min(m,len(ss[i%len(ss)]["requests"])) for i in range(n)))')
else
    EXPECTED_REQUESTS=$((SESSIONS * MAXREQ))
fi
export ARM SEED SESSIONS MAXREQ MAXSEQS LINK KV CPU_GB MODEL CALIB
export WORKLOAD POOL=similar REGIME=lab_mid SCHEDULE=sim K LABGEN_TRACE
export KV_TIER=remote KV_SERVER=local SRC_SNAPSHOT=${SRC_SNAPSHOT:-}

PROGRESS="results/raw/pace/ablation_progress/${TAG}_${ARM}_session${SESSIONS}.csv"
mkdir -p "$(dirname "$PROGRESS")"
if [ ! -f "$PROGRESS" ]; then
    printf 'seed,arm,gap,workload_mode,sessions,maxreq,max_tokens,exit_code,started,finished,run_dir\n' > "$PROGRESS"
fi
if [ ! -f "$VLLM_ENV/.complete" ]; then
    echo "incomplete vLLM environment: $VLLM_ENV" >&2
    exit 2
fi
if [ ! -x "$VLLM_ENV/bin/ninja" ]; then
    echo "ninja missing from $VLLM_ENV/bin; install it into the vLLM environment first" >&2
    exit 2
fi

cell_is_complete() {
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

T0=$(date +%s)
failed=0
stopped=0
cell_index=0
run_cell() {
    local mode=$1 max_tokens=$2 label=$3 name started ended rc found elapsed remaining cells_left budget
    name="${TAG}_s${SEED}_${ARM}_lab_mid_${label}_s${SESSIONS}"
    # Keep earlier lazy component runs under their original names on resume.
    case "$ARM" in
        edgekv_place_stock_fetch|edgekv_stock_place_fetch) name="${name}_proactive" ;;
    esac
    found=$(cell_is_complete "$name" 2>/dev/null) && {
        echo "== resume: already complete arm=$ARM mode=$mode sessions=$SESSIONS at $found"
        printf '%s,%s,lab_mid,%s,%s,%s,%s,0,skipped,skipped,%s\n' \
            "$SEED" "$ARM" "$mode" "$SESSIONS" "$MAXREQ" "$max_tokens" "$found" >> "$PROGRESS"
        cell_index=$((cell_index + 1))
        return 0
    }

    elapsed=$(( $(date +%s) - T0 ))
    remaining=$(( TIME_LIMIT_S - elapsed - 900 ))
    if [ "$remaining" -lt 300 ]; then
        echo "== stopping before $mode cell; only ${remaining}s remain" >&2
        stopped=1
        return 99
    fi
    cells_left=$((CELL_COUNT - cell_index))
    budget=$((remaining / cells_left))
    started=$(date -Is)
    echo "== cell arm=$ARM mode=$mode sessions=$SESSIONS maxreq=$MAXREQ maxseqs=$MAXSEQS output=$max_tokens budget=${budget}s"
    ARM="$ARM" NAME="$name" MAXTOK="$max_tokens" WALL_BUDGET_OVERRIDE_S="$budget" \
        bash scripts/remote/pace/edgekv_vllm.sbatch
    rc=$?
    ended=$(date -Is)
    found=$(find results/raw/pace/runner -maxdepth 1 -type d -name "${name}_*" -print | sort | tail -1)
    if [ "$rc" -ne 0 ] || ! cell_is_complete "$name" >/dev/null 2>&1; then
        [ "$rc" -ne 0 ] || rc=1
        failed=$((failed + 1))
        echo "== cell did not finish cleanly arm=$ARM mode=$mode rc=$rc dir=${found:-missing}" >&2
    fi
    printf '%s,%s,lab_mid,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$SEED" "$ARM" "$mode" "$SESSIONS" "$MAXREQ" "$max_tokens" "$rc" "$started" "$ended" "$found" >> "$PROGRESS"
    cell_index=$((cell_index + 1))
    return 0
}

if [ "$RUN_TTFT" -eq 1 ]; then
    run_cell ttft fixed:1 ttft_s64 || { [ "$?" -eq 99 ] && stopped=1; }
fi
if [ "$RUN_THROUGHPUT" -eq 1 ] && [ "$stopped" -eq 0 ]; then
    run_cell throughput fixed:64 throughput_s64 || { [ "$?" -eq 99 ] && stopped=1; }
fi

echo "== arm=$ARM failed_cells=$failed stopped_for_time=$stopped progress=$PROGRESS"
cat "$PROGRESS"
[ "$failed" -eq 0 ] && [ "$stopped" -eq 0 ]
