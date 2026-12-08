#!/usr/bin/env bash
# Full single-seed 2x2 factorial plus the plain-LRU reference, using one GPU allocation.
# A submission wrapper may set --time; the default is ten hours. Cells are run serially so
# one vLLM server and one GPU are active at a time. Set SEEDS=0+1+... to extend the run.
#SBATCH --job-name=e6-matrix
#SBATCH --account=gts-ag117
#SBATCH --partition=ice-gpu,coc-gpu,coe-gpu,pace-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|H200|A100|A40|L40S"
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
export VLLM_ENV=${VLLM_ENV:-$HOME/scratch/edgekv/uv_envs/edgekv-vllm033}
source scripts/remote/pace/env.sh
export ABLATION_MODE=proactive
export PYTHONUNBUFFERED=1 VLLM_ENABLE_V1_MULTIPROCESSING=1

TAG=${MATRIX_TAG:-e6matrix_${SLURM_JOB_ID}}
SEEDS=${SEEDS:-0}
IFS='+' read -r -a seed_values <<< "$SEEDS"
ARMS=(lru tiering_lru edgekv_place_stock_fetch edgekv_stock_place_fetch edgekv_proactive)
GAPS=(lab_mid lab_fast stress_1s)
THROUGHPUT_SESSIONS=(2 4 6 8)
MAXREQ=${MAXREQ:-10}; LINK=${LINK:-lan_40g}; KV=${KV:-8589934592}; CPU_GB=${CPU_GB:-8}
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}; CALIB=${CALIB:-auto}
VLLM_ENV=${VLLM_ENV:-$VLLM_ENV}; KV_TIER=${KV_TIER:-remote}; KV_SERVER=local
export MODEL CALIB VLLM_ENV KV_TIER KV_SERVER LINK KV CPU_GB MAXREQ

mkdir -p results/raw/pace/runner/snapshots
SNAP="$PWD/results/raw/pace/runner/snapshots/${TAG}_src"
if [ -n "${SRC_SNAPSHOT:-}" ] && [ -d "$SRC_SNAPSHOT" ]; then
    SNAP=$SRC_SNAPSHOT
else
    mkdir -p "$SNAP" && cp -r src/. "$SNAP/"
    printf 'git %s (%s) copied %s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" \
        "$(git branch --show-current 2>/dev/null || echo unknown)" "$(date -Is)" > "$SNAP/SNAPSHOT.txt"
fi
export SRC_SNAPSHOT=$SNAP
PROGRESS="results/raw/pace/runner/${TAG}_progress.csv"
printf 'seed,arm,gap,workload_mode,sessions,exit_code,started,finished\n' > "$PROGRESS"
T0=$(date +%s)
TIME_LIMIT_S=${TIME_LIMIT_S:-36000}

run_cell() {
    local seed=$1 arm=$2 gap=$3 mode=$4 sessions=$5 label=$6
    local elapsed remaining started ended rc
    elapsed=$(( $(date +%s) - T0 )); remaining=$(( TIME_LIMIT_S - elapsed - 900 ))
    if [ "$remaining" -lt 300 ]; then
        echo "== stopping before cell: only ${remaining}s remain; keeping 15-minute shutdown/report margin"
        return 99
    fi
    started=$(date -Is)
    export SEED=$seed ARM=$arm REGIME=$gap SESSIONS=$sessions NAME="${TAG}_s${seed}_${arm}_${gap}_${label}"
    if [ "$mode" = ttft ]; then MAXTOK=fixed:1; else MAXTOK=fixed:64; fi
    export MAXTOK WALL_BUDGET_OVERRIDE_S=$remaining
    echo "== cell seed=$seed arm=$arm gap=$gap mode=$mode sessions=$sessions remaining=${remaining}s"
    bash scripts/remote/pace/edgekv_vllm.sbatch
    rc=$?
    CELL_RC=$rc
    ended=$(date -Is)
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' "$seed" "$arm" "$gap" "$mode" "$sessions" "$rc" "$started" "$ended" >> "$PROGRESS"
    return 0
}

stopped=0
failed=0
for seed in "${seed_values[@]}"; do
    for gap in "${GAPS[@]}"; do
        for arm in "${ARMS[@]}"; do
            run_cell "$seed" "$arm" "$gap" ttft 8 ttft_s8 || { stopped=1; break 3; }
            [ "${CELL_RC:-0}" -eq 0 ] || failed=$((failed + 1))
            for sessions in "${THROUGHPUT_SESSIONS[@]}"; do
                run_cell "$seed" "$arm" "$gap" throughput "$sessions" "throughput_s${sessions}" || { stopped=1; break 4; }
                [ "${CELL_RC:-0}" -eq 0 ] || failed=$((failed + 1))
            done
        done
    done
done

echo "== cell progress: $PROGRESS"
cat "$PROGRESS"
if [ "$stopped" = 1 ]; then echo "== matrix stopped at the 15-minute safety margin; progress and completeness report are saved"; fi
if [ "$failed" -gt 0 ]; then echo "== matrix had $failed failed cells"; exit 1; fi
