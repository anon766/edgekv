#!/usr/bin/env bash
#SBATCH --job-name=e6-mid-pro
#SBATCH --array=0-4%5
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --constraint=L40S
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-e6-mid-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
arms=(lru tiering_lru edgekv_place_stock_fetch edgekv_stock_place_fetch edgekv_proactive)
export ARM=${arms[${SLURM_ARRAY_TASK_ID:?}]}
export ABLATION_MODE=proactive REGIME=lab_mid WORKLOAD=agentx POOL=similar
export SESSIONS=8 MAXREQ=10 MAXTOK=fixed:1 SEED=0 SCHEDULE=sim K=1
export LINK=lan_40g KV_TIER=fs KV=8589934592 CPU_GB=8 CALIB=auto JIT=true WARM=0
export MODEL=Qwen/Qwen2.5-7B-Instruct
unset SRC_SNAPSHOT
export NAME="e6midpro_${CAMPAIGN_ID:-$SLURM_ARRAY_JOB_ID}_${ARM}"
complete_cell() {
    python3 - "$1" <<'PYTHON'
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
try:
    summary = json.loads((directory / "simdrive_summary.json").read_text())
    run = json.loads((directory / "run.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    complete = (manifest["status"] == "completed" and run["simdrive_rc"] == 0
                and summary["requests"] == 80 and summary["errors"] == 0
                and summary["cancelled_sessions"] == 0
                and (directory / "requests.jsonl.gz").is_file())
except (OSError, ValueError, KeyError):
    complete = False
sys.exit(0 if complete else 1)
PYTHON
}
root=results/raw/pace/runner
for previous in "$root/${NAME}_"*; do
    if [[ -d "$previous" ]] && complete_cell "$previous"; then
        echo "Already complete: $previous"
        exit 0
    fi
done
bash scripts/remote/pace/edgekv_vllm.sbatch
complete_cell "$root/${NAME}_${SLURM_JOB_ID}" || {
    echo "Incomplete cell: $root/${NAME}_${SLURM_JOB_ID}" >&2
    exit 1
}
