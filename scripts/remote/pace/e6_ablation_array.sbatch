#!/usr/bin/env bash
# One deterministic cell of the 5 arms x 3 gap profiles x 2 output lengths pilot.
# Submitted by e6_ablation_pilot.sh; direct array submission is also supported.
#SBATCH --job-name=e6-ablate
#SBATCH --account=gts-ag117
#SBATCH --partition=ice-gpu,coc-gpu,coe-gpu,pace-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="H100|H200|A100|A40|L40S"
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=results/raw/pace/slurm-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
idx=${SLURM_ARRAY_TASK_ID:?submit as a Slurm array}
arms=(lru tiering_lru edgekv_place_stock_fetch edgekv_stock_place_fetch edgekv_proactive)
gaps=(lab_mid lab_fast stress_1s)
outputs=(fixed:1 fixed:64)
arm_i=$((idx / 6)); gap_i=$(((idx % 6) / 2)); out_i=$((idx % 2))
ARM=${arms[$arm_i]}; REGIME=${gaps[$gap_i]}; MAXTOK=${outputs[$out_i]}
export ARM REGIME MAXTOK
export ABLATION_MODE=proactive
export WORKLOAD=agentx POOL=similar SESSIONS=6 MAXREQ=6 SEED=0 SCHEDULE=sim K=1
export LINK=${LINK:-lan_40g} KV=${KV:-8589934592} CPU_GB=${CPU_GB:-8}
export CALIB=${CALIB:-auto} MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
export KV_TIER=${KV_TIER:-remote} KV_SERVER=local
export NAME="${PILOT_TAG:-e6pilot}_${ARM}_${REGIME}_${MAXTOK//:/}_${SLURM_ARRAY_TASK_ID}"
echo "pilot=${PILOT_TAG:-e6pilot} cell=$idx arm=$ARM gap=$REGIME output=$MAXTOK"
bash scripts/remote/pace/edgekv_vllm.sbatch
