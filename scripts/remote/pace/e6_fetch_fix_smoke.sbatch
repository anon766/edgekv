#!/usr/bin/env bash
#SBATCH --job-name=e6-fetch-fix
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-gpu
#SBATCH --constraint=L40S
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-fetch-fix-%j.out
# Submit from the repo root. Reuse the short-gap cell that previously crashed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repo root}"
unset SRC_SNAPSHOT
export ARM=edgekv_stock_place_fetch WORKLOAD=agentx POOL=similar SCHEDULE=sim
export REGIME=stress_1s SESSIONS=8 MAXREQ=10 SEED=0 K=1 MAXTOK=fixed:1
export LINK=lan_40g KV=8589934592 CPU_GB=8 KV_TIER=remote KV_SERVER=local CALIB=auto JIT=true
export NAME=e6_fetch_fix_smoke
dir="results/raw/pace/runner/${NAME}_${SLURM_JOB_ID}"
echo "Run artifacts: $dir"
bash scripts/remote/pace/edgekv_vllm.sbatch
python3 - "$dir" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
summary = json.loads((run / "simdrive_summary.json").read_text())
print("Requests:", summary["requests"], "errors:", summary["errors"],
      "cancelled sessions:", summary["cancelled_sessions"])
if (summary["requests"] != 80 or summary["errors"] or summary["cancelled_sessions"]
        or json.loads((run / "manifest.json").read_text())["status"] != "completed"):
    sys.exit("FAIL: workload did not complete cleanly; inspect server.log and simdrive.log")

with (run / "decisions.jsonl").open() as stream:
    events = [json.loads(line) for line in stream if line.strip()]
fired = sum(e["event"] == "jit_fired" for e in events)
skipped = sum(e["event"] == "jit_skipped" and "admit" in e for e in events)
print("JIT fetches fired:", fired, "skips after admission calculation:", skipped)
if not (fired or skipped):
    sys.exit("INCONCLUSIVE: no recorded decision reached the repaired admission calculation")
print("PASS: stock LRU placement reached JIT admission and all 80 requests completed.")
PY
