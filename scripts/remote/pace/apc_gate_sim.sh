#!/usr/bin/env bash
# Simulator side of the APC gate: replay each run's JSONL through edgekv.calib.apc_sim
# with the capacity the server reported, and print server vs simulated hit rate.
# Runs on a login node in seconds.
set -euo pipefail
cd "$(dirname "$0")/../../.."
for d in results/raw/pace/apc/*/; do
    [ -f "$d/summary.json" ] || continue
    tok=$(python3 -c "import json;print(json.load(open('$d/run.json'))['kv_cache_size_tokens'])")
    nb=$(( tok / 16 ))
    echo "== $(basename "$d")  kv_cache_size_tokens=$tok  blocks=$nb"
    .venv/bin/python -m edgekv.calib.apc_sim --log "$d/rounds.jsonl" --num-blocks "$nb" \
        --out "$d/sim.json" | grep -vE '"per_round"'
done
