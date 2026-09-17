#!/usr/bin/env bash
# Simulator side of the APC gate: replay each run's JSONL through edgekv.calib.apc_sim
# with the capacity the server reported, and print server vs simulated hit rate.
# Runs on a login node in seconds.
set -euo pipefail
cd "$(dirname "$0")/../../.."
for d in results/raw/pace/apc/*/; do
    [ -s "$d/rounds.jsonl" ] || continue          # a partial (preempted) run is still usable
    tok=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$d/server.log" | head -1 | tr -d ',' | grep -oE "[0-9]+")
    nb=$(( tok / 16 ))
    state=complete; [ -f "$d/summary.json" ] || state=PARTIAL
    echo "== $(basename "$d")  kv_cache_size_tokens=$tok  blocks=$nb  $state ($(wc -l < "$d/rounds.jsonl") rounds)"
    .venv/bin/python -m edgekv.calib.apc_sim --log "$d/rounds.jsonl" --num-blocks "$nb" \
        --out "$d/sim.json" | grep -vE '"per_round"'
done
