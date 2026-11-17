#!/usr/bin/env bash
# The EdgeKV blob service (edgekv.kvserver) on its own node, for a two-machine E6 cell: the "server" KV tier
# really lives on another host and every chunk crosses the cluster network (the emulated link is applied on
# top by the client tier). Writes its host:port to a rendezvous file that edgekv_vllm.sbatch reads with
# KV_TIER=remote KV_SERVER=<that file>; stops when $STOP_FILE appears or at the wall limit.
#
#   sbatch --export=ALL,ADDR=results/raw/pace/runner/kvserver_e6remote.addr scripts/remote/pace/kvserver.sbatch
#   sbatch --export=ALL,...,KV_TIER=remote,KV_SERVER=$PWD/results/raw/pace/runner/kvserver_e6remote.addr scripts/remote/pace/edgekv_vllm.sbatch
#   touch results/raw/pace/runner/kvserver_e6remote.addr.stop      # when the cell is done
#
# Memory: the store is in RAM; --mem must exceed CAPACITY_GIB. 2026-11-17.
#SBATCH --job-name=edgekv-kvserver
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-small
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
export VLLM_ENV=${VLLM_ENV:-/storage/project/r-ag117-0/avandevoorde3/uv_envs/edgekv-vllm033}
source scripts/remote/pace/env.sh
export PYTHONPATH="$PWD/src"
ADDR=${ADDR:-results/raw/pace/runner/kvserver_${SLURM_JOB_ID}.addr}
STOP_FILE=${STOP_FILE:-$ADDR.stop}
CAPACITY_GIB=${CAPACITY_GIB:-64}
PORT=${PORT:-$(( 30000 + SLURM_JOB_ID % 20000 ))}
STATS=${STATS:-${ADDR%.addr}_stats.json}
rm -f "$STOP_FILE"
HOST=$(hostname -s)
echo "== $(date -Is) kvserver job $SLURM_JOB_ID on $HOST:$PORT capacity ${CAPACITY_GIB} GiB; addr file $ADDR; stop file $STOP_FILE"
"$PY" -m edgekv.kvserver --host 0.0.0.0 --port "$PORT" --capacity-gib "$CAPACITY_GIB" --stats-path "$STATS" --stats-every 10 &
SRV=$!
sleep 3
kill -0 $SRV 2>/dev/null || { echo "kvserver died"; exit 1; }
printf '%s:%s\n' "$HOST" "$PORT" > "$ADDR"
while kill -0 $SRV 2>/dev/null && [ ! -f "$STOP_FILE" ]; do sleep 10; done
echo "== $(date -Is) stopping (stop file: $([ -f "$STOP_FILE" ] && echo yes || echo no))"
kill $SRV 2>/dev/null; sleep 3; kill -9 $SRV 2>/dev/null; wait 2>/dev/null
rm -f "$ADDR"
[ -f "$STATS" ] && echo "== final stats: $(tr -d '\n ' < "$STATS" | cut -c1-400)"
echo "== done"
