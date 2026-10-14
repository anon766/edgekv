#!/usr/bin/env bash
# M0b: does the vendored UniLabOS host (v0.11.3, ROS 2 Humble via RoboStack) run offline on a
# PACE CPU node, and what do its plain-argument workbench actions cost over :8002?
#   sbatch scripts/remote/pace/unilab_spike.sbatch
# Output: results/raw/pace/unilab_spike_<job>/{host.log, stub.log, spike.json}
#SBATCH --job-name=edgekv-unilab
#SBATCH --account=gts-ag117
#SBATCH --qos=embers
#SBATCH --partition=cpu-small,cpu-medium
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/raw/pace/slurm-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
MM=/storage/project/r-ag117-0/avandevoorde3/micromamba
ENV=$MM/envs/unilab
REPO=$PWD/third_party/Uni-Lab-OS
DIR=results/raw/pace/unilab_spike_${SLURM_JOB_ID}
mkdir -p "$DIR"
STUB=$(( 40000 + SLURM_JOB_ID % 10000 )); HOSTPORT=$(( STUB + 1 ))
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src:${PYTHONPATH:-}
echo "== $(date -Is) job $SLURM_JOB_ID on $(hostname); env $ENV; stub :$STUB host :$HOSTPORT"
$MM/bin/micromamba run -p "$ENV" python -c "import rclpy, unilabos, sys; from unilabos.registry.registry import build_registry; print('rclpy', rclpy.__file__); print('unilabos', unilabos.__file__); print(sys.version)" || { echo "host env import failed"; exit 1; }
.venv/bin/python -m edgekv.runner.unilab_spike stub --port "$STUB" > "$DIR/stub.log" 2>&1 &
STUB_PID=$!
# unilab asks "first use? (Y/n)" on stdin when the working dir has no local_config.py and dies
# on EOF under Slurm (job 14032350); seed the working dir with the packaged example config.
mkdir -p "$DIR/work" && cp "$REPO/unilabos/config/example_config.py" "$DIR/work/local_config.py"
t0=$(date +%s)
$MM/bin/micromamba run -p "$ENV" unilab -g "$REPO/unilabos/test/experiments/virtual_bench.json" \
    --ak x --sk x --addr "http://127.0.0.1:$STUB/api/v1" --app_bridges none --skip_env_check --disable_browser \
    --port "$HOSTPORT" --backend ros --working_dir "$DIR/work" --config "$DIR/work/local_config.py" < /dev/null > "$DIR/host.log" 2>&1 &
HOST_PID=$!
.venv/bin/python -m edgekv.runner.unilab_spike drive --host "http://127.0.0.1:$HOSTPORT" --out "$DIR/spike.json" --startup-wait-s 1200
rc=$?
echo "== $(date -Is) drive rc=$rc after $(( $(date +%s) - t0 )) s; host alive: $(kill -0 $HOST_PID 2>/dev/null && echo yes || echo no)"
echo "== stub saw $(grep -c '\[stub\] ' "$DIR/stub.log") cloud calls; first 8:"; grep '\[stub\] ' "$DIR/stub.log" | head -8
echo "== host.log tail:"; tail -25 "$DIR/host.log" | cut -c1-200
kill $HOST_PID $STUB_PID 2>/dev/null; sleep 2; pkill -P $HOST_PID 2>/dev/null; wait 2>/dev/null
exit $rc
