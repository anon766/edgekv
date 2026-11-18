#!/usr/bin/env bash
# E6 first grid (experiments/E6-edgekv-vllm/README.md "First grid"): submits one edgekv_vllm.sbatch cell per
# (arm, link, schedule), all pinned to ONE GPU class so arms are compared on the same prefill speed, with the
# cost tables calibrated on that class (CALIB=auto -> pace_gpu_<class>_vllm033.yaml).
#
#   scripts/remote/pace/e6_grid.sh                 # dry run: prints the sbatch lines
#   SUBMIT=1 scripts/remote/pace/e6_grid.sh        # submits
#   SCHEDULES="sim" LINKS="lan_10g campus_wan_phoenix" SUBMIT=1 scripts/remote/pace/e6_grid.sh   # a subset
#
# lru and cpu_lru never touch the link, so they run once per schedule (LINK recorded as the nominal lan_10g,
# name suffix "nolink"). K=4 sensitivity cells (link scaled by K) only for the two edgekv arms on lan_10g/sim.
#
# Links (2026-11-10): on an H200 (pace_gpu_h200_vllm033: 600 chunks recompute in 1.4 s) nothing is
# preserve-eligible at <= 10 GbE, so campus_*/lan_1g would all behave as lan_10g (everything drops).
# lan_10g is kept as that control; lan_25g puts the boundary inside the `similar` pool (~600 chunks),
# lan_40g/lan_100g are the regimes where write-back pays. All four UNMEASURED (calibration/link_profiles.yaml).
set -euo pipefail
cd "$(dirname "$0")/../../.."
export VLLM_ENV=${VLLM_ENV:-/storage/project/r-ag117-0/avandevoorde3/uv_envs/edgekv-vllm033}
PART=${PART:-gpu-h200}; CONSTRAINT=${CONSTRAINT:-H200}
# QOS: embers (free) preempts after 1 h with 1 h grace and the job container removes /tmp (= the server tier
# root) at the signal -- the first grid's stagger600 link cells (15446665-77, ~1 h 57 each) lost their server
# tier at +1 h. Cells longer than 1 h need QOS=inferno (credits; ask dax) -- see docs/04-experiment-log.md 2026-11-15.
QOS=${QOS:-embers}
SESSIONS=${SESSIONS:-8}; MAXREQ=${MAXREQ:-10}; SEED=${SEED:-0}; REGIME=${REGIME:-lab_mid}; POOL=${POOL:-similar}
KV=${KV:-8589934592}; CPU_GB=${CPU_GB:-8}; MAXTOK=${MAXTOK:-fixed:1}
LINKS=${LINKS:-"lan_10g lan_25g lan_40g lan_100g"}
SCHEDULES=${SCHEDULES:-"sim stagger600"}
ARMS=${ARMS:-"lru cpu_lru tiering_lru edgekv_lazy edgekv_proactive"}
K4=${K4:-1}
PREFIX=${PREFIX:-ekv}

# One copy of src/ per invocation, taken NOW: the jobs run this code whenever they start (edgekv_vllm.sbatch
# SRC_SNAPSHOT), so the working tree is free to change while they queue. 2026-11-17.
SNAP_DIR=${SNAP_DIR:-results/raw/pace/runner/snapshots}
SRC_DIR=${SRC_DIR:-src}          # another checkout's src/ (e.g. ../edgekv-integrate/src) runs from THIS launch tree's results/
if [ "${SUBMIT:-0}" = 1 ]; then
    SRC_SNAPSHOT="$PWD/$SNAP_DIR/src_$(date +%Y%m%dT%H%M%S)_$$"
    mkdir -p "$SRC_SNAPSHOT" && cp -r "$SRC_DIR/." "$SRC_SNAPSHOT/"
    # (not ".snapshot": PACE project storage exposes a virtual .snapshot directory in every folder -> EEXIST)
    printf 'git %s%s (%s) taken %s by %s\n' "$(git -C "$SRC_DIR" rev-parse --short HEAD 2>/dev/null)" "$([ -n "$(git -C "$SRC_DIR" status --porcelain . 2>/dev/null)" ] && echo '+uncommitted' || echo '')" "$(git -C "$SRC_DIR" branch --show-current 2>/dev/null)" "$(date -Is)" "${PREFIX}" > "$SRC_SNAPSHOT/SNAPSHOT.txt"
    echo "# src snapshot for this submission: $SRC_SNAPSHOT ($(cat "$SRC_SNAPSHOT/SNAPSHOT.txt"))"
else
    SRC_SNAPSHOT=""
fi

submit() {   # submit <time> <name> <extra exports...>
    local t=$1 name=$2; shift 2
    local exports="ALL,VLLM_ENV=$VLLM_ENV,WORKLOAD=agentx,POOL=$POOL,SESSIONS=$SESSIONS,REGIME=$REGIME,SEED=$SEED,MAXREQ=$MAXREQ,KV=$KV,CPU_GB=$CPU_GB,MAXTOK=$MAXTOK,CALIB=auto,NAME=$name,SRC_SNAPSHOT=$SRC_SNAPSHOT"
    for kv in "$@"; do exports="$exports,$kv"; done
    local cmd=(sbatch --partition="$PART" --constraint="$CONSTRAINT" --qos="$QOS" --time="$t" --export="$exports" scripts/remote/pace/edgekv_vllm.sbatch)
    if [ "${SUBMIT:-0}" = 1 ]; then printf '%s -> ' "$name"; "${cmd[@]}"; else echo "${cmd[*]}"; fi
}

for sched in $SCHEDULES; do
    # stagger600 spreads 8 launches over 70 min on top of the ~50 min session: give it 3 h
    t=02:00:00; [ "$sched" = stagger600 ] && t=03:30:00
    for arm in $ARMS; do
        case "$arm" in
            lru|cpu_lru)
                submit "$t" "${PREFIX}_${arm}_nolink_${sched}" "ARM=$arm" "SCHEDULE=$sched" "LINK=lan_10g" "K=1" ;;
            *)
                for link in $LINKS; do
                    submit "$t" "${PREFIX}_${arm}_${link}_${sched}" "ARM=$arm" "SCHEDULE=$sched" "LINK=$link" "K=1"
                done ;;
        esac
    done
done
if [ "$K4" = 1 ]; then
    for arm in edgekv_lazy edgekv_proactive; do
        case " $ARMS " in *" $arm "*)
            submit 01:30:00 "${PREFIX}_${arm}_lan_10g_sim_K4" "ARM=$arm" "SCHEDULE=sim" "LINK=lan_10g" "K=4" ;;
        esac
    done
fi
