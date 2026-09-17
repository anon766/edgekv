#!/usr/bin/env bash
# Free GPUs per node on Phoenix GPU partitions. `sinfo %t` says "mix" for a node with
# free CPUs but every GPU taken, so it is useless for deciding where to submit; this
# reads AllocTRES vs CfgTRES per node instead.
#   scripts/remote/pace/gpu_free.sh            # all GPU partitions
#   scripts/remote/pace/gpu_free.sh gpu-h100   # one partition
set -uo pipefail
parts=${1:-$(sinfo -h -o "%P" | grep '^gpu-' | sort -u | tr '\n' ',')}
for p in ${parts//,/ }; do
    for n in $(sinfo -h -p "$p" -N -o "%N" | sort -u); do
        info=$(scontrol show node "$n" 2>/dev/null)
        cfg=$(grep -oE 'CfgTRES=[^ ]*' <<<"$info" | grep -oE 'gres/gpu=[0-9]+' | cut -d= -f2)
        alloc=$(grep -oE 'AllocTRES=[^ ]*' <<<"$info" | grep -oE 'gres/gpu=[0-9]+' | cut -d= -f2)
        state=$(grep -oE 'State=[^ ]*' <<<"$info" | cut -d= -f2)
        gres=$(grep -oE 'Gres=[^ ]*' <<<"$info" | cut -d= -f2 | cut -d: -f2)
        free=$(( ${cfg:-0} - ${alloc:-0} ))
        printf '%-22s %-24s %-8s %-28s free=%s/%s\n' "$p" "$n" "$gres" "$state" "$free" "${cfg:-0}"
    done
done | sort -t= -k2 -rn
