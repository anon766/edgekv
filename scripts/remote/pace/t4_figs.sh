#!/usr/bin/env bash
# Regenerate every T4 figure from results/t4 (2026-10-19). Run on a compute node:
#   EDGEKV_ROOT=$PWD PYTHONPATH=$PWD/src srun -p cpu-small -c 2 --mem=8G -t 15 bash scripts/remote/pace/t4_figs.sh
set -e
cd "$(dirname "$0")/../../.."
export EDGEKV_ROOT="${EDGEKV_ROOT:-$PWD}" PYTHONPATH="${PYTHONPATH:-$PWD/src}"
P=".venv/bin/python -m edgekv.analysis.throughput_figs --rows results/t4"
$P --capacity-sessions 120,393,786 | tail -14
T="Belady-leaf (offline),pin-ttl-learned,pred-reuse-cond"       # the three-policy slide versions
$P --capacity-sessions 30,60  --only-policies "$T" --suffix belady_continuum_cachewise_s30-60 --bar-sessions 30,60,120,240,393 >/dev/null
$P --capacity-sessions 2,4,8  --only-policies "$T" --suffix belady_continuum_cachewise_s2-8   --bar-sessions 1,2,4,8,30,60 >/dev/null
$P --capacity-sessions 8,16,32 --only-policies "$T" --suffix belady_continuum_cachewise_s8-32_gruvbox     --bar-sessions 4,8,16,32,60 --palette gruvbox >/dev/null
$P --capacity-sessions 8,16,32 --only-policies "$T" --suffix belady_continuum_cachewise_s8-32only_gruvbox --bar-sessions 8,16,32     --palette gruvbox >/dev/null
echo regenerated
# 2026-10-20: the declared-duration arm with synthetic timing error (results/t4/sweep_t4decl-*), as one
# extra line on the 8/16/32 figure, and a variant that also shows the zero-error declared arm.
D="$T,pred-reuse-declared"
$P --capacity-sessions 8,16,32 --only-policies "$D" --suffix belady_continuum_cachewise_declared_s8-32_gruvbox --bar-sessions 8,16,32 --palette gruvbox >/dev/null
$P --capacity-sessions 8,16,32 --only-policies "$D,pred-reuse-known" --suffix declared_vs_known_s8-32_gruvbox --bar-sessions 8,16,32 --palette gruvbox >/dev/null
F="Belady-leaf (offline),pin-ttl-learned,pred-reuse-cond,pred-reuse-known,return-aware-leaf(drop)"   # five-policy comparison (2026-10-19)
$P --capacity-sessions 32,60,120 --only-policies "$F" --suffix five_s32-120 --bar-sessions 8,16,32,60,120 >/dev/null
$P --capacity-sessions 32,60,120 --only-policies "$F" --suffix five_s32-120_gruvbox --bar-sessions 8,16,32,60,120 --palette gruvbox >/dev/null
echo five-policy done
