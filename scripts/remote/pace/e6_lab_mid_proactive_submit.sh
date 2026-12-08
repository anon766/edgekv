#!/usr/bin/env bash
# Pass sbatch overrides (e.g. --array=3) after the script name.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p results/raw/pace
job=$(sbatch --parsable "$@" scripts/remote/pace/e6_lab_mid_proactive.sbatch)
array=${job%%;*}
tag=e6midpro_${CAMPAIGN_ID:-$array}
echo "GPU array $array; campaign $tag"
sbatch --parsable --account="${SBATCH_ACCOUNT:-coc}" --qos="${QOS:-coc-ice}" --partition="${REPORT_PART:-coc-cpu}" \
  --dependency="afterany:$array" --export="ALL,REPORT_EDGEKV_MODE=proactive,PILOT_TAG=$tag,REPORT_DESIGN=proactive5" scripts/remote/pace/e6_ablation_report.sbatch
echo "Summary: results/e6_ablation/$tag/run_summary.csv"
