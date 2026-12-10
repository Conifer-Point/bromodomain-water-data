#!/bin/bash
# Copyright © 2026 Conifer Point Pharmaceuticals. Released under the MIT License (see LICENSE in the repository root).
# Run the manuscript's analysis on the published snapshots, in order:
#   1. water_site_autocorr.py   per case: occupancy of every crystal water (crystal) and of the simulation's
#                               own density peaks (cluster) in each replicate and B' set -> RESULTS/cases/
#   2. water_nittinger_score.py placement, per-water threshold B' and SAR pairs        -> RESULTS/nittinger.*
#   3. nittinger_map.py         Nittinger's numbered waters mapped onto the crystal sites -> RESULTS/nittinger.map.tsv
#   4. nittinger_paper.py       Tests 1-3 at B' -2 (placement, area of interest, network) -> RESULTS/paper.*
# Usage: run_analysis.sh [-j JOBS] [CASE ...]     (default: every case under DATA, 4 jobs)
# DATA, INPUTS and RESULTS are set by paths.py (env BWD_DATA, BWD_INPUTS, BWD_RESULTS).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
eval "$(python3 - "$HERE" <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
from paths import DATA, INPUTS, RESULTS
print(f"DATA='{DATA}' INPUTS='{INPUTS}' RESULTS='{RESULTS}'")
EOF
)"
JOBS=4
if [ "${1:-}" = "-j" ]; then JOBS=$2; shift 2; fi
CASES=("$@")
[ ${#CASES[@]} -gt 0 ] || CASES=($(cd "$DATA" && ls -d *_holo *_apo))
mkdir -p "$RESULTS/cases"
export HERE DATA INPUTS RESULTS

one_case() {
  local case=$1 pdb=${1%_*} lig
  lig=$(awk -F'\t' -v p="$pdb" '!/^#/ && $2==p {print $3}' "$INPUTS/manifest.tsv")
  local P=$INPUTS/structures/$pdb.pdb O=$RESULTS/cases/$case
  python3 "$HERE/water_site_autocorr.py" --case-dir "$DATA/$case" --sites crystal --pdb "$P" \
    --ligand-pdb "$P" --ligand "$lig" --region-radius 8 --out "${O}_crystal" > "${O}_crystal.txt" 2>&1
  python3 "$HERE/water_site_autocorr.py" --case-dir "$DATA/$case" --sites cluster --cluster-bprime 0 \
    --min-site-occ 0.2 --pdb "$P" --ligand-pdb "$P" --ligand "$lig" --region-radius 8 \
    --out "${O}_cluster" > "${O}_cluster.txt" 2>&1
  echo "  $case done"
}
export -f one_case
echo "step 1: per-case site occupancy (${#CASES[@]} cases, $JOBS jobs)"
printf '%s\n' "${CASES[@]}" | xargs -P "$JOBS" -I{} bash -c 'one_case {}'

echo "step 2: placement, threshold B', SAR"
python3 "$HERE/water_nittinger_score.py" --cases-dir "$RESULTS/cases" --manifest "$INPUTS/manifest.tsv" \
  --structures "$INPUTS/structures" --reference "$INPUTS/reference_lukac2021.tsv" \
  --pairs "$INPUTS/sar_pairs.tsv" --out "$RESULTS/nittinger" > "$RESULTS/nittinger.txt"
echo "step 3: numbered waters"
python3 "$HERE/nittinger_map.py" > "$RESULTS/nittinger_map.txt"
echo "step 4: manuscript tests at B' -2"
python3 "$HERE/nittinger_paper.py" --bprime -2 --workers "$JOBS" > "$RESULTS/nittinger_paper.txt"
echo "done: $RESULTS"
