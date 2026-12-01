#!/usr/bin/env bash
# Run pipeline steps in order.
#
#   ./run_pipeline.sh            steps 1–3 (then curate by hand)
#   ./run_pipeline.sh 4 6        steps 4–6 (after curation)
#
# Data root defaults to /data1/2022eeb1220/CTA_IA; override with CTA_IA_ROOT.
set -euo pipefail

FROM=${1:-1}
TO=${2:-3}
cd "$(dirname "$0")"

STEPS=(
  ""                                   # 1-based indexing
  scripts/01_dicom_to_nifti.py
  scripts/02_resample_annotations.py
  scripts/03_extract_vessels.py
  scripts/04_build_labels.py
  scripts/05_make_folds.py
  scripts/06_extract_patches.py
)

for ((i = FROM; i <= TO; i++)); do
  echo "=== Step $i: ${STEPS[$i]} ==="
  python "${STEPS[$i]}"
  if [[ $i -eq 3 && $TO -gt 3 ]]; then
    echo "Step 3 done. Curate 03_vessels/all → 03_vessels/curated, then run: $0 4 6"
    exit 0
  fi
done
