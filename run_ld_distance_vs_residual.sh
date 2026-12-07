#!/usr/bin/env bash
# Two sealed historical runs -> all LD test images -> relocatable HTML and ZIP (no GPU/training).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export PYTHONUNBUFFERED=1
extra=()
if [[ -n "${RESIDUAL_WORK_DIR:-}" ]]; then extra=(--residual-work-dir "$RESIDUAL_WORK_DIR"); fi
exec "${TRAIN_PYTHON:-python}" build_ld_distance_vs_residual.py \
  --distance-work-dir "${DISTANCE_WORK_DIR:-./checkpoint/patchcore_hr_comparison_v1}" \
  --output-dir "${OUTPUT_DIR:-./checkpoint/ld_distance_vs_residual_full_v1}" \
  --max-side "${MAX_SIDE:-512}" "${extra[@]}" "$@"
