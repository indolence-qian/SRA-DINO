#!/usr/bin/env bash
# Sealed paper-baseline LD predictions -> all cases -> offline HTML and ZIP. CPU only.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

BASELINE_DIR="${BASELINE_DIR:-/mnt/qfg/coreset32_residual_fresh_t3_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/qfg/coreset32_ld_full_report_v1}"
RUN_LOG_PATH="${RUN_LOG_PATH:-./logs/coreset32_ld_full_report.log}"
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >> "$RUN_LOG_PATH" 2>&1
fi
export CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
printf 'Read-only LD export: baseline=%s, output=%s\n' "$BASELINE_DIR" "$OUTPUT_DIR"
exec "${TRAIN_PYTHON:-python}" build_coreset32_ld_report.py \
  --baseline-dir "$BASELINE_DIR" --output-dir "$OUTPUT_DIR" --max-side "${MAX_SIDE:-512}"
