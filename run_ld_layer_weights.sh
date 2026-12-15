#!/usr/bin/env bash
# Frozen weights only. No write paths in the parent run or the LD dataset.
set -euo pipefail
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${PROJECT_ROOT:-$CODE_ROOT}"
PROJECT_ROOT="$PWD"
SEED="${SEED:-42}"
GPU_ID="${GPU_ID:-1}"
[[ "$GPU_ID" =~ ^[0-9]+$ && "$SEED" =~ ^[0-9]+$ ]] || { echo 'GPU_ID and SEED must be integers' >&2; exit 1; }
FINAL_DIR="${FINAL_DIR:-/mnt/qfg/coreset32_residual_fresh_t3_v1}"
WORK_DIR="$(realpath -m -- "${WORK_DIR:-/mnt/qfg/ld_layer_weights_seed${SEED}_v1}")"
LD_DATA_ROOT="${LD_DATA_ROOT:-/mnt/qfg/Tate_qfg/data/LD_AD_20261116}"
LAYER_REPORT_DIR="${LAYER_REPORT_DIR-/mnt/qfg/ld_base_vs_final_dino_layers_v1}"
RUN_LOG_PATH="${RUN_LOG_PATH:-$PROJECT_ROOT/logs/ld_layer_weights_seed${SEED}.log}"
mkdir -p -- "$PROJECT_ROOT/logs"
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >> "$RUN_LOG_PATH" 2>&1
fi
lock_name="$(printf '%s' "$WORK_DIR" | sha256sum | cut -c1-20)"
exec 9>>"$PROJECT_ROOT/logs/ld_layer_weights_${lock_name}.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf '\n%s LD layer pilot | GPU=%s | seed=%s | output=%s\n' "$(date -Is)" "$GPU_ID" "$SEED" "$WORK_DIR"
extra=()
if [[ -n "$LAYER_REPORT_DIR" ]]; then extra+=(--layer-report-dir "$LAYER_REPORT_DIR"); fi
exec "${TRAIN_PYTHON:-python}" "$CODE_ROOT/ld_layer_weights.py" \
  --final-dir "$FINAL_DIR" --work-dir "$WORK_DIR" --ld-root "$LD_DATA_ROOT" \
  --dino-repo-dir "${DINO_REPO_DIR:-$PROJECT_ROOT/dinov3}" \
  --dino-weights "${DINO_WEIGHTS:-$PROJECT_ROOT/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}" \
  --mode "${PIPELINE_MODE:-run}" --device cuda:0 --seed "$SEED" \
  --structure-ids "${STRUCTURE_IDS:-2,6}" --appearance-ids "${APPEARANCE_IDS:-0,3,4}" \
  --sample-fraction "${SAMPLE_FRACTION:-0.1}" --max-side "${MAX_SIDE:-1024}" \
  "${extra[@]}" "$@"
