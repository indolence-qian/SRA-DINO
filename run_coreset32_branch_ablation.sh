#!/usr/bin/env bash
# Read-only baseline. Cache missing signed scores, evaluate, export offline HTML.
set -euo pipefail
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${PROJECT_ROOT:-$CODE_ROOT}"
mkdir -p -- logs
RUN_LOG_PATH="${RUN_LOG_PATH:-$PWD/logs/coreset32_branch_ablation.log}"
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >>"$RUN_LOG_PATH" 2>&1
fi
WORK_DIR="$(realpath -m -- "${WORK_DIR:-/mnt/qfg/coreset32_branch_ablation_v1}")"
FINAL_DIR="${FINAL_DIR:-/mnt/qfg/coreset32_residual_fresh_t3_v1}"
lock_name="$(printf '%s' "$WORK_DIR" | sha256sum | cut -c1-20)"
exec 9>>"logs/branch_ablation_$lock_name.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf '\n%s  Frozen branch comparison  final=%s  work=%s\n' "$(date -Is)" "$FINAL_DIR" "$WORK_DIR"
exec "${TRAIN_PYTHON:-python}" "$CODE_ROOT/coreset32_branch_ablation.py" \
  --final-dir "$FINAL_DIR" --work-dir "$WORK_DIR" \
  --dino-repo-dir "${DINO_REPO_DIR:-$PWD/dinov3}" \
  --dino-weights "${DINO_WEIGHTS:-$PWD/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}" \
  --device "${DEVICE:-cuda:0}" --mode "${PIPELINE_MODE:-run}" \
  --sample-fraction "${SAMPLE_FRACTION:-0.1}" --max-side "${MAX_SIDE:-384}" "$@"
