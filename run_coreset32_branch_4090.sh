#!/usr/bin/env bash
# Match the physical card shown at index 0 by nvidia-smi, even if CUDA
# would normally enumerate cards in a different order.
set -euo pipefail
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${PROJECT_ROOT:-$CODE_ROOT}"
mkdir -p -- logs
RUN_LOG_PATH="${RUN_LOG_PATH:-$PWD/logs/coreset32_branch_4090.log}"
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >>"$RUN_LOG_PATH" 2>&1
fi
WORK_DIR="$(realpath -m -- "${WORK_DIR:-/mnt/qfg/coreset32_branch_4090_v2}")"
FINAL_DIR="${FINAL_DIR:-/mnt/qfg/coreset32_residual_fresh_t3_v1}"
lock_name="$(printf '%s' "$WORK_DIR" | sha256sum | cut -c1-20)"
exec 9>>"logs/branch_ablation_$lock_name.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
if [[ "${PIPELINE_MODE:-run}" == run ]] && command -v nvidia-smi >/dev/null; then
  uuid="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
  uuid="${uuid%$'\r'}"
  [[ "$uuid" =~ ^GPU-[0-9a-fA-F-]+$ ]] || { echo 'Cannot identify GPU 0' >&2; exit 1; }
  export CUDA_VISIBLE_DEVICES="$uuid"
  printf 'GPU 0 UUID %s\n' "$uuid"
fi
export OMP_NUM_THREADS="${CPU_THREADS:-6}" MKL_NUM_THREADS="${CPU_THREADS:-6}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf '\n%s  GPU 0 only  final=%s  work=%s\n' "$(date -Is)" "$FINAL_DIR" "$WORK_DIR"
exec "${TRAIN_PYTHON:-python}" "$CODE_ROOT/coreset32_branch_4090.py" \
  --final-dir "$FINAL_DIR" --work-dir "$WORK_DIR" \
  --dino-repo-dir "${DINO_REPO_DIR:-$PWD/dinov3}" \
  --dino-weights "${DINO_WEIGHTS:-$PWD/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}" \
  --mode "${PIPELINE_MODE:-run}" --sample-fraction "${SAMPLE_FRACTION:-0.1}" --max-side "${MAX_SIDE:-384}" \
  --target-gib "${GPU_TARGET_GIB:-15}" --reserve-gib "${GPU_RESERVE_GIB:-3}" \
  --max-batch "${MAX_BATCH:-48}" --workers "${DECODE_WORKERS:-6}" --query-chunk "${QUERY_CHUNK:-8192}" "$@"
