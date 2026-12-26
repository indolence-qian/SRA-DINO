#!/usr/bin/env bash
# Match the physical card shown at index 0 by nvidia-smi, even if CUDA
# would normally enumerate cards in a different order.
set -euo pipefail
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${PROJECT_ROOT:-$CODE_ROOT}"
if (( $# > 1 )) || [[ $# == 1 && "$1" != --background ]]; then
  echo 'Usage: bash run_coreset32_top1.sh [--background]' >&2
  exit 2
fi
mkdir -p -- logs
# No version means a new experiment. mkdir is the atomic sequence allocator.
# An explicit version resumes the same frozen protocol, including after interruption.
base_dir="${EXPERIMENT_ROOT:-/mnt/qfg}"
version="${EXPERIMENT_VERSION:-}"
if [[ -z "$version" ]]; then
  if [[ "${PIPELINE_MODE:-train}" != train || -n "${WORK_DIR:-}" ]]; then
    echo 'Set EXPERIMENT_VERSION=YYYYMMDD_vNN for a report or a custom WORK_DIR.' >&2
    exit 2
  fi
  day="$(TZ=Asia/Shanghai date +%Y%m%d)"
  mkdir -p -- "$base_dir"
  for ((n=1; n<=99; ++n)); do
    printf -v candidate '%s_v%02d' "$day" "$n"
    path="$base_dir/coreset32_top1_$candidate"
    [[ -e "$path" ]] && continue
    if mkdir -- "$path"; then
      version="$candidate"
      break
    fi
    [[ -d "$path" ]] || exit 1
  done
fi
[[ "$version" =~ ^[0-9]{8}_v[0-9]{2}$ && "$version" != *_v00 ]] || {
  echo 'Use EXPERIMENT_VERSION=YYYYMMDD_vNN, NN from 01 to 99.' >&2
  exit 2
}
RUN_LOG_PATH="${RUN_LOG_PATH:-$PWD/logs/coreset32_top1_$version.log}"
WORK_DIR="$(realpath -m -- "${WORK_DIR:-$base_dir/coreset32_top1_$version}")"
if [[ "${1:-}" == --background ]]; then
  [[ "$RUN_LOG_PATH" != - ]] || { echo 'Choose a log file for --background.' >&2; exit 2; }
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  : >> "$RUN_LOG_PATH"
  nohup env PROJECT_ROOT="$PWD" RUN_LOG_PATH=- EXPERIMENT_VERSION="$version" WORK_DIR="$WORK_DIR" \
    bash "$CODE_ROOT/run_coreset32_top1.sh" >> "$RUN_LOG_PATH" 2>&1 </dev/null &
  pid=$!
  printf 'Version %s   PID %s\nLog %s\nOutput %s\n' "$version" "$pid" "$RUN_LOG_PATH" "$WORK_DIR"
  tail --pid="$pid" -n 40 -F "$RUN_LOG_PATH"
  wait "$pid"
  exit 0
fi
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >>"$RUN_LOG_PATH" 2>&1
fi
FINAL_DIR="${FINAL_DIR:-/mnt/qfg/coreset32_residual_fresh_t3_v1}"
lock_name="$(printf '%s' "$WORK_DIR" | sha256sum | cut -c1-20)"
exec 9>>"logs/top1_$lock_name.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
if [[ "${PIPELINE_MODE:-train}" == train ]]; then
  command -v nvidia-smi >/dev/null || { echo "Cannot identify GPU 0 without nvidia-smi" >&2; exit 1; }
  uuid="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
  uuid="${uuid%$'\r'}"
  [[ "$uuid" =~ ^GPU-[0-9a-fA-F-]+$ ]] || { echo 'Cannot identify GPU 0' >&2; exit 1; }
  export CUDA_VISIBLE_DEVICES="$uuid"
  printf 'GPU 0 UUID %s\n' "$uuid"
fi
export OMP_NUM_THREADS="${CPU_THREADS:-6}" MKL_NUM_THREADS="${CPU_THREADS:-6}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf '\n%s  version=%s  GPU 0 only  final=%s  work=%s\n' "$(date -Is)" "$version" "$FINAL_DIR" "$WORK_DIR"
exec "${TRAIN_PYTHON:-python}" "$CODE_ROOT/coreset32_top1_study.py" --version "$version" \
  --final-dir "$FINAL_DIR" --work-dir "$WORK_DIR" \
  --directions-dir "${DIRECTIONS_DIR:-/mnt/qfg/coreset32_directions_20261222_v01}" \
  --train-workers "${TRAIN_WORKERS:-2}" \
  --dino-repo-dir "${DINO_REPO_DIR:-$PWD/dinov3}" \
  --dino-weights "${DINO_WEIGHTS:-$PWD/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}" \
  --mode "${PIPELINE_MODE:-train}" --sample-fraction "${SAMPLE_FRACTION:-0.1}" --max-side "${MAX_SIDE:-384}" \
  --target-gib "${GPU_TARGET_GIB:-15}" --reserve-gib "${GPU_RESERVE_GIB:-3}" \
  --max-batch "${MAX_BATCH:-48}" --workers "${DECODE_WORKERS:-6}" --query-chunk "${QUERY_CHUNK:-8192}"
