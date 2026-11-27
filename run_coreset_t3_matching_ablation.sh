#!/usr/bin/env bash
# Same-bank frozen T3 comparison: CAL, nearest prediction, lock, evaluation, offline report.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON="${TRAIN_PYTHON:-python}"
WORK_DIR="${WORK_DIR:-./checkpoint/coreset_t3_matching_ablation_v1}"
SOFT_WORK_DIR="${SOFT_WORK_DIR:-./checkpoint/coreset_t3_hr_v1}"
MODE="${PIPELINE_MODE:-auto}"
[[ "$MODE" == auto || "$MODE" == report ]] || { echo 'PIPELINE_MODE must be auto or report' >&2; exit 1; }
command -v flock >/dev/null || { echo 'flock is required (util-linux)' >&2; exit 1; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

driver() { "$PYTHON" coreset_t3_matching_ablation.py "$@" --work-dir "$WORK_DIR" --soft-work-dir "$SOFT_WORK_DIR"; }
if [[ "$MODE" == report && ! -f "$WORK_DIR/config.json" ]]; then
  echo 'Report mode requires an existing matching ablation' >&2
  exit 1
fi
driver preflight
mkdir -p -- "$WORK_DIR"
exec 9>"$WORK_DIR/.run.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
exec > >(tee -a "$WORK_DIR/run.log") 2>&1

if [[ "$MODE" == auto ]]; then
  gpu_ids="${GPU_IDS:-0,1}"
  gpu_ids="${gpu_ids//[[:space:]]/}"
  [[ "$gpu_ids" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] || { echo 'Invalid GPU_IDS' >&2; exit 1; }
  IFS=',' read -r -a gpus <<< "$gpu_ids"
  declare -A seen=()
  for gpu in "${gpus[@]}"; do
    [[ -z "${seen[$gpu]:-}" ]] || { echo 'Duplicate GPU IDs' >&2; exit 1; }
    seen[$gpu]=1
  done
  device="${DEVICE:-cuda:0}"
  driver prepare --shards "${#gpus[@]}"
  CUDA_VISIBLE_DEVICES="${gpus[0]}" driver calibrate --device "$device"

  pids=()
  cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  run_shards() {
    local stage="$1" slot
    for slot in "${!gpus[@]}"; do
      CUDA_VISIBLE_DEVICES="${gpus[$slot]}" "$PYTHON" coreset_t3_matching_ablation.py "$stage" \
        --work-dir "$WORK_DIR" --shard "$slot" --device "$device" &
      pids[$slot]=$!
    done
    for slot in "${!pids[@]}"; do
      if ! wait "${pids[$slot]}"; then
        unset 'pids[slot]'
        echo "$stage worker failed" >&2
        return 1
      fi
      unset 'pids[slot]'
    done
  }
  run_shards predict
  driver lock
  run_shards evaluate
fi
driver report --sample-fraction "${SAMPLE_FRACTION:-0.1}"
