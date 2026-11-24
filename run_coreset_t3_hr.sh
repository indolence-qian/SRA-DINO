#!/usr/bin/env bash
# Build normal memory, run frozen T3 inference, evaluate, and export an offline report.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRAIN_PYTHON="${TRAIN_PYTHON:-python}"
WORK_DIR="${WORK_DIR:-./checkpoint/coreset_t3_hr_v1}"
COHORT_DIR="${COHORT_DIR:-./checkpoint/residual_hr_text_four_datasets_v1}"
TEXT_WORK_DIR="${TEXT_WORK_DIR:-./checkpoint/text_comparison_v1}"
MODE="${PIPELINE_MODE:-auto}"
[[ "$MODE" == auto || "$MODE" == report ]] || { echo 'PIPELINE_MODE must be auto or report' >&2; exit 1; }
command -v flock >/dev/null || { echo 'flock is required (util-linux)' >&2; exit 1; }

# Check output ownership before opening the run log or taking a write lock.
"$TRAIN_PYTHON" - "$WORK_DIR" "$COHORT_DIR" "$TEXT_WORK_DIR" "${TEXT_PARENT_DIR:-}" "$MODE" <<'PY'
import json, sys
from pathlib import Path

work, cohort, text = (Path(value).resolve() for value in sys.argv[1:4])
parent, mode = sys.argv[4:]
if mode == "auto" and not parent:
    parent = json.loads((text / "config.json").read_text(encoding="utf-8"))["base_work_dir"]
inputs = [cohort, text] + ([Path(parent).resolve()] if parent else [])
if any(work == path or work in path.parents or path in work.parents for path in inputs):
    sys.exit("WORK_DIR must be separate from the input experiments")
config = work / "config.json"
if config.exists() and json.loads(config.read_text(encoding="utf-8")).get("protocol") != "coreset_soft_residual_t3_hr_v1":
    sys.exit("WORK_DIR belongs to another experiment")
if mode == "report" and not config.exists():
    sys.exit("Report mode requires an existing completed coreset T3 run")
PY

mkdir -p -- "$WORK_DIR"
exec 9>"$WORK_DIR/.run.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
exec > >(tee -a "$WORK_DIR/run.log") 2>&1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DRIVER=coreset_t3_hr_experiment.py
if [[ "$MODE" == auto ]]; then
  gpu_ids="${GPU_IDS:-0,1}"
  gpu_ids="${gpu_ids//[[:space:]]/}"
  [[ "$gpu_ids" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Invalid GPU_IDS' >&2; exit 1; }
  IFS=',' read -r -a gpus <<< "$gpu_ids"
  declare -A seen=()
  for gpu in "${gpus[@]}"; do
    [[ -z "${seen[$gpu]:-}" ]] || { echo 'Duplicate GPU IDs' >&2; exit 1; }
    seen[$gpu]=1
  done
  device="${DEVICE:-cuda:0}"
  roots="${DATA_ROOTS_JSON:-}"
  [[ -n "$roots" ]] || roots='{}'
  parent_args=()
  [[ -z "${TEXT_PARENT_DIR:-}" ]] || parent_args=(--text-parent-dir "$TEXT_PARENT_DIR")
  "$TRAIN_PYTHON" "$DRIVER" prepare --work-dir "$WORK_DIR" --cohort-dir "$COHORT_DIR" \
    --text-work-dir "$TEXT_WORK_DIR" "${parent_args[@]}" --data-roots "$roots" --shards "${#gpus[@]}" \
    --memory-seed "${MEMORY_SEED:-42}" --temperature "${MATCH_TEMPERATURE:-0.07}" \
    --bank-budget "${BANK_BUDGET:-4096}" --candidate-limit "${CANDIDATE_LIMIT:-8192}" \
    --image-fpr "${IMAGE_FPR:-0.05}" --pixel-fpr "${PIXEL_FPR:-0.01}"
  CUDA_VISIBLE_DEVICES="${gpus[0]}" "$TRAIN_PYTHON" "$DRIVER" calibrate --work-dir "$WORK_DIR" --device "$device"

  pids=()
  cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  shards() {
    local stage="$1" slot
    pids=()
    for slot in "${!gpus[@]}"; do
      CUDA_VISIBLE_DEVICES="${gpus[$slot]}" "$TRAIN_PYTHON" "$DRIVER" "$stage" --work-dir "$WORK_DIR" \
        --shard "$slot" --device "$device" &
      pids+=("$!")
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
  shards predict
  "$TRAIN_PYTHON" "$DRIVER" lock --work-dir "$WORK_DIR"
  shards evaluate
fi
"$TRAIN_PYTHON" "$DRIVER" report --work-dir "$WORK_DIR" --sample-fraction "${SAMPLE_FRACTION:-0.1}"
