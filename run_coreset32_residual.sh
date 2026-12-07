#!/usr/bin/env bash
# New Coreset reference banks -> fresh VisA T3 -> locked four-dataset test -> offline HTML.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

TRAIN_PYTHON="${TRAIN_PYTHON:-python}"
WORK_DIR="${WORK_DIR:-./checkpoint/coreset32_residual_fresh_t3_v1}"
COHORT_DIR="${COHORT_DIR-./checkpoint/residual_hr_text_four_datasets_v1}"
PIPELINE_MODE="${PIPELINE_MODE:-train}"
RUN_LOG_PATH="${RUN_LOG_PATH:-./logs/$(basename -- "$WORK_DIR").log}"
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >> "$RUN_LOG_PATH" 2>&1
fi
announce() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
announce "Coreset32 run: $WORK_DIR ($PIPELINE_MODE)"
[[ "$PIPELINE_MODE" == train || "$PIPELINE_MODE" == report ]] || { echo 'PIPELINE_MODE must be train or report' >&2; exit 1; }
command -v flock >/dev/null || { echo 'flock is required (util-linux)' >&2; exit 1; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_DATA_ROOT="${LD_DATA_ROOT:-/mnt/qfg/Tate_qfg/data/LD_AD_20261116}"

driver() { "$TRAIN_PYTHON" coreset32_residual_experiment.py "$@" --work-dir "$WORK_DIR"; }
cohort=()
if [[ -n "$COHORT_DIR" ]]; then cohort+=(--cohort-dir "$COHORT_DIR"); fi
driver preflight "${cohort[@]}"
if [[ "$PIPELINE_MODE" == report && ! -f "$WORK_DIR/config.json" ]]; then
  echo 'Report mode requires an existing Coreset32 experiment' >&2
  exit 1
fi
mkdir -p -- "$WORK_DIR"
exec 9>>"$WORK_DIR/.run.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }

if [[ "$PIPELINE_MODE" == train ]]; then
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
  if [[ "$device" != cpu ]]; then
    CUDA_VISIBLE_DEVICES="$gpu_ids" "$TRAIN_PYTHON" -c \
      'import sys, torch; n=torch.cuda.device_count(); print("CUDA devices:", n); sys.exit(0 if n == int(sys.argv[1]) else 1)' "${#gpus[@]}"
  fi
  roots="${DATA_ROOTS_JSON:-}"
  [[ -n "$roots" ]] || roots='{}'
  announce 'Prepare the new cohort and Coreset settings (only original split/reference lists are optional inputs)'
  driver prepare "${cohort[@]}" --data-roots "$roots" --shards "${#gpus[@]}" \
    --dino-repo-dir "${DINO_REPO_DIR:-./dinov3}" \
    --dino-weights "${DINO_WEIGHTS:-./dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}" \
    --clip-weights "${CLIP_WEIGHTS:-./CLIP/ckpt/ViT-L-14-336px.pt}" \
    --dino-model-name "${DINO_MODEL_NAME:-dinov3_vitl16}" --layers "${VISUAL_LAYERS:-5,11,17,23}" \
    --image-size "${IMAGE_SIZE:-512}" --patch-size "${PATCH_SIZE:-16}" --input-dim "${INPUT_DIM:-1024}" \
    --feature-dim "${FEATURE_DIM:-256}" --eval-size "${EVAL_SIZE:-512}" --selection-size "${SELECTION_SIZE:-128}" \
    --tile-fraction "${TILE_FRACTION:-0.6}" --high-weight "${HIGH_WEIGHT:-0.25}" \
    --precision "${PRECISION:-bf16}" --seed "${TRAIN_SEED:-42}" \
    --epochs "${EPOCHS:-15}" --batch-size "${BATCH_SIZE:-4}" --lr "${T3_LR:-0.0001}" \
    --normal-count "${NORMAL_COUNT:-32}" --bank-budget "${BANK_BUDGET:-4096}" \
    --candidate-limit "${CANDIDATE_LIMIT:-8192}" --projection-dim "${CORESET_PROJECTION_DIM:-64}" \
    --query-chunk "${QUERY_CHUNK:-1024}" --bank-chunk "${BANK_CHUNK:-4096}" \
    --image-fpr "${IMAGE_FPR:-0.05}" --pixel-fpr "${PIXEL_FPR:-0.01}"

  pids=()
  cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  run_shards() {
    local stage="$1" slot
    for slot in "${!gpus[@]}"; do
      CUDA_VISIBLE_DEVICES="${gpus[$slot]}" "$TRAIN_PYTHON" coreset32_residual_experiment.py "$stage" \
        --work-dir "$WORK_DIR" --shard "$slot" --device "$device" &
      pids[$slot]=$!
    done
    for slot in "${!pids[@]}"; do
      if ! wait "${pids[$slot]}"; then
        unset 'pids[slot]'
        echo "$stage worker $slot failed" >&2
        return 1
      fi
      unset 'pids[slot]'
    done
  }

  status="$(driver t3-status)"
  case "$status" in
    train)
      announce 'Build VisA Coresets and export source residuals on both workers'
      run_shards export
      announce 'Train and calibrate a fresh T3 (or finish this same run after an interruption)'
      CUDA_VISIBLE_DEVICES="${gpus[0]}" driver train --device "$device"
      ;;
    sealed) announce 'T3 is sealed in this run; skip reading source residual arrays' ;;
    *) echo "Unexpected T3 status: $status" >&2; exit 1 ;;
  esac
  announce 'Build missing target Coresets and predict on the four target datasets'
  run_shards predict
  driver lock
  announce 'Evaluate locked predictions by category on CPU'
  for slot in "${!gpus[@]}"; do driver evaluate --shard "$slot"; done
fi
announce 'Build offline HTML and ZIP'
driver report --sample-fraction "${SAMPLE_FRACTION:-0.1}"
announce 'Complete'
