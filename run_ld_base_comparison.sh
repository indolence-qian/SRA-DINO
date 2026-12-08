#!/usr/bin/env bash
# Historical frozen Base -> same VisA CAL + LD TEST -> two paired offline reports.
set -euo pipefail
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$CODE_ROOT}"
cd -- "$PROJECT_ROOT"
PROJECT_ROOT="$PWD"
WORK_DIR="${WORK_DIR:-$PROJECT_ROOT/checkpoint/ld_base_distance_residual_v1}"
RUN_LOG_PATH="${RUN_LOG_PATH:-$PROJECT_ROOT/logs/ld_base_comparison.log}"
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >> "$RUN_LOG_PATH" 2>&1
fi
MODE="${PIPELINE_MODE:-run}"
[[ "$MODE" == run || "$MODE" == report || "$MODE" == check ]] || { echo 'PIPELINE_MODE must be run, report or check' >&2; exit 1; }
GPU_ID="${GPU_ID:-0}"
[[ "$GPU_ID" =~ ^[0-9]+$ ]] || { echo 'GPU_ID must be one GPU number' >&2; exit 1; }
command -v flock >/dev/null || { echo 'flock is required' >&2; exit 1; }
# Keep the run lock outside the artifact directory so prepare can reject unrelated files.
mkdir -p -- "$PROJECT_ROOT/logs"
lock_name="$(printf '%s' "$WORK_DIR" | sha256sum | cut -c1-20)"
exec 9>>"$PROJECT_ROOT/logs/ld_base_comparison_${lock_name}.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
extra=()
[[ -z "${BASE_CKPT:-}" ]] || extra+=(--base-ckpt "$BASE_CKPT")
[[ -z "${REPORT_DIR:-}" ]] || extra+=(--report-dir "$REPORT_DIR")
printf '[%s] LD Base comparison: mode=%s work=%s\n' "$(date '+%F %T')" "$MODE" "$WORK_DIR"
exec "${TRAIN_PYTHON:-python}" "$CODE_ROOT/ld_base_comparison.py" --mode "$MODE" \
  --project-root "$PROJECT_ROOT" --work-dir "$WORK_DIR" \
  --distance-work-dir "${DISTANCE_WORK_DIR:-$PROJECT_ROOT/checkpoint/patchcore_hr_comparison_v1}" \
  --residual-work-dir "${RESIDUAL_WORK_DIR:-$PROJECT_ROOT/checkpoint/residual_hr_text_four_datasets_v1}" \
  --dino-repo-dir "${DINO_REPO_DIR:-$PROJECT_ROOT/dinov3}" \
  --dino-weights "${DINO_WEIGHTS:-$PROJECT_ROOT/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}" \
  --clip-weights "${CLIP_WEIGHTS:-$PROJECT_ROOT/CLIP/ckpt/ViT-L-14-336px.pt}" \
  --dino-model-name "${DINO_MODEL_NAME:-dinov3_vitl16}" --hfa-setting "${HFA_SETTING:-hfa3}" \
  --device "${DEVICE:-cuda:0}" --batch-size "${BATCH_SIZE:-4}" --workers "${NUM_WORKERS:-2}" \
  --sample-fraction "${SAMPLE_FRACTION:-0.1}" --max-side "${MAX_SIDE:-512}" "${extra[@]}" "$@"
