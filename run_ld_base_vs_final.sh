#!/usr/bin/env bash
# Reuse frozen final scores and the original Base checkpoint on matching LD images.
set -euo pipefail
CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${PROJECT_ROOT:-$CODE_ROOT}"
PROJECT_ROOT="$PWD"
FINAL_DIR="${FINAL_DIR:-/mnt/qfg/coreset32_residual_fresh_t3_v1}"
WORK_DIR="$(realpath -m -- "${WORK_DIR:-$PROJECT_ROOT/checkpoint/ld_base_on_coreset32_v1}")"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/qfg/ld_base_vs_final_dino_layers_v1}"
RUN_LOG_PATH="${RUN_LOG_PATH:-$PROJECT_ROOT/logs/ld_base_vs_final.log}"
if [[ "$RUN_LOG_PATH" != - ]]; then
  mkdir -p -- "$(dirname -- "$RUN_LOG_PATH")"
  printf 'Log: %s\n' "$RUN_LOG_PATH"
  exec >> "$RUN_LOG_PATH" 2>&1
fi

mkdir -p -- "$PROJECT_ROOT/logs"
lock_name="$(printf '%s' "$WORK_DIR" | sha256sum | cut -c1-20)"
exec 9>>"$PROJECT_ROOT/logs/ld_base_vs_final_${lock_name}.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
extra=()
[[ -z "${BASE_CKPT:-}" ]] || extra+=(--base-ckpt "$BASE_CKPT")
[[ -z "${BASE_CACHE_DIR:-}" ]] || extra+=(--base-cache-dir "$BASE_CACHE_DIR")
case "${EXPORT_DINO_TOKENS:-0}" in
  0) ;;
  1) extra+=(--export-dino-tokens) ;;
  *) echo 'EXPORT_DINO_TOKENS must be 0 or 1' >&2; exit 1 ;;
esac
printf 'Historical Base versus final LD: final=%s, work=%s, output=%s\n' "$FINAL_DIR" "$WORK_DIR" "$OUTPUT_DIR"
exec "${TRAIN_PYTHON:-python}" "$CODE_ROOT/build_ld_base_vs_final.py" \
  --project-root "$PROJECT_ROOT" --final-dir "$FINAL_DIR" --work-dir "$WORK_DIR" --output-dir "$OUTPUT_DIR" \
  --dino-repo-dir "${DINO_REPO_DIR:-$PROJECT_ROOT/dinov3}" \
  --dino-weights "${DINO_WEIGHTS:-$PROJECT_ROOT/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth}" \
  --clip-weights "${CLIP_WEIGHTS:-$PROJECT_ROOT/CLIP/ckpt/ViT-L-14-336px.pt}" \
  --mode "${PIPELINE_MODE:-run}" --device "${DEVICE:-cuda:0}" --batch-size "${BATCH_SIZE:-4}" \
  --workers "${NUM_WORKERS:-2}" --sample-fraction "${SAMPLE_FRACTION:-0.1}" --max-side "${MAX_SIDE:-512}" \
  --dino-layers "${DINO_LAYERS:-all}" \
  "${extra[@]}" "$@"
