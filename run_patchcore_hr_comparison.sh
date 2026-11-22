#!/usr/bin/env bash
# Scheme B: frozen v1 + same-backbone five-view HR normal-memory comparisons.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
TRAIN_PYTHON="${TRAIN_PYTHON:-python}"
BASE_WORK_DIR="${BASE_WORK_DIR:-./checkpoint/residual_hr_text_four_datasets_v1}"
WORK_DIR="${WORK_DIR:-./checkpoint/patchcore_hr_comparison_v1}"
BASE_WORK_DIR="${BASE_WORK_DIR//\\//}"
WORK_DIR="${WORK_DIR//\\//}"
GPU_IDS="${GPU_IDS:-0,1}"; GPU_IDS="${GPU_IDS//[[:space:]]/}"
[[ "${GPU_IDS}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Invalid GPU_IDS' >&2; exit 1; }
IFS=',' read -r -a GPUS <<< "${GPU_IDS}"
declare -A SEEN=()
for gpu in "${GPUS[@]}"; do
  [[ -z "${SEEN[${gpu}]:-}" ]] || { echo 'Duplicate GPU' >&2; exit 1; }
  SEEN[${gpu}]=1
done
MODE="${PIPELINE_MODE:-auto}"
[[ "${MODE}" == auto || "${MODE}" == report ]] || { echo 'PIPELINE_MODE must be auto or report; no head training in Scheme B' >&2; exit 1; }
# Check before creating locks/logs, so a mistaken WORK_DIR cannot touch v1.
"${TRAIN_PYTHON}" -c 'import sys; from pathlib import Path; a,b=map(lambda p:Path(p).resolve(),sys.argv[1:]); overlap=a==b or a.is_relative_to(b) or b.is_relative_to(a); sys.exit("WORK_DIR must be separate from BASE_WORK_DIR" if overlap else 0)' "${BASE_WORK_DIR}" "${WORK_DIR}"
mkdir -p "${WORK_DIR}"
command -v flock >/dev/null || { echo 'flock is required' >&2; exit 1; }
exec 9>"${WORK_DIR}/.run.lock"
flock -n 9 || { echo 'Another process owns this WORK_DIR' >&2; exit 1; }
exec > >(tee -a "${WORK_DIR}/run.log") 2>&1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${CPU_THREADS:-4}" MKL_NUM_THREADS="${CPU_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COMMON=(--work-dir "${WORK_DIR}" --base-work-dir "${BASE_WORK_DIR}" --seed "${TRAIN_SEED:-42}")
[[ -z "${TRAIN_UNTIL_EPOCH:-}" ]] || COMMON+=(--until-epoch "${TRAIN_UNTIL_EPOCH}")
DEVICE="${DEVICE:-cuda:0}"
if [[ "${MODE}" == auto ]]; then
  if [[ -z "${DATA_ROOTS_JSON:-}" ]]; then DATA_ROOTS_JSON='{}'; fi
  "${TRAIN_PYTHON}" patchcore_hr_experiment.py --stage prepare "${COMMON[@]}" \
    --num-shards "${#GPUS[@]}" --normal-count "${NORMAL_COUNT:-32}" --memory-seed "${MEMORY_SEED:-42}" \
    --bank-budget "${BANK_BUDGET:-4096}" --candidate-limit "${CANDIDATE_LIMIT:-8192}" \
    --projection-dim "${CORESET_PROJECTION_DIM:-64}" --query-chunk "${MATCH_CHUNK:-128}" --bank-chunk "${BANK_CHUNK:-4096}" \
    --image-fpr "${IMAGE_FPR:-0.05}" --pixel-fpr "${PIXEL_FPR:-0.01}" --data-roots "${DATA_ROOTS_JSON}"
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "${TRAIN_PYTHON}" patchcore_hr_experiment.py --stage calibrate "${COMMON[@]}" --device "${DEVICE}"
  PIDS=()
  cleanup() { local pid; for pid in "${PIDS[@]}"; do kill "${pid}" 2>/dev/null || true; done; }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  shards() {
    local stage="$1" slot
    PIDS=()
    for slot in "${!GPUS[@]}"; do
      CUDA_VISIBLE_DEVICES="${GPUS[${slot}]}" "${TRAIN_PYTHON}" patchcore_hr_experiment.py --stage "${stage}" "${COMMON[@]}" \
        --shard-id "${slot}" --device "${DEVICE}" & PIDS+=("$!")
    done
    local index
    for index in "${!PIDS[@]}"; do
      if ! wait "${PIDS[${index}]}"; then unset 'PIDS[index]'; echo "${stage} worker failed; stopping" >&2; return 1; fi
      unset 'PIDS[index]'
    done
    PIDS=()
  }
  shards predict
  "${TRAIN_PYTHON}" patchcore_hr_experiment.py --stage lock "${COMMON[@]}"
  shards evaluate
fi
"${TRAIN_PYTHON}" patchcore_hr_experiment.py --stage report "${COMMON[@]}" \
  --sample-fraction "${SAMPLE_FRACTION:-0.1}" --max-side "${MAX_SIDE:-512}"
echo "Download HTML + all local assets: ${WORK_DIR}/patchcore_hr_comparison_html.zip"
