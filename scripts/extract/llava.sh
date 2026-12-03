#!/bin/bash
# Extract LLaVA-1.5 hidden states on LLaVA-Instruct for SAE training (resumable; one worker per GPU).
#
#   scripts/extract/llava.sh --workers 4
#   scripts/extract/llava.sh --model llava-1.5-13b --workers 4

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

MODEL="llava-1.5-7b"
CORPUS="llava-instruct"
LAYERS=""
BATCH_SIZE=32
SHARD_SIZE=500
SHARD_RANGE=""
WORKERS=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)       MODEL="$2"; shift 2 ;;
        --layers)      LAYERS="$2"; shift 2 ;;
        --batch-size)  BATCH_SIZE="$2"; shift 2 ;;
        --shard-size)  SHARD_SIZE="$2"; shift 2 ;;
        --shard-range) SHARD_RANGE="$2"; shift 2 ;;
        --workers)     WORKERS="$2"; shift 2 ;;
        -h|--help)     sed -n '2,5p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

# Default layer is the 50% depth midpoint.
case "${MODEL}" in
    llava-1.5-7b)  MODEL_PATH="${LLAVA_7B_PATH}";  DEFAULT_LAYERS="16" ;;
    llava-1.5-13b) MODEL_PATH="${LLAVA_13B_PATH}"; DEFAULT_LAYERS="20" ;;
    *) echo "Unsupported --model ${MODEL}; use scripts/extract/internvl.sh for InternVL3" >&2
       exit 2 ;;
esac
LAYERS="${LAYERS:-${DEFAULT_LAYERS}}"

for _pair in "model:${MODEL_PATH}" "clip:${CLIP_VISION_PATH}" \
             "corpus:${LLAVA_INSTRUCT_PATH}" "images:${COCO_TRAIN2014_PATH}"; do
    if [[ ! -d "${_pair#*:}" ]]; then
        echo "ERROR: ${_pair%%:*} directory not found: ${_pair#*:}" >&2
        echo "Run scripts/download.sh --stage1 first." >&2
        exit 1
    fi
done

OUT_DIR="${ACTIVATIONS_DIR}/${MODEL}__${CORPUS}"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"

RANGE_ARGS=()
if [[ -n "${SHARD_RANGE}" ]]; then
    # shellcheck disable=SC2206
    RANGE_ARGS=(--shard_range ${SHARD_RANGE})
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader)
else
    GPU_LIST=(0)
fi
if [[ "${WORKERS}" -gt "${#GPU_LIST[@]}" ]]; then
    echo "ERROR: --workers ${WORKERS} exceeds the ${#GPU_LIST[@]} visible GPU(s)" >&2
    exit 1
fi

echo "model   : ${MODEL}  (${MODEL_PATH})"
echo "layers  : ${LAYERS}"
echo "output  : ${OUT_DIR}"
echo "workers : ${WORKERS}  (GPUs: ${GPU_LIST[*]:0:${WORKERS}})"

pids=()
for ((w = 0; w < WORKERS; w++)); do
    log="${LOG_DIR}/extract_${MODEL}_w${w}_${STAMP}.log"
    echo "  worker ${w} -> GPU ${GPU_LIST[w]} -> ${log}"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPU_LIST[w]}" python -u -m masae.extract.llava \
        --model_path "${MODEL_PATH}" \
        --clip_path  "${CLIP_VISION_PATH}" \
        --data_path  "${LLAVA_INSTRUCT_PATH}" \
        --image_dir  "${COCO_TRAIN2014_PATH}" \
        --output_dir "${OUT_DIR}" \
        --layers ${LAYERS} \
        --batch_size "${BATCH_SIZE}" \
        --shard_size "${SHARD_SIZE}" \
        --num_workers "${WORKERS}" \
        --worker_id "${w}" \
        "${RANGE_ARGS[@]}" > "${log}" 2>&1 &
    pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
    wait "${pid}" || rc=1
done
if [[ "${rc}" -ne 0 ]]; then
    echo "ERROR: at least one worker failed; see logs in ${LOG_DIR}" >&2
    exit 1
fi
echo "All ${WORKERS} workers finished."
