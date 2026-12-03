#!/bin/bash
# Pre-compute evaluation-CLIP (ViT-B/32) image and caption embeddings for LLaVA-Instruct, shared by all backbones.
#
#   scripts/extract/clip_cache.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

BATCH_SIZE=256
LOADER_THREADS=8

while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch-size)     BATCH_SIZE="$2"; shift 2 ;;
        --loader-threads) LOADER_THREADS="$2"; shift 2 ;;
        -h|--help)        sed -n '2,4p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

for _pair in "clip:${CLIP_EVAL_PATH}" "corpus:${LLAVA_INSTRUCT_PATH}" \
             "images:${COCO_TRAIN2014_PATH}"; do
    if [[ ! -d "${_pair#*:}" ]]; then
        echo "ERROR: ${_pair%%:*} directory not found: ${_pair#*:}" >&2
        echo "Run scripts/download.sh --stage1 first." >&2
        exit 1
    fi
done

OUT_FILE="${CLIP_CACHE_DIR}/llava-instruct__eval.pt"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/clip_cache_$(date +%Y%m%d_%H%M%S).log"

echo "output : ${OUT_FILE}"
echo "log    : ${LOG}"

python -u -m masae.extract.clip_cache \
    --data_path "${LLAVA_INSTRUCT_PATH}" \
    --image_dir "${COCO_TRAIN2014_PATH}" \
    --clip_path "${CLIP_EVAL_PATH}" \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${LOADER_THREADS}" \
    --output "${OUT_FILE}" 2>&1 | tee "${LOG}"
