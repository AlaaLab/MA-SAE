#!/bin/bash
# Evaluate a trained MA-SAE: reconstruction, sparsity, coverage, feature similarity and MMS.
#
#   scripts/sae/evaluate.sh --model llava-1.5-7b --run <run_name under $SAE_CKPT_DIR>
#   scripts/sae/evaluate.sh --model llava-1.5-7b --checkpoint <path/to/final.pt>

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

RUN=""
CHECKPOINT=""
MODEL="llava-1.5-7b"
CORPUS="llava-instruct"
LAYER=""
SPLIT="val"
EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run)        RUN="$2"; shift 2 ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --model)      MODEL="$2"; shift 2 ;;
        --layer)      LAYER="$2"; shift 2 ;;
        --split)      SPLIT="$2"; shift 2 ;;
        -h|--help)    sed -n '2,5p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

case "${MODEL}" in
    llava-1.5-7b)  DEFAULT_LAYER=16 ;;
    llava-1.5-13b) DEFAULT_LAYER=20 ;;
    internvl3-8b)  DEFAULT_LAYER=14 ;;
    *) echo "Unknown --model ${MODEL}" >&2; exit 2 ;;
esac
LAYER="${LAYER:-${DEFAULT_LAYER}}"

if [[ -z "${RUN}" && -z "${CHECKPOINT}" ]]; then
    echo "ERROR: pass --run <run_name> or --checkpoint <path/to/final.pt>" >&2
    exit 2
fi
CHECKPOINT="${CHECKPOINT:-${SAE_CKPT_DIR}/${RUN}/final.pt}"
if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "ERROR: checkpoint not found: ${CHECKPOINT}" >&2
    exit 1
fi

DATA_DIR="${ACTIVATIONS_DIR}/${MODEL}__${CORPUS}"
if [[ ! -d "${DATA_DIR}/layer_$(printf '%02d' "${LAYER}")" ]]; then
    echo "ERROR: no activations at ${DATA_DIR}/layer_$(printf '%02d' "${LAYER}")" >&2
    exit 1
fi

NAME="$(basename "$(dirname "${CHECKPOINT}")")"
OUT_JSON="${SAE_EVAL_DIR}/${NAME}_${SPLIT}_layer${LAYER}.json"
CLIP_CACHE="${CLIP_CACHE_DIR}/${CORPUS}__eval.pt"
if [[ ! -f "${CLIP_CACHE}" ]]; then
    echo "WARNING: no CLIP cache at ${CLIP_CACHE}; feature similarity will be skipped." >&2
    echo "  Build it with scripts/extract/clip_cache.sh." >&2
fi

LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/sae_eval_${NAME}_${SPLIT}_$(date +%Y%m%d_%H%M%S).log"

echo "checkpoint : ${CHECKPOINT}"
echo "data       : ${DATA_DIR}  layer ${LAYER}"
echo "output     : ${OUT_JSON}"

python -u -m masae.sae.evaluate \
    --checkpoint "${CHECKPOINT}" \
    --data_dir   "${DATA_DIR}" \
    --layer      "${LAYER}" \
    --split      "${SPLIT}" \
    --corpus     "${CORPUS}" \
    --clip_cache "${CLIP_CACHE}" \
    --output     "${OUT_JSON}" \
    "${EXTRA[@]}" 2>&1 | tee "${LOG}"
