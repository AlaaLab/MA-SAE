#!/bin/bash
# Train the MA-SAE (Top-K or MoE router, Barlow Twins cross-modal alignment, AuxK dead-feature loss) on extracted activations.
#
#   scripts/sae/train.sh --model llava-1.5-7b [--variant moe] [--tag run01] [extra masae.sae.train flags]

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

MODEL="llava-1.5-7b"
CORPUS="llava-instruct"
LAYER=""
TAG=""
EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --layer) LAYER="$2"; shift 2 ;;
        --tag)   TAG="$2"; shift 2 ;;
        -h|--help) sed -n '2,4p' "${BASH_SOURCE[0]}"; exit 0 ;;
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

DATA_DIR="${ACTIVATIONS_DIR}/${MODEL}__${CORPUS}"
if [[ ! -d "${DATA_DIR}/layer_$(printf '%02d' "${LAYER}")" ]]; then
    echo "ERROR: no activations at ${DATA_DIR}/layer_$(printf '%02d' "${LAYER}")" >&2
    echo "Run scripts/extract/llava.sh or scripts/extract/internvl.sh first." >&2
    exit 1
fi

SUFFIX="${MODEL}_${CORPUS}${TAG:+_${TAG}}"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/sae_train_${SUFFIX}_layer${LAYER}_$(date +%Y%m%d_%H%M%S).log"

echo "data   : ${DATA_DIR}  layer ${LAYER}"
echo "output : ${SAE_CKPT_DIR}"
echo "log    : ${LOG}"

python -u -m masae.sae.train \
    --data_dir "${DATA_DIR}" \
    --layer "${LAYER}" \
    --output_dir "${SAE_CKPT_DIR}" \
    --run_name_suffix "${SUFFIX}" \
    "${EXTRA[@]}" 2>&1 | tee "${LOG}"
