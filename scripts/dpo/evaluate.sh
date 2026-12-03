#!/bin/bash
# Merge a trained LoRA adapter into its base model and run AMBER, Object HalBench and MSCOCO.
#
#   scripts/dpo/evaluate.sh --model llava-1.5-7b --run masae [--epoch 3] [--mdpo] [--step eval|score]
#
# Generations and CHAIR results go to <run>/epoch_N/merged/eval; the merged weights go to $MERGED_MODEL_DIR.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

RUN=""
MODEL="llava-1.5-7b"
STEP="all"
EPOCH=""
MDPO=0
BENCHMARKS="amber_gen object_hal mscoco"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run)        RUN="$2"; shift 2 ;;
        --model)      MODEL="$2"; shift 2 ;;
        --step)       STEP="$2"; shift 2 ;;
        --epoch)      EPOCH="$2"; shift 2 ;;
        --benchmarks) BENCHMARKS="${2//,/ }"; shift 2 ;;
        --mdpo)       MDPO=1; shift ;;
        -h|--help)    sed -n '2,6p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${RUN}" ]]; then
    echo "ERROR: --run is required" >&2
    exit 2
fi

source "${HERE}/scripts/dpo/_models.sh"
resolve_model "${MODEL}"
[[ "${MDPO}" -eq 1 ]] && RUN_FAMILY="m${RUN_FAMILY}"

RUN_DIR="${MASAE_ARTIFACTS_ROOT}/${RUN_FAMILY}/${RUN}"
if [[ -n "${EPOCH}" ]]; then
    EPOCH_DIR="${RUN_DIR}/epoch_${EPOCH}"
else
    EPOCH_DIR="$(find "${RUN_DIR}" -maxdepth 1 -type d -name 'epoch_*' 2>/dev/null \
                 | sort -t_ -k2 -n | tail -1)"
fi
ADAPTER="${EPOCH_DIR}/lora_adapter"
if [[ ! -d "${ADAPTER}" ]]; then
    echo "ERROR: no LoRA adapter at ${ADAPTER}" >&2
    exit 1
fi

TAG="${RUN_FAMILY}_${RUN}_$(basename "${EPOCH_DIR}")"
MERGED="${MERGED_MODEL_DIR}/${TAG}"
EVAL_OUT="${EPOCH_DIR}/merged/eval"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "adapter  : ${ADAPTER}"
echo "merged   : ${MERGED}"
echo "eval out : ${EVAL_OUT}"

if [[ "${STEP}" == "all" || "${STEP}" == "eval" ]]; then
    if [[ ! -f "${MERGED}/config.json" ]]; then
        echo "=== Merging LoRA adapter ==="
        python -u -m masae.dpo.merge_lora \
            --base_model  "${MODEL_PATH}" \
            --adapter_dir "${ADAPTER}" \
            --output_dir  "${MERGED}"
    fi

    echo "=== Evaluating: ${BENCHMARKS} ==="
    # shellcheck disable=SC2086
    python -u -m masae.bench.evaluate \
        --model_path "${MERGED}" \
        --clip_path  "${CLIP_VISION_PATH}" \
        --benchmark_dir "${BENCHMARKS_DIR}" \
        --output_dir "${EVAL_OUT}" \
        --benchmarks ${BENCHMARKS} \
        --device "cuda:0" \
        --model_name "${TAG}" 2>&1 | tee "${LOG_DIR}/eval_${TAG}_$(date +%Y%m%d_%H%M%S).log"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "score" ]] && [[ "${BENCHMARKS}" == *amber* ]]; then
    echo "=== Scoring: AMBER ==="
    bash "${HERE}/scripts/bench/score_amber.sh" "${EVAL_OUT}"
fi
