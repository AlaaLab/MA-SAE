#!/bin/bash
# Benchmark an untuned backbone on AMBER, Object HalBench and MSCOCO, then AMBER-score it.
#
#   CUDA_VISIBLE_DEVICES=0 scripts/bench/baseline.sh --model llava-1.5-7b

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

MODEL="llava-1.5-7b"
BENCHMARKS="amber_gen object_hal mscoco"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)      MODEL="$2"; shift 2 ;;
        --benchmarks) BENCHMARKS="${2//,/ }"; shift 2 ;;
        -h|--help)    sed -n '2,4p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "${MODEL}" in
    llava-1.5-7b)  OUT_NAME="baseline" ;;
    llava-1.5-13b) OUT_NAME="baseline_13b" ;;
    internvl3-8b)  OUT_NAME="baseline_internvl3_8b" ;;
    *) echo "ERROR: --model must be llava-1.5-7b, llava-1.5-13b or internvl3-8b" >&2; exit 2 ;;
esac

OUT_DIR="${MASAE_ARTIFACTS_ROOT}/${OUT_NAME}"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "model  : ${MODEL}"
echo "output : ${OUT_DIR}"

# shellcheck disable=SC2086
python -u -m masae.bench.evaluate \
    --model "${MODEL}" \
    --clip_path "${CLIP_VISION_PATH}" \
    --benchmark_dir "${BENCHMARKS_DIR}" \
    --output_dir "${OUT_DIR}" \
    --benchmarks ${BENCHMARKS} \
    --device "cuda:0" \
    --model_name "${MODEL}" 2>&1 | tee "${LOG_DIR}/${OUT_NAME}_$(date +%Y%m%d_%H%M%S).log"

if [[ "${BENCHMARKS}" == *amber* ]]; then
    bash "${HERE}/scripts/bench/score_amber.sh" "${OUT_DIR}"
fi
