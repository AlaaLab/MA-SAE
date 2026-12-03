#!/bin/bash
# Paths and environment for both stages; `source env.sh` first (export any *_ROOT beforehand to override it).

_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MASAE_ROOT="${_HERE}"

export MASAE_DATA_ROOT="${MASAE_DATA_ROOT:-${MASAE_ROOT}/data_root}"
export MASAE_ARTIFACTS_ROOT="${MASAE_ARTIFACTS_ROOT:-${MASAE_ROOT}/artifacts}"
export MASAE_WORK_ROOT="${MASAE_WORK_ROOT:-${MASAE_ROOT}/work}"

# ---- Models -----------------------------------------------------------------
export LLAVA_7B_PATH="${MASAE_DATA_ROOT}/models/llava-v1.5-7b"
export LLAVA_13B_PATH="${MASAE_DATA_ROOT}/models/llava-v1.5-13b"
export INTERNVL3_8B_PATH="${MASAE_DATA_ROOT}/models/internvl3-8b"
# LLaVA's own vision tower, used for extraction and scoring.
export CLIP_VISION_PATH="${MASAE_DATA_ROOT}/models/clip-vit-large-patch14-336"
# A different CLIP for feature-quality metrics, so they are not circular.
export CLIP_EVAL_PATH="${MASAE_DATA_ROOT}/models/clip-vit-base-patch32"

# ---- Datasets and benchmarks ------------------------------------------------
export LLAVA_INSTRUCT_PATH="${MASAE_DATA_ROOT}/datasets/llava-instruct-150k"
export COCO_TRAIN2014_PATH="${MASAE_DATA_ROOT}/benchmarks/coco/train2014"
export VLFEEDBACK_PATH="${MASAE_DATA_ROOT}/datasets/vlfeedback"
export BENCHMARKS_DIR="${MASAE_DATA_ROOT}/benchmarks"
export AMBER_PATH="${BENCHMARKS_DIR}/amber"

# ---- Outputs ----------------------------------------------------------------
export ACTIVATIONS_DIR="${MASAE_WORK_ROOT}/activations"
export MERGED_MODEL_DIR="${MASAE_WORK_ROOT}/merged"
export CLIP_CACHE_DIR="${MASAE_ARTIFACTS_ROOT}/clip_cache"
export SAE_CKPT_DIR="${MASAE_ARTIFACTS_ROOT}/sae"
export SAE_EVAL_DIR="${MASAE_ARTIFACTS_ROOT}/sae_eval"
export DPO_CKPT_DIR="${MASAE_ARTIFACTS_ROOT}/dpo"
export REF_CACHE_DIR="${MASAE_ARTIFACTS_ROOT}/ref_cache"

# ---- Python and toolchain ---------------------------------------------------
export PYTHONPATH="${MASAE_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${CONDA_PREFIX:-}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# DeepSpeed (Stage 2) JIT-compiles fused ops and needs a CUDA toolkit.
if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]]; then
    export CUDA_HOME=/usr/local/cuda
fi

export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Fail on a missing asset instead of downloading; run scripts/download.sh first.
export HF_HOME="${MASAE_DATA_ROOT}/hf_cache"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ---- Check inputs -----------------------------------------------------------
_missing=0
for _var in LLAVA_7B_PATH CLIP_VISION_PATH LLAVA_INSTRUCT_PATH; do
    if [[ ! -d "${!_var}" ]]; then
        echo "ERROR: ${_var} not found at ${!_var}" >&2
        _missing=1
    fi
done
if [[ "${_missing}" -ne 0 ]]; then
    echo "Set MASAE_DATA_ROOT or run scripts/download.sh --stage1." >&2
    return 1 2>/dev/null || exit 1
fi
for _var in VLFEEDBACK_PATH BENCHMARKS_DIR; do
    if [[ ! -d "${!_var}" ]]; then
        echo "NOTE: ${_var} not found at ${!_var} -- Stage 2 will not run" >&2
    fi
done

echo "environment ready"
echo "  data      : ${MASAE_DATA_ROOT}"
echo "  artifacts : ${MASAE_ARTIFACTS_ROOT}"
echo "  work      : ${MASAE_WORK_ROOT}"
