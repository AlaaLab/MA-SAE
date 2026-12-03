#!/bin/bash
# LoRA DPO (or mDPO with --mdpo) on MA-SAE-labelled pairs, then merge, benchmark and AMBER-score the result.
#
#   scripts/dpo/train.sh --model llava-1.5-7b --gpus 0,1,2,3
#   scripts/dpo/train.sh --model internvl3-8b --mdpo --gpus 0,1,2,3
#   scripts/dpo/train.sh --model llava-1.5-7b --label masae_onpolicy_r1 --step train
#
# Steps (default all; each skips work already on disk):
#   ref    reference-policy log-prob cache       train  DeepSpeed ZeRO-1 LoRA training
#   eval   merge + generate on the benchmarks    score  AMBER official scorer

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

LABEL="masae"
MODEL="llava-1.5-7b"
STEP="all"
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
LR=1e-5
EPOCHS=3
BETA=0.1
SEED=42
LORA_RANK=64
LORA_ALPHA=128
MDPO=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --label)  LABEL="$2"; shift 2 ;;
        --model)  MODEL="$2"; shift 2 ;;
        --step)   STEP="$2"; shift 2 ;;
        --gpus)   GPUS="$2"; shift 2 ;;
        --lr)     LR="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --beta)   BETA="$2"; shift 2 ;;
        --seed)   SEED="$2"; shift 2 ;;
        --mdpo)   MDPO=1; shift ;;
        -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

source "${HERE}/scripts/dpo/_models.sh"
resolve_model "${MODEL}"

IFS=', ' read -r -a DEVICES <<< "${GPUS}"
NUM_GPUS="${#DEVICES[@]}"

# mDPO adds a third forward pass, so halve the micro-batch and keep the effective batch at 32.
MDPO_ARGS=()
CACHE_SUFFIX=""
OBJECTIVE="DPO"
if [[ "${MDPO}" -eq 1 ]]; then
    RUN_FAMILY="m${RUN_FAMILY}"
    MDPO_ARGS=(--mdpo)
    CACHE_SUFFIX="_mdpo"
    OBJECTIVE="mDPO"
    BATCH_SIZE=$((BATCH_SIZE / 2))
    GRAD_ACCUM=$((GRAD_ACCUM * 2))
fi

DS_CONFIG="${HERE}/configs/ds_config_zero1.json"
if [[ "${PRECISION}" == "bf16" ]]; then
    DS_CONFIG="${DS_CONFIG%.json}_bf16.json"
fi

DATASET="dpo_pairs_${NAME_INFIX}${LABEL}"
DATA_PATH="${PAIR_DIR}/${DATASET}.json"
RUN="${LABEL}"
OUT="${MASAE_ARTIFACTS_ROOT}/${RUN_FAMILY}/${RUN}"
CACHE="${REF_CACHE_DIR}/${MODEL//./}_${DATASET}${CACHE_SUFFIX}.pt"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

if [[ ! -f "${DATA_PATH}" ]]; then
    echo "ERROR: pair file not found: ${DATA_PATH}" >&2
    echo "  Build it with scripts/dpo/build_pairs.sh --model ${MODEL} --label ${LABEL}" >&2
    exit 1
fi

echo "model     : ${MODEL}  (${OBJECTIVE})"
echo "pairs     : ${DATA_PATH}"
echo "run       : ${OUT}"
echo "recipe    : lr=${LR} epochs=${EPOCHS} beta=${BETA} bs=${BATCH_SIZE}x${GRAD_ACCUM}x${NUM_GPUS}" \
     "LoRA r=${LORA_RANK}/a=${LORA_ALPHA} ${PRECISION}"
echo "GPUs      : ${DEVICES[*]}"

if [[ "${STEP}" == "all" || "${STEP}" == "ref" ]]; then
    if [[ -f "${CACHE}" ]]; then
        echo "=== Reference cache present: ${CACHE} ==="
    else
        echo "=== Building reference cache: ${CACHE} ==="
        CUDA_VISIBLE_DEVICES="${DEVICES[0]}" python -u -m masae.dpo.ref_logprobs \
            --model_path "${MODEL_PATH}" \
            "${CLIP_ARGS[@]}" "${MDPO_ARGS[@]}" \
            --data_path  "${DATA_PATH}" \
            --output     "${CACHE}" 2>&1 | tee "${LOG_DIR}/ref_${MODEL//./}_${DATASET}${CACHE_SUFFIX}.log"
    fi
fi

if [[ "${STEP}" == "all" || "${STEP}" == "train" ]]; then
    if [[ -f "${OUT}/epoch_${EPOCHS}/lora_adapter/adapter_model.safetensors" ]]; then
        echo "=== Checkpoint present: ${OUT}/epoch_${EPOCHS} ==="
    elif [[ ! -f "${CACHE}" ]]; then
        echo "ERROR: no reference cache at ${CACHE}; run --step ref first" >&2
        exit 1
    else
        echo "=== ${OBJECTIVE} training ==="
        export CUDA_VISIBLE_DEVICES="$(IFS=,; printf '%s' "${DEVICES[*]}")"
        # The DeepSpeed launcher only accepts --module, not -m. Passing --num_gpus
        # would make it ignore CUDA_VISIBLE_DEVICES and run on GPUs 0..N-1.
        deepspeed --module masae.dpo.train \
            --deepspeed  "${DS_CONFIG}" \
            --ref_cache  "${CACHE}" \
            --model_path "${MODEL_PATH}" \
            "${CLIP_ARGS[@]}" \
            --data_path  "${DATA_PATH}" \
            --output_dir "${OUT}" \
            --beta "${BETA}" --lr "${LR}" --epochs "${EPOCHS}" \
            --seed "${SEED}" \
            --batch_size "${BATCH_SIZE}" --grad_accum "${GRAD_ACCUM}" \
            --lora_rank "${LORA_RANK}" --lora_alpha "${LORA_ALPHA}" \
            "${MDPO_ARGS[@]}" \
            --save_every 9999 2>&1 | tee "${LOG_DIR}/train_${RUN_FAMILY}_${RUN}_$(date +%Y%m%d_%H%M%S).log"
    fi
fi

if [[ "${STEP}" == "all" || "${STEP}" == "eval" || "${STEP}" == "score" ]]; then
    CUDA_VISIBLE_DEVICES="${DEVICES[0]}" bash "${HERE}/scripts/dpo/evaluate.sh" \
        --run "${RUN}" --model "${MODEL}" --epoch "${EPOCHS}" \
        "${MDPO_ARGS[@]}" --step "${STEP}"
fi
