#!/bin/bash
# On-policy DPO: sample 4 candidates per prompt from the policy, label pairs with MA-SAE, then train and evaluate.
#
#   scripts/dpo/onpolicy.sh --model llava-1.5-7b --checkpoint "$SAE_CKPT_DIR/<run>/final.pt" --gpus 0,1,2,3
#   scripts/dpo/onpolicy.sh ... --round 2 --policy <merged model from round 1>
#   scripts/dpo/onpolicy.sh ... --label masae_moe   # keeps runs from different SAEs apart
#   scripts/dpo/onpolicy.sh ... --epochs 3          # default 2; the last epoch is evaluated
#
# Steps (default all): sample, pairs, train (scripts/dpo/train.sh with --label <label>_onpolicy_r<round>).

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

ROUND=1
POLICY="base"
CHECKPOINT=""
MODEL="llava-1.5-7b"
GPUS="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
N=4
TEMPERATURE=1.0
TOP_P=0.9
SEED=42
STEP="all"
EPOCHS=2
LABEL_PREFIX="masae"
TRAIN_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --round)       ROUND="$2"; shift 2 ;;
        --policy)      POLICY="$2"; shift 2 ;;
        --checkpoint)  CHECKPOINT="$2"; shift 2 ;;
        --model)       MODEL="$2"; shift 2 ;;
        --gpus)        GPUS="$2"; shift 2 ;;
        --seed)        SEED="$2"; shift 2 ;;
        --step)        STEP="$2"; shift 2 ;;
        --label)       LABEL_PREFIX="$2"; shift 2 ;;
        --epochs)      EPOCHS="$2"; shift 2 ;;
        --mdpo)        TRAIN_ARGS+=(--mdpo); shift ;;
        -h|--help)     sed -n '2,9p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

source "${HERE}/scripts/dpo/_models.sh"
resolve_model "${MODEL}"

POLICY_PATH="${POLICY}"
[[ "${POLICY}" == "base" ]] && POLICY_PATH="${MODEL_PATH}"
if [[ ! -f "${POLICY_PATH}/config.json" ]]; then
    echo "ERROR: ${POLICY_PATH} is not a model directory (no config.json)" >&2
    exit 1
fi
if [[ "${STEP}" == "all" || "${STEP}" == "pairs" ]] && [[ ! -f "${CHECKPOINT}" ]]; then
    echo "ERROR: --checkpoint (MA-SAE final.pt) is required; got '${CHECKPOINT}'" >&2
    exit 2
fi

IFS=',' read -ra DEVICES <<< "${GPUS}"
NUM_SHARDS="${#DEVICES[@]}"
LABEL="${LABEL_PREFIX}_onpolicy_r${ROUND}"
SAMPLE_DIR="${MASAE_ARTIFACTS_ROOT}/onpolicy/${NAME_INFIX}${LABEL}"
ENTRIES="${SAMPLE_DIR}/entries.json"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "round   : ${ROUND}  (label ${LABEL}, ${EPOCHS} epochs)"
echo "model   : ${MODEL}"
echo "policy  : ${POLICY_PATH}"
echo "samples : ${SAMPLE_DIR}"
echo "devices : ${DEVICES[*]}"

if [[ "${STEP}" == "all" || "${STEP}" == "sample" ]]; then
    echo "=== Sampling ${N} candidates per prompt ==="
    pids=()
    for i in "${!DEVICES[@]}"; do
        log="${LOG_DIR}/onpolicy_sample_${NAME_INFIX}r${ROUND}_shard${i}.log"
        CUDA_VISIBLE_DEVICES="${DEVICES[$i]}" python -u -m masae.dpo.sample \
            --model "${MODEL}" \
            --policy "${POLICY_PATH}" \
            "${CLIP_ARGS[@]}" \
            --n "${N}" --temperature "${TEMPERATURE}" --top_p "${TOP_P}" \
            --seed "${SEED}" --round "${ROUND}" \
            --output_dir "${SAMPLE_DIR}" \
            --shard_idx "${i}" --num_shards "${NUM_SHARDS}" > "${log}" 2>&1 &
        pids+=($!)
        echo "  shard ${i} -> GPU ${DEVICES[$i]}  ${log}"
    done
    failed=0
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || { echo "  ERROR: sample shard ${i} failed" >&2; failed=1; }
    done
    [[ "${failed}" -eq 0 ]] || exit 1
    python -u -m masae.dpo.sample --merge \
        --output_dir "${SAMPLE_DIR}" --num_shards "${NUM_SHARDS}"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "pairs" ]]; then
    bash "${HERE}/scripts/dpo/build_pairs.sh" \
        --model "${MODEL}" \
        --checkpoint "${CHECKPOINT}" \
        --label "${LABEL}" \
        --gpus "${GPUS}" \
        --seed "${SEED}" \
        --entries_json "${ENTRIES}"
fi

if [[ "${STEP}" == "all" || "${STEP}" == "train" ]]; then
    bash "${HERE}/scripts/dpo/train.sh" \
        --model "${MODEL}" --label "${LABEL}" --gpus "${GPUS}" \
        --epochs "${EPOCHS}" "${TRAIN_ARGS[@]}"
fi
