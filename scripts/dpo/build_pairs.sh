#!/bin/bash
# Score candidate responses with the MA-SAE grounding score and build one preference pair per prompt.
#
#   scripts/dpo/build_pairs.sh --model llava-1.5-7b --checkpoint "$SAE_CKPT_DIR/<run>/final.pt" --gpus 0,1,2,3
#   scripts/dpo/build_pairs.sh ... --label masae_onpolicy_r1 --entries_json <samples>/entries.json
#
# Step 1 scores every candidate (GPU, one shard per device); step 2 merges shards and builds pairs (CPU).
# Pairs land at <pair dir>/dpo_pairs_<infix><label>.json, which scripts/dpo/train.sh reads.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

CHECKPOINT=""
LABEL="masae"
MODEL="llava-1.5-7b"
LAYER=""
STEP="all"
GPUS="${CUDA_VISIBLE_DEVICES:-0}"
MAX_RESPONSE_LEN=512
NUM_PAIRS=10000
SEED=42
EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --label)      LABEL="$2"; shift 2 ;;
        --model)      MODEL="$2"; shift 2 ;;
        --layer)      LAYER="$2"; shift 2 ;;
        --step)       STEP="$2"; shift 2 ;;
        --gpus)       GPUS="$2"; shift 2 ;;
        --num-pairs)  NUM_PAIRS="$2"; shift 2 ;;
        --seed)       SEED="$2"; shift 2 ;;
        -h|--help)    sed -n '2,8p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

if [[ "${STEP}" != "2" && ! -f "${CHECKPOINT}" ]]; then
    echo "ERROR: --checkpoint (MA-SAE final.pt) is required for scoring; got '${CHECKPOINT}'" >&2
    exit 2
fi

source "${HERE}/scripts/dpo/_models.sh"
resolve_model "${MODEL}"
LAYER="${LAYER:-${SAE_LAYER}}"

IFS=',' read -ra DEVICES <<< "${GPUS}"
NUM_SHARDS="${#DEVICES[@]}"

SCORED_DIR="${MASAE_ARTIFACTS_ROOT}/scored/${NAME_INFIX}${LABEL}"
OUT="${PAIR_DIR}/dpo_pairs_${NAME_INFIX}${LABEL}.json"
LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "model      : ${MODEL}  layer ${LAYER}"
echo "checkpoint : ${CHECKPOINT:-(step 2 only)}"
echo "devices    : ${DEVICES[*]}  (${NUM_SHARDS} shard(s))"
echo "scored dir : ${SCORED_DIR}"
echo "pairs      : ${OUT}"

if [[ "${STEP}" == "all" || "${STEP}" == "1" ]]; then
    echo "=== Step 1: scoring candidates ==="
    pids=()
    for i in "${!DEVICES[@]}"; do
        log="${LOG_DIR}/score_${NAME_INFIX}${LABEL}_shard${i}.log"
        CUDA_VISIBLE_DEVICES="${DEVICES[$i]}" python -u -m masae.dpo.construct \
            --model      "${MODEL}" \
            --model_path "${MODEL_PATH}" \
            "${CLIP_ARGS[@]}" \
            --checkpoint "${CHECKPOINT}" \
            --vlfeedback_dir "${VLFEEDBACK_PATH}" \
            --layer "${LAYER}" \
            --max_response_len "${MAX_RESPONSE_LEN}" \
            --output_dir "${SCORED_DIR}" \
            --shard_idx "${i}" \
            --num_shards "${NUM_SHARDS}" \
            "${EXTRA[@]}" > "${log}" 2>&1 &
        pids+=($!)
        echo "  shard ${i} -> GPU ${DEVICES[$i]}  ${log}"
    done
    failed=0
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || { echo "  ERROR: shard ${i} failed" >&2; failed=1; }
    done
    [[ "${failed}" -eq 0 ]] || exit 1
fi

if [[ "${STEP}" == "all" || "${STEP}" == "2" ]]; then
    echo "=== Step 2: merging shards and building pairs ==="
    python -u -m masae.dpo.construct \
        --merge_shards --output_dir "${SCORED_DIR}" --num_shards "${NUM_SHARDS}"
    python -u -m masae.dpo.construct \
        --build_pairs \
        --scored_path "${SCORED_DIR}/scored_completions.json" \
        --num_pairs "${NUM_PAIRS}" \
        --seed "${SEED}" \
        --output "${OUT}"
    echo "Train with: scripts/dpo/train.sh --model ${MODEL} --label ${LABEL}"
fi
