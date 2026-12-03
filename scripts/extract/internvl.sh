#!/bin/bash
# Extract InternVL3-8B hidden states (layer 14, one 448px tile) on LLaVA-Instruct for SAE training (resumable; one worker per GPU).
#
#   scripts/extract/internvl.sh --workers 4

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

MODEL="internvl3-8b"
CORPUS="llava-instruct"
LAYERS="14"
MAX_TILES=1
BATCH_SIZE=8
SHARD_SIZE=500
SHARD_RANGE=""
WORKERS=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --layers)      LAYERS="$2"; shift 2 ;;
        --max-tiles)   MAX_TILES="$2"; shift 2 ;;
        --batch-size)  BATCH_SIZE="$2"; shift 2 ;;
        --shard-size)  SHARD_SIZE="$2"; shift 2 ;;
        --shard-range) SHARD_RANGE="$2"; shift 2 ;;
        --workers)     WORKERS="$2"; shift 2 ;;
        -h|--help)     sed -n '2,4p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

for _pair in "model:${INTERNVL3_8B_PATH}" "corpus:${LLAVA_INSTRUCT_PATH}" \
             "images:${COCO_TRAIN2014_PATH}"; do
    if [[ ! -d "${_pair#*:}" ]]; then
        echo "ERROR: ${_pair%%:*} directory not found: ${_pair#*:}" >&2
        echo "Run scripts/download.sh --stage1 first." >&2
        exit 1
    fi
done

# Shards at different tile counts have different vision lengths, so they get separate directories.
TILE_SUFFIX=""
if [[ "${MAX_TILES}" != "1" ]]; then
    TILE_SUFFIX="_t${MAX_TILES}"
fi
OUT_DIR="${ACTIVATIONS_DIR}/${MODEL}${TILE_SUFFIX}__${CORPUS}"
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

echo "model    : ${MODEL}  (${INTERNVL3_8B_PATH})"
echo "layers   : ${LAYERS}"
echo "max tiles: ${MAX_TILES}"
echo "output   : ${OUT_DIR}"
echo "workers  : ${WORKERS}  (GPUs: ${GPU_LIST[*]:0:${WORKERS}})"

pids=()
for ((w = 0; w < WORKERS; w++)); do
    log="${LOG_DIR}/extract_${MODEL}_w${w}_${STAMP}.log"
    echo "  worker ${w} -> GPU ${GPU_LIST[w]} -> ${log}"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPU_LIST[w]}" python -u -m masae.extract.internvl \
        --model_path "${INTERNVL3_8B_PATH}" \
        --data_path  "${LLAVA_INSTRUCT_PATH}" \
        --image_dir  "${COCO_TRAIN2014_PATH}" \
        --output_dir "${OUT_DIR}" \
        --layers ${LAYERS} \
        --max_tiles "${MAX_TILES}" \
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
