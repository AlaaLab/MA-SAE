#!/bin/bash
# Fetch models, the SAE corpus, VLFeedback and the benchmarks into $MASAE_DATA_ROOT (needs network access).
#
#   scripts/download.sh --summary     # report what is present
#   scripts/download.sh               # everything

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# env.sh fails when inputs are missing, which is expected before the first download.
# shellcheck source=../env.sh
source "${HERE}/env.sh" || true

# env.sh forces offline mode; downloading needs the opposite.
unset HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE

LOG_DIR="${MASAE_ARTIFACTS_ROOT}/logs"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/download_$(date +%Y%m%d_%H%M%S).log"

echo "data root : ${MASAE_DATA_ROOT}"
echo "log       : ${LOG}"
echo

python -u -m masae.download "$@" 2>&1 | tee "${LOG}"
