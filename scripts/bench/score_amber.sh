#!/bin/bash
# Score saved AMBER generative responses with AMBER's official scorer (CPU) and write amber_metrics.json.
#
#   scripts/bench/score_amber.sh <eval dir> [<eval dir> ...]

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=../../env.sh
source "${HERE}/env.sh"

if [[ $# -eq 0 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,4p' "${BASH_SOURCE[0]}"; exit 2
fi
if [[ ! -f "${AMBER_PATH}/inference.py" ]]; then
    echo "ERROR: AMBER's inference.py not found under ${AMBER_PATH}; run scripts/download.sh --benchmarks" >&2
    exit 1
fi

for RESULTS_DIR in "$@"; do
    RESULTS_DIR="$(cd "${RESULTS_DIR}" && pwd)"
    AMBER_INPUT="${RESULTS_DIR}/amber_generative_responses.json"
    if [[ ! -f "${AMBER_INPUT}" ]]; then
        echo "ERROR: ${AMBER_INPUT} not found" >&2
        exit 1
    fi
    echo "=== AMBER: ${RESULTS_DIR} ==="

    SCORER_OUT="$(mktemp)"
    # AMBER's scorer resolves its data files relative to the cwd.
    ( cd "${AMBER_PATH}" && python inference.py \
        --inference_data "${AMBER_INPUT}" --evaluation_type g ) 2>&1 | tee "${SCORER_OUT}"

    python - "${SCORER_OUT}" "${RESULTS_DIR}/amber_metrics.json" <<'PYEOF'
import json, re, sys

src_path, out_path = sys.argv[1:3]
text = open(src_path).read()
gen = {}
for metric, label in [("CHAIR", "chair"), ("Cover", "cover"),
                      ("Hal", "hal_rate"), ("Cog", "cognition")]:
    m = re.search(metric + r"[:\t ]+([0-9.]+)", text)
    if m:
        gen[label] = float(m.group(1))
if not gen:
    sys.exit("could not parse any AMBER metric from the scorer output")
with open(out_path, "w") as f:
    json.dump({"generative": gen}, f, indent=2)
print(f"  saved AMBER metrics: {out_path}")
PYEOF
    rm -f "${SCORER_OUT}"
done
