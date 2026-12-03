#!/bin/bash
# Create the `masae` conda environment from environment.yml, with the CUDA 12.8 torch build.
#
#   scripts/setup_env.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${HERE}"

ENV_NAME="masae"
TORCH_VERSION="2.10.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

if ! command -v conda &> /dev/null; then
    echo "ERROR: conda not on PATH. Install or load conda first." >&2
    exit 1
fi

if [[ ! -f environment.yml ]]; then
    echo "ERROR: no environment.yml in ${HERE}" >&2
    exit 1
fi

if conda env list | grep -qE "^${ENV_NAME}\s"; then
    echo "Environment '${ENV_NAME}' already exists; to rebuild:"
    echo "  conda env remove -n ${ENV_NAME} -y && scripts/setup_env.sh"
    exit 0
fi

echo "Creating '${ENV_NAME}' from environment.yml ..."
conda env create -f environment.yml

# Activate inside a non-interactive shell.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

echo
echo "Reinstalling torch ${TORCH_VERSION} from the CUDA 12.8 index ..."
pip install --force-reinstall "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"

echo
echo "Installing language data for the benchmark scorers ..."
# AMBER's official scorer loads en_core_web_lg; CHAIR and AMBER tokenize,
# tag and lemmatize with NLTK. Fetched at setup because evaluation machines
# may have no internet access.
python -m spacy download en_core_web_lg
python -m nltk.downloader punkt punkt_tab wordnet omw-1.4 \
    averaged_perceptron_tagger averaged_perceptron_tagger_eng

echo
echo "Verifying ..."
python - <<'PY'
import importlib
import sys

ok = True
try:
    import torch
    print(f"  torch          {torch.__version__}  (CUDA build {torch.version.cuda})")
    print(f"  cuda available {torch.cuda.is_available()}"
          "   (False is normal on a machine without a GPU)")
except Exception as e:
    print(f"  torch FAILED: {e}")
    ok = False

for mod, label in [("transformers", "transformers"),
                   ("accelerate", "accelerate"),
                   ("numpy", "numpy"),
                   ("timm", "timm (InternVL arm)"),
                   ("einops", "einops (InternVL arm)"),
                   ("peft", "peft (Stage 2)"),
                   ("deepspeed", "deepspeed (Stage 2)"),
                   ("en_core_web_lg", "en_core_web_lg (Stage 2)")]:
    try:
        m = importlib.import_module(mod)
        print(f"  {label:<26s} {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        severity = "warn" if "Stage 2" in label else "FAILED"
        print(f"  {label:<26s} {severity}: {e}")
        if severity == "FAILED":
            ok = False

sys.exit(0 if ok else 1)
PY

echo
echo "Environment ready. Next:"
echo "  conda activate ${ENV_NAME}"
echo "  source env.sh"
echo "  scripts/download.sh --summary"
