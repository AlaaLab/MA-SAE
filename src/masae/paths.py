"""Path resolution for both stages, driven by the roots exported in ``env.sh``."""

from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _root(env_var: str, default: Path) -> Path:
    return Path(os.environ.get(env_var, str(default)))


DATA_ROOT = _root("MASAE_DATA_ROOT", _REPO_ROOT / "data_root")
ARTIFACTS_ROOT = _root("MASAE_ARTIFACTS_ROOT", _REPO_ROOT / "artifacts")

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

MODELS = {
    "llava-1.5-7b": DATA_ROOT / "models" / "llava-v1.5-7b",
    "llava-1.5-13b": DATA_ROOT / "models" / "llava-v1.5-13b",
    "internvl3-8b": DATA_ROOT / "models" / "internvl3-8b",
}

#: LLaVA's own vision tower.
CLIP_VISION = DATA_ROOT / "models" / "clip-vit-large-patch14-336"

#: A separate CLIP used only for feature-quality metrics.
CLIP_EVAL = DATA_ROOT / "models" / "clip-vit-base-patch32"

MODEL_DIMS = {
    "llava-1.5-7b": {"d_model": 4096, "n_layers": 32},
    "llava-1.5-13b": {"d_model": 5120, "n_layers": 40},
    "internvl3-8b": {"d_model": 3584, "n_layers": 28},
}

# ---------------------------------------------------------------------------
# SAE training corpus
# ---------------------------------------------------------------------------

CORPORA = {
    "llava-instruct": {
        "data_path": DATA_ROOT / "datasets" / "llava-instruct-150k",
        "image_dir": DATA_ROOT / "benchmarks" / "coco" / "train2014",
        "format": "llava_instruct",
    },
}

# ---------------------------------------------------------------------------
# Stage 2: preference data and benchmarks
# ---------------------------------------------------------------------------

VLFEEDBACK = DATA_ROOT / "datasets" / "vlfeedback"

BENCHMARKS = DATA_ROOT / "benchmarks"

#: The official CHAIR synonym list (Rohrbach et al., 2018).
COCO_SYNONYMS = BENCHMARKS / "coco" / "chair_synonyms.txt"


def clip_cache_path(corpus: str, encoder: str) -> Path:
    """Precomputed CLIP embeddings for one (corpus, encoder) pair."""
    return ARTIFACTS_ROOT / "clip_cache" / f"{corpus}__{encoder}.pt"


def resolve_model(model: str) -> Path:
    if model not in MODELS:
        raise KeyError(f"Unknown model {model!r}; known: {sorted(MODELS)}")
    path = MODELS[model]
    if not path.is_dir():
        raise FileNotFoundError(f"Model {model!r} not found at {path}")
    return path
