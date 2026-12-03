"""mDPO negative image: a random crop keeping 1-20% of the area, deterministic per pair id."""

from __future__ import annotations

import hashlib
import math
import random

# Fraction of the original area the crop retains.
MDPO_CROP_MIN_AREA = 0.01
MDPO_CROP_MAX_AREA = 0.20

# Salt for the per-pair crop PRNG; recorded in the reference cache and checked at training time.
MDPO_CROP_SEED = 0

_ASPECT_RANGE = (3.0 / 4.0, 4.0 / 3.0)
_MIN_SIDE_PX = 8


def _rng_for(pair_id, seed):
    """A PRNG keyed by pair id, stable across processes and machines."""
    digest = hashlib.sha256(f"{seed}:{pair_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def crop_negative(pil_image, pair_id,
                  min_area=MDPO_CROP_MIN_AREA,
                  max_area=MDPO_CROP_MAX_AREA,
                  seed=MDPO_CROP_SEED):
    """Deterministic random crop retaining ``min_area``..``max_area`` of the image area."""
    if not 0.0 < min_area <= max_area <= 1.0:
        raise ValueError(
            f"need 0 < min_area <= max_area <= 1, got {min_area}, {max_area}")

    rng = _rng_for(pair_id, seed)
    width, height = pil_image.size
    target_area = width * height * rng.uniform(min_area, max_area)
    aspect = math.exp(rng.uniform(math.log(_ASPECT_RANGE[0]),
                                  math.log(_ASPECT_RANGE[1])))

    crop_w = int(round(math.sqrt(target_area * aspect)))
    crop_h = int(round(math.sqrt(target_area / aspect)))
    crop_w = min(max(crop_w, _MIN_SIDE_PX), width)
    crop_h = min(max(crop_h, _MIN_SIDE_PX), height)

    left = rng.randint(0, width - crop_w)
    top = rng.randint(0, height - crop_h)
    return pil_image.crop((left, top, left + crop_w, top + crop_h))


def negative_vision_features(backbone, pil_image, pair_id,
                             min_area=MDPO_CROP_MIN_AREA,
                             max_area=MDPO_CROP_MAX_AREA,
                             seed=MDPO_CROP_SEED):
    """Frozen vision features of the cropped negative image."""
    cropped = crop_negative(pil_image, pair_id, min_area=min_area,
                            max_area=max_area, seed=seed)
    return backbone.vision_features(cropped)


def negative_config(min_area=MDPO_CROP_MIN_AREA,
                    max_area=MDPO_CROP_MAX_AREA,
                    seed=MDPO_CROP_SEED):
    """Fields a reference cache records so training can validate the crop."""
    return {"mdpo": True, "mdpo_negative": "crop",
            "mdpo_crop_min_area": min_area,
            "mdpo_crop_max_area": max_area,
            "mdpo_crop_seed": seed}
