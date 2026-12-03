#!/usr/bin/env python3
"""Precompute the frozen reference policy's log-probs (and the mDPO negative-image term) for every pair.

Usage:
    python -m masae.dpo.ref_logprobs \\
        --model_path "$LLAVA_7B_PATH" --clip_path "$CLIP_VISION_PATH" \\
        --data_path  "$VLFEEDBACK_PATH/dpo_pairs_masae.json" \\
        --output     "$REF_CACHE_DIR/ref_cache_masae.pt" [--mdpo]
"""

import argparse
import json
import os
import time

import torch
from PIL import Image
from tqdm import tqdm

from masae.bench.backends import INTERNVL_MAX_TILES, INTERNVL_USE_THUMBNAIL
from masae.dpo.backbones import load_dpo_backbone
from masae.dpo.negative_image import (
    MDPO_CROP_MAX_AREA,
    MDPO_CROP_MIN_AREA,
    MDPO_CROP_SEED,
    negative_config,
    negative_vision_features,
)
from masae.dpo.train import (
    compute_log_probs,
    pair_fingerprint,
    resolve_data_path,
    truncate_response,
)


@torch.no_grad()
def precompute(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16

    backbone = load_dpo_backbone(
        args.model_path, device, clip_path=args.clip_path, dtype=dtype,
        max_tiles=args.max_tiles, use_thumbnail=args.use_thumbnail)
    ref_model = backbone.lm.eval()
    tokenizer = backbone.tokenizer
    for p in ref_model.parameters():
        p.requires_grad = False

    data_path = resolve_data_path(args.data_path)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"DPO pairs file not found: {data_path}")
    with open(data_path) as f:
        pairs = json.load(f)
    print(f"\nLoaded {len(pairs)} pairs from {data_path}\n")

    vlfeedback_dir = os.path.dirname(data_path)
    if "merged_images" not in os.listdir(vlfeedback_dir):
        vlfeedback_dir = os.path.dirname(vlfeedback_dir)

    cache = {}
    skipped = 0
    t0 = time.time()

    def logp(feats, prompt, response):
        embeds, resp_mask, ids, _ = backbone.build_input_embeds(
            ref_model, feats, prompt, response, device, dtype)
        return compute_log_probs(ref_model, embeds, ids, resp_mask).item()

    for idx, pair in enumerate(tqdm(pairs, desc="Pre-computing ref log-probs")):
        pair_id = pair.get("id", str(idx))
        img_path = os.path.join(vlfeedback_dir, pair["image"])
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"WARNING: Failed to load {img_path}: {e}. Using placeholder.")
            image = Image.new("RGB", (336, 336), (128, 128, 128))
            skipped += 1

        prompt = pair["prompt"]
        chosen = truncate_response(pair["chosen"], tokenizer,
                                   args.max_response_len)
        rejected = truncate_response(pair["rejected"], tokenizer,
                                     args.max_response_len)

        vision_feats = backbone.vision_features(image)
        entry = {
            "ref_chosen_logp": logp(vision_feats, prompt, chosen),
            "ref_rejected_logp": logp(vision_feats, prompt, rejected),
            "fingerprint": pair_fingerprint(
                pair_id, pair["image"], prompt, chosen, rejected),
        }
        if args.mdpo:
            negative_feats = negative_vision_features(
                backbone, image, pair_id,
                min_area=args.mdpo_crop_min_area,
                max_area=args.mdpo_crop_max_area,
                seed=args.mdpo_crop_seed)
            entry["ref_chosen_logp_negative"] = logp(negative_feats, prompt,
                                                     chosen)
        cache[pair_id] = entry

    output = {
        "config": {
            "model_path": args.model_path,
            "clip_path": args.clip_path,
            "data_path": data_path,
            "max_response_len": args.max_response_len,
            "num_pairs": len(pairs),
            "num_cached": len(cache),
            "num_skipped": skipped,
            **backbone.describe(),
            **(negative_config(
                min_area=args.mdpo_crop_min_area,
                max_area=args.mdpo_crop_max_area,
                seed=args.mdpo_crop_seed) if args.mdpo else {}),
        },
        "cache": cache,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(output, args.output)
    print(f"\nCached {len(cache)} pairs ({skipped} skipped) in "
          f"{(time.time() - t0) / 60:.1f} min -> {args.output} "
          f"({os.path.getsize(args.output) / 1e6:.1f} MB)")


def main():
    p = argparse.ArgumentParser(
        description="Pre-compute reference model log-probs for DPO training")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--clip_path", type=str, default=None,
                   help="CLIP ViT-L/14-336 (LLaVA only)")
    p.add_argument("--max_tiles", type=int, default=INTERNVL_MAX_TILES,
                   help="InternVL only; must match training and evaluation")
    p.add_argument("--use_thumbnail", action="store_true",
                   default=INTERNVL_USE_THUMBNAIL,
                   help="InternVL only; must match training and evaluation")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--output", type=str, required=True,
                   help="Output .pt cache file path")
    p.add_argument("--max_response_len", type=int, default=512,
                   help="Must match training; it is fingerprinted")
    p.add_argument("--mdpo", action="store_true",
                   help="Also cache the chosen response's log-prob under the "
                        "cropped negative image")
    p.add_argument("--mdpo_crop_min_area", type=float,
                   default=MDPO_CROP_MIN_AREA)
    p.add_argument("--mdpo_crop_max_area", type=float,
                   default=MDPO_CROP_MAX_AREA)
    p.add_argument("--mdpo_crop_seed", type=int, default=MDPO_CROP_SEED)
    precompute(p.parse_args())


if __name__ == "__main__":
    main()
