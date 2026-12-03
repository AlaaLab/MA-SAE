#!/usr/bin/env python3
"""Run the hallucination benchmarks: AMBER (generative), Object HalBench and MSCOCO.

Usage:
    python -m masae.bench.evaluate --model llava-1.5-7b \\
        --output_dir "$MASAE_ARTIFACTS_ROOT/baseline"

    python -m masae.bench.evaluate --model_path <merged checkpoint> \\
        --output_dir <run>/eval --benchmarks object_hal mscoco
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from masae import paths
from masae.bench import chair
from masae.bench.backends import (
    INTERNVL_MAX_TILES,
    INTERNVL_USE_THUMBNAIL,
    load_backend,
)

CHAIR_PROMPT = "Describe this image in detail."
BENCHMARK_CHOICES = ["amber_gen", "object_hal", "mscoco"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def eval_amber_generative(args, backend):
    """Generate AMBER descriptions and save them for the official scorer."""
    print("\n" + "=" * 60 + "\n  AMBER (generative)\n" + "=" * 60)
    amber_dir = os.path.join(args.benchmark_dir, "amber")
    query_path = os.path.join(amber_dir, "data", "query", "query_generative.json")
    image_dir = os.path.join(amber_dir, "image")
    if not os.path.exists(query_path) or not os.path.isdir(image_dir):
        print(f"  AMBER queries or images not found under {amber_dir}")
        return None

    with open(query_path) as f:
        queries = json.load(f)

    results = []
    for item in tqdm(queries, desc="AMBER-Gen"):
        image_path = os.path.join(image_dir, item["image"])
        if not os.path.exists(image_path):
            continue
        response = backend.generate(
            item["query"], Image.open(image_path).convert("RGB"),
            max_new_tokens=256)
        results.append({"id": item["id"], "image": item["image"],
                        "query": item["query"], "response": response})

    out_path = os.path.join(args.output_dir, "amber_generative_responses.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved {len(results)} responses: {out_path}")
    return {"num_responses": len(results)}


def eval_chair(args, backend, num_images, use_caption_augmentation,
               output_filename, banner, response_cache=None):
    """CHAIR on COCO val2014; the 300 Object HalBench images are a prefix of the 500 MSCOCO ones."""
    print("\n" + "=" * 60 + f"\n  {banner}\n" + "=" * 60)
    coco_image_dir = os.path.join(args.benchmark_dir, "coco", "val2014")
    anno_dir = os.path.join(args.benchmark_dir, "coco", "annotations")
    instance_anno_path = os.path.join(anno_dir, "instances_val2014.json")
    caption_anno_path = os.path.join(anno_dir, "captions_val2014.json")
    if not os.path.isdir(coco_image_dir) or not os.path.exists(instance_anno_path):
        print(f"  COCO val2014 images or annotations not found under "
              f"{args.benchmark_dir}/coco")
        return None

    mscoco_objects, inverse_synonym_dict, double_word_dict = chair.load()
    selected = chair.select_images(coco_image_dir, num_images)
    image_objects, fname_to_id = chair.build_ground_truth(
        instance_anno_path, caption_anno_path, selected,
        mscoco_objects, inverse_synonym_dict, double_word_dict,
        use_caption_augmentation=use_caption_augmentation)

    all_results = []
    totals = dict(coco_words=0, hal_words=0, captions=0, captions_hal=0,
                  gt_objects=0, gt_covered=0)
    for img_fname in tqdm(selected, desc=banner.split(" ")[0]):
        image_id = fname_to_id.get(img_fname)
        gt_objects = image_objects.get(image_id, set()) if image_id else set()

        # Greedy decoding: the same image and prompt always give the same text.
        if response_cache is not None and img_fname in response_cache:
            response = response_cache[img_fname]
        else:
            pil_image = Image.open(
                os.path.join(coco_image_dir, img_fname)).convert("RGB")
            response = backend.generate(CHAIR_PROMPT, pil_image,
                                        max_new_tokens=256)
            if response_cache is not None:
                response_cache[img_fname] = response

        n_words, n_hal, has_hal, covered = chair.compute_chair(
            response, gt_objects, mscoco_objects, inverse_synonym_dict,
            double_word_dict)
        totals["coco_words"] += n_words
        totals["hal_words"] += n_hal
        totals["captions"] += 1
        totals["captions_hal"] += int(has_hal)
        totals["gt_objects"] += len(gt_objects)
        totals["gt_covered"] += len(covered)
        all_results.append({
            "image": img_fname, "image_id": image_id,
            "prompt": CHAIR_PROMPT, "response": response,
            "gt_objects": sorted(gt_objects),
            "coco_words_mentioned": n_words, "hallucinated_words": n_hal,
            "has_hallucination": has_hal,
            "gt_objects_covered": sorted(covered),
        })

    chair_i, chair_s, coverage = chair.aggregate(
        totals["coco_words"], totals["hal_words"], totals["captions"],
        totals["captions_hal"], totals["gt_objects"], totals["gt_covered"])
    print(f"  CHAIR_i {chair_i:.1f}%  CHAIR_s {chair_s:.1f}%  "
          f"coverage {coverage:.1f}%")

    metrics = {
        "chair_i": chair_i,
        "chair_s": chair_s,
        "coverage": coverage,
        "total_coco_words": totals["coco_words"],
        "total_hallucinated_words": totals["hal_words"],
        "total_captions": totals["captions"],
        "total_captions_with_hallucination": totals["captions_hal"],
        "total_gt_objects": totals["gt_objects"],
        "total_gt_covered": totals["gt_covered"],
        "num_images": len(selected),
        "seed": chair.SEED,
        "caption_augmented_gt": bool(use_caption_augmentation),
    }
    out_path = os.path.join(args.output_dir, output_filename)
    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "results": all_results}, f, indent=2)
    print(f"  Saved: {out_path}")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run AMBER, Object HalBench and MSCOCO")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", type=str, choices=sorted(paths.MODELS),
                     help="A named model from paths.MODELS")
    src.add_argument("--model_path", type=str,
                     help="Any model directory, e.g. a merged DPO checkpoint")
    parser.add_argument("--clip_path", type=str, default=None,
                        help="CLIP ViT-L/14-336 (LLaVA only; default paths.CLIP_VISION)")
    parser.add_argument("--benchmark_dir", type=str, default=None,
                        help="Benchmarks directory (default: paths.BENCHMARKS)")
    parser.add_argument("--output_dir", type=str, default="baseline")
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARK_CHOICES,
                        choices=BENCHMARK_CHOICES)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Name for reporting (default: from the path)")
    parser.add_argument("--max_tiles", type=int, default=INTERNVL_MAX_TILES,
                        help="InternVL only: 448px tiles per image")
    parser.add_argument("--use_thumbnail", action="store_true",
                        default=INTERNVL_USE_THUMBNAIL,
                        help="InternVL only: append a thumbnail tile")
    args = parser.parse_args()

    if args.model:
        args.model_path = str(paths.resolve_model(args.model))
    args.clip_path = args.clip_path or str(paths.CLIP_VISION)
    args.benchmark_dir = args.benchmark_dir or str(paths.BENCHMARKS)
    if args.model_name is None:
        args.model_name = args.model or os.path.basename(
            args.model_path.rstrip("/"))
        if args.model_name in ("final", "merged"):
            args.model_name = os.path.basename(
                os.path.dirname(args.model_path.rstrip("/")))

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(42)

    t0 = time.time()
    backend = load_backend(args.model_path, torch.device(args.device),
                           clip_path=args.clip_path, dtype=torch.float16,
                           max_tiles=args.max_tiles,
                           use_thumbnail=args.use_thumbnail)

    summary = {}
    if "amber_gen" in args.benchmarks:
        result = eval_amber_generative(args, backend)
        if result:
            summary["amber_generative"] = result

    chair_responses = {}
    if "mscoco" in args.benchmarks:
        result = eval_chair(args, backend, num_images=500,
                            use_caption_augmentation=False,
                            output_filename="mscoco_results.json",
                            banner="MSCOCO (500 images, instance-only GT)",
                            response_cache=chair_responses)
        if result:
            summary["mscoco"] = result
    if "object_hal" in args.benchmarks:
        result = eval_chair(args, backend, num_images=chair.NUM_IMAGES,
                            use_caption_augmentation=True,
                            output_filename="object_halbench_results.json",
                            banner="ObjectHalBench (300 images, caption-augmented GT)",
                            response_cache=chair_responses)
        if result:
            summary["object_halbench"] = result

    summary["_model_name"] = args.model_name
    summary["_model_path"] = args.model_path
    summary.update({f"_{k}": v for k, v in backend.describe().items()})

    # Merged into any existing summary so partial runs keep earlier results.
    summary_path = os.path.join(args.output_dir, "summary.json")
    merged = {}
    if os.path.exists(summary_path):
        try:
            with open(summary_path) as f:
                merged = json.load(f)
        except (json.JSONDecodeError, OSError):
            merged = {}
    merged.update(summary)
    with open(summary_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"\n  Summary saved: {summary_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
