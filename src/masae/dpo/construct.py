#!/usr/bin/env python3
"""Build DPO preference pairs by ranking candidate responses with the MA-SAE grounding score.

Usage:
    # 1. Score candidates (GPU, shardable)
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python -m masae.dpo.construct \\
            --model llava-1.5-7b --layer 16 \\
            --checkpoint "$SAE_CKPT_DIR/<run>/final.pt" \\
            --output_dir <scored_dir> \\
            --shard_idx $i --num_shards 4 &
    done; wait

    # 2. Merge shards (CPU)
    python -m masae.dpo.construct --merge_shards \\
        --output_dir <scored_dir> --num_shards 4

    # 3. Build pairs (CPU)
    python -m masae.dpo.construct --build_pairs \\
        --scored_path <scored_dir>/scored_completions.json \\
        --num_pairs 10000 --output "$VLFEEDBACK_PATH/dpo_pairs_masae.json"
"""

import argparse
import glob
import json
import os
import random
import re
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from masae import paths
from masae.bench.backends import INTERNVL_MAX_TILES, INTERNVL_USE_THUMBNAIL
from masae.dpo.grounding import (
    compute_grounding_scores,
    load_sae,
    truncate_response,
)
from masae.dpo.score_backbones import load_scoring_backbone

METRIC = "overlap_frac"

# A shard this far below the largest one is treated as truncated.
SHARD_BALANCE_TOLERANCE = 0.05


def parse_args():
    p = argparse.ArgumentParser(
        description="Construct DPO pairs from VLFeedback via SAE grounding")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--merge_shards", action="store_true",
                      help="Merge per-shard scored JSONs and exit (CPU)")
    mode.add_argument("--build_pairs", action="store_true",
                      help="Build DPO pairs from scored completions (CPU)")

    # Scoring
    p.add_argument("--model", default=None, choices=sorted(paths.MODELS),
                   help="Backbone by name; fills in --model_path and --d_model")
    p.add_argument("--model_path", default=None)
    p.add_argument("--clip_path", default=None)
    p.add_argument("--checkpoint", default=None, help="MA-SAE checkpoint (.pt)")
    p.add_argument("--entries_json", default=None,
                   help="Score on-policy candidates from dpo.sample instead of "
                        "VLFeedback completions")
    p.add_argument("--vlfeedback_dir", default=None,
                   help="Dir with vlfeedback_80k.jsonl, instruction_source.jsonl, merged_images/")
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--max_response_len", type=int, default=512)
    p.add_argument("--max_tiles", type=int, default=INTERNVL_MAX_TILES,
                   help="InternVL 448px tiles per image (ignored for LLaVA)")
    p.add_argument("--use_thumbnail", default=INTERNVL_USE_THUMBNAIL,
                   action=argparse.BooleanOptionalAction,
                   help="InternVL whole-image thumbnail tile")
    p.add_argument("--source_prefix", nargs="+", default=["llava"],
                   help="Filter VLFeedback entries by id prefix(es)")
    p.add_argument("--output_dir", default="results/sae_completions")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--allow_unbalanced_shards", action="store_true",
                   help="Merge even when a shard looks truncated")

    # Pair construction
    p.add_argument("--scored_path", default=None,
                   help="Path to scored_completions.json (for --build_pairs)")
    p.add_argument("--num_pairs", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default=None,
                   help="Output path for DPO pairs JSON (--build_pairs mode)")
    return p.parse_args()


def load_entries_json(path):
    """Load on-policy candidates written by ``dpo.sample`` in ``load_vlfeedback``'s format."""
    with open(path) as f:
        entries = json.load(f)
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a non-empty JSON list")

    required = {"id", "prompt", "image", "completions"}
    out = []
    for i, e in enumerate(entries):
        missing = required - set(e)
        if missing:
            raise ValueError(f"{path}: entry {i} is missing {sorted(missing)}")
        comps = [c for c in e["completions"]
                 if c.get("response") and c["response"].strip()]
        if len(comps) < 2:
            continue
        out.append({"id": e["id"], "prompt": e["prompt"], "image": e["image"],
                    "completions": [{"response": c["response"],
                                     "model": c.get("model", "onpolicy")}
                                    for c in comps]})
    if not out:
        raise ValueError(f"{path}: no entry has two usable completions")
    return out


def _merge_completions(by_id, entry):
    """Add an entry to ``by_id``, merging completions of duplicate VLFeedback ids."""
    eid = entry["id"]
    if eid not in by_id:
        by_id[eid] = entry
        return
    existing = {(c["model"], c["response"][:100])
                for c in by_id[eid]["completions"]}
    for comp in entry["completions"]:
        key = (comp["model"], comp["response"][:100])
        if key not in existing:
            by_id[eid]["completions"].append(comp)
            existing.add(key)


def load_vlfeedback(vlfeedback_dir, source_prefixes):
    """Load VLFeedback prompts with at least two completions and an available image."""
    id_to_img = {}
    with open(os.path.join(vlfeedback_dir, "instruction_source.jsonl")) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                id_to_img[d["id"]] = d.get("img", "")

    by_id = OrderedDict()
    with open(os.path.join(vlfeedback_dir, "vlfeedback_80k.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if not any(d["id"].startswith(p) for p in source_prefixes):
                continue
            img_file = id_to_img.get(d["id"], "")
            if not img_file:
                continue
            img_path = os.path.join("merged_images", img_file)
            if not os.path.exists(os.path.join(vlfeedback_dir, img_path)):
                continue
            comps = [{"response": c["response"],
                      "model": c.get("model", "unknown")}
                     for c in d["completions"]
                     if (c.get("response") or "").strip()]
            if comps:
                _merge_completions(by_id, {"id": d["id"], "prompt": d["prompt"],
                                           "image": img_path,
                                           "completions": comps})

    return [e for e in by_id.values() if len(e["completions"]) >= 2]


def score_completions(args):
    """Score every candidate response with the frozen MA-SAE (GPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_scoring_backbone(
        args.model_path, device, clip_path=args.clip_path, dtype=torch.float16,
        max_tiles=args.max_tiles, use_thumbnail=args.use_thumbnail)
    tokenizer = backbone.tokenizer

    print("Loading MA-SAE...")
    sae, in_norm = load_sae(args.checkpoint, device, args.d_model,
                            expect_layer=args.layer)

    if args.entries_json:
        print(f"Loading on-policy entries from {args.entries_json}")
        entries = load_entries_json(args.entries_json)
    else:
        print("Loading VLFeedback entries...")
        entries = load_vlfeedback(args.vlfeedback_dir, args.source_prefix)
    print(f"  {len(entries)} entries with valid completions")

    if args.num_shards > 1:
        shard_size = len(entries) // args.num_shards
        start = args.shard_idx * shard_size
        end = (start + shard_size if args.shard_idx < args.num_shards - 1
               else len(entries))
        entries = entries[start:end]
        print(f"  Shard {args.shard_idx}/{args.num_shards}: entries [{start}, {end})")

    os.makedirs(args.output_dir, exist_ok=True)
    results = []
    image_cache = {}
    n_errors = 0
    n_scored = 0

    for i, entry in enumerate(tqdm(entries, desc="Scoring completions")):
        img_path = os.path.join(args.vlfeedback_dir, entry["image"])
        try:
            if img_path not in image_cache:
                image_cache[img_path] = Image.open(img_path).convert("RGB")
            vision_feats = backbone.vision_features(image_cache[img_path])
        except Exception as e:
            print(f"  Image error for {entry['id']}: {e}")
            n_errors += 1
            continue

        scored = []
        for comp in entry["completions"]:
            response = truncate_response(comp["response"], tokenizer,
                                         args.max_response_len)
            try:
                hs, modality, positions = backbone.hidden_states(
                    entry["prompt"], response, vision_feats, args.layer)
                grounding = compute_grounding_scores(
                    hs, modality, sae, device, positions, in_norm)
            except Exception as e:
                print(f"  Completion error for {entry['id']} ({comp['model']}): {e}")
                continue
            scored.append({"response": comp["response"],
                           "model": comp["model"], "grounding": grounding})
            n_scored += 1

        if len(scored) < 2:
            n_errors += 1
            continue
        results.append({"id": entry["id"], "prompt": entry["prompt"],
                        "image": entry["image"], "completions": scored})

        if len(image_cache) > 500:
            image_cache.clear()
        if (i + 1) % 500 == 0:
            _save_scored(results, args, n_errors, n_scored)

    _save_scored(results, args, n_errors, n_scored)


def _save_scored(results, args, n_errors, n_scored):
    shard_suffix = f"_shard{args.shard_idx}" if args.num_shards > 1 else ""
    out_path = os.path.join(args.output_dir,
                            f"scored_completions{shard_suffix}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved {len(results)} entries ({n_scored} completions) to "
          f"{out_path}; errors: {n_errors}")
    if results:
        vals = [c["grounding"]["response"][METRIC]
                for e in results for c in e["completions"]]
        print(f"  {METRIC}: mean={np.mean(vals):.4f} ± {np.std(vals):.4f}")


def merge_shards(output_dir, expected_num_shards=None, allow_unbalanced=False):
    """Merge per-shard scored files, refusing missing or truncated shards."""
    shard_files = sorted(glob.glob(
        os.path.join(output_dir, "scored_completions_shard*.json")))
    if not shard_files:
        print(f"No shard files found in {output_dir}")
        return

    found = {int(m.group(1)) for sf in shard_files
             if (m := re.search(r"_shard(\d+)\.json$", sf))}
    if expected_num_shards is not None:
        missing = set(range(expected_num_shards)) - found
        if missing:
            print(f"ERROR: missing shard(s) {sorted(missing)}; aborting merge.")
            return

    raw, counts = [], {}
    for sf in shard_files:
        with open(sf) as f:
            data = json.load(f)
        print(f"  {sf}: {len(data)} entries")
        counts[sf] = len(data)
        raw.extend(data)

    biggest = max(counts.values())
    short = [sf for sf, n in counts.items()
             if biggest - n > SHARD_BALANCE_TOLERANCE * biggest]
    if short:
        print(f"{'WARNING' if allow_unbalanced else 'ERROR'}: shards look "
              f"truncated: {[os.path.basename(s) for s in short]}")
        if not allow_unbalanced:
            print("  Re-run them, or pass --allow_unbalanced_shards.")
            return

    by_id = OrderedDict()
    for entry in raw:
        _merge_completions(by_id, entry)
    merged = list(by_id.values())
    n_comps = sum(len(e["completions"]) for e in merged)
    print(f"Merged {len(shard_files)} shards -> {len(merged)} entries "
          f"({n_comps} completions)")

    out_path = os.path.join(output_dir, "scored_completions.json")
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Saved to {out_path}")


def build_pairs(args):
    """Draw two candidates per prompt and label the higher-scoring one as chosen (CPU)."""
    random.seed(args.seed)
    with open(args.scored_path) as f:
        scored = json.load(f)
    print(f"Loaded {len(scored)} scored entries from {args.scored_path}")

    pairs = []
    for entry in scored:
        scores = [(c["grounding"]["response"][METRIC], c)
                  for c in entry["completions"]
                  if c["grounding"].get("response", {}).get(METRIC) is not None]
        if len(scores) < 2:
            continue
        a, b = random.sample(scores, 2)
        (chosen_score, chosen), (rejected_score, rejected) = \
            (a, b) if a[0] >= b[0] else (b, a)
        pairs.append({
            "id": entry["id"],
            "image": entry["image"],
            "prompt": entry["prompt"],
            "chosen": chosen["response"],
            "rejected": rejected["response"],
            "chosen_model": chosen["model"],
            "rejected_model": rejected["model"],
            "chosen_grounding_score": round(chosen_score, 6),
            "rejected_grounding_score": round(rejected_score, 6),
        })

    seen, deduped = set(), []
    for p in pairs:
        key = (p["image"], p["prompt"], p["chosen"], p["rejected"])
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    print(f"  Valid pairs: {len(deduped)} "
          f"(duplicates removed: {len(pairs) - len(deduped)})")
    pairs = deduped
    if not pairs:
        print("ERROR: No valid pairs. Nothing to save.")
        return

    if len(pairs) < args.num_pairs:
        print(f"  WARNING: only {len(pairs)} pairs available, "
              f"requested {args.num_pairs}. Using all.")
        selected = pairs
    else:
        selected = random.sample(pairs, args.num_pairs)

    gaps = [p["chosen_grounding_score"] - p["rejected_grounding_score"]
            for p in selected]
    print(f"Selected {len(selected)} pairs; mean {METRIC} gap {np.mean(gaps):.4f}")

    output_path = args.output or os.path.join(
        args.output_dir or ".", "dpo_pairs_masae.json")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(selected, f, indent=2)
    print(f"Saved to {output_path}")


def resolve_defaults(args):
    """Fill unset paths from ``paths``; explicit arguments win."""
    if args.model:
        if not args.model_path:
            args.model_path = str(paths.resolve_model(args.model))
        if args.d_model is None:
            args.d_model = paths.MODEL_DIMS[args.model]["d_model"]
    if not args.clip_path:
        args.clip_path = str(paths.CLIP_VISION)
    if not args.vlfeedback_dir:
        args.vlfeedback_dir = str(paths.VLFEEDBACK)
    if args.d_model is None:
        args.d_model = 4096


def main():
    args = parse_args()
    resolve_defaults(args)

    if args.merge_shards:
        expected = args.num_shards if args.num_shards > 1 else None
        merge_shards(args.output_dir, expected_num_shards=expected,
                     allow_unbalanced=args.allow_unbalanced_shards)
    elif args.build_pairs:
        if not args.scored_path:
            print("ERROR: --scored_path required for --build_pairs")
            return
        build_pairs(args)
    else:
        if not all([args.model_path, args.clip_path, args.checkpoint,
                    args.vlfeedback_dir]):
            print("ERROR: scoring needs --model (or --model_path), "
                  "--checkpoint and a resolvable --vlfeedback_dir")
            return
        score_completions(args)


if __name__ == "__main__":
    main()
