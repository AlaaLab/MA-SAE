#!/usr/bin/env python3
"""Sample on-policy candidate responses for the VLFeedback prompts, in the format ``construct --entries_json`` reads.

Usage:
    # one shard per GPU
    python -m masae.dpo.sample --model llava-1.5-7b --policy "$LLAVA_7B_PATH" \\
        --n 4 --output_dir <run>/samples --shard_idx 0 --num_shards 4

    # then, on CPU
    python -m masae.dpo.sample --merge --output_dir <run>/samples --num_shards 4
"""

from __future__ import annotations

import argparse
import json
import os

from PIL import Image
from tqdm import tqdm

from masae import paths

DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.9
DEFAULT_N = 4
DEFAULT_MAX_NEW_TOKENS = 512


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--merge", action="store_true",
                   help="Concatenate shards into entries.json (CPU only)")
    p.add_argument("--model", default=None, choices=sorted(paths.MODELS),
                   help="Backbone name")
    p.add_argument("--policy", default=None,
                   help="Model directory to sample from (base model or merged checkpoint)")
    p.add_argument("--clip_path", default=None)
    p.add_argument("--vlfeedback_dir", default=None)
    p.add_argument("--source_prefix", nargs="+", default=["llava"])
    p.add_argument("--n", type=int, default=DEFAULT_N)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--seed", type=int, default=42,
                   help="Offset by entry index so every entry draws a distinct seed")
    p.add_argument("--round", default="1",
                   help="Round label recorded in each completion's model tag")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)

    args = p.parse_args()
    if not args.merge and not (args.model and args.policy):
        p.error("--model and --policy are required when sampling")
    return args


def prompt_set(vlfeedback_dir, source_prefixes, limit=None):
    """The same prompts and images as the off-policy candidate pool."""
    from masae.dpo.construct import load_vlfeedback

    out = [{"id": e["id"], "prompt": e["prompt"], "image": e["image"]}
           for e in load_vlfeedback(vlfeedback_dir, source_prefixes)]
    return out[:limit] if limit is not None else out


def shard_of(items, shard_idx, num_shards):
    """Contiguous shard, sliced as in ``construct``."""
    if num_shards <= 1:
        return items, 0, len(items)
    size = len(items) // num_shards
    start = shard_idx * size
    end = start + size if shard_idx < num_shards - 1 else len(items)
    return items[start:end], start, end


def shard_path(output_dir, shard_idx, num_shards):
    if num_shards <= 1:
        return os.path.join(output_dir, "samples.json")
    return os.path.join(output_dir, f"samples_shard{shard_idx}.json")


def load_done(path):
    """Rows already written to this shard, so an interrupted run resumes."""
    if not os.path.exists(path):
        return [], set()
    try:
        with open(path) as f:
            rows = json.load(f)
    except (json.JSONDecodeError, ValueError):
        return [], set()
    return rows, {r["id"] for r in rows}


def sample_shard(args):
    import torch
    from masae.bench.backends import load_backend

    vlf = args.vlfeedback_dir or str(paths.VLFEEDBACK)
    items, start, end = shard_of(prompt_set(vlf, args.source_prefix, args.limit),
                                 args.shard_idx, args.num_shards)
    print(f"  shard {args.shard_idx}/{args.num_shards}: entries "
          f"[{start}, {end}) -> {len(items)}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = shard_path(args.output_dir, args.shard_idx, args.num_shards)
    rows, done = load_done(out_path)
    if done:
        print(f"  resuming: {len(done)} entries already sampled")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = load_backend(args.policy, device, clip_path=args.clip_path)

    tag = f"onpolicy_r{args.round}"
    for i, item in enumerate(tqdm(items, desc=f"sample s{args.shard_idx}")):
        if item["id"] in done:
            continue
        try:
            with Image.open(os.path.join(vlf, item["image"])) as im:
                pil = im.convert("RGB")
            texts = backend.generate_many(
                item["prompt"], pil, args.n,
                temperature=args.temperature, top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + start + i)
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {item['id']}: {type(exc).__name__}: {exc}")
            continue

        # Empty samples are dropped: they would trivially win on overlap_frac.
        comps = [{"response": t, "model": f"{tag}_s{j}"}
                 for j, t in enumerate(texts) if t and t.strip()]
        if len(comps) < 2:
            continue
        rows.append({"id": item["id"], "prompt": item["prompt"],
                     "image": item["image"], "completions": comps})
        if len(rows) % 200 == 0:
            with open(out_path, "w") as f:
                json.dump(rows, f)

    with open(out_path, "w") as f:
        json.dump(rows, f)
    print(f"\n  wrote {len(rows)} entries to {out_path}")


def merge(args):
    """Concatenate shards, refusing missing or truncated ones."""
    rows, sizes = [], []
    for i in range(args.num_shards):
        p = shard_path(args.output_dir, i, args.num_shards)
        if not os.path.exists(p):
            raise SystemExit(f"refusing to merge: {p} is missing")
        with open(p) as f:
            part = json.load(f)
        sizes.append(len(part))
        rows.extend(part)
        print(f"  shard {i}: {len(part)} entries")

    if sizes and max(sizes) - min(sizes) > 0.05 * max(sizes):
        raise SystemExit(f"refusing to merge: shard sizes {sizes} differ by "
                         f"more than 5%; re-run the short shard.")

    seen, dedup = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            dedup.append(r)
    out = os.path.join(args.output_dir, "entries.json")
    with open(out, "w") as f:
        json.dump(dedup, f)
    print(f"\n  merged {len(dedup)} entries -> {out}")


def main():
    args = parse_args()
    if args.merge:
        merge(args)
    else:
        sample_shard(args)


if __name__ == "__main__":
    main()
