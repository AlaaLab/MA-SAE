#!/usr/bin/env python3
"""Precompute CLIP ViT-B/32 image and caption embeddings for LLaVA-Instruct, used to score SAE features.

Usage:
    python -m masae.extract.clip_cache --image_dir "$COCO_TRAIN2014_PATH"
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from masae import paths

CORPUS = "llava-instruct"
ENCODER = "eval"


def load_single_image(args_tuple):
    idx, img_path = args_tuple
    try:
        img = Image.open(img_path).convert("RGB")
        img.load()
        return idx, img, None
    except Exception as e:
        return idx, None, str(e)


def load_instruct(data_path, dataset_json=None):
    """Return [(image_relpath, response)] with one row per (human, gpt) turn."""
    if dataset_json:
        json_path = (dataset_json if os.path.isabs(dataset_json)
                     else os.path.join(data_path, dataset_json))
    else:
        json_path = os.path.join(data_path, "llava_instruct_150k.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(
                f"No instruct JSON in {data_path}; pass --dataset_json")

    print(f"Loading instruct dataset from {json_path} ...")
    with open(json_path) as f:
        dataset = json.load(f)
    samples = []
    for entry in dataset:
        img = entry.get("image", "")
        convs = entry.get("conversations", [])
        for t in range(len(convs) // 2):
            samples.append((img, convs[2 * t + 1]["value"]))
    return samples


def _resolve_image_path(img_rel, base_dir):
    """Resolve an image path, tolerating missing COCO filename prefixes."""
    direct = os.path.join(base_dir, img_rel)
    if os.path.exists(direct):
        return direct
    for prefix in ("COCO_train2014_", "COCO_val2014_"):
        prefixed = os.path.join(base_dir, prefix + img_rel)
        if os.path.exists(prefixed):
            return prefixed
    return None


@torch.no_grad()
def build_cache(args):
    spec = paths.CORPORA[CORPUS]
    data_path = args.data_path or str(spec["data_path"])
    image_dir = args.image_dir or str(spec["image_dir"])
    samples = load_instruct(data_path, args.dataset_json)

    clip_path = args.clip_path or str(paths.CLIP_EVAL)
    out_path = args.output or str(paths.clip_cache_path(CORPUS, ENCODER))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    N = len(samples)
    print(f"  {N} samples, images from {image_dir}")
    print(f"Loading CLIP from {clip_path} ...")
    from transformers import CLIPModel, CLIPProcessor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    clip_model = CLIPModel.from_pretrained(
        clip_path, torch_dtype=dtype).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(clip_path)

    dummy_tok = clip_proc(text=["test"], return_tensors="pt",
                          padding=True, truncation=True, max_length=77)
    d_clip = clip_model.get_text_features(
        input_ids=dummy_tok["input_ids"].to(device),
        attention_mask=dummy_tok["attention_mask"].to(device)).shape[-1]

    vis_emb = torch.zeros(N, d_clip, dtype=torch.float16)
    txt_emb = torch.zeros(N, d_clip, dtype=torch.float16)
    valid_mask = torch.zeros(N, dtype=torch.bool)

    n_failed = 0
    pool = ThreadPoolExecutor(max_workers=args.num_workers)
    for bi in tqdm(range(0, N, args.batch_size), desc="Encoding"):
        batch_indices = list(range(bi, min(bi + args.batch_size, N)))
        tasks = []
        for idx in batch_indices:
            img_rel = samples[idx][0]
            tasks.append((idx, _resolve_image_path(img_rel, image_dir)
                          or os.path.join(image_dir, img_rel)))
        results = {}
        for fut in as_completed([pool.submit(load_single_image, t)
                                 for t in tasks]):
            idx, img, _ = fut.result()
            results[idx] = img

        images, img_indices, captions = [], [], []
        for idx in batch_indices:
            if results[idx] is None:
                n_failed += 1
                continue
            images.append(results[idx])
            img_indices.append(idx)
            captions.append(samples[idx][1])
        if not images:
            continue

        pix = clip_proc(images=images, return_tensors="pt")
        v = F.normalize(clip_model.get_image_features(
            pixel_values=pix["pixel_values"].to(device=device, dtype=dtype)
        ).float(), dim=-1).cpu().half()
        tok = clip_proc(text=captions, return_tensors="pt",
                        padding=True, truncation=True, max_length=77)
        t = F.normalize(clip_model.get_text_features(
            input_ids=tok["input_ids"].to(device),
            attention_mask=tok["attention_mask"].to(device)
        ).float(), dim=-1).cpu().half()

        for i, idx in enumerate(img_indices):
            vis_emb[idx] = v[i]
            txt_emb[idx] = t[i]
            valid_mask[idx] = True
    pool.shutdown(wait=True)

    print(f"\nEncoded {int(valid_mask.sum())}/{N} samples ({n_failed} failed)")
    torch.save({
        "vis_emb": vis_emb,
        "txt_emb": txt_emb,
        "valid_mask": valid_mask,
        "d_clip": d_clip,
        "n_samples": N,
        "corpus": CORPUS,
        "encoder": ENCODER,
        "clip_path": clip_path,
    }, out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path) / 2**20:.1f} MB)")


def main():
    p = argparse.ArgumentParser(
        description="Pre-compute CLIP embeddings for LLaVA-Instruct")
    p.add_argument("--data_path", default=None,
                   help="Override the corpus directory from paths.CORPORA")
    p.add_argument("--image_dir", default=None,
                   help="COCO train2014 image directory")
    p.add_argument("--dataset_json", default=None,
                   help="Explicit dataset JSON, when several coexist")
    p.add_argument("--clip_path", default=None,
                   help="Override the evaluation CLIP (ViT-B/32) directory")
    p.add_argument("--output", default=None,
                   help="Override paths.clip_cache_path(corpus, 'eval')")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8,
                   help="Threads for parallel image loading")
    build_cache(p.parse_args())


if __name__ == "__main__":
    main()
