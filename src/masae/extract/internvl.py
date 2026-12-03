#!/usr/bin/env python3
"""Extract InternVL3-8B hidden states on LLaVA-Instruct-150K into activation shards for MA-SAE training.

Usage (prefer scripts/extract/internvl.sh, which fills these in from env.sh):
    python -m masae.extract.internvl \\
        --model_path "$INTERNVL3_8B_PATH" \\
        --data_path  "$LLAVA_INSTRUCT_PATH" --image_dir "$COCO_TRAIN2014_PATH" \\
        --output_dir "$ACTIVATIONS_DIR/internvl3-8b__llava-instruct" \\
        --layers 14 --batch_size 8 --shard_size 500
"""

import argparse
import json
import os
import time

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# InternVL preprocesses with ImageNet statistics, not CLIP's.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

# ChatML markers of the ``internvl2_5`` template that InternVL3 uses.
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

# The model's own default system message (excluded from every loss as prefix).
DEFAULT_SYSTEM_PROMPT = (
    "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位"
    "联合开发的多模态大语言模型。"
)


def load_llava_instruct(data_path, image_dir):
    """Load LLaVA-Instruct-150K as one sample per turn, flattened exactly as in ``extract.llava``."""
    json_candidates = [
        os.path.join(data_path, "llava_instruct_150k.json"),
        os.path.join(data_path, "llava_instruct_80k.json"),
        data_path,
    ]
    json_path = next((p for p in json_candidates if os.path.isfile(p)), None)
    if json_path is None:
        raise FileNotFoundError(f"No LLaVA-Instruct JSON found in {data_path}")

    print(f"Loading LLaVA-Instruct from {json_path} ...")
    with open(json_path) as f:
        raw = json.load(f)
    print(f"  {len(raw)} entries (before flattening)")

    flat = []
    for entry in raw:
        convs = entry.get("conversations", [])
        image = entry["image"]
        source_id = str(entry.get("id", ""))
        for t in range(len(convs) // 2):
            h_msg = convs[2 * t]["value"]
            g_msg = convs[2 * t + 1]["value"]
            # InternVL marks the image with its own <img>...</img> block.
            h_msg = h_msg.replace("<image>\n", "").replace("<image>", "")
            flat.append({
                "image": image,
                "question": h_msg.strip(),
                "answer": g_msg,
                "source_id": source_id,
                "turn": t,
            })

    print(f"  {len(flat)} samples after flattening "
          f"({len(flat) - len(raw)} extra turns)\n")

    def resolve(sample):
        fname = sample["image"]
        if not fname.startswith("COCO_"):
            fname = f"COCO_train2014_{fname}"
        return os.path.join(image_dir, fname)

    return flat, resolve


def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size),
                 interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height,
                              image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448,
                       use_thumbnail=False):
    """Split an image into 448px tiles exactly as the InternVL reference implementation does."""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = sorted(
        {(i, j)
         for n in range(min_num, max_num + 1)
         for i in range(1, n + 1)
         for j in range(1, n + 1)
         if min_num <= i * j <= max_num},
        key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        cols = target_width // image_size
        box = (
            (i % cols) * image_size,
            (i // cols) * image_size,
            ((i % cols) + 1) * image_size,
            ((i // cols) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    assert len(processed_images) == blocks

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def load_image_tiles(image_path, transform, input_size, max_tiles,
                     use_thumbnail):
    """Return (n_tiles, 3, H, W) pixel values for one image."""
    image = Image.open(image_path).convert("RGB")
    tiles = dynamic_preprocess(image, image_size=input_size,
                               use_thumbnail=use_thumbnail,
                               max_num=max_tiles)
    return torch.stack([transform(tile) for tile in tiles])


def build_prompt_parts(question, answer, system_prompt):
    """Return (before, after_prompt, response); vision embeddings go between the first two."""
    before = (f"{IM_START}system\n{system_prompt}{IM_END}\n"
              f"{IM_START}user\n{IMG_START_TOKEN}")
    after_prompt = (f"{IMG_END_TOKEN}\n{question}{IM_END}\n"
                    f"{IM_START}assistant\n")
    response = f"{answer}{IM_END}"
    return before, after_prompt, response


def build_internvl_input(sample, tokenizer, embed_fn, vision_embeds,
                         system_prompt, device):
    """Build (inputs_embeds, modality, meta) for one sample."""
    question = sample["question"]
    answer = sample["answer"]

    before, after_prompt, response = build_prompt_parts(
        question, answer, system_prompt)

    # No special tokens: the ChatML markers are the only framing.
    before_ids = tokenizer(before, return_tensors="pt",
                           add_special_tokens=False).input_ids.to(device)
    after_ids = tokenizer(after_prompt, return_tensors="pt",
                          add_special_tokens=False).input_ids.to(device)
    resp_ids = tokenizer(response, return_tensors="pt",
                         add_special_tokens=False).input_ids.to(device)

    before_emb = embed_fn(before_ids).squeeze(0)
    after_emb = embed_fn(after_ids).squeeze(0)
    resp_emb = embed_fn(resp_ids).squeeze(0)

    inputs_embeds = torch.cat(
        [before_emb, vision_embeds.to(before_emb.dtype), after_emb, resp_emb],
        dim=0)

    n_before = before_emb.shape[0]
    n_vision = vision_embeds.shape[0]
    n_after = after_emb.shape[0] + resp_emb.shape[0]

    modality = torch.zeros(n_before + n_vision + n_after, dtype=torch.uint8)
    modality[n_before:n_before + n_vision] = 1

    caption_start = n_before + n_vision + after_emb.shape[0]

    token_ids = (before_ids.squeeze(0).cpu().tolist()
                 + [-1] * n_vision
                 + after_ids.squeeze(0).cpu().tolist()
                 + resp_ids.squeeze(0).cpu().tolist())

    meta = {
        "image": sample["image"],
        "caption": answer,
        "token_ids": token_ids,
        "vision_start": n_before,
        "n_before": n_before,
        "n_after": n_after,
        "caption_start": caption_start,
    }
    if "source_id" in sample:
        meta["source_id"] = sample["source_id"]
    if "turn" in sample:
        meta["turn"] = sample["turn"]

    return inputs_embeds, modality, meta


@torch.no_grad()
def extract(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # bf16 where supported (fp16 can overflow InternViT); shards are stored as fp16.
    if args.dtype == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
    else:
        dtype = {"bfloat16": torch.bfloat16,
                 "float16": torch.float16,
                 "float32": torch.float32}[args.dtype]
    print(f"Compute dtype: {str(dtype).replace('torch.', '')}")

    print("[1/2] Loading InternVL3 (trust_remote_code) ...")
    model = AutoModel.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval().to(device)

    print("[2/2] Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, use_fast=False)

    cfg = model.config
    d_model = cfg.llm_config.hidden_size
    n_layers = cfg.llm_config.num_hidden_layers
    num_image_token = model.num_image_token
    input_size = cfg.force_image_size
    embed_fn = model.language_model.get_input_embeddings()

    # Sanity check that --model_path is an InternVL checkpoint.
    if tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN) in (None, -1):
        raise RuntimeError(
            f"{IMG_CONTEXT_TOKEN} missing from the tokenizer at "
            f"{args.model_path}; this does not look like an InternVL "
            f"checkpoint.")

    # The inner decoder gives identical hidden states without computing logits.
    lm = getattr(model.language_model, "model", model.language_model)

    print(f"  d_model={d_model}  n_layers={n_layers}  "
          f"tokens/tile={num_image_token}  tile={input_size}px")
    print(f"  max_tiles={args.max_tiles}  thumbnail={args.use_thumbnail}  "
          f"-> up to {num_image_token * args.max_tiles} vision tokens/sample\n")

    bad_layers = [l for l in args.layers if not 0 <= l < n_layers]
    if bad_layers:
        raise ValueError(
            f"--layers {bad_layers} out of range (valid: 0..{n_layers - 1})")

    dataset, resolve_image = load_llava_instruct(args.data_path, args.image_dir)

    transform = build_transform(input_size)
    target_layers = sorted(args.layers)
    shard_size = args.shard_size
    batch_size = args.batch_size

    for layer in target_layers:
        os.makedirs(os.path.join(args.output_dir, f"layer_{layer:02d}"),
                    exist_ok=True)

    num_shards = (len(dataset) + shard_size - 1) // shard_size
    shard_start, shard_end = 0, num_shards
    if args.shard_range is not None:
        shard_start = max(0, args.shard_range[0])
        shard_end = min(num_shards, args.shard_range[1])

    total_tokens = 0
    t0 = time.time()
    print(f"Batch size: {batch_size}")
    print(f"Shards: {shard_start}-{shard_end} of {num_shards}")
    if args.num_workers > 1:
        print(f"Worker {args.worker_id}/{args.num_workers} "
              f"(shards where idx %% {args.num_workers} == {args.worker_id})")
    print()

    for shard_idx in range(shard_start, shard_end):
        # Round-robin across parallel workers; shard numbering stays global.
        if (args.num_workers > 1
                and shard_idx % args.num_workers != args.worker_id):
            continue

        if all(os.path.exists(
                os.path.join(args.output_dir, f"layer_{l:02d}",
                             f"shard_{shard_idx:05d}.pt"))
               for l in target_layers):
            print(f"Shard {shard_idx}/{num_shards} already exists -- skipping")
            continue

        start = shard_idx * shard_size
        end = min(start + shard_size, len(dataset))
        shard_samples = dataset[start:end]

        shard_hidden = {l: [] for l in target_layers}
        shard_modality, shard_meta = [], []
        boundaries = [0]
        skipped = 0

        n_batches = (len(shard_samples) + batch_size - 1) // batch_size
        pbar = tqdm(range(n_batches), desc=f"Shard {shard_idx}/{num_shards}",
                    leave=True)

        for batch_i in pbar:
            b_start = batch_i * batch_size
            b_end = min(b_start + batch_size, len(shard_samples))
            batch_samples = shard_samples[b_start:b_end]

            try:
                embeds_list, mod_list, meta_list = [], [], []

                for j, sample in enumerate(batch_samples):
                    img_path = resolve_image(sample)
                    if not os.path.exists(img_path):
                        skipped += 1
                        continue

                    pixel_values = load_image_tiles(
                        img_path, transform, input_size,
                        args.max_tiles, args.use_thumbnail
                    ).to(device=device, dtype=dtype)

                    # Tile-major flat run of vision tokens.
                    vit_embeds = model.extract_feature(pixel_values)
                    n_tiles = vit_embeds.shape[0]
                    vision_embeds = vit_embeds.reshape(-1, vit_embeds.shape[-1])

                    emb, mod, meta = build_internvl_input(
                        sample, tokenizer, embed_fn,
                        vision_embeds, args.system_prompt, device)
                    meta["global_idx"] = start + b_start + j
                    meta["n_tiles"] = int(n_tiles)

                    embeds_list.append(emb)
                    mod_list.append(mod)
                    meta_list.append(meta)

                if not embeds_list:
                    continue

                seq_lens = [e.shape[0] for e in embeds_list]
                max_len = max(seq_lens)
                B = len(embeds_list)

                padded = torch.zeros(B, max_len, d_model,
                                     device=device, dtype=dtype)
                attn_mask = torch.zeros(B, max_len, device=device,
                                        dtype=torch.long)
                for i, (emb, sl) in enumerate(zip(embeds_list, seq_lens)):
                    padded[i, :sl] = emb
                    attn_mask[i, :sl] = 1

                out = lm(inputs_embeds=padded,
                         attention_mask=attn_mask,
                         output_hidden_states=True,
                         use_cache=False)

                for i in range(B):
                    sl = seq_lens[i]
                    for layer in target_layers:
                        hs = out.hidden_states[layer + 1][i, :sl]
                        shard_hidden[layer].append(hs.cpu().half())
                    shard_modality.append(mod_list[i])
                    shard_meta.append(meta_list[i])
                    boundaries.append(boundaries[-1] + sl)

                del out, padded, attn_mask
                pbar.set_postfix(tok=boundaries[-1])

            except Exception as e:
                skipped += len(batch_samples)
                pbar.write(f"  batch error: {e}")
                continue

        if skipped:
            print(f"  skipped {skipped} samples")

        if not shard_modality:
            print("  empty shard -- nothing to save")
            continue

        mod_cat = torch.cat(shard_modality, dim=0)
        bnd = torch.tensor(boundaries, dtype=torch.long)
        total_tokens += mod_cat.shape[0]

        for layer in target_layers:
            hs_cat = torch.cat(shard_hidden[layer], dim=0)
            if not (hs_cat.shape[0] == mod_cat.shape[0] == int(bnd[-1])):
                raise RuntimeError(
                    f"shard {shard_idx} layer {layer} is desynchronized: "
                    f"{hs_cat.shape[0]} activation rows, "
                    f"{mod_cat.shape[0]} mask entries, "
                    f"{int(bnd[-1])} tokens in boundaries. Refusing to write "
                    f"a corrupt shard; re-run this shard range.")
            torch.save({
                "hidden_states": hs_cat,
                "modality_mask": mod_cat,
                "sample_boundaries": bnd,
                "sample_meta": shard_meta,
            }, os.path.join(args.output_dir, f"layer_{layer:02d}",
                            f"shard_{shard_idx:05d}.pt"))

        del shard_hidden
        if device.type == "cuda":
            torch.cuda.empty_cache()

        elapsed = time.time() - t0
        n_done = shard_idx - shard_start + 1
        print(f"  tokens so far: {total_tokens:,}  "
              f"| {elapsed/3600:.1f} h elapsed  "
              f"| ~{n_done / elapsed * 3600:.0f} shards/h")

    # Only worker 0 writes metadata.json, so parallel workers cannot race on it.
    if args.num_workers <= 1 or args.worker_id == 0:
        with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
            json.dump({
                "model_path": args.model_path,
                "model_name": "internvl3-8b",
                "dataset_format": "llava_instruct",
                "layers": target_layers,
                "shard_size": shard_size,
                "num_shards": num_shards,
                "num_samples": len(dataset),
                "d_model": d_model,
                "num_layers": n_layers,
                "max_tiles": args.max_tiles,
                "use_thumbnail": args.use_thumbnail,
                "num_image_token": num_image_token,
            }, f, indent=2)

    print(f"\n{'='*60}")
    print("Extraction complete!")
    print(f"  Total time : {(time.time() - t0)/3600:.1f} hours")
    print(f"  Saved to   : {args.output_dir}")
    print(f"  Layers     : {target_layers}")
    print(f"  d_model    : {d_model}")
    print(f"{'='*60}")


def main():
    p = argparse.ArgumentParser(
        description="Extract InternVL3-8B hidden states for MA-SAE")
    p.add_argument("--model_path", required=True,
                   help="Path to the InternVL3-8B directory")
    p.add_argument("--data_path", required=True)
    p.add_argument("--image_dir", required=True,
                   help="COCO train2014 image directory")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[14],
                   help="0-based block indices; InternVL3-8B has 28 layers")
    p.add_argument("--max_tiles", type=int, default=1,
                   help="Max 448px tiles per image, 256 vision tokens each")
    p.add_argument("--use_thumbnail", default=False,
                   action=argparse.BooleanOptionalAction,
                   help="Append a thumbnail tile (no effect at --max_tiles 1)")
    p.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT,
                   help="System message (defaults to the model's own)")
    p.add_argument("--dtype", default="auto",
                   choices=["auto", "bfloat16", "float16", "float32"],
                   help="Compute dtype; shards are stored as float16")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--shard_size", type=int, default=500)
    p.add_argument("--shard_range", type=int, nargs=2, default=None,
                   metavar=("START", "END"))
    p.add_argument("--num_workers", type=int, default=1,
                   help="Number of parallel extraction processes (one per GPU)")
    p.add_argument("--worker_id", type=int, default=0,
                   help="This process's index in [0, num_workers)")
    args = p.parse_args()

    if args.max_tiles < 1:
        p.error("--max_tiles must be >= 1")
    if args.num_workers < 1:
        p.error("--num_workers must be >= 1")
    if not 0 <= args.worker_id < args.num_workers:
        p.error("--worker_id must be in [0, --num_workers)")
    extract(args)


if __name__ == "__main__":
    main()
