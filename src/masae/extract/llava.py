#!/usr/bin/env python3
"""Extract LLaVA-1.5 hidden states on LLaVA-Instruct-150K into activation shards for MA-SAE training.

Usage (prefer scripts/extract/llava.sh, which fills these in from env.sh):
    python -m masae.extract.llava \\
        --model_path "$LLAVA_7B_PATH" --clip_path "$CLIP_VISION_PATH" \\
        --data_path  "$LLAVA_INSTRUCT_PATH" --image_dir "$COCO_TRAIN2014_PATH" \\
        --output_dir "$ACTIVATIONS_DIR/llava-1.5-7b__llava-instruct" \\
        --layers 16 --batch_size 4 --shard_size 500
"""

import os
import json
import glob
import argparse
import time
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

from masae.data import ASSISTANT_PATTERN


class AssistantPatternNotFound(RuntimeError):
    """The ``ASSISTANT:`` marker is missing, i.e. a prompt-template or tokenizer mismatch."""


from transformers import (
    LlamaForCausalLM,
    LlamaConfig,
    LlamaTokenizer,
    CLIPVisionModel,
    CLIPImageProcessor,
)

NUM_VISION_TOKENS = 576

SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def load_llava_instruct(data_path, image_dir):
    """Load LLaVA-Instruct-150K as one sample per (human, gpt) turn; returns (samples, image_resolver)."""
    json_candidates = [
        os.path.join(data_path, "llava_instruct_150k.json"),
        os.path.join(data_path, "llava_instruct_80k.json"),
        data_path,  # direct file path
    ]
    json_path = None
    for p in json_candidates:
        if os.path.isfile(p):
            json_path = p
            break
    if json_path is None:
        raise FileNotFoundError(
            f"No LLaVA-Instruct JSON found in {data_path}")

    print(f"Loading LLaVA-Instruct from {json_path} ...")
    with open(json_path) as f:
        raw = json.load(f)
    print(f"  {len(raw)} entries (before flattening)")

    flat = []
    for entry in raw:
        convs = entry.get("conversations", [])
        image = entry["image"]
        source_id = str(entry.get("id", ""))
        n_turns = len(convs) // 2
        for t in range(n_turns):
            h_msg = convs[2 * t]["value"]
            g_msg = convs[2 * t + 1]["value"]
            if "<image>" not in h_msg:
                h_msg = "<image>\n" + h_msg
            flat.append({
                "image": image,
                "conversations": [
                    {"from": "human", "value": h_msg},
                    {"from": "gpt",   "value": g_msg},
                ],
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


def load_llava_components(model_path, clip_path, device, dtype=torch.float16):
    """Load the LLaMA backbone, CLIP ViT-L/14-336 tower, mm_projector and tokenizer of LLaVA-1.5."""
    print("[1/4] Loading LLaMA backbone ...")
    with open(os.path.join(model_path, "config.json")) as f:
        model_cfg = json.load(f)

    llama_cfg = LlamaConfig(
        hidden_size=model_cfg["hidden_size"],
        intermediate_size=model_cfg["intermediate_size"],
        num_hidden_layers=model_cfg["num_hidden_layers"],
        num_attention_heads=model_cfg["num_attention_heads"],
        num_key_value_heads=model_cfg.get("num_key_value_heads",
                                          model_cfg["num_attention_heads"]),
        max_position_embeddings=model_cfg["max_position_embeddings"],
        rms_norm_eps=model_cfg["rms_norm_eps"],
        vocab_size=model_cfg["vocab_size"],
        hidden_act=model_cfg["hidden_act"],
    )

    state_dict = {}
    shards = sorted(glob.glob(os.path.join(model_path, "pytorch_model-*.bin")))
    if not shards:
        single = os.path.join(model_path, "pytorch_model.bin")
        if os.path.exists(single):
            shards = [single]
    for shard in shards:
        print(f"  loading {os.path.basename(shard)} ...")
        state_dict.update(torch.load(shard, map_location="cpu", weights_only=False))

    proj_state, llama_state = {}, {}
    for k, v in state_dict.items():
        if "mm_projector" in k:
            proj_state[k.replace("model.mm_projector.", "")] = v
        else:
            llama_state[k] = v
    del state_dict

    llama_model = LlamaForCausalLM(llama_cfg)
    llama_model.load_state_dict(llama_state, strict=False)
    llama_model = llama_model.to(device=device, dtype=dtype).eval()
    del llama_state

    print("[2/4] Loading CLIP vision tower ...")
    vision_tower = CLIPVisionModel.from_pretrained(clip_path, torch_dtype=dtype)
    vision_tower = vision_tower.to(device).eval()
    image_processor = CLIPImageProcessor.from_pretrained(clip_path)

    print("[3/4] Loading mm_projector ...")
    mm_hidden = model_cfg.get("mm_hidden_size", 1024)
    hidden = model_cfg["hidden_size"]
    projector = nn.Sequential(
        nn.Linear(mm_hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
    )
    projector.load_state_dict(proj_state)
    projector = projector.to(device=device, dtype=dtype).eval()

    print("[4/4] Loading tokenizer ...")
    tokenizer = LlamaTokenizer.from_pretrained(model_path)

    print("All components loaded.\n")
    return llama_model, vision_tower, image_processor, projector, tokenizer, model_cfg


def expand2square(pil_img, bg_color):
    w, h = pil_img.size
    if w == h:
        return pil_img
    s = max(w, h)
    out = Image.new(pil_img.mode, (s, s), bg_color)
    out.paste(pil_img, ((s - w) // 2, (s - h) // 2))
    return out


@torch.no_grad()
def get_vision_features_batch(image_paths, image_processor, vision_tower,
                              projector, model_cfg, device, dtype):
    bg = tuple(int(x * 255) for x in image_processor.image_mean)
    images = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        if model_cfg.get("image_aspect_ratio") == "pad":
            img = expand2square(img, bg)
        images.append(img)

    pixel_values = image_processor(images=images, return_tensors="pt")["pixel_values"]
    pixel_values = pixel_values.to(device=device, dtype=dtype)

    outputs = vision_tower(pixel_values, output_hidden_states=True)
    sel_layer = model_cfg.get("mm_vision_select_layer", -2)
    features = outputs.hidden_states[sel_layer]

    if model_cfg.get("mm_vision_select_feature") == "patch":
        features = features[:, 1:]  # drop CLS

    features = projector(features)
    assert features.shape[1] == NUM_VISION_TOKENS, (
        f"Expected {NUM_VISION_TOKENS} vision tokens, got {features.shape[1]}"
    )
    return features


def build_llava_input(sample, tokenizer, embed_fn,
                      vision_features, device, dtype):
    """Build (inputs_embeds, modality, meta) for one single-turn sample with one <image> tag."""
    convs = sample.get("conversations", [])
    assert len(convs) >= 2, f"Expected >= 2 conversation turns, got {len(convs)}"
    human_msg = convs[0]["value"]
    gpt_msg   = convs[1]["value"]

    assert "<image>" in human_msg, "Expected exactly one <image> tag in human message"
    parts = human_msg.split("<image>")
    assert len(parts) == 2, f"Expected exactly one <image>, found {len(parts) - 1}"
    text_before = parts[0]
    text_after  = parts[1]

    before_str = f"{SYSTEM_PROMPT} USER: {text_before}"
    post_vision_str = f"{text_after} ASSISTANT: {gpt_msg}</s>"

    before_ids = tokenizer(before_str, return_tensors="pt",
                           add_special_tokens=True).input_ids.to(device)
    post_vision_ids = tokenizer(post_vision_str, return_tensors="pt",
                                add_special_tokens=False).input_ids.to(device)

    before_emb = embed_fn(before_ids).squeeze(0)
    post_vision_emb = embed_fn(post_vision_ids).squeeze(0)

    inputs_embeds = torch.cat([before_emb, vision_features,
                               post_vision_emb], dim=0)

    n_before = before_emb.shape[0]
    n_vision = vision_features.shape[0]
    n_after  = post_vision_emb.shape[0]
    modality = torch.zeros(n_before + n_vision + n_after, dtype=torch.uint8)
    modality[n_before : n_before + n_vision] = 1

    pv_id_list = post_vision_ids.squeeze(0).cpu().tolist()
    plen = len(ASSISTANT_PATTERN)
    caption_offset = None
    for j in range(len(pv_id_list) - plen + 1):
        if pv_id_list[j : j + plen] == ASSISTANT_PATTERN:
            caption_offset = j + plen
            break
    if caption_offset is None:
        raise AssistantPatternNotFound(
            f"'ASSISTANT:' not found in {len(pv_id_list)} post-vision tokens")
    caption_start = n_before + n_vision + caption_offset

    before_id_list = before_ids.squeeze(0).cpu().tolist()
    vision_placeholder = [-1] * n_vision
    token_ids = before_id_list + vision_placeholder + pv_id_list

    meta = {
        "image":        sample["image"],
        "caption":      gpt_msg,
        "token_ids":    token_ids,
        "vision_start": n_before,
        "n_before":     n_before,
        "n_after":      n_after,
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
    dtype  = torch.float16

    model, vision_tower, image_processor, projector, tokenizer, cfg = \
        load_llava_components(args.model_path, args.clip_path, device, dtype)
    embed_fn = model.model.embed_tokens

    dataset, resolve_image = load_llava_instruct(args.data_path, args.image_dir)

    target_layers = sorted(args.layers)
    shard_size    = args.shard_size

    n_layers = cfg["num_hidden_layers"]
    bad_layers = [l for l in target_layers if not 0 <= l < n_layers]
    if bad_layers:
        raise ValueError(
            f"--layers {bad_layers} out of range (valid: 0..{n_layers - 1})")

    for layer in target_layers:
        os.makedirs(os.path.join(args.output_dir, f"layer_{layer:02d}"), exist_ok=True)

    batch_size = args.batch_size
    num_shards = (len(dataset) + shard_size - 1) // shard_size

    shard_start = 0
    shard_end   = num_shards
    if args.shard_range is not None:
        shard_start = max(0, args.shard_range[0])
        shard_end   = min(num_shards, args.shard_range[1])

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

        shard_done = all(
            os.path.exists(
                os.path.join(args.output_dir, f"layer_{l:02d}",
                             f"shard_{shard_idx:05d}.pt"))
            for l in target_layers
        )
        if shard_done:
            print(f"Shard {shard_idx}/{num_shards} already exists -- skipping")
            continue

        start = shard_idx * shard_size
        end   = min(start + shard_size, len(dataset))
        shard_samples = dataset[start:end]

        shard_hidden   = {l: [] for l in target_layers}
        shard_modality = []
        shard_meta     = []
        boundaries     = [0]
        skipped        = 0

        num_batches = (len(shard_samples) + batch_size - 1) // batch_size
        pbar = tqdm(range(num_batches),
                    desc=f"Shard {shard_idx}/{num_shards}",
                    leave=True)

        for batch_i in pbar:
            b_start = batch_i * batch_size
            b_end   = min(b_start + batch_size, len(shard_samples))
            batch_samples = shard_samples[b_start:b_end]

            try:
                valid_samples, valid_global_ids = [], []
                # Map image path -> list of (batch_position, sample) for
                # vision feature caching when the same image appears in
                # multiple turns within the same batch.
                img_to_positions = {}
                for j, s in enumerate(batch_samples):
                    p = resolve_image(s)
                    if os.path.exists(p):
                        pos = len(valid_samples)
                        valid_samples.append(s)
                        valid_global_ids.append(start + b_start + j)
                        img_to_positions.setdefault(p, []).append(pos)
                    else:
                        skipped += 1

                if not valid_samples:
                    continue

                # Deduplicate vision encoding: one forward pass per unique image
                unique_paths = list(img_to_positions.keys())
                unique_feats = get_vision_features_batch(
                    unique_paths, image_processor, vision_tower,
                    projector, cfg, device, dtype)

                vision_feats_per_sample = [None] * len(valid_samples)
                for ui, upath in enumerate(unique_paths):
                    for pos in img_to_positions[upath]:
                        vision_feats_per_sample[pos] = unique_feats[ui]

                embeds_list, mod_list, meta_list = [], [], []
                for i, sample in enumerate(valid_samples):
                    emb, mod, meta = build_llava_input(
                        sample, tokenizer, embed_fn,
                        vision_feats_per_sample[i], device, dtype)
                    meta["global_idx"] = valid_global_ids[i]
                    embeds_list.append(emb)
                    mod_list.append(mod)
                    meta_list.append(meta)

                seq_lens = [e.shape[0] for e in embeds_list]
                max_len  = max(seq_lens)
                B = len(embeds_list)
                d = embeds_list[0].shape[1]

                padded    = torch.zeros(B, max_len, d, device=device, dtype=dtype)
                attn_mask = torch.zeros(B, max_len, device=device, dtype=torch.long)
                for i, (emb, sl) in enumerate(zip(embeds_list, seq_lens)):
                    padded[i, :sl] = emb
                    attn_mask[i, :sl] = 1

                out = model(inputs_embeds=padded,
                            attention_mask=attn_mask,
                            output_hidden_states=True)

                for i in range(B):
                    sl = seq_lens[i]
                    for layer in target_layers:
                        hs = out.hidden_states[layer + 1][i, :sl].cpu().half()
                        shard_hidden[layer].append(hs)
                    shard_modality.append(mod_list[i])
                    shard_meta.append(meta_list[i])
                    boundaries.append(boundaries[-1] + sl)

                del out, padded, attn_mask, unique_feats
                pbar.set_postfix(tok=boundaries[-1])

            except AssistantPatternNotFound as e:
                raise RuntimeError(
                    f"Prompt template mismatch while building a sample: {e}. "
                    f"caption_start could not be located, so no response "
                    f"tokens would survive the bridge exclusion. Check the "
                    f"tokenizer against masae.data.ASSISTANT_PATTERN."
                ) from e

            except Exception as e:
                skipped += len(batch_samples)
                pbar.write(f"  batch error: {e}")
                continue

        if skipped:
            pct = 100.0 * skipped / max(len(shard_samples), 1)
            print(f"  skipped {skipped} samples ({pct:.1f}% of shard)")
            if skipped == len(shard_samples):
                raise RuntimeError(
                    f"Every sample in shard {shard_idx} was skipped. The "
                    f"image directory is probably wrong or unreadable; "
                    f"continuing would write empty shards and report success.")

        if not shard_modality:
            print(f"  empty shard -- nothing to save")
            continue

        mod_cat = torch.cat(shard_modality, dim=0)
        bnd     = torch.tensor(boundaries, dtype=torch.long)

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
            save_path = os.path.join(args.output_dir,
                                     f"layer_{layer:02d}",
                                     f"shard_{shard_idx:05d}.pt")
            torch.save({
                "hidden_states":     hs_cat,
                "modality_mask":     mod_cat,
                "sample_boundaries": bnd,
                "sample_meta":       shard_meta,
            }, save_path)

        del shard_hidden
        torch.cuda.empty_cache()

        elapsed = time.time() - t0
        n_done = shard_idx - shard_start + 1
        rate = n_done / elapsed * 3600
        print(f"  tokens so far: {total_tokens:,}  "
              f"| {elapsed/3600:.1f} h elapsed  "
              f"| ~{rate:.0f} shards/h")

    # ---- Save metadata ----
    meta = {
        "model_path":    args.model_path,
        "clip_path":     args.clip_path,
        "dataset_format": "llava_instruct",
        "layers":        target_layers,
        "shard_size":    shard_size,
        "num_shards":    num_shards,
        "num_samples":   len(dataset),
        "d_model":       cfg["hidden_size"],
        "num_layers":    cfg["num_hidden_layers"],
    }
    # Only worker 0 writes metadata.json, so parallel workers cannot race on it.
    if args.num_workers <= 1 or args.worker_id == 0:
        with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

    total_time = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Extraction complete!")
    print(f"  Total time : {total_time/3600:.1f} hours")
    print(f"  Saved to   : {args.output_dir}")
    print(f"  Layers     : {target_layers}")
    print(f"  Shards     : {num_shards}")
    print(f"{'='*60}")


def main():
    p = argparse.ArgumentParser(description="Extract LLaVA hidden states for MA-SAE")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--clip_path", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True,
                   help="LLaVA-Instruct directory or JSON file")
    p.add_argument("--image_dir", type=str, required=True,
                   help="COCO train2014 image directory")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[16],
                   help="0-based transformer block indices to extract "
                        "(e.g. 16 = output of block 16, valid range 0..N-1)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--shard_size", type=int, default=500)
    p.add_argument("--shard_range", type=int, nargs=2, default=None,
                   metavar=("START", "END"))
    p.add_argument("--num_workers", type=int, default=1,
                   help="Number of parallel extraction processes (one per GPU)")
    p.add_argument("--worker_id", type=int, default=0,
                   help="This process's index in [0, num_workers)")
    args = p.parse_args()

    if args.num_workers < 1:
        p.error("--num_workers must be >= 1")
    if not 0 <= args.worker_id < args.num_workers:
        p.error("--worker_id must be in [0, --num_workers)")
    extract(args)


if __name__ == "__main__":
    main()
