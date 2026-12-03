#!/usr/bin/env python3
"""LoRA DPO / mDPO training on SAE-scored preference pairs (DeepSpeed).

Usage:
    CUDA_VISIBLE_DEVICES=0,1,2,3 deepspeed --module masae.dpo.train \\
        --deepspeed configs/ds_config_zero1.json \\
        --model_path "$LLAVA_7B_PATH" --clip_path "$CLIP_VISION_PATH" \\
        --data_path  "$VLFEEDBACK_PATH/dpo_pairs_masae.json" \\
        --ref_cache  "$REF_CACHE_DIR/ref_cache_masae.pt" \\
        --output_dir "$DPO_CKPT_DIR/<run>" [--mdpo]
"""

import argparse
import hashlib
import json
import os
import random
import warnings

import deepspeed
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from deepspeed.runtime.zero.partition_parameters import GatheredParameters
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from masae.bench.backends import INTERNVL_MAX_TILES, INTERNVL_USE_THUMBNAIL
from masae.dpo.backbones import load_dpo_backbone
from masae.dpo.negative_image import (
    MDPO_CROP_MAX_AREA,
    MDPO_CROP_MIN_AREA,
    MDPO_CROP_SEED,
    negative_vision_features,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_data_path(data_path):
    if os.path.isdir(data_path):
        data_path = os.path.join(data_path, "dpo_pairs_10k.json")
    return data_path


def truncate_response(text, tokenizer, max_len):
    """Truncate a response to ``max_len`` tokens."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(ids) > max_len:
        text = tokenizer.decode(ids[:max_len], skip_special_tokens=True)
    return text


def pair_fingerprint(pair_id, image, prompt, chosen, rejected):
    """SHA-256 of the exact pair text, used to detect a stale reference cache."""
    payload = json.dumps(
        {"pair_id": pair_id, "image": image, "prompt": prompt,
         "chosen": chosen, "rejected": rejected},
        sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def setup_distributed():
    deepspeed.init_distributed()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return (int(os.environ.get("RANK", 0)),
            int(os.environ.get("WORLD_SIZE", 1)), local_rank)


def is_main_process(rank):
    return rank == 0


class DPODataset(Dataset):
    """Preference pairs with their images, responses truncated as in the reference cache."""

    def __init__(self, data_path, vlfeedback_dir, tokenizer, max_response_len=512):
        with open(data_path) as f:
            self.pairs = json.load(f)
        self.vlfeedback_dir = vlfeedback_dir
        self.tokenizer = tokenizer
        self.max_response_len = max_response_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        img_path = os.path.join(self.vlfeedback_dir, pair["image"])
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"WARNING: Failed to load {img_path}: {e}. Using placeholder.")
            image = Image.new("RGB", (336, 336), (128, 128, 128))
        return {
            "image": image,
            "image_rel": pair["image"],
            "prompt": pair["prompt"],
            "chosen": truncate_response(pair["chosen"], self.tokenizer,
                                        self.max_response_len),
            "rejected": truncate_response(pair["rejected"], self.tokenizer,
                                          self.max_response_len),
            "id": pair.get("id", str(idx)),
        }


def dpo_collate_fn(batch):
    return batch


def compute_log_probs(model, inputs_embeds, token_ids, response_mask):
    """Summed log-probability of the response tokens (``token_ids`` is -1 at vision positions)."""
    attention_mask = torch.ones(1, inputs_embeds.shape[1],
                                device=inputs_embeds.device, dtype=torch.long)
    logits = model(inputs_embeds=inputs_embeds,
                   attention_mask=attention_mask).logits
    log_probs_all = F.log_softmax(logits[0], dim=-1)

    resp_positions = response_mask.nonzero(as_tuple=True)[0]
    if len(resp_positions) == 0:
        return torch.tensor(0.0, device=inputs_embeds.device)
    pred_positions = torch.cat([resp_positions[:1] - 1, resp_positions[:-1]])
    target_ids = token_ids[resp_positions]
    valid = target_ids >= 0
    if not valid.any():
        return torch.tensor(0.0, device=inputs_embeds.device)
    return log_probs_all[pred_positions[valid], target_ids[valid]].sum()


def dpo_loss(policy_chosen_logp, policy_rejected_logp,
             ref_chosen_logp, ref_rejected_logp, beta=0.1):
    """Standard DPO loss."""
    chosen_ratio = policy_chosen_logp - ref_chosen_logp
    rejected_ratio = policy_rejected_logp - ref_rejected_logp
    logits = beta * (chosen_ratio - rejected_ratio)
    loss = -F.logsigmoid(logits)

    reward_chosen = beta * chosen_ratio.detach()
    reward_rejected = beta * rejected_ratio.detach()
    return loss, {
        "loss": loss.item(),
        "dpo_loss": loss.item(),
        "reward_chosen": reward_chosen.item(),
        "reward_rejected": reward_rejected.item(),
        "reward_margin": (reward_chosen - reward_rejected).item(),
        "accuracy": (logits > 0).float().item(),
    }


def mdpo_loss(policy_chosen_logp, policy_rejected_logp, policy_negative_logp,
              ref_chosen_logp, ref_rejected_logp, ref_negative_logp,
              beta=0.1, delta=0.0):
    """mDPO: response preference + image-conditional preference + chosen anchor, weighted 1:1:1."""
    chosen_ratio = policy_chosen_logp - ref_chosen_logp
    rejected_ratio = policy_rejected_logp - ref_rejected_logp
    negative_ratio = policy_negative_logp - ref_negative_logp

    response_logits = chosen_ratio - rejected_ratio
    image_logits = chosen_ratio - negative_ratio
    anchor_logits = chosen_ratio - delta

    response_loss = -F.logsigmoid(beta * response_logits)
    image_loss = -F.logsigmoid(beta * image_logits)
    anchor_loss = -F.logsigmoid(beta * anchor_logits)
    loss = response_loss + image_loss + anchor_loss

    reward_chosen = beta * chosen_ratio.detach()
    reward_rejected = beta * rejected_ratio.detach()
    reward_negative = beta * negative_ratio.detach()
    return loss, {
        "loss": loss.item(),
        "dpo_loss": response_loss.item(),
        "image_loss": image_loss.item(),
        "anchor_loss": anchor_loss.item(),
        "reward_chosen": reward_chosen.item(),
        "reward_rejected": reward_rejected.item(),
        "reward_negative": reward_negative.item(),
        "reward_margin": (reward_chosen - reward_rejected).item(),
        "image_margin": (reward_chosen - reward_negative).item(),
        "accuracy": (response_logits > 0).float().item(),
        "image_accuracy": (image_logits > 0).float().item(),
    }


def load_ref_cache(path, verbose=True):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    cache, config = raw["cache"], raw.get("config", {})
    if verbose:
        print(f"  Loaded ref cache: {len(cache)} pairs "
              f"(source: {config.get('data_path', 'unknown')})")
    return cache, config


def save_lora_adapter(model_engine, output_dir, rank):
    """Gather LoRA weights and save the adapter on rank 0 (collective call)."""
    os.makedirs(output_dir, exist_ok=True)
    lora_state = {}
    for name, param in model_engine.module.named_parameters():
        if param.requires_grad:
            with GatheredParameters([param], modifier_rank=None):
                if is_main_process(rank):
                    lora_state[name] = param.data.cpu().clone()
    if is_main_process(rank):
        model_engine.module.save_pretrained(output_dir, state_dict=lora_state)
        print(f"LoRA adapter saved to {output_dir}")


def validate_ref_cache(cfg, args, data_path, dataset_len):
    """Refuse a reference cache computed under different settings."""
    checks = [("model_path", os.path.basename(args.model_path)),
              ("max_response_len", args.max_response_len),
              ("data_path", os.path.abspath(data_path)),
              ("num_pairs", dataset_len)]
    if args.clip_path:
        checks.insert(1, ("clip_path", os.path.basename(args.clip_path)))
    if cfg.get("backend") == "internvl":
        checks += [("max_tiles", args.max_tiles),
                   ("use_thumbnail", bool(args.use_thumbnail))]
    if args.mdpo:
        if not cfg.get("mdpo"):
            raise ValueError(
                f"--mdpo needs a reference cache built with --mdpo; "
                f"{os.path.basename(args.ref_cache)} was built for plain DPO.")
        checks += [("mdpo_negative", "crop"),
                   ("mdpo_crop_min_area", args.mdpo_crop_min_area),
                   ("mdpo_crop_max_area", args.mdpo_crop_max_area),
                   ("mdpo_crop_seed", args.mdpo_crop_seed)]

    hard, soft = [], []
    for key, expected in checks:
        cached = cfg.get(key)
        if cached is None:
            continue
        if key in ("model_path", "clip_path"):
            cached = os.path.basename(cached)
        elif key == "data_path":
            cached = os.path.abspath(cached)
        elif key == "num_pairs" and expected <= cached:
            continue
        if cached != expected:
            (soft if key == "data_path" else hard).append(
                f"{key}: cache={cached!r} training={expected!r}")
    if soft:
        warnings.warn("Reference cache data_path differs:\n  " + "\n  ".join(soft))
    if hard:
        raise ValueError("Reference cache is incompatible with this run:\n  "
                         + "\n  ".join(hard))


def train(args):
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.float16
    main_proc = is_main_process(rank)

    # Same seed on every rank so LoRA initializes identically; reseeded per rank below.
    set_seed(args.seed)

    ref_cache, ref_cache_config = load_ref_cache(args.ref_cache, verbose=main_proc)

    backbone = load_dpo_backbone(
        args.model_path, device, clip_path=args.clip_path, dtype=dtype,
        verbose=main_proc, lm_device=torch.device("cpu"),
        max_tiles=args.max_tiles, use_thumbnail=args.use_thumbnail)
    policy_model = backbone.lm
    tokenizer = backbone.tokenizer
    backbone.freeze_vision()

    if args.gradient_checkpointing:
        policy_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    policy_model = get_peft_model(policy_model, LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=args.lora_targets.split(","),
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    ))
    if main_proc:
        policy_model.print_trainable_parameters()

    set_seed(args.seed + rank)

    vlfeedback_dir = os.path.dirname(args.data_path)
    if "merged_images" not in os.listdir(vlfeedback_dir):
        vlfeedback_dir = os.path.dirname(vlfeedback_dir)
    dataset = DPODataset(args.data_path, vlfeedback_dir, tokenizer,
                         max_response_len=args.max_response_len)
    if ref_cache_config:
        validate_ref_cache(ref_cache_config, args,
                           resolve_data_path(args.data_path), len(dataset))

    sampler = DistributedSampler(dataset, num_replicas=world_size,
                                 rank=rank, shuffle=True, seed=args.seed)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            sampler=sampler, collate_fn=dpo_collate_fn,
                            num_workers=0, drop_last=True)

    total_steps = len(dataloader) * args.epochs // args.grad_accum
    warmup_steps = min(100, total_steps // 10)

    with open(args.deepspeed) as f:
        ds_config = json.load(f)
    ds_config["train_micro_batch_size_per_gpu"] = args.batch_size
    ds_config["gradient_accumulation_steps"] = args.grad_accum
    ds_config["optimizer"]["params"]["lr"] = args.lr
    ds_config["scheduler"]["params"]["warmup_max_lr"] = args.lr
    ds_config["scheduler"]["params"]["warmup_num_steps"] = warmup_steps
    ds_config["scheduler"]["params"]["total_num_steps"] = total_steps

    # A bf16 checkpoint forced through an fp16 config gives NaN losses from step 1.
    param_dtype = next(p.dtype for p in policy_model.parameters())
    if param_dtype == torch.bfloat16 and ds_config.get("fp16", {}).get("enabled"):
        raise ValueError(f"{args.model_path} loads in bfloat16; use the _bf16 "
                         f"DeepSpeed config instead of {args.deepspeed}.")
    if param_dtype == torch.float16 and ds_config.get("bf16", {}).get("enabled"):
        raise ValueError(f"{args.model_path} loads in float16 but "
                         f"{args.deepspeed} enables bf16.")

    model_engine, _, _, scheduler = deepspeed.initialize(
        model=policy_model, config=ds_config,
        model_parameters=[p for p in policy_model.parameters()
                          if p.requires_grad])

    os.makedirs(args.output_dir, exist_ok=True)
    dist.barrier()

    log_file = None
    log_path = os.path.join(args.output_dir, "train_log.jsonl")
    if main_proc:
        log_file = open(log_path, "w")
        with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        print(f"\n{'mDPO' if args.mdpo else 'DPO'}: {len(dataset)} pairs, "
              f"effective batch {args.batch_size * args.grad_accum * world_size}, "
              f"{total_steps} steps (warmup {warmup_steps}), beta {args.beta}\n")

    global_step = 0
    model_engine.train()
    raw_policy = model_engine.module

    def policy_logp(feats, prompt, response):
        embeds, resp_mask, ids, _ = backbone.build_input_embeds(
            raw_policy, feats, prompt, response, device, dtype)
        return compute_log_probs(model_engine, embeds, ids, resp_mask)

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}",
                    disable=not main_proc)
        accum_metrics = []

        for batch in pbar:
            batch_loss = torch.zeros(1, device=device)
            for sample in batch:
                pair_id = sample["id"]
                prompt, chosen, rejected = (sample["prompt"], sample["chosen"],
                                            sample["rejected"])

                cached = ref_cache.get(pair_id)
                if cached is None:
                    raise KeyError(f"pair_id '{pair_id}' not in ref cache.")
                if cached.get("fingerprint") != pair_fingerprint(
                        pair_id, sample["image_rel"], prompt, chosen, rejected):
                    raise ValueError(
                        f"Ref cache fingerprint mismatch for pair_id "
                        f"'{pair_id}'; rebuild the cache with ref_logprobs.")
                ref_chosen = torch.tensor(cached["ref_chosen_logp"], device=device)
                ref_rejected = torch.tensor(cached["ref_rejected_logp"],
                                            device=device)

                vision_feats = backbone.vision_features(sample["image"])
                pol_chosen = policy_logp(vision_feats, prompt, chosen)
                pol_rejected = policy_logp(vision_feats, prompt, rejected)

                if not args.mdpo:
                    loss, metrics = dpo_loss(pol_chosen, pol_rejected,
                                             ref_chosen, ref_rejected,
                                             beta=args.beta)
                else:
                    if "ref_chosen_logp_negative" not in cached:
                        raise KeyError(
                            f"Ref cache entry '{pair_id}' has no negative-image "
                            "log-prob; build the cache with --mdpo.")
                    ref_negative = torch.tensor(
                        cached["ref_chosen_logp_negative"], device=device)
                    negative_feats = negative_vision_features(
                        backbone, sample["image"], pair_id,
                        min_area=args.mdpo_crop_min_area,
                        max_area=args.mdpo_crop_max_area,
                        seed=args.mdpo_crop_seed)
                    pol_negative = policy_logp(negative_feats, prompt, chosen)
                    loss, metrics = mdpo_loss(
                        pol_chosen, pol_rejected, pol_negative,
                        ref_chosen, ref_rejected, ref_negative,
                        beta=args.beta, delta=args.mdpo_delta)

                batch_loss = batch_loss + loss / len(batch)
                accum_metrics.append(metrics)

            model_engine.backward(batch_loss)
            model_engine.step()

            if model_engine.is_gradient_accumulation_boundary():
                global_step += 1
                if accum_metrics:
                    avg = {k: sum(m[k] for m in accum_metrics if k in m)
                           / sum(1 for m in accum_metrics if k in m)
                           for k in accum_metrics[0]}
                    accum_metrics = []
                    avg.update(step=global_step, epoch=epoch + 1,
                               lr=scheduler.get_lr()[0])
                    if main_proc:
                        log_file.write(json.dumps(avg) + "\n")
                        log_file.flush()
                        pbar.set_postfix(loss=f"{avg['loss']:.4f}",
                                         acc=f"{avg['accuracy']:.2f}",
                                         margin=f"{avg['reward_margin']:.3f}")
                if global_step % args.save_every == 0:
                    save_lora_adapter(model_engine, os.path.join(
                        args.output_dir, f"checkpoint-{global_step}"), rank)

        save_lora_adapter(model_engine, os.path.join(
            args.output_dir, f"epoch_{epoch + 1}", "lora_adapter"), rank)

    if log_file is not None:
        log_file.close()

    final_adapter = os.path.join(args.output_dir, "lora_adapter")
    if main_proc and not os.path.exists(final_adapter):
        os.symlink(os.path.join(f"epoch_{args.epochs}", "lora_adapter"),
                   final_adapter)
    if main_proc:
        print(f"\nTraining complete: {global_step} optimizer steps. "
              f"Adapter: {final_adapter}; log: {log_path}")


def main():
    p = argparse.ArgumentParser(
        description="LoRA DPO / mDPO training on SAE-scored preference pairs")
    p.add_argument("--model_path", type=str, required=True,
                   help="LLaVA-1.5 or InternVL3 directory (detected from config.json)")
    p.add_argument("--clip_path", type=str, default=None,
                   help="CLIP ViT-L/14-336 (LLaVA only)")
    p.add_argument("--data_path", type=str, required=True,
                   help="DPO pairs JSON from dpo.construct --build_pairs")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--deepspeed", type=str, required=True,
                   help="DeepSpeed JSON config")
    p.add_argument("--local_rank", type=int, default=-1,
                   help="Set by the deepspeed launcher")
    p.add_argument("--ref_cache", type=str, required=True,
                   help="Reference log-prob cache from dpo.ref_logprobs")

    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=1,
                   help="Per-GPU micro batch size")
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_response_len", type=int, default=512)

    p.add_argument("--mdpo", action="store_true",
                   help="Train mDPO; needs a ref cache built with --mdpo")
    p.add_argument("--mdpo_delta", type=float, default=0.0,
                   help="mDPO anchor reward offset")
    p.add_argument("--mdpo_crop_min_area", type=float,
                   default=MDPO_CROP_MIN_AREA)
    p.add_argument("--mdpo_crop_max_area", type=float,
                   default=MDPO_CROP_MAX_AREA)
    p.add_argument("--mdpo_crop_seed", type=int, default=MDPO_CROP_SEED)

    p.add_argument("--lora_rank", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_targets", type=str, default="q_proj,v_proj",
                   help="Comma-separated LoRA target modules")

    p.add_argument("--max_tiles", type=int, default=INTERNVL_MAX_TILES,
                   help="InternVL only: 448px tiles per image")
    p.add_argument("--use_thumbnail", action="store_true",
                   default=INTERNVL_USE_THUMBNAIL,
                   help="InternVL only: append a thumbnail tile")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_every", type=int, default=500,
                   help="Save the adapter every N optimizer steps")
    p.add_argument("--gradient_checkpointing", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
