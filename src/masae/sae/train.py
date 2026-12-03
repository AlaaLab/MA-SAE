#!/usr/bin/env python3
"""Train an MA-SAE on cached activation shards.

Usage:
    python -m masae.sae.train \\
        --data_dir "$ACTIVATIONS_DIR/llava-1.5-7b__llava-instruct" \\
        --layer 16 --output_dir "$SAE_CKPT_DIR"
"""

import argparse
import glob
import json
import math
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from masae.data import (
    IGNORE,
    TEXT,
    VISION,
    ShardedActivationDataset,
    apply_token_exclusions,
    iter_sample_batches,
)
from masae.sae.inputnorm import InputNorm
from masae.sae.model import (
    ModalityAwareSAE,
    auxk_loss,
    barlow_twins_loss,
    reconstruction_loss,
    router_balance_loss,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_lr(step, warmup_steps, base_lr):
    """Linear warmup, then constant."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * step / warmup_steps
    return base_lr


def gate_modality(mod):
    """Modality codes fed to the gate: IGNORE tokens are routed as text."""
    gate = mod.clone()
    gate[mod == IGNORE] = TEXT
    return gate


def compute_losses(h, h_hat, z, mod, sid, sae, args, align_scale):
    """Reconstruction plus Barlow Twins alignment, over non-ignored tokens."""
    keep = mod != IGNORE
    if not keep.any():
        zero = torch.tensor(0.0, device=h.device)
        return zero, {"loss": 0.0, "recon": 0.0, "align": 0.0, "l0": 0.0}
    h_k, h_hat_k, z_k, mod_k = h[keep], h_hat[keep], z[keep], mod[keep]
    l_rec = reconstruction_loss(h_k, h_hat_k, mod_k)
    l_align = align_scale * args.lambda_bt * barlow_twins_loss(
        z_k, mod_k, sid[keep], sae, lambda_off=args.lambda_bt_off)
    total = l_rec + l_align
    return total, {
        "loss": total.item(),
        "recon": l_rec.item(),
        "align": l_align.item(),
        "l0": (z_k != 0).float().sum(dim=-1).mean().item(),
    }


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(args.data_dir, "metadata.json")) as f:
        d_model = json.load(f)["d_model"]
    mv, mt, mb = args.bank_mult
    k_visual = int(round(mv * d_model))
    k_text = int(round(mt * d_model))
    k_binding = int(round(mb * d_model))
    print(f"d_model={d_model}  banks V/T/B = {k_visual}/{k_text}/{k_binding}")

    set_seed(args.seed)
    sae = ModalityAwareSAE(d_model=d_model, k_visual=k_visual, k_text=k_text,
                           k_binding=k_binding, topk_k=args.topk_k,
                           variant=args.variant,
                           router_temp=args.router_temp).to(device)
    if args.variant == "moe":
        print(f"MoE K={args.topk_k}: router target {args.router_target:g}  "
              f"lambda_router={args.lambda_router:g}  temp={args.router_temp:g}")
    else:
        k_mod, k_bind = sae._split_budget(k_visual)
        print(f"TopK K={args.topk_k}: K_mod={k_mod}  K_cross={k_bind}")

    ckpt_config = dict(vars(args))
    ckpt_config.update({"d_model": d_model, "k_visual": k_visual,
                        "k_text": k_text, "k_binding": k_binding})

    optimizer = torch.optim.AdamW(
        sae.parameters(), lr=args.lr,
        betas=(args.adam_beta1, args.adam_beta2), weight_decay=0.0)

    dataset = ShardedActivationDataset(args.data_dir, args.layer)
    n_shards = len(dataset)
    # Shuffled off the global RNG so every later shuffle follows the same stream.
    all_shards = list(range(n_shards))
    random.shuffle(all_shards)
    n_val = 0 if n_shards == 1 or args.val_fraction <= 0 else \
        min(max(1, int(n_shards * args.val_fraction)), n_shards - 1)
    val_shards = set(all_shards[:n_val])
    train_shards = [i for i in range(n_shards) if i not in val_shards]
    print(f"Train shards: {len(train_shards)}  Val shards: {len(val_shards)}")

    exclusions = dict(exclude_prefix=args.exclude_prefix,
                      exclude_bridge=args.exclude_bridge,
                      exclude_eos=args.exclude_eos)

    probe = torch.load(dataset.shard_files[train_shards[0]],
                       map_location="cpu", weights_only=False)
    steps_per_shard = math.ceil(
        (len(probe["sample_boundaries"]) - 1) / args.batch_samples)
    del probe
    print(f"Estimated total steps: "
          f"{len(train_shards) * steps_per_shard * args.epochs:,}")

    run_name = (f"masae_k{args.topk_k}_bt{args.lambda_bt:g}"
                f"_v{k_visual}_t{k_text}_b{k_binding}")
    if args.variant == "moe":
        run_name += f"_moe_tgt{args.router_target:g}"
    if args.run_name_suffix:
        run_name += f"_{args.run_name_suffix}"
    run_name += f"_layer{args.layer:02d}"
    ckpt_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(os.path.join(ckpt_dir, "logs"))
    with open(os.path.join(ckpt_dir, "train_config.json"), "w") as f:
        json.dump(ckpt_config, f, indent=2)
    print(f"Checkpoints -> {ckpt_dir}")

    in_norm = InputNorm()
    n_fit = min(args.input_norm_shards, len(train_shards))
    in_norm.fit(dataset, train_shards[:n_fit], device,
                exclusions=lambda m, b, s: apply_token_exclusions(
                    m, b, s, **exclusions))
    print(in_norm.describe())

    @torch.no_grad()
    def run_validation():
        sae.eval()
        totals = defaultdict(float)
        n_batches, n_tok, sse = 0, 0, 0.0
        h_sum = torch.zeros(d_model, device=device)
        h_sq = torch.zeros(d_model, device=device)
        fired = torch.zeros(sae.k_total, dtype=torch.bool, device=device)
        for shard_idx in val_shards:
            hidden, modality, boundaries, meta = dataset.load_shard(
                dataset.shard_files[shard_idx])
            apply_token_exclusions(modality, boundaries, meta, **exclusions)
            for h, mod, sid in iter_sample_batches(
                    hidden, modality, boundaries, args.val_batch_samples,
                    device):
                h = in_norm.apply(h, mod)
                h_hat, z, _ = sae(h, gate_modality(mod))
                _, metrics = compute_losses(h, h_hat, z, mod, sid, sae, args, 1.0)
                for k, v in metrics.items():
                    totals[k] += v
                n_batches += 1
                keep = mod != IGNORE
                h_k = h[keep]
                n_tok += h_k.shape[0]
                sse += (h_k - h_hat[keep]).pow(2).sum().item()
                h_sum += h_k.sum(dim=0)
                h_sq += h_k.pow(2).sum(dim=0)
                fired |= (z[keep] != 0).any(dim=0)
        sae.train()
        if not n_batches:
            return {}
        out = {k: v / n_batches for k, v in totals.items()}
        sst = (h_sq - h_sum.pow(2) / max(n_tok, 1)).sum().item()
        out["explained_var"] = 1.0 - sse / max(sst, 1e-8)
        out["dead_features"] = int((~fired).sum().item())
        return out

    def log_validation(prefix, step):
        val = run_validation()
        for k, v in val.items():
            writer.add_scalar(f"val/{k}", v, step)
        if val:
            tqdm.write(f"  [{prefix} step {step}] recon={val['recon']:.4f} "
                       f"ExpVar={val['explained_var']:.4f} L0={val['l0']:.0f} "
                       f"dead={val['dead_features']}")

    def save(path, epoch):
        torch.save({"model": sae.state_dict(), "global_step": global_step,
                    "epoch": epoch, "config": ckpt_config,
                    "input_norm": in_norm.state_dict()}, path)

    num_tokens_since_fired = torch.zeros(sae.k_total, device=device,
                                         dtype=torch.long)
    global_step = 0
    running = defaultdict(float)
    running_count = 0
    t0 = time.time()
    prefetch = ThreadPoolExecutor(max_workers=args.num_workers)

    for epoch in range(args.epochs):
        shard_order = train_shards.copy()
        random.shuffle(shard_order)
        future = prefetch.submit(dataset.load_shard,
                                 dataset.shard_files[shard_order[0]])
        for pos, _ in enumerate(tqdm(shard_order, unit="shard",
                                     desc=f"Epoch {epoch + 1}/{args.epochs}")):
            hidden, modality, boundaries, meta = future.result()
            if pos < len(shard_order) - 1:
                future = prefetch.submit(
                    dataset.load_shard,
                    dataset.shard_files[shard_order[pos + 1]])
            apply_token_exclusions(modality, boundaries, meta, **exclusions)

            for h, mod, sid in iter_sample_batches(
                    hidden, modality, boundaries, args.batch_samples, device):
                h = in_norm.apply(h, mod)
                gmod = gate_modality(mod)
                h_hat, z, pre_act = sae(h, gmod)
                align_scale = (min(1.0, global_step / args.align_warmup_steps)
                               if args.align_warmup_steps > 0 else 1.0)
                loss, metrics = compute_losses(h, h_hat, z, mod, sid, sae,
                                               args, align_scale)

                if args.variant == "moe" and args.lambda_router > 0:
                    gate = sae.last_router_gate
                    l_router = router_balance_loss(gate, gmod,
                                                   args.router_target)
                    loss = loss + args.lambda_router * l_router
                    metrics["router"] = l_router.item()
                    with torch.no_grad():
                        for m, name in ((VISION, "vis"), (TEXT, "txt")):
                            if (gmod == m).any():
                                metrics[f"gate_cross_{name}"] = \
                                    gate[gmod == m, 1].mean().item()

                keep = mod != IGNORE
                dead_mask = num_tokens_since_fired > args.dead_feature_window
                l_aux = auxk_loss(sae, h[keep], h_hat[keep], pre_act[keep],
                                  dead_mask, k_aux=args.k_aux)
                loss = loss + args.lambda_aux * l_aux
                metrics["aux"] = l_aux.item()
                metrics["loss"] = loss.item()
                with torch.no_grad():
                    z_keep = z[keep]
                    fired = (z_keep != 0).any(dim=0)
                    num_tokens_since_fired[fired] = 0
                    num_tokens_since_fired[~fired] += z_keep.shape[0]

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(sae.parameters(),
                                                   args.grad_clip)
                lr = get_lr(global_step, args.warmup_steps, args.lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.step()
                sae.normalize_decoder()
                global_step += 1

                running_count += 1
                for k, v in metrics.items():
                    running[k] += v
                if global_step % args.log_interval == 0:
                    for k in running:
                        writer.add_scalar(f"train/{k}",
                                          running[k] / running_count,
                                          global_step)
                    writer.add_scalar("train/lr", lr, global_step)
                    line = (f"  [epoch {epoch + 1} step {global_step}] "
                            f"loss={running['loss'] / running_count:.4f} "
                            f"recon={running['recon'] / running_count:.4f} "
                            f"align={running['align'] / running_count:.4f} ")
                    # A gate stuck at its initial 0.5 or sliding to 0 is
                    # invisible in loss and L0.
                    if "gate_cross_vis" in running:
                        line += (f"gate_cross vis="
                                 f"{running['gate_cross_vis'] / running_count:.3f} "
                                 f"txt="
                                 f"{running.get('gate_cross_txt', 0) / running_count:.3f} ")
                    tqdm.write(line + f"({(time.time() - t0) / 60:.0f}m)")
                    running.clear()
                    running_count = 0
                if args.val_interval and global_step % args.val_interval == 0:
                    log_validation("VAL", global_step)
                if global_step % args.save_interval == 0:
                    save(os.path.join(ckpt_dir, f"step_{global_step:06d}.pt"),
                         epoch)
            del hidden, modality, boundaries
        if val_shards:
            log_validation(f"EPOCH {epoch + 1}", global_step)

    prefetch.shutdown(wait=True)
    final_path = os.path.join(ckpt_dir, "final.pt")
    save(final_path, args.epochs - 1)
    if os.path.getsize(final_path) > 0:
        for f in glob.glob(os.path.join(ckpt_dir, "step_*.pt")):
            os.remove(f)
    writer.close()
    print(f"\nTraining complete: {global_step} steps in "
          f"{(time.time() - t0) / 3600:.1f} h -> {final_path}")


def main():
    p = argparse.ArgumentParser(description="Train an MA-SAE")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--run_name_suffix", default="")

    # Architecture: 30% / 30% / 40% of a 5x dictionary, K = 64.
    p.add_argument("--bank_mult", type=float, nargs=3, default=[1.5, 1.5, 2.0],
                   metavar=("V", "T", "B"),
                   help="Vision/text/cross-modal bank sizes as multiples of d_model")
    p.add_argument("--topk_k", type=int, default=64)
    p.add_argument("--variant", choices=ModalityAwareSAE.VARIANTS, default="topk",
                   help="topk: fixed per-bank budget (paper default). moe: learned "
                        "per-token router between the token's own bank and the "
                        "cross-modal bank")
    p.add_argument("--router_target", type=float, default=0.7,
                   help="moe: target batch-mean gate on the cross-modal bank")
    p.add_argument("--lambda_router", type=float, default=1.0,
                   help="moe: weight of the router balance loss")
    p.add_argument("--router_temp", type=float, default=1.0,
                   help="moe: softmax temperature of the router")

    # Tokens excluded from every loss term.
    p.add_argument("--exclude_prefix", default=True,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--exclude_bridge", default=True,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--exclude_eos", default=True,
                   action=argparse.BooleanOptionalAction)

    # Optimization.
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_samples", type=int, default=32)
    p.add_argument("--val_batch_samples", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    # Barlow Twins alignment on the cross-modal bank.
    p.add_argument("--lambda_bt", type=float, default=5.0)
    p.add_argument("--lambda_bt_off", type=float, default=0.005)
    p.add_argument("--align_warmup_steps", type=int, default=5000)

    # AuxK dead-feature loss.
    p.add_argument("--lambda_aux", type=float, default=1 / 32)
    p.add_argument("--k_aux", type=int, default=2048)
    p.add_argument("--dead_feature_window", type=int, default=10_000_000)

    p.add_argument("--input_norm_shards", type=int, default=8,
                   help="Train shards used to fit the per-modality centering")
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--log_interval", type=int, default=50)
    p.add_argument("--val_interval", type=int, default=500)
    p.add_argument("--save_interval", type=int, default=2000)
    p.add_argument("--num_workers", type=int, default=2)

    train(p.parse_args())


if __name__ == "__main__":
    main()
