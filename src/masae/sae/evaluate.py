#!/usr/bin/env python3
"""Evaluate a trained MA-SAE on held-out shards: reconstruction and cross-modal feature quality.

Usage:
    python -m masae.sae.evaluate \\
        --checkpoint "$SAE_CKPT_DIR/<run>/final.pt" \\
        --data_dir   "$ACTIVATIONS_DIR/llava-1.5-7b__llava-instruct" \\
        --layer 16 --output "$SAE_EVAL_DIR/<run>.json"
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from masae.data import (
    IGNORE,
    TEXT,
    VISION,
    ShardedActivationDataset,
    apply_token_exclusions,
    iter_sample_batches,
    split_shard_indices,
)
from masae.paths import clip_cache_path
from masae.sae.inputnorm import InputNorm
from masae.sae.model import ModalityAwareSAE
from masae.sae.scoring import (
    aggregate_mms_scores,
    compute_intra_inter_scores,
    compute_mms_scores,
    coverage_check,
    load_clip_cache,
)


def load_sae(checkpoint_path, device):
    """Rebuild an MA-SAE from a training checkpoint; returns (sae, cfg, step, input_norm)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    sae = ModalityAwareSAE.from_config(cfg)
    sae.load_state_dict(ckpt["model"])
    return (sae.to(device).eval(), cfg, ckpt.get("global_step"),
            InputNorm.from_state_dict(ckpt.get("input_norm")))


def select_shards(dataset, args):
    """Held-out shards by default, matching the training split."""
    n = len(dataset)
    if args.split == "all":
        chosen = list(range(n))
    else:
        train_idx, val_idx = split_shard_indices(n, args.val_fraction,
                                                 seed=args.seed)
        chosen = list(val_idx) if args.split == "val" else list(train_idx)
    if args.max_shards and 0 < args.max_shards < len(chosen):
        chosen = sorted(random.Random(args.seed).sample(chosen, args.max_shards))
    print(f"  evaluating {len(chosen)} of {n} shards (split={args.split})")
    return [dataset.shard_files[i] for i in chosen]


@torch.no_grad()
def evaluate(sae, cfg, dataset, args, device, in_norm):
    d = sae.d_model
    sse = {"all": 0.0, VISION: 0.0, TEXT: 0.0}
    n_tok = {"all": 0, VISION: 0, TEXT: 0}
    h_sum = torch.zeros(d, device=device, dtype=torch.float64)
    h_sq = torch.zeros(d, device=device, dtype=torch.float64)
    act_vis = torch.zeros(sae.k_total, device=device, dtype=torch.float64)
    act_txt = torch.zeros(sae.k_total, device=device, dtype=torch.float64)
    l0_sum = 0.0

    # Per-sample cross-modal codes, mean-pooled separately over vision and text.
    mean_v, mean_t, mean_gid = [], [], []

    for path in tqdm(select_shards(dataset, args), desc="shards", unit="shard"):
        hidden, modality, boundaries, sample_meta = dataset.load_shard(path)
        apply_token_exclusions(
            modality, boundaries, sample_meta,
            exclude_prefix=cfg.get("exclude_prefix", True),
            exclude_bridge=cfg.get("exclude_bridge", True),
            exclude_eos=cfg.get("exclude_eos", True))

        for h, mod, sid, batch_sel in iter_sample_batches(
                hidden, modality, boundaries, args.batch_samples, device,
                return_sample_indices=True, shuffle=False):
            mod_gate = mod.clone()
            mod_gate[mod == IGNORE] = TEXT
            h_hat, z, _ = sae(in_norm.apply(h, mod), mod_gate)
            h_hat = in_norm.invert(h_hat, mod)

            keep = mod != IGNORE
            if not keep.any():
                continue
            h_k, z_k, mod_k = h[keep], z[keep], mod[keep]
            err = (h_k - h_hat[keep]).pow(2)
            sse["all"] += err.sum().item()
            n_tok["all"] += h_k.shape[0]
            h_sum += h_k.sum(dim=0).double()
            h_sq += h_k.pow(2).sum(dim=0).double()
            for m in (VISION, TEXT):
                sel = mod_k == m
                if sel.any():
                    sse[m] += err[sel].sum().item()
                    n_tok[m] += int(sel.sum().item())

            active = z_k != 0
            act_vis += active[mod_k == VISION].sum(dim=0).double()
            act_txt += active[mod_k == TEXT].sum(dim=0).double()
            l0_sum += active.sum(dim=-1).float().sum().item()

            z_bind = z_k[:, sae.binding_slice]
            sid_k = sid[keep]
            for local in sid_k.unique():
                s = sid_k == local
                v, t = s & (mod_k == VISION), s & (mod_k == TEXT)
                if v.any() and t.any():
                    mean_v.append(z_bind[v].mean(dim=0).cpu())
                    mean_t.append(z_bind[t].mean(dim=0).cpu())
                    pos = batch_sel[int(local)]
                    mean_gid.append(sample_meta[pos].get("global_idx")
                                    if pos < len(sample_meta) else None)
        del hidden, modality, boundaries, sample_meta

    if n_tok["all"] == 0:
        raise RuntimeError("No non-ignored tokens found; check exclusions.")

    total = n_tok["all"]
    sst = (h_sq - h_sum.pow(2) / total).sum().item()
    live_v, live_t = act_vis > 0, act_txt > 0
    results = {
        "n_tokens": total,
        "mse": sse["all"] / (total * d),
        "mse_vision": sse[VISION] / max(n_tok[VISION] * d, 1),
        "mse_text": sse[TEXT] / max(n_tok[TEXT] * d, 1),
        "explained_var": 1.0 - sse["all"] / max(sst, 1e-8),
        "l0_mean": l0_sum / total,
        "dead_features": int((~live_v & ~live_t).sum().item()),
        # Fraction of the full dictionary active in both modalities.
        "coverage": float((live_v & live_t).sum().item()) / sae.k_total,
    }
    results.update(score_features(mean_v, mean_t, mean_gid, args))
    return results


def score_features(mean_v, mean_t, mean_gid, args):
    """Intra/Inter-Similarity and MMS of the cross-modal bank against the eval CLIP."""
    cache = (Path(args.clip_cache) if args.clip_cache
             else clip_cache_path(args.corpus, "eval"))
    if not os.path.exists(cache):
        print(f"WARNING: no CLIP cache at {cache}; skipping feature scoring. "
              f"Build it with scripts/extract/clip_cache.sh")
        return {"feature_scoring_skipped": f"no cache at {cache}"}

    gids = [g for g in mean_gid if g is not None]
    if not gids:
        return {"feature_scoring_skipped": "no global_idx in sample_meta"}
    idx = list(range(len(mean_v)))
    if len(idx) > args.score_max_samples:
        idx = sorted(random.Random(args.seed).sample(idx, args.score_max_samples))
    clip_vis, clip_txt = load_clip_cache(str(cache), gids)
    coverage_check("clip-eval", clip_vis, gids, str(cache))

    feat_vis, feat_txt = defaultdict(list), defaultdict(list)
    for i in idx:
        gid = mean_gid[i]
        if gid is None:
            continue
        for vec, dest in ((mean_v[i], feat_vis), (mean_t[i], feat_txt)):
            nz = vec.nonzero(as_tuple=True)[0]
            for fi, val in zip(nz.tolist(), vec[nz].tolist()):
                dest[int(fi)].append((gid, float(val)))
    records = {f: {"vis": feat_vis.get(f, []), "txt": feat_txt.get(f, [])}
               for f in set(feat_vis) | set(feat_txt)}
    n_dict = int(mean_v[0].numel()) if mean_v else 0

    intra_scores, inter = compute_intra_inter_scores(
        records, clip_vis, clip_txt, top_k=args.score_top_k)
    intra = [v["intra"] for v in intra_scores.values() if not np.isnan(v["intra"])]

    mms = compute_mms_scores(records, clip_vis, clip_txt,
                             max_per_modality=args.mms_max_per_modality)
    out = aggregate_mms_scores(mms, n_dict,
                               max_per_modality=args.mms_max_per_modality)
    # Matched MMS: mean MMS(v,t) over the n features with the most co-activation.
    ranked = sorted(mms.values(), key=lambda v: -v["coact"])[:args.matched_n]
    out.update({
        "intra_mean": float(np.mean(intra)) if intra else None,
        "inter": float(inter) if inter == inter else None,
        "n_features_intra": len(intra),
        "mms_vt_matched": (float(np.mean([v["mms_vt"] for v in ranked]))
                           if ranked else None),
        "matched_n": args.matched_n,
        "n_samples_scored": len(idx),
    })
    return out


def main():
    p = argparse.ArgumentParser(description="Evaluate a trained MA-SAE")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--batch_samples", type=int, default=16)
    p.add_argument("--split", choices=["all", "train", "val"], default="val")
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--max_shards", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--corpus", default="llava-instruct")
    p.add_argument("--clip_cache", default=None)
    p.add_argument("--score_top_k", type=int, default=50,
                   help="Top-activating samples per modality for Intra/Inter-Similarity")
    p.add_argument("--score_max_samples", type=int, default=5000)
    p.add_argument("--mms_max_per_modality", type=int, default=128)
    p.add_argument("--matched_n", type=int, default=None,
                   help="Feature budget for matched MMS (default: the cross-modal bank size)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sae, cfg, step, in_norm = load_sae(args.checkpoint, device)
    print(f"Loaded {args.checkpoint} (step {step}, k_total={sae.k_total})")
    if args.matched_n is None:
        args.matched_n = sae.k_binding
    dataset = ShardedActivationDataset(args.data_dir, args.layer)

    results = evaluate(sae, cfg, dataset, args, device, in_norm)
    results["_meta"] = {"checkpoint": str(args.checkpoint),
                        "layer": args.layer, "split": args.split,
                        "global_step": step}

    out_path = Path(args.output) if args.output else (
        Path(args.checkpoint).parent / "eval.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"ExpVar {results['explained_var']:.4f}  L0 {results['l0_mean']:.1f}  "
          f"dead {results['dead_features']}  coverage {results['coverage']:.3f}")
    if results.get("mms_vt_mean_dict") is not None:
        print(f"MMS v-t {results['mms_vt_mean_dict']:.4f}  "
              f"v-v {results['mms_vv_mean_dict']:.4f}  "
              f"t-t {results['mms_tt_mean_dict']:.4f}  "
              f"bimodal v-t {results['mms_vt_mean_bimodal']:.4f}  "
              f"matched v-t {results['mms_vt_matched']:.4f}")
    if results.get("intra_mean") is not None:
        print(f"Intra {results['intra_mean']:.4f}  Inter {results['inter']:.4f}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
