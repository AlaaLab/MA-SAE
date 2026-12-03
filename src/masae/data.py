"""Activation shards (hidden_states, modality_mask, sample_boundaries, sample_meta) and token-modality labels."""

from __future__ import annotations

import glob
import os
import random

import torch

TEXT = 0
VISION = 1
IGNORE = 2

# LLaVA-1.5 token ids for "ASSISTANT:", a fallback when ``caption_start`` is absent.
ASSISTANT_PATTERN = [319, 1799, 9047, 13566, 29901]


class ShardedActivationDataset:
    """Lazily loads sharded ``.pt`` activation files one at a time."""

    def __init__(self, data_dir, layer):
        layer_dir = os.path.join(str(data_dir), f"layer_{layer:02d}")
        self.layer_dir = layer_dir
        self.shard_files = sorted(glob.glob(
            os.path.join(layer_dir, "shard_*.pt")))
        if not self.shard_files:
            raise FileNotFoundError(f"No shards in {layer_dir}")

    def __len__(self):
        return len(self.shard_files)

    def load_shard(self, path, device="cpu"):
        data = torch.load(path, map_location=device, weights_only=False)
        return (data["hidden_states"],
                data["modality_mask"],
                data["sample_boundaries"],
                data.get("sample_meta", []))


def get_caption_start(sample_entry, post_vision):
    """First response-token position for one sample, or None."""
    caption_start = sample_entry.get("caption_start")
    if isinstance(caption_start, int) and caption_start >= post_vision:
        return caption_start

    tids = sample_entry.get("token_ids", [])
    plen = len(ASSISTANT_PATTERN)
    for j in range(post_vision, len(tids) - plen + 1):
        if tids[j:j + plen] == ASSISTANT_PATTERN:
            return j + plen
    return None


def apply_token_exclusions(modality, boundaries, sample_meta,
                           exclude_prefix=True, exclude_bridge=True,
                           exclude_eos=True):
    """Relabel prompt prefix, prompt-to-response bridge and EOS tokens as IGNORE, in place."""
    n_samples = len(boundaries) - 1
    for i in range(n_samples):
        s = int(boundaries[i])
        e = int(boundaries[i + 1])
        if s >= e:
            continue
        m = modality[s:e]
        vis_positions = (m == VISION).nonzero(as_tuple=True)[0]
        if len(vis_positions) == 0:
            continue

        if exclude_prefix:
            first_vis = vis_positions[0].item()
            if first_vis > 0:
                modality[s:s + first_vis] = IGNORE

        if exclude_bridge and i < len(sample_meta):
            post_vision = vis_positions[-1].item() + 1
            caption_start = get_caption_start(sample_meta[i], post_vision)
            if caption_start is not None and caption_start > post_vision:
                modality[s + post_vision:s + caption_start] = IGNORE

        if exclude_eos:
            modality[e - 1] = IGNORE


def split_shard_indices(n_shards, val_fraction, seed=42):
    """Split shard indices into (train, val) lists with a seeded shuffle."""
    order = list(range(n_shards))
    random.Random(seed).shuffle(order)

    if n_shards <= 1 or val_fraction <= 0:
        n_val = 0
    else:
        n_val = min(max(1, int(n_shards * val_fraction)), n_shards - 1)

    val = set(order[:n_val])
    return [i for i in range(n_shards) if i not in val], sorted(val)


def iter_sample_batches(hidden, modality, boundaries, batch_samples, device,
                        return_sample_indices=False, shuffle=True):
    """Yield batches of whole samples from one shard."""
    n_samples = len(boundaries) - 1
    indices = list(range(n_samples))
    if shuffle:
        random.shuffle(indices)

    for start in range(0, n_samples, batch_samples):
        sel = indices[start:start + batch_samples]

        h_parts, m_parts, sid_parts = [], [], []
        for local_id, idx in enumerate(sel):
            s, e = int(boundaries[idx]), int(boundaries[idx + 1])
            h_parts.append(hidden[s:e])
            m_parts.append(modality[s:e].clone())
            sid_parts.append(torch.full((e - s,), local_id, dtype=torch.long))

        h = torch.cat(h_parts).to(device=device, dtype=torch.float32)
        mod = torch.cat(m_parts).to(device=device)
        sid = torch.cat(sid_parts).to(device=device)
        if return_sample_indices:
            yield h, mod, sid, sel
        else:
            yield h, mod, sid
