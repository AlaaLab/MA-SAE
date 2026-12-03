"""CLIP-based feature scoring: Intra/Inter-Similarity and multimodal monosemanticity (MMS)."""

import os

import torch
import torch.nn.functional as F
from tqdm import tqdm


def load_clip_cache(cache_path, requested_ids):
    """Load precomputed CLIP embeddings as ``(vis, txt)`` dicts keyed by global index."""
    if not cache_path or not os.path.exists(cache_path):
        return None, None

    print(f"Loading CLIP cache from {cache_path} ...")
    data = torch.load(cache_path, map_location="cpu", weights_only=False)
    vis_all = data["vis_emb"].float()
    txt_all = data["txt_emb"].float()
    valid = data["valid_mask"]

    vis = {i: vis_all[i] for i in requested_ids
           if i < len(valid) and valid[i]}
    txt = {i: txt_all[i] for i in requested_ids
           if i < len(valid) and valid[i]}
    del data, vis_all, txt_all
    print(f"  usable embeddings for {len(vis)} samples")
    return vis, txt


def coverage_check(label, lookup, requested_ids, cache_path):
    """Warn when the CLIP cache misses many of the requested samples."""
    if not requested_ids:
        return
    missing = sum(1 for gid in requested_ids if gid not in lookup)
    pct = 100.0 * missing / max(len(requested_ids), 1)
    msg = (f"  [{label}] {len(lookup)} hit / {len(requested_ids)} requested "
           f"({pct:.1f}% missing)  cache={cache_path}")
    if pct > 25.0:
        print(f"  WARNING: {msg}")
        print("  WARNING: most global_idx are missing from this cache; was it "
              "built from the same corpus JSON as the shards?")
    else:
        print(msg)


def compute_intra_inter_scores(feature_records, clip_vis_emb, clip_txt_emb,
                               top_k=50):
    """Per-feature Intra-Similarity and the dictionary-level Inter-Similarity."""
    results = {}
    v_means_list = []
    t_means_list = []

    for fid in tqdm(sorted(feature_records.keys()),
                    desc="Computing intra/inter scores"):
        recs = feature_records[fid]
        vis_data = sorted(((g, a) for g, a in recs["vis"] if g in clip_vis_emb),
                          key=lambda x: -x[1])[:top_k]
        txt_data = sorted(((g, a) for g, a in recs["txt"] if g in clip_txt_emb),
                          key=lambda x: -x[1])[:top_k]

        entry = {"n_vis": len(vis_data), "n_txt": len(txt_data)}
        if vis_data and txt_data:
            V = torch.stack([clip_vis_emb[gid] for gid, _ in vis_data])
            T = torch.stack([clip_txt_emb[gid] for gid, _ in txt_data])
            v_mean = F.normalize(V.mean(dim=0, keepdim=True), dim=-1)
            t_mean = F.normalize(T.mean(dim=0, keepdim=True), dim=-1)
            entry["intra"] = (v_mean @ t_mean.T).item()
            v_means_list.append(v_mean.squeeze(0))
            t_means_list.append(t_mean.squeeze(0))
        else:
            entry["intra"] = float("nan")
        results[fid] = entry

    inter_sim = float("nan")
    n = len(v_means_list)
    if n >= 2:
        sim = torch.stack(v_means_list) @ torch.stack(t_means_list).T
        mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)
        inter_sim = sim[mask].mean().item()

    return results, inter_sim


def aggregate_mms_scores(scores, n_dict, max_per_modality=None):
    """Average per-feature MMS over active features, the full bank, and bimodal features."""
    if not scores:
        return {}

    out = {"mms_max_per_modality": max_per_modality,
           "mms_n_features_active": len(scores),
           "mms_n_features_dict": n_dict}
    for key in ("mms_vt", "mms_vv", "mms_tt"):
        vals = [v[key] for v in scores.values()]
        out[f"{key}_mean_active"] = float(sum(vals) / len(vals))
        out[f"{key}_median_active"] = float(
            torch.tensor(vals, dtype=torch.float64).median())
        out[f"{key}_mean_dict"] = (float(sum(vals) / n_dict)
                                   if n_dict else None)

    bi = [v["mms_vt"] for v in scores.values()
          if v["n_vis"] > 0 and v["n_txt"] > 0]
    out["mms_frac_bimodal_active"] = len(bi) / len(scores)
    out["mms_frac_bimodal_dict"] = len(bi) / n_dict if n_dict else None
    out["mms_vt_mean_bimodal"] = float(sum(bi) / len(bi)) if bi else None
    out["mms_n_features_bimodal"] = len(bi)
    return out


def _mms_pair(emb_a, acts_a, emb_b, acts_b, same_modality):
    """Co-activation-weighted mean pairwise cosine similarity for one modality pair."""
    A = torch.outer(acts_a, acts_b).abs()
    if same_modality:
        A = A.clone()
        A.fill_diagonal_(0.0)
    total = A.sum()
    if total <= 0:
        return 0.0
    return float(((A / total) * (emb_a @ emb_b.T)).sum())


def compute_mms_scores(feature_records, clip_vis_emb, clip_txt_emb,
                       max_per_modality=128):
    """Per-feature MMS(v,t), MMS(v,v) and MMS(t,t) over each feature's strongest activations."""
    results = {}

    for fid in tqdm(sorted(feature_records.keys()), desc="Computing MMS"):
        recs = feature_records[fid]
        vis_data = sorted(((g, a) for g, a in recs["vis"] if g in clip_vis_emb),
                          key=lambda x: -x[1])[:max_per_modality]
        txt_data = sorted(((g, a) for g, a in recs["txt"] if g in clip_txt_emb),
                          key=lambda x: -x[1])[:max_per_modality]

        entry = {"n_vis": len(vis_data), "n_txt": len(txt_data),
                 "mms_vt": 0.0, "mms_vv": 0.0, "mms_tt": 0.0,
                 "coact": (sum(a for _, a in vis_data)
                           * sum(a for _, a in txt_data))}

        V = T = a_v = a_t = None
        if vis_data:
            V = F.normalize(
                torch.stack([clip_vis_emb[g] for g, _ in vis_data]).float(),
                dim=-1)
            a_v = torch.tensor([a for _, a in vis_data], dtype=torch.float32)
        if txt_data:
            T = F.normalize(
                torch.stack([clip_txt_emb[g] for g, _ in txt_data]).float(),
                dim=-1)
            a_t = torch.tensor([a for _, a in txt_data], dtype=torch.float32)

        if V is not None and T is not None:
            entry["mms_vt"] = _mms_pair(V, a_v, T, a_t, False)
        if V is not None and len(vis_data) >= 2:
            entry["mms_vv"] = _mms_pair(V, a_v, V, a_v, True)
        if T is not None and len(txt_data) >= 2:
            entry["mms_tt"] = _mms_pair(T, a_t, T, a_t, True)
        results[fid] = entry

    return results
