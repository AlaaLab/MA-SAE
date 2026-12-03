"""SAE grounding score: overlap of cross-modal features active on the image and on the response."""

import torch

from masae.extract.llava import (
    NUM_VISION_TOKENS,
    SYSTEM_PROMPT,
    expand2square,
)
from masae.sae.inputnorm import InputNorm
from masae.sae.model import ModalityAwareSAE


def get_vision_features(pil_image, image_processor, vision_tower,
                        projector, model_cfg, device, dtype):
    """Project one PIL image into LLaVA's (576, d) vision-token embeddings."""
    bg = tuple(int(x * 255) for x in image_processor.image_mean)
    if model_cfg.get("image_aspect_ratio") == "pad":
        pil_image = expand2square(pil_image, bg)
    pixel_values = image_processor(
        images=[pil_image], return_tensors="pt"
    )["pixel_values"].to(device=device, dtype=dtype)
    outputs = vision_tower(pixel_values, output_hidden_states=True)
    features = outputs.hidden_states[model_cfg.get("mm_vision_select_layer", -2)]
    if model_cfg.get("mm_vision_select_feature") == "patch":
        features = features[:, 1:]
    return projector(features).squeeze(0)


@torch.no_grad()
def extract_hidden_states(prompt, response, vision_feats, llama_model,
                          tokenizer, device, dtype, layer):
    """Run LLaVA on [system, image, prompt, response] and return (hidden, modality, positions)."""
    embed_fn = llama_model.model.embed_tokens

    before_ids = tokenizer(f"{SYSTEM_PROMPT} USER: ", return_tensors="pt",
                           add_special_tokens=True).input_ids.to(device)
    prompt_ids = tokenizer(f"\n{prompt} ASSISTANT:", return_tensors="pt",
                           add_special_tokens=False).input_ids.to(device)
    response_ids = tokenizer(f" {response}</s>", return_tensors="pt",
                             add_special_tokens=False).input_ids.to(device)

    before_emb = embed_fn(before_ids).squeeze(0)
    prompt_emb = embed_fn(prompt_ids).squeeze(0)
    response_emb = embed_fn(response_ids).squeeze(0)
    inputs_embeds = torch.cat(
        [before_emb, vision_feats, prompt_emb, response_emb], dim=0
    ).unsqueeze(0)

    seq_len = inputs_embeds.shape[1]
    n_before = before_emb.shape[0]
    response_start = n_before + NUM_VISION_TOKENS + prompt_emb.shape[0]
    positions = {
        "vision_start": n_before,
        "vision_end": n_before + NUM_VISION_TOKENS,
        "response_start": response_start,
        "response_end": response_start + response_emb.shape[0],
    }

    out = llama_model(
        inputs_embeds=inputs_embeds,
        attention_mask=torch.ones(1, seq_len, device=device, dtype=dtype),
        output_hidden_states=True,
        use_cache=False,
    )
    hs = out.hidden_states[layer + 1].squeeze(0).float()

    modality = torch.zeros(seq_len, dtype=torch.uint8)
    modality[positions["vision_start"]:positions["vision_end"]] = 1
    return hs, modality, positions


def _overlap_frac(z_bind_vision, z_bind_text):
    """|S_V ∩ S_T| / |S_T| over cross-modal features active on vision and on response tokens."""
    active_v = z_bind_vision.mean(dim=0) > 0
    active_t = z_bind_text.mean(dim=0) > 0
    shared = (active_v & active_t).sum().item()
    n_t = active_t.sum().item()
    return {
        "overlap_frac": shared / n_t if n_t > 0 else 0.0,
        "n_vision": active_v.sum().item(),
        "n_text": n_t,
        "n_shared": shared,
    }


@torch.no_grad()
def compute_grounding_scores(hs, modality, sae, device, positions, in_norm):
    """Encode hidden states with the frozen MA-SAE and score the response against the image."""
    mod = modality.to(device)
    _, z, _ = sae(in_norm.apply(hs.to(device), mod), mod)
    z_bind = z[:, sae.binding_slice]
    z_vision = z_bind[positions["vision_start"]:positions["vision_end"]]
    z_response = z_bind[positions["response_start"]:positions["response_end"]]
    return {"response": _overlap_frac(z_vision, z_response)}


def load_sae(checkpoint_path, device, d_model=4096, expect_layer=None):
    """Load a trained MA-SAE and its input centering; refuses a checkpoint trained on another layer."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})

    ckpt_layer = cfg.get("layer")
    if expect_layer is not None and ckpt_layer is not None \
            and int(ckpt_layer) != int(expect_layer):
        raise ValueError(
            f"SAE/layer mismatch: {checkpoint_path} was trained on layer "
            f"{ckpt_layer}, but scoring was asked for layer {expect_layer}. "
            f"Pass --layer {ckpt_layer}.")

    sae = ModalityAwareSAE.from_config(cfg, d_model).to(device).eval()
    sae.load_state_dict(ckpt["model"])
    print(f"Loaded SAE: V={sae.k_visual}, T={sae.k_text}, "
          f"B={sae.k_binding}, topk={sae.topk_k}, variant={sae.variant}")

    in_norm = InputNorm.from_state_dict(ckpt.get("input_norm"))
    print(f"  {in_norm.describe()}")
    return sae, in_norm


def truncate_response(text, tokenizer, max_len):
    """Truncate a response to ``max_len`` tokens, matching DPO training."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if len(ids) > max_len:
        text = tokenizer.decode(ids[:max_len], skip_special_tokens=True)
    return text
