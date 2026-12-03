"""Backbone adapters for scoring: hidden states at the SAE layer, framed exactly as in Stage 1 extraction."""

from __future__ import annotations

import torch

from masae.bench.backends import (
    INTERNVL_MAX_TILES,
    INTERNVL_USE_THUMBNAIL,
    detect_kind,
)
from masae.extract.internvl import (
    DEFAULT_SYSTEM_PROMPT as INTERNVL_SYSTEM_PROMPT,
    build_prompt_parts as internvl_prompt_parts,
    build_transform as internvl_transform,
    dynamic_preprocess as internvl_tiles,
)


def internvl_token_layout(tokenizer, prompt, response, system_prompt,
                          n_vision, device=None):
    """Tokenize the InternVL ChatML sequence around a vision block of ``n_vision`` rows."""
    before, after, response_str = internvl_prompt_parts(
        prompt, response, system_prompt)

    def ids(text):
        out = tokenizer(text, return_tensors="pt",
                        add_special_tokens=False).input_ids
        return out.to(device) if device is not None else out

    before_ids, after_ids = ids(before), ids(after)
    response_ids = ids(response_str)

    n_before = before_ids.shape[1]
    response_start = n_before + n_vision + after_ids.shape[1]
    positions = {
        "vision_start": n_before,
        "vision_end": n_before + n_vision,
        "response_start": response_start,
        "response_end": response_start + response_ids.shape[1],
    }
    return before_ids, after_ids, response_ids, positions


class LlavaScoringBackbone:
    """LLaVA-1.5 (7B / 13B), delegating to ``dpo.grounding``."""

    kind = "llava"

    def __init__(self, model_path, clip_path, device, dtype=torch.float16,
                 verbose=True):
        from masae.extract.llava import load_llava_components

        if verbose:
            print("Loading LLaVA components...")
        (self.lm, self.vision_tower, self.image_processor, self.projector,
         self.tokenizer, self.model_cfg) = load_llava_components(
            model_path, clip_path, device, dtype)
        self.device = device
        self.dtype = dtype

    def vision_features(self, pil_image):
        from masae.dpo.grounding import get_vision_features

        return get_vision_features(
            pil_image, self.image_processor, self.vision_tower,
            self.projector, self.model_cfg, self.device, self.dtype)

    def hidden_states(self, prompt, response, vision_feats, layer):
        from masae.dpo.grounding import extract_hidden_states

        return extract_hidden_states(
            prompt, response, vision_feats, self.lm,
            self.tokenizer, self.device, self.dtype, layer)


class InternVLScoringBackbone:
    """InternVL3-8B, with vision embeddings spliced into ``inputs_embeds`` as in ``extract.internvl``."""

    kind = "internvl"

    def __init__(self, model_path, device, dtype=None, verbose=True,
                 max_tiles=INTERNVL_MAX_TILES,
                 use_thumbnail=INTERNVL_USE_THUMBNAIL,
                 system_prompt=INTERNVL_SYSTEM_PROMPT):
        from transformers import AutoModel, AutoTokenizer

        log = print if verbose else (lambda *a, **k: None)
        if dtype is None:
            dtype = (torch.bfloat16
                     if device.type == "cuda" and torch.cuda.is_bf16_supported()
                     else torch.float16)

        log("[1/2] Loading InternVL3 (trust_remote_code) ...")
        model = AutoModel.from_pretrained(
            model_path, torch_dtype=dtype, low_cpu_mem_usage=True,
            trust_remote_code=True).eval().to(device)

        log("[2/2] Loading tokenizer ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False)

        self.wrapper = model
        self.lm = getattr(model.language_model, "model", model.language_model)
        self.embed_fn = model.language_model.get_input_embeddings()
        self.model_cfg = model.config
        self.device = device
        self.dtype = dtype
        self.max_tiles = max_tiles
        self.use_thumbnail = use_thumbnail
        self.system_prompt = system_prompt
        self.input_size = model.config.force_image_size
        self.transform = internvl_transform(self.input_size)
        self.num_image_token = model.num_image_token
        log(f"  {self.num_image_token * max_tiles} vision tokens/image "
            f"(max_tiles={max_tiles}, thumbnail={use_thumbnail})\n")

    @torch.no_grad()
    def vision_features(self, pil_image):
        tiles = internvl_tiles(pil_image, image_size=self.input_size,
                               use_thumbnail=self.use_thumbnail,
                               max_num=self.max_tiles)
        pixel_values = torch.stack([self.transform(t) for t in tiles]).to(
            device=self.device, dtype=self.dtype)
        vit_embeds = self.wrapper.extract_feature(pixel_values)
        return vit_embeds.reshape(-1, vit_embeds.shape[-1])

    @torch.no_grad()
    def hidden_states(self, prompt, response, vision_feats, layer):
        before_ids, after_ids, response_ids, positions = internvl_token_layout(
            self.tokenizer, prompt, response, self.system_prompt,
            n_vision=vision_feats.shape[0], device=self.device)

        before_emb = self.embed_fn(before_ids).squeeze(0)
        after_emb = self.embed_fn(after_ids).squeeze(0)
        response_emb = self.embed_fn(response_ids).squeeze(0)
        inputs_embeds = torch.cat(
            [before_emb, vision_feats.to(before_emb.dtype),
             after_emb, response_emb], dim=0).unsqueeze(0)

        seq_len = inputs_embeds.shape[1]
        out = self.lm(
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones(1, seq_len, device=self.device,
                                      dtype=torch.long),
            output_hidden_states=True,
            use_cache=False,
        )
        hs = out.hidden_states[layer + 1].squeeze(0).float()

        modality = torch.zeros(seq_len, dtype=torch.uint8)
        modality[positions["vision_start"]:positions["vision_end"]] = 1
        return hs, modality, positions


def load_scoring_backbone(model_path, device, clip_path=None,
                          dtype=torch.float16, verbose=True,
                          max_tiles=INTERNVL_MAX_TILES,
                          use_thumbnail=INTERNVL_USE_THUMBNAIL, **kwargs):
    """Load the LLaVA or InternVL scoring backbone for ``model_path``."""
    kind = detect_kind(model_path)
    if verbose:
        print(f"Backbone: {kind}  ({model_path})")

    if kind == "llava":
        if clip_path is None:
            raise ValueError("LLaVA needs --clip_path (CLIP ViT-L/14-336).")
        return LlavaScoringBackbone(model_path, clip_path, device, dtype,
                                    verbose=verbose)
    return InternVLScoringBackbone(model_path, device, verbose=verbose,
                                   max_tiles=max_tiles,
                                   use_thumbnail=use_thumbnail, **kwargs)
