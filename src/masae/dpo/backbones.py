"""Backbone adapters for DPO: load the policy and embed (image, prompt, response) with the benchmark prompt layout."""

from __future__ import annotations

import glob
import json
import os
from contextlib import nullcontext

import torch
import torch.nn as nn
from deepspeed.runtime.zero.partition_parameters import GatheredParameters
from PIL import Image
from transformers import (
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaTokenizer,
)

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

SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def _embed_fn(model):
    """Token embedding layer, looking through a PeftModel wrapper."""
    if hasattr(model, "get_input_embeddings"):
        return model.get_input_embeddings()
    return model.model.embed_tokens


def _gather_ctx(embed_layer):
    """Materialize embedding weights if ZeRO-3 has partitioned them."""
    params = list(embed_layer.parameters())
    if params and hasattr(params[0], "ds_id"):
        return GatheredParameters(params, modifier_rank=None)
    return nullcontext()


def _assemble(embed_layer, device, id_groups, vision_feats, n_response):
    """Concatenate [prefix, vision, suffix] embeddings; returns (embeds, response_mask, ids, n_before)."""
    embeds, all_ids = [], []
    n_before = 0
    seen_vision = False

    with _gather_ctx(embed_layer):
        target_dtype = embed_layer.weight.dtype
        for ids, is_vision in id_groups:
            if is_vision:
                embeds.append(vision_feats.to(target_dtype))
                all_ids.append(torch.full((vision_feats.shape[0],), -1,
                                          device=device, dtype=torch.long))
                seen_vision = True
                continue
            embeds.append(embed_layer(ids).squeeze(0))
            all_ids.append(ids.squeeze(0))
            if not seen_vision:
                n_before += ids.shape[1]

    inputs_embeds = torch.cat(embeds, dim=0).unsqueeze(0)
    all_ids = torch.cat(all_ids)
    seq_len = inputs_embeds.shape[1]
    response_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    response_mask[seq_len - n_response:] = True
    return inputs_embeds, response_mask, all_ids, n_before


def expand2square(pil_img, bg_color):
    w, h = pil_img.size
    if w == h:
        return pil_img
    s = max(w, h)
    out = Image.new(pil_img.mode, (s, s), bg_color)
    out.paste(pil_img, ((s - w) // 2, (s - h) // 2))
    return out


class LlavaDPOBackbone:
    """LLaVA-1.5: ``[BOS] <system> USER: <576 vision>\\n<prompt> ASSISTANT: <response> [EOS]``."""

    kind = "llava"

    def __init__(self, model_path, clip_path, device, dtype=torch.float16,
                 verbose=True, lm_device=None):
        log = print if verbose else (lambda *a, **k: None)
        lm_device = lm_device if lm_device is not None else device

        log("[1/4] Loading LLaMA backbone ...")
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
        for shard in sorted(glob.glob(
                os.path.join(model_path, "pytorch_model*.bin"))):
            log(f"  loading {os.path.basename(shard)} ...")
            state_dict.update(
                torch.load(shard, map_location="cpu", weights_only=False))
        proj_state, llama_state = {}, {}
        for k, v in state_dict.items():
            if "mm_projector" in k:
                proj_state[k.replace("model.mm_projector.", "")] = v
            else:
                llama_state[k] = v
        del state_dict

        lm = LlamaForCausalLM(llama_cfg)
        lm.load_state_dict(llama_state, strict=False)
        self.lm = lm.to(device=lm_device, dtype=dtype)
        del llama_state

        log("[2/4] Loading CLIP vision tower ...")
        self.vision_tower = CLIPVisionModelWithProjection.from_pretrained(
            clip_path, torch_dtype=dtype).to(device).eval()
        self.image_processor = CLIPImageProcessor.from_pretrained(clip_path)

        log("[3/4] Loading mm_projector ...")
        hidden = model_cfg["hidden_size"]
        projector = nn.Sequential(
            nn.Linear(model_cfg.get("mm_hidden_size", 1024), hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        projector.load_state_dict(proj_state)
        self.projector = projector.to(device=device, dtype=dtype).eval()

        log("[4/4] Loading tokenizer ...")
        self.tokenizer = LlamaTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model_cfg = model_cfg
        self.device = device
        self.dtype = dtype
        log("All components loaded.\n")

    def describe(self):
        return {"backend": self.kind}

    def freeze_vision(self):
        for p in self.vision_tower.parameters():
            p.requires_grad = False
        for p in self.projector.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def vision_features(self, pil_image):
        proc = self.image_processor
        if self.model_cfg.get("image_aspect_ratio") == "pad":
            pil_image = expand2square(
                pil_image, tuple(int(x * 255) for x in proc.image_mean))
        pixel_values = proc(images=[pil_image], return_tensors="pt")[
            "pixel_values"].to(device=self.device, dtype=self.dtype)
        outputs = self.vision_tower(pixel_values, output_hidden_states=True)
        features = outputs.hidden_states[
            self.model_cfg.get("mm_vision_select_layer", -2)]
        if self.model_cfg.get("mm_vision_select_feature") == "patch":
            features = features[:, 1:]
        return self.projector(features).squeeze(0)

    def build_input_embeds(self, policy, vision_feats, prompt, response,
                           device, dtype):
        tok = self.tokenizer
        before_ids = tok(f"{SYSTEM_PROMPT} USER: ", return_tensors="pt",
                         add_special_tokens=True).input_ids.to(device)
        after_ids = tok(f"\n{prompt} ASSISTANT:", return_tensors="pt",
                        add_special_tokens=False).input_ids.to(device)
        response_ids = tok(f" {response}", return_tensors="pt",
                           add_special_tokens=False).input_ids.to(device)
        response_ids = torch.cat(
            [response_ids,
             torch.tensor([[tok.eos_token_id]], device=device)], dim=1)
        return _assemble(
            _embed_fn(policy), device,
            [(before_ids, False), (None, True),
             (after_ids, False), (response_ids, False)],
            vision_feats, n_response=response_ids.shape[1])


class InternVLDPOBackbone:
    """InternVL3-8B: only ``language_model`` trains; InternViT and ``mlp1`` stay frozen."""

    kind = "internvl"

    def __init__(self, model_path, device, dtype=None, verbose=True,
                 lm_device=None, max_tiles=INTERNVL_MAX_TILES,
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
            trust_remote_code=True).eval()
        self.vision_model = model.vision_model.to(device).eval()
        self.mlp1 = model.mlp1.to(device).eval()
        self.lm = model.language_model.to(
            lm_device if lm_device is not None else device)

        log("[2/2] Loading tokenizer ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False)

        self.wrapper = model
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

    def describe(self):
        return {
            "backend": self.kind,
            "max_tiles": self.max_tiles,
            "use_thumbnail": self.use_thumbnail,
            "vision_tokens": self.num_image_token * self.max_tiles,
        }

    def freeze_vision(self):
        for p in self.vision_model.parameters():
            p.requires_grad = False
        for p in self.mlp1.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def vision_features(self, pil_image):
        tiles = internvl_tiles(pil_image, image_size=self.input_size,
                               use_thumbnail=self.use_thumbnail,
                               max_num=self.max_tiles)
        pixel_values = torch.stack([self.transform(t) for t in tiles]).to(
            device=self.device, dtype=self.dtype)
        vit_embeds = self.wrapper.extract_feature(pixel_values)
        return vit_embeds.reshape(-1, vit_embeds.shape[-1])

    def build_input_embeds(self, policy, vision_feats, prompt, response,
                           device, dtype):
        before, after, response_str = internvl_prompt_parts(
            prompt, response, self.system_prompt)

        def ids(text):
            return self.tokenizer(text, return_tensors="pt",
                                  add_special_tokens=False).input_ids.to(device)

        response_ids = ids(response_str)  # already ends in <|im_end|>
        return _assemble(
            _embed_fn(policy), device,
            [(ids(before), False), (None, True),
             (ids(after), False), (response_ids, False)],
            vision_feats, n_response=response_ids.shape[1])


def load_dpo_backbone(model_path, device, clip_path=None,
                      dtype=torch.float16, verbose=True, lm_device=None,
                      **kwargs):
    """Load the LLaVA or InternVL policy backbone for ``model_path``."""
    kind = detect_kind(model_path)
    if verbose:
        print(f"Backbone: {kind}  ({model_path})")

    if kind == "llava":
        if clip_path is None:
            raise ValueError("LLaVA needs --clip_path (CLIP ViT-L/14-336).")
        return LlavaDPOBackbone(model_path, clip_path, device, dtype,
                                verbose=verbose, lm_device=lm_device)
    return InternVLDPOBackbone(
        model_path, device, verbose=verbose, lm_device=lm_device, **kwargs)
