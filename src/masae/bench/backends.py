"""Greedy (benchmarks) and sampled (on-policy) generation for LLaVA-1.5 and InternVL3."""

from __future__ import annotations

import json
import os

import torch

from masae.extract.internvl import (
    DEFAULT_SYSTEM_PROMPT as INTERNVL_SYSTEM_PROMPT,
    build_prompt_parts,
    build_transform,
    dynamic_preprocess,
)
from masae.extract.llava import (
    SYSTEM_PROMPT as LLAVA_SYSTEM_PROMPT,
    expand2square,
    load_llava_components,
)

# InternVL runs with one 448px tile and no thumbnail throughout (256 vision
# tokens), matching the activations the InternVL MA-SAE was trained on.
INTERNVL_MAX_TILES = 1
INTERNVL_USE_THUMBNAIL = False


class Backend:
    """One backbone, loaded and ready to answer questions about images."""

    kind: str = "unknown"

    def _prompt_inputs(self, question, pil_image):
        raise NotImplementedError

    def _generate(self, **kwargs):
        raise NotImplementedError

    def _eos_kwargs(self):
        return {}

    @torch.no_grad()
    def generate(self, question, pil_image, max_new_tokens=512,
                 min_new_tokens=None):
        """Greedy decoding, used by every benchmark."""
        inputs_embeds, attention_mask = self._prompt_inputs(question, pil_image)
        gen_kwargs = dict(inputs_embeds=inputs_embeds,
                          attention_mask=attention_mask,
                          max_new_tokens=max_new_tokens, do_sample=False,
                          temperature=1.0, top_p=1.0, use_cache=True,
                          **self._eos_kwargs())
        if min_new_tokens:
            gen_kwargs["min_new_tokens"] = min_new_tokens
        outputs = self._generate(**gen_kwargs)
        return self.tokenizer.decode(outputs[0],
                                     skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_many(self, question, pil_image, n, temperature=1.0,
                      top_p=0.9, max_new_tokens=512, min_new_tokens=None,
                      seed=None):
        """``n`` sampled answers under the benchmark prompt, for on-policy candidates."""
        inputs_embeds, attention_mask = self._prompt_inputs(question, pil_image)
        gen_kwargs = dict(inputs_embeds=inputs_embeds,
                          attention_mask=attention_mask,
                          max_new_tokens=max_new_tokens, do_sample=True,
                          temperature=temperature, top_p=top_p,
                          num_return_sequences=n, use_cache=True,
                          **self._eos_kwargs())
        if min_new_tokens:
            gen_kwargs["min_new_tokens"] = min_new_tokens
        if seed is not None:
            torch.manual_seed(seed)
        outputs = self._generate(**gen_kwargs)
        return [self.tokenizer.decode(o, skip_special_tokens=True).strip()
                for o in outputs]

    def describe(self):
        return {"backend": self.kind}


class LlavaBackend(Backend):
    """LLaVA-1.5 (7B / 13B) with the prompt ``<system> USER: <576 vision>\\n<question> ASSISTANT:``."""

    kind = "llava"

    def __init__(self, model_path, clip_path, device, dtype=torch.float16):
        (self.model, self.vision_tower, self.image_processor,
         self.projector, self.tokenizer, self.cfg) = load_llava_components(
            model_path, clip_path, device, dtype)
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def _vision_features(self, pil_image):
        proc = self.image_processor
        if self.cfg.get("image_aspect_ratio") == "pad":
            pil_image = expand2square(
                pil_image, tuple(int(x * 255) for x in proc.image_mean))
        pixel_values = proc(images=[pil_image],
                            return_tensors="pt")["pixel_values"]
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        outputs = self.vision_tower(pixel_values, output_hidden_states=True)
        features = outputs.hidden_states[self.cfg.get("mm_vision_select_layer", -2)]
        if self.cfg.get("mm_vision_select_feature") == "patch":
            features = features[:, 1:]
        return self.projector(features).squeeze(0)

    def _prompt_inputs(self, question, pil_image):
        vision_feats = self._vision_features(pil_image)
        embed_fn = self.model.model.embed_tokens
        before_ids = self.tokenizer(
            f"{LLAVA_SYSTEM_PROMPT} USER: ", return_tensors="pt",
            add_special_tokens=True).input_ids.to(self.device)
        after_ids = self.tokenizer(
            f"\n{question} ASSISTANT:", return_tensors="pt",
            add_special_tokens=False).input_ids.to(self.device)
        inputs_embeds = torch.cat([
            embed_fn(before_ids).squeeze(0),
            vision_feats,
            embed_fn(after_ids).squeeze(0),
        ], dim=0).unsqueeze(0)
        attention_mask = torch.ones(1, inputs_embeds.shape[1],
                                    device=self.device, dtype=self.dtype)
        return inputs_embeds, attention_mask

    def _eos_kwargs(self):
        return {"pad_token_id": self.tokenizer.eos_token_id}

    def _generate(self, **kwargs):
        return self.model.generate(**kwargs)


class InternVLBackend(Backend):
    """InternVL3-8B, with InternViT features spliced into the ChatML prompt as in ``extract.internvl``."""

    kind = "internvl"

    def __init__(self, model_path, device, dtype=None,
                 max_tiles=INTERNVL_MAX_TILES,
                 use_thumbnail=INTERNVL_USE_THUMBNAIL,
                 system_prompt=INTERNVL_SYSTEM_PROMPT):
        from transformers import AutoModel, AutoTokenizer

        device = torch.device(device)
        if dtype is None:
            dtype = (torch.bfloat16
                     if device.type == "cuda" and torch.cuda.is_bf16_supported()
                     else torch.float16)

        self.model = AutoModel.from_pretrained(
            model_path, torch_dtype=dtype, low_cpu_mem_usage=True,
            trust_remote_code=True).eval().to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False)

        self.device = device
        self.dtype = dtype
        self.max_tiles = max_tiles
        self.use_thumbnail = use_thumbnail
        self.system_prompt = system_prompt
        self.input_size = self.model.config.force_image_size
        self.transform = build_transform(self.input_size)
        self.lm = self.model.language_model
        self.embed_fn = self.lm.get_input_embeddings()

        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.eos_token_id = eos if eos is not None and eos >= 0 \
            else self.tokenizer.eos_token_id

    def describe(self):
        return {
            "backend": self.kind,
            "max_tiles": self.max_tiles,
            "use_thumbnail": self.use_thumbnail,
            "vision_tokens": self.model.num_image_token * self.max_tiles,
        }

    @torch.no_grad()
    def _vision_features(self, pil_image):
        tiles = dynamic_preprocess(
            pil_image, image_size=self.input_size,
            use_thumbnail=self.use_thumbnail, max_num=self.max_tiles)
        pixel_values = torch.stack([self.transform(t) for t in tiles])
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        vit_embeds = self.model.extract_feature(pixel_values)
        return vit_embeds.reshape(-1, vit_embeds.shape[-1])

    @torch.no_grad()
    def _prompt_inputs(self, question, pil_image):
        vision_embeds = self._vision_features(pil_image)
        before, after_prompt, _ = build_prompt_parts(
            question, "", self.system_prompt)

        def embed(text):
            ids = self.tokenizer(text, return_tensors="pt",
                                 add_special_tokens=False).input_ids
            return self.embed_fn(ids.to(self.device)).squeeze(0)

        inputs_embeds = torch.cat([
            embed(before),
            vision_embeds.to(self.dtype),
            embed(after_prompt),
        ], dim=0).unsqueeze(0)
        attention_mask = torch.ones(1, inputs_embeds.shape[1],
                                    device=self.device, dtype=torch.long)
        return inputs_embeds, attention_mask

    def _eos_kwargs(self):
        return {"eos_token_id": self.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id or self.eos_token_id}

    def _generate(self, **kwargs):
        return self.lm.generate(**kwargs)


def detect_kind(model_path):
    """Return ``"llava"`` or ``"internvl"`` from a model directory's ``config.json``."""
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(
            f"No config.json in {model_path}; cannot tell which backbone this is.")
    with open(cfg_path) as f:
        cfg = json.load(f)

    architectures = cfg.get("architectures") or []
    if any("InternVL" in a for a in architectures) or "llm_config" in cfg:
        return "internvl"
    if any("Llava" in a or "Llama" in a for a in architectures):
        return "llava"
    raise ValueError(
        f"Unrecognised architecture in {cfg_path}: {architectures}. Supported "
        f"backbones are LLaVA-1.5 and InternVL3.")


def load_backend(model_path, device, clip_path=None, dtype=torch.float16,
                 **kwargs):
    """Load the generation backend for ``model_path``."""
    kind = detect_kind(model_path)
    print(f"Backbone: {kind}  ({model_path})")

    if kind == "llava":
        if clip_path is None:
            raise ValueError("LLaVA needs --clip_path (CLIP ViT-L/14-336).")
        return LlavaBackend(model_path, clip_path, device, dtype)

    backend = InternVLBackend(model_path, device, **kwargs)
    d = backend.describe()
    print(f"  {d['vision_tokens']} vision tokens/image "
          f"(max_tiles={d['max_tiles']}, thumbnail={d['use_thumbnail']})")
    return backend
