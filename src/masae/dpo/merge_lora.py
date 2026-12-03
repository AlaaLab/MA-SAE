"""Merge a LoRA adapter into its base LLaVA-1.5 or InternVL3 model as a standalone directory.

Usage:
    python -m masae.dpo.merge_lora \\
        --base_model  "$LLAVA_7B_PATH" \\
        --adapter_dir "$DPO_CKPT_DIR/<run>/epoch_3/lora_adapter" \\
        --output_dir  "$MERGED_MODEL_DIR/dpo_<run>_epoch_3"
"""

import argparse
import glob
import json
import os
import shutil

import torch
from transformers import LlamaForCausalLM, LlamaConfig, LlamaTokenizer
from peft import PeftModel

from masae.bench.backends import detect_kind


def merge_llava(args):
    with open(os.path.join(args.base_model, "config.json")) as f:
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

    print("Loading base model ...")
    state_dict = {}
    shards = sorted(glob.glob(
        os.path.join(args.base_model, "pytorch_model-*.bin")))
    if not shards:
        shards = sorted(glob.glob(
            os.path.join(args.base_model, "pytorch_model*.bin")))
    for shard in shards:
        print(f"  {os.path.basename(shard)}")
        state_dict.update(
            torch.load(shard, map_location="cpu", weights_only=False))

    proj_state = {}
    llama_state = {}
    for k, v in state_dict.items():
        if "mm_projector" in k:
            proj_state[k] = v
        else:
            llama_state[k] = v
    del state_dict

    llama_model = LlamaForCausalLM(llama_cfg)
    llama_model.load_state_dict(llama_state, strict=False)
    del llama_state

    print("Loading LoRA adapter ...")
    llama_model = PeftModel.from_pretrained(llama_model, args.adapter_dir)

    print("Merging LoRA weights ...")
    llama_model = llama_model.merge_and_unload()

    print("Saving merged model ...")
    os.makedirs(args.output_dir, exist_ok=True)

    merged_state = llama_model.state_dict()
    merged_state.update(proj_state)
    torch.save(merged_state,
               os.path.join(args.output_dir, "pytorch_model.bin"))
    del merged_state, llama_model

    shutil.copy2(
        os.path.join(args.base_model, "config.json"),
        os.path.join(args.output_dir, "config.json"),
    )

    tokenizer = LlamaTokenizer.from_pretrained(args.base_model)
    tokenizer.save_pretrained(args.output_dir)


def merge_internvl(args):
    """Merge into ``language_model`` and re-save the whole InternVL wrapper."""
    from transformers import AutoModel, AutoTokenizer

    print("Loading base model (trust_remote_code) ...")
    model = AutoModel.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()

    print("Loading LoRA adapter ...")
    lm = PeftModel.from_pretrained(model.language_model, args.adapter_dir)

    print("Merging LoRA weights ...")
    model.language_model = lm.merge_and_unload()

    print("Saving merged model ...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, trust_remote_code=True, use_fast=False)
    tokenizer.save_pretrained(args.output_dir)

    # save_pretrained writes an auto_map pointing at remote-code files it does not copy.
    for py in glob.glob(os.path.join(args.base_model, "*.py")):
        shutil.copy2(py, args.output_dir)
    print(f"  copied {len(glob.glob(os.path.join(args.output_dir, '*.py')))} "
          f"remote-code files")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    kind = detect_kind(args.base_model)
    print(f"Base model:  {args.base_model}  ({kind})")
    print(f"Adapter:     {args.adapter_dir}")
    print(f"Output:      {args.output_dir}")

    if kind == "llava":
        merge_llava(args)
    else:
        merge_internvl(args)

    print(f"Merged model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
