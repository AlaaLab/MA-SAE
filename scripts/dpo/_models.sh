#!/bin/bash
# Per-backbone settings shared by the scripts/dpo drivers; sourced after env.sh.

resolve_model() {
    CLIP_ARGS=(--clip_path "${CLIP_VISION_PATH}")
    PRECISION="fp16"
    case "$1" in
        llava-1.5-7b)
            MODEL_PATH="${LLAVA_7B_PATH}";    SAE_LAYER=16
            PAIR_DIR="${VLFEEDBACK_PATH}";    NAME_INFIX=""
            RUN_FAMILY="dpo";                 BATCH_SIZE=4; GRAD_ACCUM=2 ;;
        llava-1.5-13b)
            MODEL_PATH="${LLAVA_13B_PATH}";   SAE_LAYER=20
            PAIR_DIR="${VLFEEDBACK_PATH}/13b"; NAME_INFIX="13b_"
            RUN_FAMILY="dpo_13b";             BATCH_SIZE=2; GRAD_ACCUM=4 ;;
        internvl3-8b)
            MODEL_PATH="${INTERNVL3_8B_PATH}"; SAE_LAYER=14
            PAIR_DIR="${VLFEEDBACK_PATH}/internvl3_8b"; NAME_INFIX="internvl_"
            RUN_FAMILY="dpo_internvl3_8b";    BATCH_SIZE=2; GRAD_ACCUM=4
            # InternVL ships its own vision tower and is bf16-native.
            CLIP_ARGS=(); PRECISION="bf16" ;;
        *)
            echo "ERROR: --model must be llava-1.5-7b, llava-1.5-13b or internvl3-8b" >&2
            exit 2 ;;
    esac
}
