"""Client side of one navigation step: episode frames + instruction -> a vLLM request.

Usage (offline)::

    config = load_config(model)
    llm = LLM(model=model, **engine_kwargs(config))
    tokenizer = llm.get_tokenizer()
    request = build_request(frames, instruction, config, tokenizer)
    out = llm.generate(request, sampling_params())   # vllm_lightnav.sampling
    pred = decode_prediction(out[0].outputs[0].text, config)   # vllm_lightnav.actions

``frames`` is every RGB frame of the episode so far, ``(T, H, W, 3)`` uint8 at the
checkpoint's ``video_fps``, the last one being the current observation. The SlowFast
tiers pick which frames go in; each tier becomes one video item whose metadata carries its
frame indices and pool factor, and the processor does the resizing.
"""

from typing import Any

import numpy as np

from vllm_lightnav.config import LightNavConfig
from vllm_lightnav.prompt import render_prompt, user_message
from vllm_lightnav.sampling import ActionTokenMask
from vllm_lightnav.slowfast import slowfast_segments


def build_request(
    frames: np.ndarray,
    instruction: str,
    config: LightNavConfig,
    tokenizer,
    embodiment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``{"prompt", "multi_modal_data"}`` for ``LLM.generate``; ``embodiment`` replaces the
    checkpoint's default robot body (it must then also scale the decode)."""
    n = len(frames)
    segments = slowfast_segments(n - 1, n, config.slowfast_tiers)
    videos = [
        (
            np.ascontiguousarray(frames[seg["frame_ids"]]),
            {
                "fps": config.video_fps,
                "frames_indices": seg["frame_ids"],
                "total_num_frames": n,
                "do_sample_frames": False,
                "pool_spatial": seg["pool_spatial"],
                "current_frame_index": n - 1,
            },
        )
        for seg in segments
    ]
    prompt = render_prompt(tokenizer, user_message(config, instruction, len(videos), embodiment))
    return {"prompt": prompt, "multi_modal_data": {"video": videos}}


def engine_kwargs(config: LightNavConfig) -> dict[str, Any]:
    """``LLM(...)`` arguments the checkpoint needs.

    Released checkpoints declare the stock ``Qwen3_5ForConditionalGeneration``, so the
    architecture is overridden to this plugin's. The GatedDeltaNet state is kept in float32
    as in lightnav (vLLM reads the config's ``mamba_ssm_dtype`` only for the stock Qwen3.5
    architecture names). One request holds one video item per SlowFast tier.
    ``ActionTokenMask`` serves ``sampling_params()``. The processor normalizes pixels
    itself, which the model class already declares; saying so here too keeps vLLM from
    warning that it turned device-side normalization off.
    """
    return {
        "hf_overrides": {"architectures": ["LightNavForConditionalGeneration"]},
        "mamba_ssm_cache_dtype": "float32",
        "limit_mm_per_prompt": {"video": len(config.slowfast_tiers)},
        "logits_processors": [ActionTokenMask],
        "mm_device_do_normalize": False,
    }
