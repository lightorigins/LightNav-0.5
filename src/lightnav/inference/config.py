"""Runtime configuration for building an inference engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class InferenceConfig:
    """Flat inference config. Only ``model_path`` is required.

    Processing parameters (video size, pooling, fps, history window, slowfast
    tiers, action tokenizer) are read from the checkpoint's ``eval_config.json``;
    the ``pool_*`` / ``video_size`` / ``num_history_frames`` / ``think_wrapper`` fields here are
    explicit overrides (``None`` = auto).
    """

    model_path: str = ""
    backend: str = "hf"  # "hf" | "vllm_local"
    max_new_tokens: int = 64
    device: str = "cuda"

    # vLLM engine sizing (vllm_local backend only).
    gpu_memory_utilization: float = 0.65
    max_num_seqs: int = 1  # vLLM batch width; >1 enables micro-batching.
    # vLLM context length; None -> sized from the history window for pinhole frames.
    # Wide cameras (panorama / multi-view canvases) need more, e.g. 4096.
    max_model_len: int | None = None

    # Weight quantization for the vllm_local backend. None -> bf16 (default).
    # "fp8_llm_only" quantizes the LLM linears to fp8 and keeps the vision tower
    # in bf16 (see vllm_utils._patch_fp8_llm_only). Full-model "fp8" is refused:
    # quantizing the ViT corrupts perception and the embedding path reuses that
    # same tower.
    quantization: str | None = None

    # ViT tubelet LRU capacity (vllm_local, speed only, never output). None ->
    # auto (512 with SlowFast). Long robot sessions want 1024.
    vit_cache_entries: int | None = None

    # HF backend attention kernel override (None -> LIGHTNAV_ATTN env or "sdpa").
    attn_implementation: str | None = None

    # Robot body {base_type, radius_m, height_m, max_lin_vel_mps, max_ang_vel_radps}; replaces
    # the checkpoint's eval_config block. It fills the prompt's body sentence AND scales the
    # decoded trajectory, so it must describe the robot actually being driven.
    embodiment: dict[str, Any] | None = None

    # Per-camera ViT pixel range {"fisheye": [min, max], "panorama": [...], "multiview": [...]};
    # overrides eval_config's common.camera_pixels. See lightnav.camera.
    camera_pixels: dict[str, Any] | None = None

    # Processing overrides (None = auto from eval_config.json).
    video_size: list[int] | None = None
    pool_enable: bool | None = None
    pool_spatial: int | None = None
    pool_mode: str | None = None
    pool_stage: str | None = None
    num_history_frames: int | None = None
    think_wrapper: str | None = None
