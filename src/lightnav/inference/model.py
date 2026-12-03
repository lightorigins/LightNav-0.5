"""Model loading: full HF model or vLLM engine + extracted ViT, with eval_config.json auto-detection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lightnav.inference.config import InferenceConfig


@dataclass
class ModelBundle:
    """Holds a loaded model and its associated processors, ready for inference."""

    model: Any
    processor: Any
    data_processor: Any  # Qwen3VLDataProcessor
    device: torch.device
    position_id_func: Any = None

    video_size: tuple[int, int] = (224, 320)
    video_fps: int = 4
    pool_enable: bool = False
    pool_spatial: int = 1
    pool_mode: str = "avg"
    pool_stage: str = "pre_vit"
    max_seq_len: int = 8192
    num_history_frames: int = 16
    predict_horizon: int = 1
    # SlowFast multi-tier history (opt-in, mirrors training). None -> legacy window.
    slowfast_tiers: Any = None
    # Action tokenizer method ("flat" | "rvq"). rvq ckpts train with the
    # coarse-to-fine output sentence (to_rvq_prompt), so the eval prompt must
    # apply the same swap; "flat" leaves the unified template wording unchanged.
    action_method: str = "flat"
    # Prompt style the checkpoint trained with (None / "unified_traj" -> unified template).
    prompt_style: str | None = None
    # Default robot body: renders the prompt's {embodiment} sentence and supplies the
    # (v_max, w_max) a prior-normalized action tokenizer is decoded with.
    embodiment: dict[str, Any] | None = None
    # Per-frame native sizing (NativeFrameSizer): every frame enters the ViT at its own aspect
    # ratio under a pixel budget instead of a hard resize to video_size. None -> fixed mode.
    frame_sizer: Any = None
    # Chat-template handling of the base model's empty <think></think> block.
    think_wrapper: str = "unset"
    # posxy pointing tokens' bins per axis and the text-pointing format ("json" | "pairs").
    posxy_axis_bins: int = 1000
    pointing_format: str = "json"
    # Per-camera ViT pixel ranges for wide cameras (lightnav.camera.CameraPixels).
    camera_pixels: Any = None

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @property
    def prior(self) -> tuple[float, float] | None:
        if not self.embodiment:
            return None
        return float(self.embodiment["max_lin_vel_mps"]), float(self.embodiment["max_ang_vel_radps"])


def resolve_model_paths(model_path: str) -> tuple[str, str, str]:
    """
    Resolve config / weights / processor directories from a model path.

    Handles HF checkpoints and hf_ckpt/ subdirectory layouts.
    """
    mp = Path(model_path)

    if (mp / "config.json").exists():
        has_weights = any(mp.glob("*.safetensors")) or any(mp.glob("*.bin")) or (mp / ".metadata").exists()
        if has_weights:
            return str(mp), str(mp), str(mp)

    hf_sub = mp / "hf_ckpt"
    if hf_sub.is_dir() and (hf_sub / "config.json").exists():
        return str(hf_sub), str(hf_sub), str(hf_sub)

    config_dir = str(mp)
    processor_dir = str(mp)

    for candidate in [mp, mp.parent, mp.parent.parent, mp.parent.parent.parent]:
        if not candidate.exists():
            continue
        if config_dir == str(mp) and (candidate / "config.json").exists():
            config_dir = str(candidate)
        if config_dir == str(mp) and (candidate / "model_assets" / "config.json").exists():
            config_dir = str(candidate / "model_assets")
        if processor_dir == str(mp) and (candidate / "tokenizer_config.json").exists():
            processor_dir = str(candidate)

    return config_dir, str(mp), processor_dir


def _resolve_processing_params(
    model_path: str,
    task_type: str = "vlnce",
    caller_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Resolve processing parameters with 3-tier priority:
      1. Explicit caller overrides (not None)
      2. eval_config.json from model checkpoint
      3. INFERENCE_FALLBACK_DEFAULTS
    """
    from lightnav.eval_config import get_task_params, load_eval_config, resolve_inference_params

    cfg_params: dict[str, Any] = {}
    config = load_eval_config(model_path)
    if config is not None:
        cfg_params = get_task_params(config, task_type)
        if cfg_params:
            print(f"[lightnav] Loaded eval_config.json (task={task_type})")

    resolved, from_config = resolve_inference_params(
        caller_overrides or {},
        cfg_params,
    )
    if from_config:
        print(f"[lightnav] Auto-configured from eval_config.json: {', '.join(from_config)}")

    return resolved


def _caller_overrides_from_config(config: InferenceConfig) -> dict[str, Any]:
    overrides = {}
    for key in (
        "video_size", "pool_enable", "pool_spatial", "pool_mode", "pool_stage", "think_wrapper",
        "num_history_frames", "embodiment", "camera_pixels",
    ):
        value = getattr(config, key, None)
        if value is not None:
            overrides[key] = tuple(value) if key == "video_size" else value
    return overrides


def _frame_sizer(params: dict[str, Any]) -> Any:
    """NativeFrameSizer for a per-frame native checkpoint, else None (fixed ``video_size``)."""
    if not params.get("native_resize_per_frame"):
        return None
    per_frame = params.get("native_max_pixels_per_frame")
    if not per_frame:
        raise ValueError("native_resize_per_frame needs native_max_pixels_per_frame in eval_config.json")
    from lightnav.inference.frame_preprocessing import NativeFrameSizer

    return NativeFrameSizer(int(per_frame))


def _make_bundle(model, processor, device, pos_id_func, params):
    from lightnav.camera import CameraPixels
    from lightnav.data_processor import Qwen3VLDataProcessor
    from lightnav.embodiment import validate_embodiment
    from lightnav.slowfast import validate_slowfast_tiers
    from lightnav.vln_utils import check_posxy_axis_bins

    # Bridge the checkpoint's recorded timestamp mode into the env flag that
    # _calculate_timestamps reads, so inference auto-matches training. setdefault:
    # an explicit env still overrides the recorded value.
    if params.get("timestamp_relative"):
        os.environ.setdefault("VLN_TIMESTAMP_RELATIVE", "1")
    if params.get("embodiment"):
        validate_embodiment(params["embodiment"])

    data_processor = Qwen3VLDataProcessor(
        processor=processor,
        model_max_length=params["max_seq_len"],
        video_fps=params["video_fps"],
        video_pool_enable=bool(params["pool_enable"]),
        video_pool_spatial=params["pool_spatial"],
        video_pool_mode=params["pool_mode"],
        video_pool_stage=params.get("pool_stage", "pre_vit"),
        video_size=params["video_size"],
        position_id_func=pos_id_func,
        think_wrapper=params["think_wrapper"],
    )
    frame_sizer = _frame_sizer(params)
    return ModelBundle(
        model=model,
        processor=processor,
        data_processor=data_processor,
        device=device,
        position_id_func=pos_id_func,
        video_size=params["video_size"],
        video_fps=params["video_fps"],
        pool_enable=bool(params["pool_enable"]),
        pool_spatial=params["pool_spatial"],
        pool_mode=params["pool_mode"],
        pool_stage=params.get("pool_stage", "pre_vit"),
        max_seq_len=params["max_seq_len"],
        num_history_frames=params["num_history_frames"],
        predict_horizon=params["predict_horizon"],
        slowfast_tiers=(
            validate_slowfast_tiers(params["slowfast_tiers"]) if params.get("slowfast_tiers") else None
        ),
        action_method=(params.get("action_tokenizer") or {}).get("method") or "flat",
        prompt_style=params.get("prompt_style"),
        embodiment=params.get("embodiment"),
        frame_sizer=frame_sizer,
        think_wrapper=params["think_wrapper"],
        posxy_axis_bins=check_posxy_axis_bins(int(params["posxy_axis_bins"])),
        pointing_format=params["pointing_format"] or "json",
        camera_pixels=CameraPixels.parse(params.get("camera_pixels")) if frame_sizer is not None else None,
    )


def load_hf_model(config: InferenceConfig, task_type: str = "vlnce") -> ModelBundle:
    """Load full model + processor + data processor from a checkpoint."""
    from transformers import AutoModelForImageTextToText

    from lightnav.processing import VLNQwen3VLProcessor

    if not config.model_path:
        raise ValueError("--model_path is required.")

    params = _resolve_processing_params(
        config.model_path,
        task_type=task_type,
        caller_overrides=_caller_overrides_from_config(config),
    )

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    config_dir, weights_dir, processor_dir = resolve_model_paths(config.model_path)

    print(f"[lightnav] Loading model from: {config.model_path}")
    print(f"[lightnav]   device={device}, video_size={params['video_size']}")

    # The checkpoints export the stock Qwen3-VL / Qwen3.5 architecture (action and pointing
    # tokens are ordinary embedding rows), so stock transformers loads them directly.
    #
    # Default to 'sdpa': it is numerically equivalent to flash_attention_2 at
    # inference and has no flash-attn dependency / version-sensitivity (some
    # flash-attn builds reject Qwen3-VL's varlen ViT call at forward time).
    # Override via InferenceConfig.attn_implementation or the LIGHTNAV_ATTN env var.
    attn = (
        getattr(config, "attn_implementation", None)
        or os.environ.get("LIGHTNAV_ATTN")
        or "sdpa"
    )
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            weights_dir,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn,
        )
    except (ImportError, ValueError) as e:
        print(f"[lightnav] attn_implementation={attn!r} unavailable ({e}); falling back to 'sdpa'")
        model = AutoModelForImageTextToText.from_pretrained(
            weights_dir,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    model = model.to(device)
    model.eval()

    processor = VLNQwen3VLProcessor.from_pretrained(
        processor_dir,
        padding_side="left",
    )

    # If the ckpt was trained with post-ViT pooling, the data processor will
    # emit pooled video tokens via _original_video_grid_thw + _post_vit_pool_factors,
    # and the model's pos_embeds expects the pooled grid. We must apply the
    # same runtime patch used at training time;
    # otherwise model.generate() runs ViT on the un-pooled grid and pos_embeds
    # adds against the pooled grid -> shape mismatch (e.g. 2560 vs 640 at K=2).
    # The patch is a no-op when pool_stage != 'post_vit'.
    model._post_vit_target = None
    if bool(params.get("pool_enable")) and params.get("pool_stage") == "post_vit":
        from lightnav.processing import enable_post_vit_pool, get_post_vit_target
        merge_size = int(getattr(processor.video_processor, "merge_size", 2))
        enable_post_vit_pool(
            model,
            spatial_factor=int(params.get("pool_spatial", 1)),
            merge_size=merge_size,
        )
        model._post_vit_target = get_post_vit_target(model)
        print(
            f"[lightnav] Enabled post-ViT pooling: spatial={params['pool_spatial']}, "
            f"merge_size={merge_size}"
        )

    # Stock transformers models have no get_position_id_func; derive the same
    # mrope position-id closure from the config so the HF path computes
    # position_ids consistently with the vllm_local path.
    if hasattr(model, "get_position_id_func"):
        pos_id_func = model.get_position_id_func()
    else:
        pos_id_func = position_id_func_from_config(config.model_path)

    print(f"[lightnav] Model loaded: {type(model).__name__}")
    return _make_bundle(model, processor, device, pos_id_func, params)


def _get_position_id(main_func, self, **kwargs):
    """Adapter around transformers ``get_rope_index`` (top-level so it stays picklable).

    transformers' ``get_rope_index`` (Qwen3VLModel and Qwen3_5Model alike) calls
    self.get_vision_position_ids(...), but we pass a minimal SimpleNamespace(config=...) as
    ``self``, which lacks that method. get_vision_position_ids uses no instance state, so bind
    it on demand from the class ``main_func`` belongs to.
    """
    import sys
    import types

    owner = getattr(sys.modules[main_func.__module__], main_func.__qualname__.split(".")[0])
    if not hasattr(self, "get_vision_position_ids") and hasattr(owner, "get_vision_position_ids"):
        self.get_vision_position_ids = types.MethodType(owner.get_vision_position_ids, self)
    position_ids, rope_deltas = main_func(self, **kwargs)
    return {"position_ids": position_ids, "rope_deltas": rope_deltas}


def position_id_func_from_config(model_path: str):
    """Build position_id_func from model config only — no weights loaded."""
    from functools import partial
    from types import SimpleNamespace

    from transformers import AutoConfig

    config_dir, _, _ = resolve_model_paths(model_path)
    config = AutoConfig.from_pretrained(config_dir, trust_remote_code=True)
    # The base model's own rope, so the HF path's positions match what vLLM computes.
    if config.model_type == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model as rope_model
    elif config.model_type == "qwen3_vl":
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel as rope_model
    else:
        raise ValueError(f"no config-only position_id_func for model_type={config.model_type!r}")

    fake_model = SimpleNamespace(config=config)
    return partial(_get_position_id, rope_model.get_rope_index, fake_model)


def load_vllm_local(config: InferenceConfig, task_type: str = "vlnce"):
    """Load a vLLM engine and extract its ViT for local inference. Returns ``(bundle, llm)``.

    The vLLM ViT returns a single concatenated tensor (base + deepstack along the
    hidden dim); ``bundle.model`` is that vision tower and ``llm`` is the engine.
    """
    # Must be set before the first `import vllm` anywhere in the process so the
    # model lives in-process and get_vllm_model can reach it.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    from lightnav.inference.vllm_utils import (
        _assert_visual_kept_bf16,
        apply_vllm_embedding_monkeypatch,
        get_vllm_model,
        load_vllm_engine,
    )
    from lightnav.processing import VLNQwen3VLProcessor

    if not config.model_path:
        raise ValueError("--model_path is required.")

    params = _resolve_processing_params(
        config.model_path,
        task_type=task_type,
        caller_overrides=_caller_overrides_from_config(config),
    )

    apply_vllm_embedding_monkeypatch()
    # Per-frame native checkpoints accept wide cameras, whose prompts run to ~3k tokens.
    max_model_len = config.max_model_len or (4096 if params.get("native_resize_per_frame") else None)
    llm = load_vllm_engine(config, num_frames=int(params["num_history_frames"]), max_model_len=max_model_len)
    # fp8_llm_only reuses vLLM's own visual tower for embeddings and relies on the
    # quant patch having kept it bf16 -- verify the prefix guard actually matched.
    _assert_visual_kept_bf16()

    vit = get_vllm_model(llm).visual
    device = next(get_vllm_model(llm).parameters()).device
    vit = vit.to(device)

    _, _, processor_dir = resolve_model_paths(config.model_path)
    processor = VLNQwen3VLProcessor.from_pretrained(processor_dir, padding_side="left")
    pos_id_func = position_id_func_from_config(config.model_path)

    vit_params = sum(p.numel() for p in vit.parameters()) / 1e6
    print(f"[lightnav] vLLM ViT extracted: {vit_params:.0f}M params on {device}")
    return _make_bundle(vit, processor, device, pos_id_func, params), llm
