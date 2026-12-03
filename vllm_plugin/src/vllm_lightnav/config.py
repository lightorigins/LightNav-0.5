"""The checkpoint's ``eval_config.json``: the input settings the checkpoint expects.

``common`` holds model-wide settings and ``tasks.<task>`` overrides them key by key. This
package serves the ``vlnce`` task with per-frame native sizing and post-ViT pooling; a
checkpoint that expects other settings is refused rather than fed inputs it does not expect.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from vllm_lightnav.slowfast import validate_slowfast_tiers

EMBODIMENT_KEYS = ("base_type", "radius_m", "height_m", "max_lin_vel_mps", "max_ang_vel_radps")


@dataclass(frozen=True)
class LightNavConfig:
    video_fps: float
    slowfast_tiers: list[dict[str, Any]]
    prompt_style: str
    timestamp_relative: bool
    max_pixels_per_frame: int
    predict_horizon: int
    # Default robot body: fills the prompt's body sentence and scales decoded trajectories.
    embodiment: dict[str, Any] | None
    # Local RVQ action decoder directory (manifest.json + codebooks), or None.
    action_bundle_path: str | None
    posxy_axis_bins: int


def load_config(model: str | Path, task: str = "vlnce", revision: str | None = None) -> LightNavConfig:
    """Read ``eval_config.json`` from a local checkpoint directory or a Hub repo."""
    raw = get_hf_file_to_dict("eval_config.json", str(model), revision)
    if raw is None:
        raise FileNotFoundError(f"{model} has no eval_config.json")
    if task != "vlnce":
        raise ValueError(f"only the vlnce task is supported, got {task!r}")
    p = {**raw.get("common", {}), **raw["tasks"][task]}

    unsupported = {
        "native_resize_per_frame": (p.get("native_resize_per_frame"), True),
        "pool_stage": (p.get("pool_stage"), "post_vit"),
        "think_wrapper": (p.get("think_wrapper"), "masked"),
        "pointing_format": (p.get("pointing_format", "json"), "json"),
        "action_tokenizer.method": ((p.get("action_tokenizer") or {}).get("method"), "rvq"),
    }
    for key, (got, want) in unsupported.items():
        if got != want:
            raise ValueError(f"eval_config {key}={got!r}: this plugin serves {key}={want!r} checkpoints only")
    tiers = validate_slowfast_tiers(p["slowfast_tiers"])
    if any(t["pool_mode"] != "avg" for t in tiers):
        raise ValueError("only avg-pooled SlowFast tiers are supported")
    embodiment = p.get("embodiment")
    if embodiment is not None:
        missing = [k for k in EMBODIMENT_KEYS if k not in embodiment]
        if missing:
            raise ValueError(f"eval_config embodiment is missing {missing}")
    axis_bins = int(p.get("posxy_axis_bins", 1000))
    if not 2 <= axis_bins <= 1000 or 1000 % axis_bins:
        raise ValueError(f"eval_config posxy_axis_bins={axis_bins} must divide 1000")

    return LightNavConfig(
        video_fps=float(p["video_fps"]),
        slowfast_tiers=tiers,
        prompt_style=p["prompt_style"],
        timestamp_relative=bool(p.get("timestamp_relative", False)),
        max_pixels_per_frame=int(p["native_max_pixels_per_frame"]),
        predict_horizon=int(p["predict_horizon"]),
        embodiment=embodiment,
        action_bundle_path=resolve_bundle_path(model, (p.get("action_tokenizer") or {}).get("bundle_path"), revision),
        posxy_axis_bins=axis_bins,
    )


def resolve_bundle_path(model: str | Path, value: str | None, revision: str | None) -> str | None:
    """``action_tokenizer.bundle_path`` as a local directory. A relative path is inside the
    checkpoint (``action_tokenizer/vlnce`` in released ones); for a Hub repo only that
    subdirectory is downloaded."""
    if value is None or Path(value).is_absolute():
        return value
    if Path(model).is_dir():
        return str(Path(model) / value)
    return str(Path(snapshot_download(str(model), revision=revision, allow_patterns=f"{value}/*")) / value)
