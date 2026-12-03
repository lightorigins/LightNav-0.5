"""Frame sizing shared by every entry point: the fixed-size resize and per-frame native sizing."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as tvF
from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

FIXED_VIDEO_SIZE = (224, 320)

# smart_resize rejects a frame whose short side is below patch*merge (16*2); native sizing
# floors the short side up to this first.
NATIVE_MIN_SIDE = 32


def native_frame_size(
    height: int, width: int, max_pixels_per_frame: int, min_pixels_per_frame: int = 32 * 32
) -> Tuple[int, int]:
    """``(h, w)`` a frame of this size enters the ViT at under a per-frame pixel range.

    The video processor's smart_resize for one temporal patch: round to 32, keep the aspect
    ratio, stay within the range. Wide-FOV cameras use a larger range than pinhole frames.
    """
    if not 32 * 32 <= min_pixels_per_frame <= max_pixels_per_frame:
        raise ValueError("native frame pixels require 1024 <= min_pixels_per_frame <= max_pixels_per_frame")
    return smart_resize(
        num_frames=2,
        height=height,
        width=width,
        factor=32,
        min_pixels=2 * min_pixels_per_frame,
        max_pixels=2 * max_pixels_per_frame,
    )


def resize_frames_native(
    video: torch.Tensor, max_pixels_per_frame: int, min_pixels_per_frame: int = 32 * 32
) -> torch.Tensor:
    """Resize ``(T, C, H, W)`` / ``(C, H, W)`` frames to :func:`native_frame_size`.

    Bicubic with antialias is the video processor's own resize (and the training-time one),
    so the pixels match training bit for bit.
    """
    h, w = int(video.shape[-2]), int(video.shape[-1])
    target = native_frame_size(h, w, max_pixels_per_frame, min_pixels_per_frame)
    if target == (h, w):
        return video
    return tvF.resize(video, list(target), interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)


def resize_video_tensor(video: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
    """Bilinear resize of ``(T, C, H, W)`` / ``(C, H, W)`` to ``(height, width)``."""
    if video.numel() == 0 or tuple(video.shape[-2:]) == tuple(target_size):
        return video
    if video.ndim == 3:
        return F.interpolate(video.unsqueeze(0), size=target_size, mode="bilinear", align_corners=False).squeeze(0)
    return F.interpolate(video, size=target_size, mode="bilinear", align_corners=False)
