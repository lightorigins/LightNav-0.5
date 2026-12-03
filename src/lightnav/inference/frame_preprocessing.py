"""Source Frame (client RGB) -> Model Frame (normalized CHW tensor at the checkpoint's size)."""

from __future__ import annotations

import numpy as np
import torch

from lightnav.video_utils import (
    NATIVE_MIN_SIDE,
    native_frame_size,
    resize_frames_native,
    resize_video_tensor,
)


class NativeFrameSizer:
    """Per-frame native sizing: each frame enters the ViT at a size fixed by its own H x W.

    The frame keeps its aspect ratio and is resized (bicubic, antialiased -- the training
    resize) to the multiple-of-32 size that fits the per-frame pixel range: the checkpoint's
    ``(1024, native_max_pixels_per_frame)`` by default, or a camera's own range (wide
    cameras train with a larger budget; see ``lightnav.camera``).
    """

    def __init__(self, max_pixels_per_frame: int):
        self.max_pixels_per_frame = int(max_pixels_per_frame)

    def pixel_range(self, pixels: tuple[int, int] | None = None) -> tuple[int, int]:
        if pixels is None:
            return 32 * 32, self.max_pixels_per_frame
        lo, hi = int(pixels[0]), int(pixels[1])
        if not 32 * 32 <= lo <= hi:
            raise ValueError(f"native frame pixels need 1024 <= min <= max, got {pixels}")
        return lo, hi

    @staticmethod
    def _floor_min_side(h: int, w: int) -> tuple[int, int]:
        short = min(h, w)
        if short < NATIVE_MIN_SIDE:
            return -(-h * NATIVE_MIN_SIDE // short), -(-w * NATIVE_MIN_SIDE // short)
        return h, w

    def target_size(self, height: int, width: int, pixels: tuple[int, int] | None = None) -> tuple[int, int]:
        """``(h, w)`` a ``height x width`` frame enters the ViT at."""
        h, w = self._floor_min_side(int(height), int(width))
        lo, hi = self.pixel_range(pixels)
        return tuple(int(v) for v in native_frame_size(h, w, hi, lo))

    def resize(self, frame: torch.Tensor, pixels: tuple[int, int] | None = None) -> torch.Tensor:
        """Resize one ``[C,H,W]`` frame in [0, 1] exactly as training does."""
        h, w = self._floor_min_side(int(frame.shape[-2]), int(frame.shape[-1]))
        if (h, w) != tuple(frame.shape[-2:]):
            frame = resize_video_tensor(frame, (h, w))
        lo, hi = self.pixel_range(pixels)
        return resize_frames_native(frame, hi, lo)


def rgb_frame_to_model_tensor(
    rgb_frame: np.ndarray,
    video_size: tuple[int, int] | None,
    frame_sizer: NativeFrameSizer | None = None,
    frame_pixels: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Convert one HWC RGB uint8 frame to the Model Frame tensor ``[C,H,W]`` in [-1, 1].

    This is the single authority for the spatial contract; do not resize anywhere else.
    Fixed mode (``frame_sizer`` None): bilinear resize to ``video_size``. Native mode:
    the frame is sized by ``frame_sizer`` under ``frame_pixels`` (None: the checkpoint's
    default range); ``video_size`` is then the session's size, locked by its first frame
    (None for that frame) -- a later frame that maps to another size is rejected rather
    than stretched, since a camera change needs a reset.
    """
    shape = tuple(int(dim) for dim in rgb_frame.shape)
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"expected an HWC RGB frame, got shape {shape}")
    t = torch.from_numpy(rgb_frame.astype(np.uint8)).permute(2, 0, 1).float() / 255.0
    if frame_sizer is None:
        t = resize_video_tensor(t, video_size)
    else:
        target = frame_sizer.target_size(shape[0], shape[1], frame_pixels)
        if video_size is not None and tuple(target) != tuple(int(dim) for dim in video_size):
            raise ValueError(
                f"frame {shape[0]}x{shape[1]} maps to {target[0]}x{target[1]}, but this session's "
                f"frames are {int(video_size[0])}x{int(video_size[1])}; a camera change needs a reset"
            )
        t = frame_sizer.resize(t, frame_pixels)
    return t * 2.0 - 1.0
