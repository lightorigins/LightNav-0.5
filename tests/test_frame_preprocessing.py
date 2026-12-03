"""Model Frame dimension contract.

Source Frames arrive at whatever resolution a client sends; the Model Frame is
fixed by the checkpoint's ``bundle.video_size``. These tests are CPU-only: no
ViT, no LLM, only the preprocessing seam and the policy buffer it feeds.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightnav.inference.frame_preprocessing import NativeFrameSizer, rgb_frame_to_model_tensor
from lightnav.inference.policies import NavigationPolicy

VIDEO_SIZE = (256, 320)  # (height, width)
SOURCE_SIZES = [(270, 480), (257, 321), VIDEO_SIZE]


def _source_frame(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(height * 1000 + width)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _fake_engine() -> SimpleNamespace:
    return SimpleNamespace(
        bundle=SimpleNamespace(
            num_history_frames=8,
            slowfast_tiers=None,
            video_size=VIDEO_SIZE,
        ),
        reset_episode_state=lambda: None,
    )


@pytest.mark.parametrize(("height", "width"), SOURCE_SIZES)
def test_every_source_frame_becomes_one_model_frame_size(height, width):
    tensor = rgb_frame_to_model_tensor(_source_frame(height, width), VIDEO_SIZE)

    assert tensor.dtype == torch.float32
    assert tensor.shape == (3, *VIDEO_SIZE)
    assert float(tensor.min()) >= -1.0
    assert float(tensor.max()) <= 1.0


def test_value_range_maps_uint8_to_minus_one_one():
    black = rgb_frame_to_model_tensor(np.zeros((*VIDEO_SIZE, 3), dtype=np.uint8), VIDEO_SIZE)
    white = rgb_frame_to_model_tensor(np.full((*VIDEO_SIZE, 3), 255, dtype=np.uint8), VIDEO_SIZE)
    assert torch.all(black == -1.0)
    assert torch.all(white == 1.0)


def test_concurrent_sessions_with_different_source_sizes_share_a_model_frame_size():
    sessions = []
    for height, width in ((270, 480), (257, 321)):
        policy = NavigationPolicy(_fake_engine(), num_history_frames=8)
        policy.reset(instruction="")
        policy.observe(_source_frame(height, width))
        policy.observe(_source_frame(height, width))
        sessions.append(policy)

    spatial_shapes = {tuple(policy._video_buffer.shape[-2:]) for policy in sessions}
    assert spatial_shapes == {VIDEO_SIZE}


@pytest.mark.parametrize("shape", [(270, 480), (270, 480, 4)])
def test_non_hwc_rgb_source_frames_fail_fast(shape):
    with pytest.raises(ValueError, match="HWC RGB"):
        rgb_frame_to_model_tensor(np.zeros(shape, dtype=np.uint8), VIDEO_SIZE)


# -- per-frame native sizing ---------------------------------------------------------


def test_native_sizing_keeps_the_aspect_ratio_under_the_pixel_budget():
    sizer = NativeFrameSizer(max_pixels_per_frame=122880)

    pinhole = rgb_frame_to_model_tensor(_source_frame(360, 640), None, sizer)
    square = rgb_frame_to_model_tensor(_source_frame(350, 350), None, sizer)

    for tensor, aspect in ((pinhole, 640 / 360), (square, 1.0)):
        height, width = tensor.shape[-2:]
        assert height % 32 == 0 and width % 32 == 0
        assert height * width <= 122880
        assert width / height == pytest.approx(aspect, rel=0.15)


def test_a_camera_pixel_range_overrides_the_checkpoint_budget():
    sizer = NativeFrameSizer(max_pixels_per_frame=122880)
    wide = (196608, 307200)

    assert sizer.target_size(384, 768, wide) == (384, 768)  # already inside the range
    height, width = sizer.target_size(384, 768)
    assert height * width <= 122880
    with pytest.raises(ValueError, match="min <= max"):
        sizer.pixel_range((500, 100))


def test_a_session_rejects_a_frame_that_maps_to_another_size():
    sizer = NativeFrameSizer(max_pixels_per_frame=122880)
    locked = tuple(rgb_frame_to_model_tensor(_source_frame(360, 640), None, sizer).shape[-2:])

    assert tuple(rgb_frame_to_model_tensor(_source_frame(360, 640), locked, sizer).shape[-2:]) == locked
    with pytest.raises(ValueError, match="camera change needs a reset"):
        rgb_frame_to_model_tensor(_source_frame(480, 480), locked, sizer)
