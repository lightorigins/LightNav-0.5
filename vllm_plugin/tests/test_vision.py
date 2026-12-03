import numpy as np
import pytest
import torch

from vllm_lightnav.vision import (
    model_frame,
    mrope_positions,
    native_frame_size,
    num_video_tokens,
    patchify,
    pool_video_embeds,
    pooled_llm_grid,
    segment_timestamps,
    smart_resize,
)


def test_native_frame_size():
    # The vlnce camera: 270x480 enters the ViT at 256x480, 8x15 merged tokens.
    assert native_frame_size(270, 480, 122880) == (256, 480)
    # Above the per-frame cap: aspect kept, both sides floored to multiples of 32.
    assert native_frame_size(1080, 1920, 122880) == (256, 448)
    # A short side below one merged patch is scaled up first.
    assert native_frame_size(16, 64, 122880) == (32, 128)


def test_smart_resize_rejects_small_sides():
    with pytest.raises(ValueError):
        smart_resize(2, 16, 64)


def test_model_frame():
    rng = np.random.default_rng(0)
    exact = rng.integers(0, 256, (256, 480, 3), dtype=np.uint8)
    out = model_frame(exact, 122880)
    torch.testing.assert_close(out, torch.from_numpy(exact).permute(2, 0, 1).float() / 255 * 2 - 1)
    assert model_frame(rng.integers(0, 256, (270, 480, 3), dtype=np.uint8), 122880).shape == (3, 256, 480)


def test_patchify_row_layout():
    T, C, H, W, p, tp, m = 4, 3, 64, 96, 16, 2, 2
    video = torch.arange(T * C * H * W, dtype=torch.float32).view(T, C, H, W)
    rows, grid = patchify(video, p, tp, m)
    assert grid == [2, 4, 6]
    assert rows.shape == (2 * 4 * 6, C * tp * p * p)
    r = 0
    for t in range(grid[0]):
        for bh in range(grid[1] // m):
            for bw in range(grid[2] // m):
                for ih in range(m):
                    for iw in range(m):
                        y, x = (bh * m + ih) * p, (bw * m + iw) * p
                        # (C, tp, p, p): the layout of the ViT's Conv3d patch embedding weight.
                        expected = video[t * tp : (t + 1) * tp, :, y : y + p, x : x + p].permute(1, 0, 2, 3)
                        assert torch.equal(rows[r], expected.reshape(-1))
                        r += 1


def test_patchify_repeats_odd_last_frame():
    video = torch.randn(3, 3, 32, 32)
    rows, grid = patchify(video, 16, 2, 2)
    assert grid == [2, 2, 2]
    padded, _ = patchify(torch.cat([video, video[-1:]]), 16, 2, 2)
    assert torch.equal(rows, padded)


@pytest.mark.parametrize("factor,expected", [(1, (1, 8, 15)), (2, (1, 4, 8)), (4, (1, 2, 4))])
def test_pooled_llm_grid(factor, expected):
    assert pooled_llm_grid([1, 16, 30], factor, 2) == expected


def test_num_video_tokens_of_a_reference_step():
    # A 120-frame vlnce step: anchor, long, mid, fast, current segments.
    grids = [[1, 16, 30], [13, 16, 30], [10, 16, 30], [16, 16, 30], [1, 16, 30]]
    factors = [4, 4, 2, 2, 1]
    assert [num_video_tokens(g, f, 2) for g, f in zip(grids, factors)] == [8, 104, 320, 512, 120]


def test_pool_video_embeds():
    # Segment 0: 2 frames of 3x3 merged tokens pooled by 2 -> 2x2 with adaptive windows
    # [0, 2) and [1, 3); segment 1: one 2x2 frame, unpooled.
    embeds = torch.randn(2 * 9 + 4, 5)
    out = pool_video_embeds(embeds, [[2, 6, 6], [1, 4, 4]], [2, 1], 2)
    x = embeds[:18].view(2, 3, 3, 5)
    windows = [(0, 2), (1, 3)]
    expected = torch.stack(
        [x[t, h0:h1, w0:w1].mean((0, 1)) for t in range(2) for h0, h1 in windows for w0, w1 in windows]
    )
    torch.testing.assert_close(out[0], expected)
    assert torch.equal(out[1], embeds[18:])


def test_pool_video_embeds_even_grid():
    embeds = torch.randn(16, 3)
    (out,) = pool_video_embeds(embeds, [[1, 8, 8]], [2], 2)
    x = embeds.view(4, 4, 3)
    expected = torch.stack([x[h : h + 2, w : w + 2].mean((0, 1)) for h in (0, 2) for w in (0, 2)])
    torch.testing.assert_close(out, expected)


def test_segment_timestamps():
    # Relative: seconds before the current frame, averaged over each tubelet's two frames.
    assert segment_timestamps([10, 11], 10.0, reference=11) == pytest.approx([0.05])
    assert segment_timestamps(list(range(10)), 10.0, reference=11) == pytest.approx([1.05, 0.85, 0.65, 0.45, 0.25])
    # Odd length: the last frame fills its tubelet.
    assert segment_timestamps([0, 1, 2], 10.0, reference=2) == pytest.approx([0.15, 0.0])
    assert segment_timestamps([10, 11], 10.0, reference=None) == pytest.approx([1.05])


def test_mrope_positions():
    V = 9
    tokens = [1, 2, V, V, V, V, 3, V, V, 4]
    positions, delta = mrope_positions(tokens, V, [(2, 2), (1, 2)])
    assert positions.tolist() == [
        [0, 1, 2, 2, 2, 2, 4, 5, 5, 7],
        [0, 1, 2, 2, 3, 3, 4, 5, 5, 7],
        [0, 1, 2, 3, 2, 3, 4, 5, 6, 7],
    ]
    assert delta == 7 + 1 - len(tokens)


def test_mrope_positions_rejects_mismatched_frames():
    V = 9
    with pytest.raises(ValueError):
        mrope_positions([1, V, V, V, V], V, [(2, 3)])
    with pytest.raises(ValueError):
        mrope_positions([1, V, V, V, V], V, [(2, 2), (1, 1)])
