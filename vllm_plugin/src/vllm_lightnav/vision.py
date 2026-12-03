"""Video tensors as lightnav builds them: frame sizing, patches, post-ViT pooling, M-RoPE.

Pure torch / numpy, no vLLM: the processor and the model import from here, and the CPU
tests exercise it directly.

Each video segment enters the ViT at its native grid. After the ViT, the merged tokens of
a segment are average-pooled by the segment's own factor ``f``, so a frame of ``h x w``
merged tokens becomes ``ceil(h / f) x ceil(w / f)`` tokens in the language model.
"""

import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F

# Short frame sides below one merged patch are scaled up to this first (the size check in
# smart_resize rejects them otherwise).
MIN_FRAME_SIDE = 32


def smart_resize(
    num_frames: int,
    height: int,
    width: int,
    temporal_factor: int = 2,
    factor: int = 32,
    min_pixels: int = 128 * 128,
    max_pixels: int = 16 * 16 * 2 * 2 * 2 * 6144,
) -> tuple[int, int]:
    """``Qwen3VLVideoProcessor``'s smart_resize as of transformers 5.9, the version lightnav
    pins (5.22 changed the rounding of ``t_bar`` and the small-side handling)."""
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = math.ceil(num_frames / temporal_factor) * temporal_factor
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((num_frames * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def native_frame_size(
    height: int, width: int, max_pixels_per_frame: int, min_pixels_per_frame: int = 32 * 32
) -> tuple[int, int]:
    """``(h, w)`` a ``height x width`` frame enters the ViT at: aspect kept, multiples of 32,
    within the per-frame pixel range (smart_resize of one 2-frame tubelet)."""
    short = min(height, width)
    if short < MIN_FRAME_SIDE:
        height, width = -(-height * MIN_FRAME_SIDE // short), -(-width * MIN_FRAME_SIDE // short)
    return smart_resize(
        num_frames=2,
        height=height,
        width=width,
        factor=32,
        min_pixels=2 * min_pixels_per_frame,
        max_pixels=2 * max_pixels_per_frame,
    )


def model_frame(rgb: np.ndarray, max_pixels_per_frame: int) -> torch.Tensor:
    """One ``(H, W, 3)`` uint8 RGB frame -> ``(3, h, w)`` float32 in [-1, 1] at its native size.

    Bicubic with antialias on [0, 1] floats, one frame at a time from the HWC buffer: the
    exact resize (kernel and memory layout) lightnav uses.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB frame, got shape {tuple(rgb.shape)}")
    t = torch.from_numpy(np.asarray(rgb, dtype=np.uint8)).permute(2, 0, 1).float() / 255.0
    h, w = int(t.shape[1]), int(t.shape[2])
    short = min(h, w)
    if short < MIN_FRAME_SIDE:
        h, w = -(-h * MIN_FRAME_SIDE // short), -(-w * MIN_FRAME_SIDE // short)
        t = F.interpolate(t.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    target = smart_resize(2, h, w, factor=32, min_pixels=2 * 32 * 32, max_pixels=2 * max_pixels_per_frame)
    if target != (h, w):
        t = F.interpolate(t.unsqueeze(0), size=list(target), mode="bicubic", align_corners=False, antialias=True)[0]
    return t * 2.0 - 1.0


def model_frames(frames: np.ndarray, max_pixels_per_frame: int) -> torch.Tensor:
    """``(T, H, W, 3)`` uint8 RGB -> ``(T, 3, h, w)`` float32 in [-1, 1]."""
    return torch.stack([model_frame(f, max_pixels_per_frame) for f in frames])


def patchify(
    video: torch.Tensor, patch_size: int, temporal_patch_size: int, merge_size: int
) -> tuple[torch.Tensor, list[int]]:
    """``(T, C, H, W)`` -> ``(t * h * w, C * tp * p * p)`` ViT rows and the grid ``[t, h, w]``.

    Rows are ordered (t, h-block, w-block, h-in-block, w-in-block), the layout the patch
    merger expects; an odd trailing frame is repeated to fill its tubelet.
    """
    if pad := -video.shape[0] % temporal_patch_size:
        video = torch.cat([video, video[-1:].expand(pad, *video.shape[1:])])
    T, C, H, W = video.shape
    t, h, w = T // temporal_patch_size, H // patch_size, W // patch_size
    x = video.view(
        t, temporal_patch_size, C, h // merge_size, merge_size, patch_size, w // merge_size, merge_size, patch_size
    )
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(t * h * w, C * temporal_patch_size * patch_size * patch_size), [t, h, w]


def pooled_llm_grid(grid_thw, factor: int, merge_size: int) -> tuple[int, int, int]:
    """``(t, h, w)`` in language-model tokens of a segment with ViT grid ``grid_thw``."""
    t, h, w = (int(v) for v in grid_thw)
    return t, math.ceil(h // merge_size / factor), math.ceil(w // merge_size / factor)


def num_video_tokens(grid_thw, factor: int, merge_size: int) -> int:
    t, h, w = pooled_llm_grid(grid_thw, factor, merge_size)
    return t * h * w


def pool_video_embeds(embeds: torch.Tensor, grids, factors, merge_size: int) -> tuple[torch.Tensor, ...]:
    """Split the ViT output (merged tokens of all segments) per segment and average-pool each
    segment's frames by its factor (adaptive pooling, so a ragged edge pools a smaller window)."""
    sizes = [int(t) * (int(h) // merge_size) * (int(w) // merge_size) for t, h, w in grids]
    out = []
    for block, (t, h, w), f in zip(embeds.split(sizes), grids, factors):
        f = int(f)
        if f == 1:
            out.append(block)
            continue
        mh, mw = int(h) // merge_size, int(w) // merge_size
        x = block.view(int(t), mh, mw, -1).permute(0, 3, 1, 2)
        x = F.adaptive_avg_pool2d(x, (math.ceil(mh / f), math.ceil(mw / f)))
        out.append(x.permute(0, 2, 3, 1).reshape(-1, block.shape[-1]))
    return tuple(out)


def segment_timestamps(frames_indices, fps: float, reference: int | None, temporal_patch_size: int = 2) -> list[float]:
    """Seconds shown before each tubelet of a segment, the mean of its two frames' times.

    ``reference`` given: time before that frame (the episode's current frame), so the newest
    tubelet reads ~0 s whatever the episode length; None: time since the episode start.
    """
    indices = [int(i) for i in frames_indices]
    if pad := -len(indices) % temporal_patch_size:
        indices += [indices[-1]] * pad
    if reference is None:
        secs = [i / fps for i in indices]
    else:
        secs = [(reference - i) / fps for i in indices]
    return [(secs[i] + secs[i + temporal_patch_size - 1]) / 2 for i in range(0, len(secs), temporal_patch_size)]


def mrope_positions(
    input_tokens: list[int], video_token_id: int, frame_grids: list[tuple[int, int]]
) -> tuple[torch.Tensor, int]:
    """3-D M-RoPE positions of a prompt whose videos are runs of ``video_token_id``.

    Every frame is one run of ``h * w`` video tokens laid out as a ``(1, h, w)`` grid; text
    tokens advance all three axes together, and after a frame the next position is
    ``start + max(h, w)``. ``frame_grids`` lists the frames' pooled ``(h, w)`` in prompt order.
    Returns ``(positions [3, L], delta)`` where ``delta = max + 1 - L``.
    """
    chunks = []
    cur = 0
    grids = iter(frame_grids)
    for is_video, run in itertools.groupby(input_tokens, key=lambda tok: tok == video_token_id):
        n = sum(1 for _ in run)
        if not is_video:
            chunks.append(np.broadcast_to(np.arange(n), (3, n)) + cur)
            cur += n
            continue
        gh, gw = next(grids)
        if gh * gw != n:
            raise ValueError(f"a frame of {n} video tokens does not match its pooled grid {gh}x{gw}")
        hh, ww = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        chunks.append(np.stack([np.zeros(n, dtype=np.int64), hh.ravel(), ww.ravel()]) + cur)
        cur += max(gh, gw)
    if next(grids, None) is not None:
        raise ValueError("fewer video-token runs in the prompt than frames in its videos")
    positions = np.concatenate(chunks, axis=1)
    return torch.from_numpy(positions.astype(np.int64)), int(positions.max()) + 1 - len(input_tokens)
