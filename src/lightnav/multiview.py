"""Multi-view input: N identical calibrated pinhole cameras -> one equirectangular canvas.

The model sees a multi-camera rig as a single image: an equirectangular patch around the
rig's virtual centre, heading at the canvas centre, azimuth increasing to the right (a full
ring puts the back seam at the left / right edge). The canvas is sized to exactly what the
rig covers, under a pixel budget, and each canvas pixel is taken from the camera that sees
it best, cross-faded over a narrow band at the seams.

This is the ideal-rig case: every camera shares one resolution and horizontal FOV, has
square pixels and no distortion, and the extrinsics (yaw around the vertical axis, a common
pitch, positions on a ring) are exact. Body frame: x right, y up, -z forward; yaw > 0 turns
left, pitch > 0 looks up. Cameras are not co-located, so each canvas ray is assumed to end
on the floor (when that hit is within ``ground_max``) or on a sphere of radius ``depth``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _rot(yaw: float, pitch: float) -> np.ndarray:
    a, b = math.radians(yaw), math.radians(pitch)
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return ry @ rx


@dataclass(frozen=True)
class MultiviewRig:
    """N identical pinhole cameras on a horizontal ring.

    ``yaws_deg`` lists each camera's heading in the order its frames are sent. Each camera
    sits ``radius_m`` from the body's vertical axis along its own heading, ``height_m``
    above the floor, and all share ``pitch_deg``.
    """

    hfov_deg: float
    yaws_deg: tuple[float, ...]
    height_m: float = 0.88
    radius_m: float = 0.10
    pitch_deg: float = 0.0
    canvas_pixels: int | None = None  # canvas pixel budget; None -> the camera's ViT budget

    _KEYS = ("hfov_deg", "yaws_deg", "height_m", "radius_m", "pitch_deg", "canvas_pixels")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MultiviewRig":
        unknown = sorted(set(raw) - set(cls._KEYS))
        if unknown:
            raise ValueError(f"unknown multiview camera keys {unknown}; allowed: {list(cls._KEYS)}")
        if "hfov_deg" not in raw or "yaws_deg" not in raw:
            raise ValueError("a multiview camera needs hfov_deg and yaws_deg")
        yaws = tuple(float(y) for y in raw["yaws_deg"])
        hfov = float(raw["hfov_deg"])
        if len(yaws) < 2 or not 0 < hfov < 180:
            raise ValueError("a multiview camera needs >= 2 yaws and 0 < hfov_deg < 180")
        rest = {k: float(raw[k]) for k in ("height_m", "radius_m", "pitch_deg") if k in raw}
        budget = raw.get("canvas_pixels")
        return cls(hfov, yaws, canvas_pixels=int(budget) if budget else None, **rest)

    @classmethod
    def ring(cls, hfov_deg: float = 110.0, overlap_deg: float = 14.0, **kwargs: Any) -> "MultiviewRig":
        """A full ring of the fewest cameras whose views overlap by at least ``overlap_deg``."""
        n = max(3, math.ceil(360.0 / (hfov_deg - overlap_deg)))
        return cls(hfov_deg, tuple(((i * 360.0 / n + 180) % 360) - 180 for i in range(n)), **kwargs)

    def payload(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k in self._KEYS if (v := getattr(self, k)) is not None}

    def positions(self) -> np.ndarray:
        a = np.radians(np.asarray(self.yaws_deg, dtype=np.float64))
        return np.stack([-self.radius_m * np.sin(a), np.full_like(a, self.height_m), -self.radius_m * np.cos(a)], -1)


@dataclass(frozen=True)
class CanvasSpec:
    width: int
    height: int
    el_top: float
    el_bottom: float
    az_half: float


_FEATHER_DEG = 1.5  # cross-fade band centred on each seam
_SUPERSAMPLE = 2
_DEPTH_M = 3.0
_GROUND_MAX_M = 4.0


def _canvas_dirs(spec: CanvasSpec, ss: int) -> np.ndarray:
    w, h = spec.width * ss, spec.height * ss
    az = ((np.arange(w) + 0.5) / w - 0.5) * 2 * math.radians(spec.az_half)
    el = math.radians(spec.el_top) + (np.arange(h) + 0.5) / h * math.radians(spec.el_bottom - spec.el_top)
    az, el = np.meshgrid(az, el)
    return np.stack([np.cos(el) * np.sin(az), np.sin(el), -np.cos(el) * np.cos(az)], -1)


def _project(rig: MultiviewRig, image_hw: tuple[int, int], points: np.ndarray):
    """Per camera: ``(u, v, edge)`` of body-frame points; edge in (0, 1] inside the image, 0 outside."""
    h, w = float(image_hw[0]), float(image_hw[1])
    f = (w / 2) / math.tan(math.radians(rig.hfov_deg) / 2)
    out = []
    for yaw, pos in zip(rig.yaws_deg, rig.positions()):
        ray = points - pos
        dc = (ray / np.linalg.norm(ray, axis=-1, keepdims=True)) @ _rot(yaw, rig.pitch_deg)
        valid = -dc[..., 2] > 1e-6
        zz = np.where(valid, -dc[..., 2], 1.0)
        u, v = w / 2 + f * dc[..., 0] / zz, h / 2 - f * dc[..., 1] / zz
        inside = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        edge = np.minimum(np.minimum(u / w, 1 - u / w), np.minimum(v / h, 1 - v / h)) * 2
        out.append((u, v, np.where(inside, np.clip(edge, 1e-6, 1.0), 0.0)))
    return out


def _surface_points(rig: MultiviewRig, dirs: np.ndarray, depth: float, ground: bool) -> np.ndarray:
    t = np.full(dirs.shape[:-1], depth)
    if ground:
        down = dirs[..., 1] < -1e-6
        tg = np.where(down, rig.height_m / np.maximum(-dirs[..., 1], 1e-6), np.inf)
        t = np.where(down & (tg * np.hypot(dirs[..., 0], dirs[..., 2]) <= _GROUND_MAX_M), tg, t)
    return np.array([0.0, rig.height_m, 0.0]) + dirs * t[..., None]


def fit_canvas(rig: MultiviewRig, image_hw: tuple[int, int], pixels: int) -> CanvasSpec:
    """The canvas that just contains what the rig sees, filling ``pixels`` (sides multiples of 32,
    never finer than a camera's own angular resolution)."""
    deg = 0.5
    probe = CanvasSpec(int(360 / deg), int(180 / deg), 90.0, -90.0, 180.0)
    points = _surface_points(rig, _canvas_dirs(probe, 1), 1e3, ground=False)
    cov = np.stack([e for _, _, e in _project(rig, image_hw, points)]).max(0) > 0
    rows, cols = np.nonzero(cov.any(1))[0], np.nonzero(cov.any(0))[0]
    if not len(rows):
        raise ValueError("rig covers no direction")
    top, bottom = 90.0 - rows[0] * deg, 90.0 - (rows[-1] + 1) * deg
    az_edges = np.abs(np.concatenate([cols, cols + 1]) * deg - 180.0)
    half = 180.0 if cov.any(0).all() else float(min(180.0, az_edges.max()))
    native = (image_hw[1] / 2) / math.tan(math.radians(rig.hfov_deg) / 2) * math.pi / 180
    s = min(math.sqrt(pixels / (2 * half * (top - bottom))), native)
    width = max(64, int(round(2 * half * s / 32.0)) * 32)
    height = max(64, int(round((top - bottom) * s / 32.0)) * 32)
    while width * height > pixels:
        if width / (2 * half) >= height / (top - bottom):
            width -= 32
        else:
            height -= 32
    return CanvasSpec(width, height, float(top), float(bottom), half)


def _box(a: np.ndarray, k: int, axis: int, wrap: bool) -> np.ndarray:
    """Centred box mean of width 2k+1 along ``axis`` (edge-clamped, or circular when ``wrap``)."""
    if k <= 0:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (k + 1, k)
    c = np.cumsum(np.pad(a, pad, mode="wrap" if wrap else "edge"), axis=axis)
    n = a.shape[axis]
    return (np.take(c, np.arange(2 * k + 1, 2 * k + 1 + n), axis=axis) - np.take(c, np.arange(n), axis=axis)) / (
        2 * k + 1
    )


def _seam_weights(edge: np.ndarray, spec: CanvasSpec) -> np.ndarray:
    best = edge.argmax(0)
    hard = np.stack([(best == i) & (edge[i] > 0) for i in range(len(edge))]).astype(np.float64)
    hs, ws = edge.shape[1:]
    kx = int(round(_FEATHER_DEG / 2 * ws / (2 * spec.az_half)))
    ky = int(round(_FEATHER_DEG / 2 * hs / (spec.el_top - spec.el_bottom)))
    soft = _box(_box(hard, kx, 2, spec.az_half >= 180), ky, 1, False) * (edge > 0)
    total = soft.sum(0)
    return np.where(total > 0, soft / np.maximum(total, 1e-12), 0.0)


class MultiviewStitcher:
    """Warp table for one rig and image size, built once and applied to every frame set."""

    def __init__(self, rig: MultiviewRig, image_hw: tuple[int, int], pixels: int):
        self.rig, self.image_hw = rig, (int(image_hw[0]), int(image_hw[1]))
        self.spec = fit_canvas(rig, self.image_hw, int(pixels))
        ws = self.spec.width * _SUPERSAMPLE
        points = _surface_points(rig, _canvas_dirs(self.spec, _SUPERSAMPLE), _DEPTH_M, ground=True)
        uve = _project(rig, self.image_hw, points)
        weights = _seam_weights(np.stack([e for _, _, e in uve]), self.spec).astype(np.float32)
        self._parts = []
        for i, (u, v, _) in enumerate(uve):
            cols = np.nonzero(weights[i].any(0))[0]
            if not len(cols):
                continue
            # the camera's columns as one contiguous run, starting after its largest gap (a ring wraps)
            gaps = np.diff(np.concatenate([cols, [cols[0] + ws]]))
            k = int(gaps.argmax())
            sel = (np.arange(ws - gaps[k] + 1) + cols[(k + 1) % len(cols)]) % ws
            grid = np.stack([2 * u[:, sel] / self.image_hw[1] - 1, 2 * v[:, sel] / self.image_hw[0] - 1], -1)
            self._parts.append(
                (i, torch.from_numpy(sel), torch.from_numpy(grid.astype(np.float32)), torch.from_numpy(weights[i][:, sel]))
            )

    def __call__(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """``images``: one HxWx3 uint8 frame per camera, in rig order -> canvas uint8 (black where unseen)."""
        if len(images) != len(self.rig.yaws_deg):
            raise ValueError(f"expected {len(self.rig.yaws_deg)} camera frames, got {len(images)}")
        acc = torch.zeros(3, self.spec.height * _SUPERSAMPLE, self.spec.width * _SUPERSAMPLE)
        for i, sel, grid, weight in self._parts:
            if tuple(images[i].shape[:2]) != self.image_hw:
                raise ValueError(f"camera {i} frame is {images[i].shape[:2]}, the rig was built for {self.image_hw}")
            im = torch.from_numpy(np.array(images[i], dtype=np.float32)).permute(2, 0, 1)[None]
            sampled = F.grid_sample(im, grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0]
            acc[:, :, sel] += sampled * weight[None]
        acc = F.avg_pool2d(acc[None], _SUPERSAMPLE)[0]
        return acc.clamp(0, 255).round().byte().permute(1, 2, 0).numpy()
