"""Frame sources of the example CLIs: a video file or a directory of images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def add_frame_args(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Video file (needs the 'video' extra).")
    src.add_argument(
        "--frames",
        help="Directory of frame images, sorted by name and already at the checkpoint's frame rate. "
        "For a multiview camera: one sub-directory per camera, sorted in rig order.",
    )
    parser.add_argument(
        "--fps", type=float, default=None, help="Subsample --video to this rate (default: the checkpoint's frame rate)."
    )


def _load_video(path: str, fps: float) -> list[np.ndarray]:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("--video needs opencv: pip install 'lightnav[video]'") from exc
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0:
        raise SystemExit(f"{path} reports no frame rate; extract frames and pass --frames")
    stride = max(1, round(src_fps / fps))
    frames, index = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if index % stride == 0:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        index += 1
    cap.release()
    return frames


def _load_dir(path: Path) -> list[np.ndarray]:
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    return [np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8) for f in files]


def load_frames(args: argparse.Namespace, fps: float) -> list:
    """One entry per time step: an HWC uint8 RGB frame, or the per-camera list of them."""
    if args.video:
        steps: list = _load_video(args.video, args.fps or fps)
    else:
        root = Path(args.frames)
        cameras = sorted(p for p in root.iterdir() if p.is_dir())
        if cameras:
            per_camera = [_load_dir(camera) for camera in cameras]
            if len({len(frames) for frames in per_camera}) != 1:
                raise SystemExit(f"camera directories under {root} hold different numbers of frames")
            steps = [list(views) for views in zip(*per_camera)]
        else:
            steps = _load_dir(root)
    if not steps:
        raise SystemExit("no frames to read")
    return steps
