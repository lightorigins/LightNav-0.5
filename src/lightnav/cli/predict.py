#!/usr/bin/env python3
"""``lightnav-predict``: frames + instruction -> waypoints, without a server.

Example::

    lightnav-predict --model_path /path/to/checkpoint \
        --video clip.mp4 --instruction "walk down the hallway and stop at the door"

Frames must be at the checkpoint's frame rate: a video is subsampled to it, a frame
directory is taken as it is.
"""

from __future__ import annotations

import argparse

import numpy as np

from lightnav.agent import TASKS, Prediction, build_agent
from lightnav.cli._frames import add_frame_args, load_frames
from lightnav.cli.eval_habitat import json_arg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lightnav-predict", description="Offline waypoint prediction.")
    p.add_argument("--model_path", required=True, help="Checkpoint directory.")
    p.add_argument("--instruction", required=True, help="Navigation instruction or target description.")
    add_frame_args(p)
    p.add_argument("--task", choices=sorted(TASKS), default="vlnce", help="Prompt family.")
    p.add_argument("--backend", choices=["hf", "vllm_local"], default="vllm_local")
    p.add_argument(
        "--action_tokenizer",
        default=None,
        help="RVQ action tokenizer directory (default: the one the checkpoint ships or references).",
    )
    p.add_argument(
        "--embodiment",
        default=None,
        help="Robot body as inline JSON or a .json path: base_type, radius_m, height_m, "
        "max_lin_vel_mps, max_ang_vel_radps (default: the checkpoint's eval_config block).",
    )
    p.add_argument(
        "--camera",
        default=None,
        help="Camera of the frames: pinhole (default), fisheye, panorama, or a multiview rig as JSON.",
    )
    p.add_argument(
        "--camera_pixels",
        default=None,
        help='Per-camera ViT pixel ranges as JSON, e.g. {"panorama": [196608, 307200]}.',
    )
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85, help="vLLM GPU memory fraction.")
    p.add_argument("--max_model_len", type=int, default=None, help="vLLM context length override.")
    p.add_argument(
        "--predict_every",
        type=int,
        default=0,
        help="Also predict after every N frames (default 0: once, on the whole clip).",
    )
    return p


def _report(step: int, pred: Prediction) -> None:
    print(f"[frame {step:>4}] {pred.latency_ms:6.1f} ms  stop={pred.is_stop}  raw={pred.text.strip()}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    agent = build_agent(
        args.model_path,
        task=args.task,
        backend=args.backend,
        action_tokenizer=args.action_tokenizer,
        embodiment=json_arg(args.embodiment),
        camera_pixels=json_arg(args.camera_pixels),
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    fps = float(agent.engine.bundle.video_fps)
    frames = load_frames(args, fps)
    agent.reset(args.instruction, camera=json_arg(args.camera))
    for index, frame in enumerate(frames, start=1):
        agent.observe(frame)
        if args.predict_every and index % args.predict_every == 0 and index < len(frames):
            _report(index, agent.predict())
    pred = agent.predict()
    _report(len(frames), pred)
    print(f"\nwaypoints (H, 3): forward_m, lateral_m (+left), yaw_rad (+ccw); {1.0 / fps:g} s apart")
    with np.printoptions(precision=4, suppress=True):
        print(pred.waypoints)
    for name, point_id, xy in (("apos", pred.apos_id, pred.apos_xy), ("opos", pred.opos_id, pred.opos_xy)):
        if point_id is not None or xy is not None:
            print(f"{name}: id={point_id} xy(0..999)={xy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
