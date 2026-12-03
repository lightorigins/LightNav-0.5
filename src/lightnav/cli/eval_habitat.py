"""``lightnav-eval-habitat``: evaluate a checkpoint against a running Habitat env server.

Example::

    lightnav-eval-habitat --model_path /path/to/checkpoint \
        --server tcp://localhost:5555 --episodes -1 --output_dir output/r2r

See ``docs/EVAL_HABITAT.md`` for the full guide.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from lightnav.habitat.runner import HabitatEvalConfig, run_habitat_eval

# Argparse defaults come from the dataclass so the CLI and the Python API cannot drift.
_DEFAULTS = HabitatEvalConfig(model_path="")


def json_arg(value: str | None) -> Any:
    """A CLI value that is inline JSON, a path to a JSON file, or (for cameras) a bare name."""
    if not value:
        return None
    text = value.strip()
    if text.startswith(("{", "[")):
        return json.loads(text)
    if text.endswith(".json"):
        with open(text) as f:
            return json.load(f)
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lightnav-eval-habitat",
        description="Run VLN-CE (R2R/RxR) or ObjectNav (HM3D/MP3D/OVON) evaluation against a "
        "Habitat env server over ZMQ.",
    )
    p.add_argument("--model_path", required=True, help="Checkpoint directory.")
    p.add_argument("--server", default=_DEFAULTS.server, help="Habitat env server address.")
    p.add_argument("--backend", choices=["hf", "vllm_local"], default=_DEFAULTS.backend)
    p.add_argument(
        "--episodes",
        type=int,
        default=_DEFAULTS.episodes,
        help="Number of episodes to run; <= 0 runs the full split (until the env wraps).",
    )
    p.add_argument("--max_steps", type=int, default=_DEFAULTS.max_steps, help="Per-episode step cap.")
    p.add_argument(
        "--exec_waypoints",
        type=int,
        default=_DEFAULTS.exec_waypoints,
        help="Waypoints executed per inference (1 = re-plan every step).",
    )
    p.add_argument(
        "--force_stop",
        action="store_true",
        help="Send an explicit STOP as the last action of the step budget instead of letting the env truncate.",
    )
    p.add_argument("--output_dir", default=_DEFAULTS.output_dir)
    p.add_argument(
        "--languages",
        nargs="+",
        default=None,
        help="RxR only: keep episodes whose info['language'] is in this list, e.g. en-US en-IN.",
    )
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
        help="Camera of the frames the env server sends: pinhole (default), fisheye, panorama, "
        "or a multiview rig as JSON. Defaults to what the server reports.",
    )
    p.add_argument(
        "--camera_pixels",
        default=None,
        help='Per-camera ViT pixel ranges as JSON, e.g. {"panorama": [196608, 307200]}.',
    )
    p.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=_DEFAULTS.gpu_memory_utilization,
        help="vLLM GPU memory fraction (vllm_local backend).",
    )
    p.add_argument("--max_model_len", type=int, default=None, help="vLLM context length override.")
    p.add_argument("--max_new_tokens", type=int, default=_DEFAULTS.max_new_tokens, help="Per-step decode cap.")
    p.add_argument("--zmq_timeout_ms", type=int, default=_DEFAULTS.zmq_timeout_ms)
    p.add_argument("--verbose", action="store_true", help="Print one line per step.")
    return p


def config_from_args(args: argparse.Namespace) -> HabitatEvalConfig:
    return HabitatEvalConfig(
        model_path=args.model_path,
        server=args.server,
        backend=args.backend,
        episodes=args.episodes,
        max_steps=args.max_steps,
        exec_waypoints=args.exec_waypoints,
        force_stop_at_max_steps=args.force_stop,
        output_dir=args.output_dir,
        languages=args.languages,
        action_tokenizer=args.action_tokenizer,
        embodiment=json_arg(args.embodiment),
        camera=json_arg(args.camera),
        camera_pixels=json_arg(args.camera_pixels),
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_new_tokens=args.max_new_tokens,
        zmq_timeout_ms=args.zmq_timeout_ms,
        verbose=args.verbose,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_habitat_eval(config_from_args(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
