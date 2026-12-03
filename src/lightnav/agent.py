"""High-level inference: frames + instruction -> (H, 3) waypoints and pointing.

``NavAgent`` is the websocket-free core every entry point shares: a per-episode frame
buffer (``NavigationPolicy``), the episode's robot body and camera, one engine call per
step, and the decode of the model's output -- a pointing prefix followed by one
``<act_l*>`` token per RVQ level -- into waypoints.

Waypoint convention: each ``(H, 3)`` row is ``[forward_m, lateral_m, yaw_rad]`` in the
robot frame at inference time, +lateral = LEFT and +yaw = CCW. Rows are ``1 / video_fps``
seconds apart.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lightnav.camera import CameraSpec, parse_camera
from lightnav.embodiment import check_prior, checkpoint_default, embodiment_prior
from lightnav.eval_config import load_eval_config, resolve_asset_path
from lightnav.inference.config import InferenceConfig
from lightnav.inference.engine import build_engine
from lightnav.inference.policies import NavigationPolicy
from lightnav.inference.samples import (
    build_tracking_sample,
    build_vln_traj_sample,
    prompt_uses_embodiment,
)
from lightnav.traj_vocab import RVQBundle, load_rvq_bundle
from lightnav.vln_utils import parse_pointing_prefix, parse_rvq_action_tokens

logger = logging.getLogger("lightnav.agent")

# task -> (eval_config.json task key, prompt family)
TASKS = {"vlnce": ("vlnce", "vlnce_traj"), "tracking": ("trackvla", "tracking")}

# The stop tuple's codeword sum only decodes to ~0, so a decode whose every waypoint is
# within this of zero (m / rad) is a stop too. Well below any real motion (~0.1 m/step).
_STOP_ATOL = 5e-3


@dataclass
class Prediction:
    """One decoded model output."""

    waypoints: np.ndarray  # (H, 3) float32; exact zeros for a stop
    is_stop: bool
    codes: list[int]
    text: str
    # Pointing prefix: grid ids (or the stop / turn / wait sentinel ids) and points on the
    # 0..999 axis of the image the model saw (the stitched canvas for a multiview camera).
    apos_id: int | None = None
    opos_id: int | None = None
    apos_xy: tuple[int, int] | None = None
    opos_xy: tuple[int, int] | None = None
    latency_ms: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)


def decode_prediction(
    text: str,
    rvq: RVQBundle,
    prior: tuple[float, float] | None = None,
    *,
    posxy_axis_bins: int = 1000,
    pointing_format: str = "json",
) -> Prediction:
    """Parse model output text into a :class:`Prediction`. No engine, no GPU.

    Raises ``ValueError`` when the text carries no well-formed action-token tuple.
    """
    codes = parse_rvq_action_tokens(text)
    if len(codes) != len(rvq.levels):
        raise ValueError(f"got {len(codes)} act levels, expected {len(rvq.levels)} from {text!r}")
    for lvl, c in enumerate(codes):
        if not 0 <= c < int(rvq.levels[lvl]):
            raise ValueError(f"<act_l{lvl}_{c}> out of range [0, {rvq.levels[lvl]}) from {text!r}")
    is_stop = rvq.is_stop(codes)
    if not is_stop:
        waypoints = rvq.decode_waypoints(codes, prior=prior)
        is_stop = bool(np.all(np.abs(waypoints) <= _STOP_ATOL))
    if is_stop:
        waypoints = np.zeros((rvq.horizon, 3), dtype=np.float32)
    apos_id, opos_id, apos_xy, opos_xy = parse_pointing_prefix(
        text, axis_bins=posxy_axis_bins, pointing_format=pointing_format
    )
    return Prediction(waypoints, is_stop, [int(c) for c in codes], text, apos_id, opos_id, apos_xy, opos_xy)


class NavAgent(NavigationPolicy):
    """One episode's state: frame buffer, robot body, camera -- and the decode."""

    def __init__(self, engine, rvq_bundle: RVQBundle, *, task: str = "vlnce", client_id: str | None = None):
        if task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}, got {task!r}")
        super().__init__(engine, num_history_frames=engine.bundle.num_history_frames, predict_horizon=1)
        self.rvq = rvq_bundle
        self.task = task
        self.client_id = client_id
        self.H = int(rvq_bundle.horizon)
        self.embodiment: dict[str, Any] | None = None
        self.camera: CameraSpec | None = None
        self._stitcher = None
        self._set_embodiment(None)

    # -- episode setup -------------------------------------------------------

    def reset(self, instruction: str = "", embodiment: dict | None = None, camera: Any = None) -> None:
        """Start an episode. ``embodiment`` / ``camera`` default to the checkpoint's body and a
        pinhole camera; both hold for the whole episode."""
        super().reset(instruction)
        self._set_embodiment(embodiment)
        self._set_camera(camera)

    def _set_embodiment(self, embodiment: dict | None) -> None:
        bundle = self.engine.bundle
        default = getattr(bundle, "embodiment", None)
        self.prior = None
        if self.rvq.is_prior:
            if embodiment:
                check_prior(embodiment, self.rvq.manifest)
            elif default:
                embodiment = checkpoint_default(default, self.rvq.manifest)
            else:
                raise ValueError(
                    "this checkpoint's action tokens are normalized by the robot's speed limits: "
                    "pass an embodiment (or ship one in eval_config.json)"
                )
            self.prior = embodiment_prior(embodiment)
        embodiment = embodiment or default
        self.embodiment = embodiment if prompt_uses_embodiment(bundle) else None

    def _set_camera(self, camera: Any) -> None:
        self.camera = parse_camera(camera)
        self._stitcher = None
        pixels = getattr(self.engine.bundle, "camera_pixels", None)
        if self.camera is not None and self.camera.model != "pinhole" and pixels is None:
            raise ValueError(
                f"camera model {self.camera.model!r} needs a checkpoint with per-frame native sizing"
            )
        self.frame_pixels = pixels.for_camera(self.camera) if pixels is not None else None

    # -- frames --------------------------------------------------------------

    def _canvas(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        from lightnav.multiview import MultiviewStitcher

        if self._stitcher is None:
            rig = self.camera.rig
            sizer = self.engine.bundle.frame_sizer
            budget = rig.canvas_pixels or sizer.pixel_range(self.frame_pixels)[1]
            self._stitcher = MultiviewStitcher(rig, frames[0].shape[:2], budget)
        return self._stitcher(frames)

    def observe(self, rgb_frame) -> None:
        """Push one time step: an HWC uint8 RGB frame, or -- for a multiview camera -- the
        list of per-camera frames in rig order."""
        multiview = self.camera is not None and self.camera.model == "multiview"
        is_list = isinstance(rgb_frame, (list, tuple))
        if multiview != is_list:
            raise ValueError(
                "a multiview camera takes a list of per-camera frames per step; every other camera one frame"
            )
        super().observe(self._canvas(rgb_frame) if multiview else rgb_frame)

    # -- inference -----------------------------------------------------------

    def build_sample(self) -> dict:
        """The processor sample for the current buffer (the engine's batched path takes this)."""
        builder = build_vln_traj_sample if TASKS[self.task][1] == "vlnce_traj" else build_tracking_sample
        return builder(
            self._get_video_tensor(), self.instruction, list(self._history_frame_ids), self.engine.bundle, self.embodiment
        )

    def decode(self, text: str) -> Prediction:
        bundle = self.engine.bundle
        return decode_prediction(
            text,
            self.rvq,
            self.prior,
            posxy_axis_bins=int(getattr(bundle, "posxy_axis_bins", 1000)),
            pointing_format=getattr(bundle, "pointing_format", "json") or "json",
        )

    def predict(self) -> Prediction:
        """Run one inference step on the current buffer. Raises ``ValueError`` when the
        model output is not a well-formed action (the caller decides the fallback)."""
        if self._buffer_len == 0:
            raise RuntimeError("predict called with an empty observation buffer")
        text, latency_ms = self.engine.generate(self.build_sample())
        pred = self.decode(text)
        pred.latency_ms = latency_ms
        pred.timings = dict(getattr(self.engine, "_last_generate_timings", {}))
        return pred


def resolve_action_tokenizer(model_path: str | Path, task: str = "vlnce") -> Path:
    """The RVQ bundle directory a checkpoint ships or references.

    Order: ``tasks.<task>.action_tokenizer.bundle_path`` in ``eval_config.json`` (a relative
    path is taken from the checkpoint directory), then the other tasks' entries, then
    ``<checkpoint>/action_tokenizer/<task key>`` and ``<checkpoint>/action_tokenizer``.
    """
    task_key = TASKS[task][0]
    model_path = str(model_path)
    tasks = {k: v for k, v in ((load_eval_config(model_path) or {}).get("tasks") or {}).items() if isinstance(v, dict)}
    candidates = []
    for entry in ([tasks[task_key]] if task_key in tasks else []) + [t for k, t in tasks.items() if k != task_key]:
        at = entry.get("action_tokenizer") or {}
        if at.get("method") == "rvq" and at.get("bundle_path"):
            candidates.append(resolve_asset_path(model_path, at["bundle_path"]))
    model_dir = Path(model_path).expanduser().resolve()
    candidates += [model_dir / "action_tokenizer" / task_key, model_dir / "action_tokenizer"]
    for path in candidates:
        if (path / "manifest.json").is_file():
            return path
    raise FileNotFoundError(
        f"no RVQ action tokenizer found for {model_path} (tried {[str(c) for c in candidates]}); "
        "pass action_tokenizer=<bundle dir>"
    )


def load_action_tokenizer(bundle_dir: str | Path) -> RVQBundle:
    bundle_dir = Path(bundle_dir)
    horizon = int(json.loads((bundle_dir / "manifest.json").read_text())["horizon"])
    return load_rvq_bundle(bundle_dir, horizon)


def build_agent(
    model_path: str,
    *,
    task: str = "vlnce",
    backend: str = "vllm_local",
    action_tokenizer: str | Path | None = None,
    config: InferenceConfig | None = None,
    **config_overrides: Any,
) -> NavAgent:
    """One-call constructor: checkpoint -> ready :class:`NavAgent`.

    Processing parameters, the default robot body and the action tokenizer come from the
    checkpoint's ``eval_config.json``. ``config_overrides`` are :class:`InferenceConfig`
    fields (``embodiment``, ``camera_pixels``, ``gpu_memory_utilization``, ...).
    """
    rvq = load_action_tokenizer(action_tokenizer or resolve_action_tokenizer(model_path, task))
    cfg = config or InferenceConfig(model_path=model_path, backend=backend)
    for key, value in config_overrides.items():
        if not hasattr(cfg, key):
            raise TypeError(f"unknown InferenceConfig field {key!r}")
        setattr(cfg, key, value)
    # pointing prefix (up to ~12 tokens as text pairs) + one token per RVQ level + eos
    cfg.max_new_tokens = max(int(cfg.max_new_tokens), len(rvq.levels) + 16)
    task_key = TASKS[task][0]
    available = (load_eval_config(model_path) or {}).get("tasks") or {}
    if available and task_key not in available:
        # resolve_inference_params has no cross-task fallback: use whichever entry exists
        # rather than silently dropping to the built-in defaults.
        fallback = next(iter(available))
        logger.info("eval_config.json has no '%s' task entry; using '%s'", task_key, fallback)
        task_key = fallback
    engine, _ = build_engine(cfg, task_type=task_key, max_new_tokens=cfg.max_new_tokens)
    return NavAgent(engine, rvq, task=task)
