"""Habitat velocity policy: model waypoints -> ``velocity_control`` actions.

On every inference step the latest RGB frame is pushed into the agent's frame buffer, the
model is run once and its tokens are decoded to ``(H, 3)`` robot-local waypoints
``[forward_m, lateral_m, yaw_rad]``. The first waypoint that moves the robot becomes a
normalized ``velocity_control`` action; with ``exec_waypoints = K > 1`` the next ``K - 1``
waypoints are executed open-loop on the following env steps (their frames still enter the
history) before the model is run again.

A decode failure falls back to a zero-velocity command, which Habitat's
``velocity_control`` treats as a stop.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from lightnav.agent import NavAgent
from lightnav.traj_vocab import diff_from_abs
from lightnav.velocity import first_waypoint_to_velocity_cmd

logger = logging.getLogger(__name__)

# A queued sub-step this small reads as STOP to Habitat's velocity_control (VLN-CE:
# 0.01 m/s and 0.5 deg/s at dt = 0.1 s), which would end the episode with a stop the
# model never asked for -- the open-loop chunk is cut there instead.
_SUBSTEP_MIN_FWD_M = 2e-3
_SUBSTEP_MIN_YAW_RAD = math.radians(0.1)


def extract_instruction(obs: dict[str, Any] | None) -> str:
    """Return the instruction text of an observation (``str`` or ``{"text": str}``), else ``""``."""
    if obs is None:
        return ""
    instruction_raw = obs.get("instruction", None)
    if instruction_raw is None:
        return ""
    if isinstance(instruction_raw, dict):
        return instruction_raw.get("text", "")
    return str(instruction_raw)


def select_action_waypoint(waypoints: np.ndarray, atol: float = 1e-6) -> tuple[int, np.ndarray]:
    """Return the first waypoint that can drive unicycle velocity, skipping leading origin rows."""
    for idx, waypoint in enumerate(waypoints):
        if abs(float(waypoint[0])) > atol or abs(float(waypoint[2])) > atol:
            return idx, waypoint
    return 0, waypoints[0]


class HabitatVelocityPolicy:
    """Drives a Habitat ``velocity_control`` agent from a :class:`NavAgent`.

    ``dt``, ``lin_vel_range`` (m/s) and ``ang_vel_range`` (deg/s) are the environment's
    ``velocity_control`` settings, reported by the Habitat server in ``info`` on reset.
    """

    def __init__(
        self,
        agent: NavAgent,
        *,
        dt: float,
        lin_vel_range: tuple[float, float],
        ang_vel_range: tuple[float, float],
        exec_waypoints: int = 1,
        embodiment: dict | None = None,
        camera: Any = None,
    ) -> None:
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if exec_waypoints < 1:
            raise ValueError(f"exec_waypoints must be >= 1, got {exec_waypoints}")
        self.agent = agent
        self.dt = float(dt)
        self.lin_vel_range = (float(lin_vel_range[0]), float(lin_vel_range[1]))
        self.ang_vel_range = (float(ang_vel_range[0]), float(ang_vel_range[1]))
        self.exec_waypoints = min(int(exec_waypoints), agent.H)
        self.embodiment = embodiment
        self.camera = camera
        self._pending: list[dict] = []
        self._last: dict[str, Any] = {}

    def _cmd(self, waypoint: np.ndarray) -> dict:
        return first_waypoint_to_velocity_cmd(waypoint, self.dt, self.lin_vel_range, self.ang_vel_range)

    def stop_action(self) -> dict:
        """The explicit STOP: a zero velocity_control command."""
        return self._cmd(np.zeros(3, dtype=np.float32))

    def reset(self, obs: dict[str, Any] | None = None) -> None:
        """Start an episode, seeding the instruction from ``obs``."""
        self.agent.reset(extract_instruction(obs), embodiment=self.embodiment, camera=self.camera)
        self._pending = []
        self._last = {}

    def _frame(self, obs: dict[str, Any]):
        return obs["rgb_views"] if "rgb_views" in obs else obs["rgb"]

    def act(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> dict:
        """Return the next ``velocity_control`` action (running the model when no sub-step is queued)."""
        self.agent.observe(self._frame(obs))
        if self._pending:
            self._last = {**self._last, "exec_sub_step": self._last.get("exec_sub_step", 0) + 1}
            return self._pending.pop(0)
        try:
            pred = self.agent.predict()
        except ValueError as exc:
            logger.warning("decode failure (%s); zero-velocity fallback", exc)
            self._last = {"raw_text": str(exc)}
            return self.stop_action()

        index, waypoint = select_action_waypoint(pred.waypoints)
        if self.exec_waypoints > 1 and not pred.is_stop:
            self._pending = self._queue_followups(pred.waypoints, index)
        self._last = {
            "predicted_traj": pred.waypoints,
            "rvq_codes": pred.codes,
            "raw_text": pred.text,
            "is_stop": pred.is_stop,
            "action_waypoint_index": index,
            "apos_id": pred.apos_id,
            "opos_id": pred.opos_id,
            "apos_xy": pred.apos_xy,
            "opos_xy": pred.opos_xy,
            "latency_ms": pred.latency_ms,
            "exec_sub_step": 0,
        }
        return self._cmd(waypoint)

    def _queue_followups(self, waypoints: np.ndarray, index: int) -> list[dict]:
        """Commands for sub-steps 2..exec_waypoints of this chunk.

        ``waypoints`` are cumulative poses in the chunk-start frame, so each sub-step uses
        the per-step SE(2) delta in the previous step's frame. The chunk is cut at the
        horizon and at the first near-zero delta.
        """
        deltas = diff_from_abs(waypoints)
        out: list[dict] = []
        for sub in range(1, self.exec_waypoints):
            idx = index + sub
            if idx >= len(deltas):
                break
            d = deltas[idx]
            if max(float(d[0]), 0.0) < _SUBSTEP_MIN_FWD_M and abs(float(d[2])) < _SUBSTEP_MIN_YAW_RAD:
                break
            out.append(self._cmd(d))
        return out

    def get_info(self) -> dict[str, Any]:
        """The last inference step's prediction, for logging."""
        return self._last
