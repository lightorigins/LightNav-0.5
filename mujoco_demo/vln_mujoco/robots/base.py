from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, TypeAlias

import mujoco

Twist2D: TypeAlias = tuple[float, float]
RobotPose: TypeAlias = tuple[float, float, float, float]
RenderCamera: TypeAlias = str | mujoco.MjvCamera


@dataclass(frozen=True)
class VelocityLimits:
    linear: float
    angular: float

    def clamp(self, linear: float, angular: float) -> Twist2D:
        if not math.isfinite(linear) or not math.isfinite(angular):
            return 0.0, 0.0
        return (
            max(-self.linear, min(linear, self.linear)),
            max(-self.angular, min(angular, self.angular)),
        )


@dataclass(frozen=True)
class RobotState:
    pose: RobotPose
    velocity: Twist2D
    telemetry: dict[str, object] = field(default_factory=dict)


class RobotBackend(Protocol):
    name: str
    camera_name: str
    model: mujoco.MjModel
    data: mujoco.MjData

    def reset(self) -> None: ...

    def step(self, command: Twist2D) -> None: ...

    def state(self) -> RobotState: ...

    def third_person_camera(self, camera: mujoco.MjvCamera) -> RenderCamera: ...
