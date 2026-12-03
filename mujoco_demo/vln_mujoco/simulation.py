from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image, ImageFilter

from .model import CAMERA_HEIGHT, CAMERA_WIDTH, INDOOR, PHYSICS_DT, SOCCER
from .mpc import TRACK_V_MAX, W_MAX
from .robots.base import RobotBackend, VelocityLimits
from .robots.turtlebot import TurtleBotBackend

COMMAND_TIMEOUT_S = 0.35
FRAME_PERIOD_S = 0.05
PITCH_FRAME_PERIOD_S = 1 / 30


@dataclass(frozen=True)
class CameraFrame:
    stamp_ns: int
    rgb: bytes
    jpeg: bytes
    pose: tuple[float, float, float]
    robot_z: float = 0.0
    projection: dict[str, object] | None = None
    viewer_jpeg: bytes | None = None


def camera_projection(
    scene: mujoco.MjvScene, width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT,
) -> dict[str, object]:
    """Copy the actual mono renderer camera, including head pitch and frustum."""
    return _projection(mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1]), width, height)


def _projection(camera: mujoco.MjvGLCamera, width: int, height: int) -> dict[str, object]:
    return {
        "position": camera.pos.tolist(),
        "forward": camera.forward.tolist(),
        "up": camera.up.tolist(),
        "near": float(camera.frustum_near),
        "far": float(camera.frustum_far),
        "top": float(camera.frustum_top),
        "bottom": float(camera.frustum_bottom),
        "center": float(camera.frustum_center),
        "orthographic": bool(camera.orthographic),
        "width": width,
        "height": height,
    }


class Simulation:
    def __init__(self, robot: RobotBackend | None = None) -> None:
        self.robot = robot or TurtleBotBackend()
        self.velocity_limits = getattr(self.robot, "velocity_limits", VelocityLimits(TRACK_V_MAX, W_MAX))
        self.scene = getattr(self.robot, "scene_config", INDOOR)
        self.model = self.robot.model
        self.data = self.robot.data
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._render_task: asyncio.Task | None = None
        self._command = (0.0, 0.0)
        self._command_at = 0.0
        self._pose_generation = 0
        self._frame: CameraFrame | None = None
        self._third_person_frame: CameraFrame | None = None
        self._frame_count = 0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._first_until = 0.0
        self._third_until = 0.0
        self.pitch_visible = False
        self._motion_until = 0.0
        self._ball_velocity = (self.data.joint("football_free").qvel
                               if self.scene == SOCCER else None)

    @property
    def robot_name(self) -> str:
        return self.robot.name

    def start(self) -> None:
        if self._thread is not None or self._render_task is not None:
            return
        self._stop.clear()
        if self.scene == SOCCER and os.environ.get("MUJOCO_GL", "").lower() != "osmesa":
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                # Filament and its macOS swap chain must stay on their owning main thread.
                self._render_task = loop.create_task(self._run_pitch())
                return
        self._thread = threading.Thread(target=self._run, name="mujoco", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._render_task is not None:
            self._render_task.cancel()
            self._render_task = None
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
        self._thread = None

    def request_camera(self, *, navigation: bool = False, third_person: bool = False) -> None:
        if self.scene != SOCCER:
            return
        now = time.monotonic()
        with self._lock:
            if third_person:
                self._third_until = now + 1.0
                cached = self._third_person_frame
            else:
                self._first_until = now + 1.0
                cached = self._frame
            if navigation or cached is None:
                self._motion_until = max(self._motion_until, now + .55)

    def _pitch_active(self, now: float) -> bool:
        if now < self._motion_until:
            return True
        if not self.pitch_visible and now >= max(self._first_until, self._third_until):
            return False
        return np.linalg.norm(self._ball_velocity[:3]) > .012

    def reset(self) -> None:
        with self._lock:
            self.robot.reset()
            self._invalidate_frames()
            self._command = (0.0, 0.0)
            self._command_at = 0.0

    def _invalidate_frames(self) -> None:
        self._pose_generation += 1
        self._motion_until = time.monotonic() + .55
        self._frame = None
        self._third_person_frame = None

    def set_head_pitch(self, degrees: float) -> None:
        with self._lock:
            setter = getattr(self.robot, "set_head_pitch", None)
            if setter is None:
                raise ValueError("This robot has no head pitch control")
            setter(degrees)
            self._invalidate_frames()
            self._motion_until = time.monotonic() + 2.0

    def set_velocity(self, linear: float, angular: float) -> None:
        linear, angular = self.velocity_limits.clamp(linear, angular)
        with self._lock:
            self._command = (linear, angular)
            self._command_at = time.monotonic()
            if linear or angular:
                self._motion_until = self._command_at + 1.25

    def frame(self) -> CameraFrame | None:
        with self._lock:
            return self._frame

    def third_person_frame(self) -> CameraFrame | None:
        with self._lock:
            return self._third_person_frame

    @staticmethod
    def _encode_frame(
        stamp_ns: int,
        rgb: np.ndarray,
        pose: tuple[float, float, float],
        robot_z: float = 0.0,
        projection: dict[str, object] | None = None,
        viewer_size: tuple[int, int] | None = None,
        defocus_mask: np.ndarray | None = None,
    ) -> CameraFrame:
        output = io.BytesIO()
        image = Image.fromarray(rgb)
        if viewer_size and image.size != viewer_size:
            image = image.resize(viewer_size, Image.Resampling.LANCZOS)
        if defocus_mask is not None:
            # Preserve the sharp foreground silhouette at the depth discontinuity.
            mask = Image.fromarray(defocus_mask).filter(ImageFilter.MinFilter(3))
            mask = mask.resize(image.size, Image.Resampling.BILINEAR)
            image = Image.composite(image.filter(ImageFilter.GaussianBlur(2.6)), image, mask)
        viewer_jpeg = None
        if projection and image.size != (CAMERA_WIDTH, CAMERA_HEIGHT):
            image.save(output, format="JPEG", quality=93, subsampling=0)
            viewer_jpeg = output.getvalue()
            output = io.BytesIO()
            # Navigation and its pixel overlays use the original camera resolution.
            image = image.resize((CAMERA_WIDTH, CAMERA_HEIGHT), Image.Resampling.BOX)
        if image.width > CAMERA_WIDTH:
            image.save(output, format="JPEG", quality=93, subsampling=0)
        else:
            image.save(output, format="JPEG", quality=82)
        return CameraFrame(stamp_ns, image.tobytes(), output.getvalue(), pose, robot_z,
                           projection, viewer_jpeg)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            state = self.robot.state()
            x, y, z, yaw = state.pose
            linear, angular = state.velocity
            command = self._command
            frame = self._frame or self._third_person_frame
            times = self._frame_times
            fps = 0.0
            if len(times) > 1 and time.monotonic() - times[-1] < 1.0:
                fps = (len(times) - 1) / (times[-1] - times[0])
            snapshot = {
                "pose": {"x": x, "y": y, "z": z, "yaw": yaw},
                "velocity": {"linear": linear, "angular": angular},
                "command": {"linear": command[0], "angular": command[1]},
                "sim_time": float(self.data.time),
                "camera": {
                    "ready": frame is not None,
                    "stamp_ns": frame.stamp_ns if frame is not None else None,
                    "fps": fps,
                },
            }
            if state.telemetry:
                snapshot["backend"] = state.telemetry
            return snapshot

    def _advance(self, now: float) -> None:
        command = self._command
        if self._command_at and now - self._command_at > COMMAND_TIMEOUT_S:
            command = (0.0, 0.0)
            self._command = command
        self.robot.step(command)

    def _run(self) -> None:
        for delay in self._ticks(physical_materials=False):
            self._stop.wait(delay)

    async def _run_pitch(self) -> None:
        for delay in self._ticks(physical_materials=True):
            await asyncio.sleep(delay)

    def _ticks(self, *, physical_materials: bool):
        width, height = self.scene.viewer_size
        if self.scene == SOCCER:
            while not self._stop.is_set() and not self._pitch_active(time.monotonic()):
                yield .10
            if self._stop.is_set():
                return
        with ExitStack() as stack:
            def open_capture():
                if physical_materials:
                    from .pitch_renderer import PitchRenderer

                    pitch_renderer = PitchRenderer(self.model, width, height, self.robot.camera_name)
                    capture = pitch_renderer.capture
                else:
                    renderer = stack.enter_context(mujoco.Renderer(self.model, height=height, width=width))

                    def capture(data, follow_camera, *, first_view, third_view):
                        first_rgb = third_rgb = eye = None
                        if first_view:
                            renderer.update_scene(data, camera=self.robot.camera_name)
                            eye = mujoco.mjv_averageCamera(*renderer.scene.camera)
                            first_rgb = renderer.render()
                        if third_view:
                            renderer.update_scene(data, camera=follow_camera)
                            third_rgb = renderer.render()
                        return first_rgb, third_rgb, eye, None

                return capture

            capture = None
            encoders = stack.enter_context(ThreadPoolExecutor(max_workers=2))
            pending = None
            third_person_camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(third_person_camera)
            next_step = time.monotonic()
            next_frame = next_step
            while not self._stop.is_set():
                now = time.monotonic()
                if now < next_step:
                    yield next_step - now
                    continue
                if pending is not None:
                    generation, first, third = pending
                    if all(job is None or job.done() for job in (first, third)):
                        pair = tuple(job.result() if job else None for job in (first, third))
                        with self._lock:
                            if generation == self._pose_generation:
                                self._frame, self._third_person_frame = pair
                                self._frame_count += 1
                                if self._frame_times and now - self._frame_times[-1] >= 1.0:
                                    self._frame_times.clear()
                                self._frame_times.append(now)
                        pending = None
                if self.scene == SOCCER and pending is None and not self._pitch_active(now):
                    next_step = now + .10
                    yield .10
                    continue
                with self._lock:
                    # Catch up physics between frames even when rendering takes a full frame period.
                    next_step = max(next_step, now - 0.25)
                    while next_step <= now:
                        self._advance(now)
                        next_step += PHYSICS_DT
                if pending is None and now >= next_frame:
                    capture_start = time.monotonic()
                    with self._lock:
                        follow_camera = self.robot.third_person_camera(third_person_camera)
                        first_view = self.scene != SOCCER or now < self._first_until
                        third_view = self.scene != SOCCER or now < self._third_until
                    if not (first_view or third_view):
                        yield max(0, next_step - time.monotonic())
                        continue
                    with self._lock:
                        if capture is None:
                            capture = open_capture()
                        rgb, third_person_rgb, eye, defocus = capture(
                            self.data, follow_camera, first_view=first_view, third_view=third_view,
                        )
                        projection = _projection(eye, width, height) if eye is not None else None
                        x, y, z, yaw = self.robot.state().pose
                        capture_pose = (x, y, yaw)
                        generation = self._pose_generation
                    stamp_ns = time.time_ns()
                    # Hold the render target until both encoders finish reading it.
                    size = (width, height)
                    first = third = None
                    if rgb is not None:
                        first = encoders.submit(self._encode_frame, stamp_ns, rgb, capture_pose,
                                                z, projection, size)
                    if third_person_rgb is not None:
                        third = encoders.submit(self._encode_frame, stamp_ns, third_person_rgb,
                                                capture_pose, z, None, size, defocus)
                    pending = generation, first, third
                    if self.scene == SOCCER:
                        # Leave time for input, physics and the desktop between GPU submissions.
                        render_time = time.monotonic() - capture_start
                        next_frame = capture_start + max(PITCH_FRAME_PERIOD_S, 1.5 * render_time)
                    else:
                        next_frame = now + FRAME_PERIOD_S
                yield 0
