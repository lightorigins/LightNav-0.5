from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from pathlib import Path
from urllib.parse import urlparse

from aiohttp import WSMsgType, web

from .catalog import DemoCatalog
from .model import SOCCER
from .mpc import (
    A_MAX_V,
    A_MAX_W,
    CONTROL_RATE_HZ,
    HORIZON,
    MPC_DT_S,
    OBJNAV_V_MAX,
    ODOM_MATCH_MAX_GAP_S,
    ODOM_TIMEOUT_S,
    Q_WEIGHTS,
    R_WEIGHTS,
    WAYPOINT_DT_S,
    MpcTracker,
    project_body_to_world,
)
from .pitch_web import PitchWebScene
from .simulation import Simulation
from .vln_client import VlnClient

WEB_DIR = Path(__file__).resolve().parent / "web"


def empty_vln_result() -> dict[str, object]:
    return {
        "latency_ms": None,
        "visible": None,
        "stop": None,
        "apos_state": None,
        "opos_state": None,
        "apos_px": None,
        "opos_px": None,
    }


class VlnMujocoServer:
    def __init__(self, *, default_vln_server: str = "", simulation: Simulation | None = None,
                 catalog: DemoCatalog | None = None, robot_id: str = "turtlebot") -> None:
        self.simulation = simulation or Simulation()
        self.catalog = catalog or DemoCatalog()
        self.robot_id = robot_id
        self.switching = False
        self.generation = 0
        self.vln = VlnClient(logging.getLogger("vln_mujoco.vln"), default_vln_server)
        self.sockets: set[web.WebSocketResponse] = set()
        self.manual_owner: web.WebSocketResponse | None = None
        self.auto_owner: web.WebSocketResponse | None = None
        self.pitch_web = PitchWebScene(self.simulation) if self.simulation.scene == SOCCER else None
        self.pitch_viewers = set()
        self.update_task: asyncio.Task | None = None
        self.last_frame_stamp = 0
        self.waypoints: tuple[tuple[float, float, float], ...] = ()
        self.last_result = empty_vln_result()
        self.world_waypoints: tuple[tuple[float, float, float], ...] = ()
        self.path_origin: tuple[float, float, float] | None = None
        self.auto_command = (0.0, 0.0)
        limits = self.simulation.velocity_limits
        self.mpc = MpcTracker(v_max=min(OBJNAV_V_MAX, limits.linear), w_max=limits.angular)
        self.capture_poses: dict[int, tuple[float, float, float]] = {}
        self._last_runtime_signature: tuple[object, ...] | None = None

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/ws", self.websocket)
        app.router.add_get("/api/health", self.health)
        app.router.add_get("/api/camera.jpg", self.camera)
        app.router.add_get("/api/third-person.jpg", self.third_person_camera)
        app.router.add_get("/api/pitch.bin", self.pitch_geometry)
        app.router.add_static("/static", WEB_DIR)
        app.on_startup.append(self.on_startup)
        app.on_shutdown.append(self.on_shutdown)
        return app

    async def on_startup(self, _app: web.Application) -> None:
        self.simulation.start()
        self.update_task = asyncio.create_task(self.update_loop())

    async def on_shutdown(self, _app: web.Application) -> None:
        if self.update_task is not None:
            self.update_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.update_task
        self.vln.stop()
        self.vln.close()
        self.mpc.close()
        self.simulation.set_velocity(0.0, 0.0)
        self.simulation.stop()
        for socket in tuple(self.sockets):
            await socket.close(code=1001, message=b"server shutdown")

    async def index(self, _request: web.Request) -> web.FileResponse:
        return web.FileResponse(WEB_DIR / "index.html")

    async def health(self, _request: web.Request) -> web.Response:
        return web.json_response({"ok": True, **self.snapshot(None)})

    async def pitch_geometry(self, _request):
        if self.pitch_web is None:
            raise web.HTTPNotFound()
        return web.Response(body=self.pitch_web.geometry(), content_type="application/octet-stream",
                            headers={"Content-Encoding": "gzip"})

    async def camera(self, _request: web.Request) -> web.Response:
        self.simulation.request_camera()
        frame = self.simulation.frame()
        return self.camera_response(frame)

    async def third_person_camera(self, _request: web.Request) -> web.Response:
        self.simulation.request_camera(third_person=True)
        frame = self.simulation.third_person_frame()
        return self.camera_response(frame)

    @staticmethod
    def camera_response(frame) -> web.Response:
        if frame is None:
            raise web.HTTPServiceUnavailable(text="camera is warming up")
        return web.Response(
            body=frame.viewer_jpeg or frame.jpeg,
            content_type="image/jpeg",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "X-Camera-Projection": json.dumps(frame.projection, separators=(",", ":")),
            },
        )

    async def websocket(self, request: web.Request) -> web.WebSocketResponse:
        origin = request.headers.get("Origin")
        if origin and urlparse(origin).netloc != request.host:
            raise web.HTTPForbidden(text="invalid WebSocket origin")
        socket = web.WebSocketResponse(heartbeat=20.0)
        await socket.prepare(request)
        self.sockets.add(socket)
        await socket.send_json({"type": "snapshot", "data": self.snapshot(socket)})
        try:
            async for message in socket:
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    payload = message.json()
                except Exception:
                    await self.result(socket, False, "invalid JSON")
                    continue
                if isinstance(payload, dict):
                    await self.handle_message(socket, payload)
        finally:
            self.sockets.discard(socket)
            self.pitch_viewers.discard(socket)
            self.simulation.pitch_visible = bool(self.pitch_viewers)
            if self.manual_owner is socket:
                self.manual_owner = None
                self.simulation.set_velocity(0.0, 0.0)
            if self.auto_owner is socket:
                self.stop_vln()
            await self.broadcast()
        return socket

    async def handle_message(self, socket: web.WebSocketResponse, payload: dict) -> None:
        kind = str(payload.get("type", ""))
        if kind == "select_setup":
            await self.select_setup(socket, payload)
            return
        if getattr(self, "switching", False):
            return
        if kind == "pitch_view" and self.pitch_web is not None:
            if payload.get("visible") is True:
                self.pitch_viewers.add(socket)
                await socket.send_json({"type": "pitch_pose", "data": self.pitch_web.pose()})
            else:
                self.pitch_viewers.discard(socket)
            self.simulation.pitch_visible = bool(self.pitch_viewers)
            return
        if kind == "set_server_url":
            if self.auto_owner is not None:
                await self.result(socket, False, "stop VLN before changing the server URL")
                return
            try:
                url = self.vln.set_server_url(str(payload.get("server_url", "")))
            except ValueError as exc:
                await self.result(socket, False, str(exc))
            else:
                message = f"VLN Server: {url}" if url else "VLN Server configuration cleared"
                await self.result(socket, True, message, server_url=url)
            return
        if kind == "set_vln":
            if not bool(payload.get("enabled")):
                self.stop_vln()
                await self.result(socket, True, "VLN stopped")
                return
            if self.manual_owner not in {None, socket} or self.auto_owner not in {None, socket}:
                await self.result(socket, False, "another page owns robot control")
                return
            if payload.get("execution_mode", "continuous") != "continuous":
                await self.result(socket, False, "Only continuous MPC navigation is supported")
                return
            instruction = str(payload.get("instruction", "")).strip()
            if len(instruction) > 500:
                await self.result(socket, False, "instruction is too long")
                return
            try:
                if "pointgoal" in payload or "pointgoal_world_xy" in payload:
                    raise ValueError("This service accepts text navigation instructions")
                self.vln.start(instruction)
            except ValueError as exc:
                await self.result(socket, False, str(exc))
                return
            if self.manual_owner is not None:
                self.manual_owner = None
            self.auto_owner = socket
            self.clear_world_path()
            self.auto_command = (0.0, 0.0)
            self.waypoints = ()
            self.last_result = empty_vln_result()
            self.capture_poses.clear()
            self.mpc.reset()
            self.simulation.set_velocity(0.0, 0.0)
            await self.result(socket, True, "VLN started")
            return
        if kind == "acquire_control":
            if self.manual_owner not in {None, socket} or self.auto_owner not in {None, socket}:
                await self.result(socket, False, "another page owns robot control")
                return
            self.stop_vln()
            self.manual_owner = socket
            await self.result(socket, True, "manual control acquired")
            return
        if kind == "release_control":
            if self.manual_owner is socket:
                self.manual_owner = None
                self.simulation.set_velocity(0.0, 0.0)
            await self.result(socket, True, "manual control released")
            return
        if kind == "set_head_pitch":
            if self.manual_owner not in {None, socket} or self.auto_owner not in {None, socket}:
                await self.result(socket, False, "another page owns robot control")
                return
            degrees = payload.get("degrees")
            if type(degrees) not in (int, float):
                await self.result(socket, False, "invalid head pitch")
                return
            try:
                self.simulation.set_head_pitch(degrees)
            except ValueError as exc:
                await self.result(socket, False, str(exc))
            return
        if kind == "twist":
            if self.manual_owner is not socket:
                await self.result(socket, False, "acquire manual control first")
                return
            try:
                linear = float(payload.get("linear", 0.0))
                angular = float(payload.get("angular", 0.0))
            except (TypeError, ValueError):
                await self.result(socket, False, "velocity must be numeric")
                return
            if not all(math.isfinite(value) for value in (linear, angular)):
                await self.result(socket, False, "velocity must be finite")
                return
            self.simulation.set_velocity(linear, angular)
            return
        if kind == "stop":
            self.manual_owner = None
            self.stop_vln()
            self.simulation.set_velocity(0.0, 0.0)
            await self.result(socket, True, "robot stopped")
            return
        if kind == "reset":
            self.manual_owner = None
            self.stop_vln()
            self.simulation.reset()
            await self.result(socket, True, "simulation reset")
            return
        await self.result(socket, False, "unknown command")

    async def select_setup(self, socket, payload) -> None:
        if self.switching or self.auto_owner is not None or self.manual_owner not in (None, socket):
            await self.result(socket, False, "Stop navigation or release control before switching")
            return
        self.switching = True
        try:
            self.simulation.set_velocity(0.0, 0.0)
            scene, robot = payload.get("scene"), payload.get("robot")
            if not isinstance(scene, str) or not isinstance(robot, str):
                raise ValueError("Select a scene and a robot")
            backend = await asyncio.to_thread(self.catalog.build, scene, robot)
            replacement = Simulation(backend)
            limits = replacement.velocity_limits
            tracker = MpcTracker(v_max=min(OBJNAV_V_MAX, limits.linear), w_max=limits.angular)
            if socket.closed:
                tracker.close()
                return
            self.stop_vln()
            self.simulation.stop()
            self.mpc.close()
            self.mpc = tracker
            self.simulation = replacement
            self.pitch_web = PitchWebScene(replacement) if replacement.scene == SOCCER else None
            self.pitch_viewers.clear()
            self.manual_owner = None
            self.robot_id = robot
            self.generation += 1
            self.last_frame_stamp = 0
            self.simulation.start()
        except (ValueError, OSError, RuntimeError) as exc:
            await self.result(socket, False, str(exc))
            return
        finally:
            self.switching = False
        await self.broadcast()

    def clear_world_path(self) -> None:
        self.world_waypoints = ()
        self.path_origin = None

    def stop_vln(self) -> None:
        self.clear_world_path()
        self.auto_owner = None
        self.auto_command = (0.0, 0.0)
        self.waypoints = ()
        self.last_result = empty_vln_result()
        self.capture_poses.clear()
        self.mpc.reset()
        self.vln.stop()
        self.simulation.set_velocity(0.0, 0.0)

    async def result(
        self,
        socket: web.WebSocketResponse,
        ok: bool,
        message: str,
        **details: object,
    ) -> None:
        await socket.send_json(
            {"type": "command_result", "ok": ok, "message": message, **details}
        )
        await self.broadcast()

    def snapshot(self, socket: web.WebSocketResponse | None) -> dict[str, object]:
        scene = self.simulation.scene
        vln = self.vln.snapshot()
        mpc_state = "ERROR" if self.mpc.error else (
            "RUNNING" if self.auto_owner is not None else "IDLE"
        )
        return {
            "scene": {"id": scene.id, "name": scene.name, "dataset": scene.dataset},
            "setup": {"generation": self.generation, "scene": "soccer" if scene == SOCCER else "indoor",
                      "robot": self.robot_id, "options": self.catalog.options()},
            "robot": {"name": self.simulation.robot_name, "connected": True},
            "simulation": self.simulation.snapshot(),
            "vln": {
                "world_waypoints": self.world_waypoints,
                "path_origin": self.path_origin,
                "state": vln.state,
                "connected": vln.connected,
                "server_url": vln.server_url,
                "instruction": vln.instruction,
                "sequence": vln.sequence,
                "error": vln.error,
                "waypoints": [list(point) for point in self.waypoints],
                **self.last_result,
            },
            "mpc": {
                "state": mpc_state,
                "error": self.mpc.error,
                "solve_ms": self.mpc.solve_ms,
                "command": {
                    "linear": self.auto_command[0],
                    "angular": self.auto_command[1],
                },
                "parameters": {
                    "control_rate_hz": CONTROL_RATE_HZ,
                    "horizon": HORIZON,
                    "mpc_dt_s": MPC_DT_S,
                    "waypoint_dt_s": WAYPOINT_DT_S,
                    "track_v_max": self.simulation.velocity_limits.linear,
                    "objnav_v_max": self.mpc.v_max,
                    "w_max": self.simulation.velocity_limits.angular,
                    "a_max_v": A_MAX_V,
                    "a_max_w": A_MAX_W,
                    "q_x": Q_WEIGHTS[0],
                    "q_y": Q_WEIGHTS[1],
                    "q_yaw": Q_WEIGHTS[2],
                    "r_v": R_WEIGHTS[0],
                    "r_w": R_WEIGHTS[1],
                    "odom_match_max_gap_s": ODOM_MATCH_MAX_GAP_S,
                    "odom_timeout_s": ODOM_TIMEOUT_S,
                },
            },
            "control": {
                "manual": self.manual_owner is socket and socket is not None,
                "auto": self.auto_owner is socket and socket is not None,
                "locked": self.manual_owner not in {None, socket} or self.auto_owner not in {None, socket},
                "source": "vln" if self.auto_owner is not None else ("manual" if self.manual_owner is not None else "idle"),
            },
        }

    async def broadcast(self) -> None:
        self._last_runtime_signature = self.runtime_signature()
        for socket in tuple(self.sockets):
            if socket.closed:
                self.sockets.discard(socket)
                continue
            with contextlib.suppress(ConnectionError, RuntimeError):
                await socket.send_json({"type": "runtime", "data": self.snapshot(socket)})

    def runtime_signature(self) -> tuple[object, ...]:
        simulation = self.simulation.snapshot()
        pose = simulation["pose"]
        velocity = simulation["velocity"]
        command = simulation["command"]
        camera = simulation["camera"]
        vln = self.vln.snapshot()
        return (
            round(float(simulation["sim_time"]), 1),  # keep the page clock ticking while idle
            *(round(float(pose[key]), 6) for key in ("x", "y", "z", "yaw")),
            *(round(float(velocity[key]), 6) for key in ("linear", "angular")),
            *(round(float(command[key]), 6) for key in ("linear", "angular")),
            simulation.get("backend", {}).get("head_pitch", {}).get("degrees"),
            camera["stamp_ns"],
            bool(camera["fps"]),
            vln.state,
            vln.connected,
            vln.server_url,
            vln.instruction,
            vln.sequence,
            vln.error,
            self.world_waypoints,
            self.waypoints,
            self.last_result["latency_ms"],
            self.last_result["visible"],
            self.last_result["stop"],
            self.last_result["apos_state"],
            self.last_result["opos_state"],
            self.last_result["apos_px"],
            self.last_result["opos_px"],
            self.mpc.error,
            self.mpc.solve_ms,
            self.auto_command,
            self.manual_owner is not None,
            self.auto_owner is not None,
        )

    async def update_loop(self) -> None:
        control_period_s = 1.0 / CONTROL_RATE_HZ
        next_control_s = time.monotonic()
        next_ui = next_pose = 0.0
        last_pose = None
        while True:
            if self.auto_owner is not None:
                self.simulation.request_camera(navigation=True)
            frame = self.simulation.frame()
            if frame is not None and frame.stamp_ns != self.last_frame_stamp:
                if self.vln.offer_frame(frame.stamp_ns, frame.jpeg):
                    self.last_frame_stamp = frame.stamp_ns
                    self.capture_poses[frame.stamp_ns] = frame.pose
                    while len(self.capture_poses) > 32:
                        self.capture_poses.pop(next(iter(self.capture_poses)))
            for result in self.vln.take_results():
                self.waypoints = result.waypoints
                self.last_result = {
                    "latency_ms": result.latency_ms,
                    "visible": result.visible,
                    "stop": result.stop,
                    "apos_state": result.apos_state,
                    "opos_state": result.opos_state,
                    "apos_px": result.apos_px,
                    "opos_px": result.opos_px,
                }
                capture_pose = self.capture_poses.pop(result.stamp_ns, None)
                if capture_pose is not None:
                    self.world_waypoints = tuple(
                        tuple(float(value) for value in point)
                        for point in project_body_to_world(result.waypoints, capture_pose)
                    )
                    self.path_origin = capture_pose
                if result.stop is True:
                    self.auto_command = (0.0, 0.0)
                    self.simulation.set_velocity(0.0, 0.0)
                    self.auto_owner = None
                    self.capture_poses.clear()
                    self.mpc.reset()
                    self.vln.stop()
                    break
                if capture_pose is None:
                    self.mpc.reset()
                    self.mpc.error = "missing robot pose for VLN capture timestamp"
                    self.auto_command = (0.0, 0.0)
                    self.simulation.set_velocity(0.0, 0.0)
                    continue
                self.mpc.set_body_path(result.waypoints, capture_pose)
                self.auto_command = self.mpc.command

            solved_command = self.mpc.poll()
            if solved_command is not None:
                self.auto_command = solved_command
                if self.auto_owner is not None:
                    self.simulation.set_velocity(*self.auto_command)

            now_s = time.monotonic()
            if self.auto_owner is not None and now_s >= next_control_s:
                simulation = self.simulation.snapshot()
                pose = simulation["pose"]
                self.mpc.submit((pose["x"], pose["y"], pose["yaw"]))
                self.simulation.set_velocity(*self.auto_command)
                while next_control_s <= now_s:
                    next_control_s += control_period_s
            elif self.auto_owner is None:
                next_control_s = now_s
            if self.pitch_viewers and now_s >= next_pose:
                revision = self.simulation.data.time, self.simulation._pose_generation
                if revision != last_pose:
                    packet = json.dumps({"type": "pitch_pose", "data": self.pitch_web.pose()}, separators=(",", ":"))
                    for viewer in tuple(self.pitch_viewers):
                        if not viewer.closed:
                            with contextlib.suppress(ConnectionError, RuntimeError):
                                await viewer.send_str(packet)
                    last_pose = revision
                    next_pose = max(next_pose + 1 / 60, now_s)
            if self.sockets and now_s >= next_ui:
                if self.runtime_signature() != self._last_runtime_signature:
                    await self.broadcast()
                next_ui = now_s + (.1 if self.pitch_web else 0)
            delay = max(.001, min(.01, next_pose - time.monotonic())) if self.pitch_viewers and next_pose > now_s else .01
            await asyncio.sleep(delay)
