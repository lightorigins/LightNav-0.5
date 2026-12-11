#!/usr/bin/env python3
"""IndoorUAV-VLN, a ground model flown at a fixed altitude (zero-shot): evaluation client.

Drives a running ``lightnav-serve`` (``--task vlnce``) through the routes of IndoorUAV-VLN's
``test_seen`` / ``test_unseen`` splits and writes one trajectory file per route in the format
IndoorUAV-Agent's ``eval_metric/vln_metric.py`` reads. ``score_indooruav.py`` then scores them.
This is the setting of the "zero-shot" rows of the LightNav-0.5 report's aerial figure; see
docs/EVAL_INDOORUAV.md for the protocol and how it relates to upstream's online evaluation.

    python indooruav/indooruav_level_eval.py --data-root /data/Indoor_UAV --split unseen \
        --server ws://localhost:8050 --out runs/indooruav_unseen

Per route:

- Start at the route's first posture; the goal is its last. Instruction: the route's
  ``instruction.json`` sentence, given in full at every decision.
- Camera: one forward pinhole camera at the pose, level, HFOV 90, rendered by habitat-sim at
  1280x720 and box-downscaled to 640x360 (IndoorUAV's screenshot size), sent as JPEG.
- A decision: the model returns 10 waypoints ``[forward_m, lateral_m, yaw_rad]`` covering 1 s,
  cumulative from the pose of the decision. Altitude never changes (the model has no vertical
  output; up = 0). Like upstream's online evaluation the camera is teleported to the 10th
  waypoint -- no physics, no collision. With ``--history all`` (default) the 9 poses before it
  are rendered too and sent as history-only frames (``instruction: null``), so the model sees
  frames one control step (0.1 s) apart, as in training.
- The route ends when the model holds still -- STOP, or a decision that moves less than 0.2 m
  and turns less than 15 deg, upstream's rule for finishing an instruction
  (``termination_reason: no_more_instructions``) -- or after 60 decisions
  (``termination_reason: max_steps``).

Runs under the habitat-sim interpreter (Python >= 3.9). Needs ``habitat_sim``, ``numpy``,
``Pillow`` and ``websocket-client``. The dataset is IndoorUAV (ModelScope
``valyentine/Indoor_UAV``): ``test_{seen,unseen}.csv``, ``without_screenshot.zip`` (or its
extracted folder) and ``scene_datasets/``.
"""

from __future__ import annotations

import argparse
import base64
import csv
import glob
import io
import json
import math
import multiprocessing
import os
import sys
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

MAX_DECISIONS = 60  # upstream online_eval/vln_eval/vln_controller.py MAX_INFERENCE_STEPS
STILL_M = 0.2  # upstream check_update_condition: a decision this close ...
STILL_YAW_RAD = math.pi / 12  # ... and turning less than this finishes the instruction
NATIVE_SIZE = (1280, 720)  # upstream test_sim.py renders 720x1280
FRAME_SIZE = (640, 360)  # IndoorUAV's screenshots; the frames sent to the model
HFOV_DEG = 90.0  # habitat-sim's default, as upstream's online evaluation renders every scene
JPEG_QUALITY = 90


# --------------------------------------------------------------------------- dataset


def read_json_bytes(data):
    """IndoorUAV's json files are UTF-8, a few of them GBK."""
    try:
        return json.loads(data.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(data.decode("gbk", errors="replace"))


class Routes:
    """Route files from ``without_screenshot.zip`` or its extracted ``without_screenshot/``."""

    def __init__(self, data_root):
        root = Path(data_root)
        self.zip = None
        self.dir = None
        for cand in (root / "without_screenshot.zip", root / "full" / "without_screenshot.zip"):
            if cand.is_file():
                self.zip = zipfile.ZipFile(cand)
                return
        for cand in (root / "without_screenshot", root / "full" / "without_screenshot"):
            if cand.is_dir():
                self.dir = cand
                return
        raise FileNotFoundError(f"no without_screenshot.zip or without_screenshot/ under {root}")

    def read(self, route, name):
        rel = f"{route.strip('/')}/{name}"
        if self.zip is not None:
            return read_json_bytes(self.zip.read(f"without_screenshot/{rel}"))
        return read_json_bytes((self.dir / rel).read_bytes())


def find_file(data_root, names):
    root = Path(data_root)
    for name in names:
        for cand in (root / name, root / "sample" / "meta" / name, root / "meta" / name):
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"none of {names} under {root}")


def load_split(data_root, split):
    """``[(row, traj_path, difficulty)]`` of ``test_<split>.csv``, in file order."""
    path = find_file(data_root, [f"test_{split}.csv"])
    with open(path, newline="") as f:
        return [(n, r["traj_path"], r.get("difficulty", "")) for n, r in enumerate(csv.DictReader(f))]


def route_parts(route):
    group, scene, traj = route.strip("/").split("/")
    return group, scene, traj


def scene_file(scene_root, group, scene):
    """Upstream online_eval/vln_eval/utils.py get_glb_path, rooted at ``scene_root``."""
    kind = group.split("_")[0]
    root = Path(scene_root)
    if kind == "mp3d":
        path = root / "mp3d" / scene / f"{scene}.glb"
    elif kind == "gibson":
        path = root / "gibson" / f"{scene}.glb"
    elif kind == "replica":
        path = root / "replica" / scene / "habitat" / "mesh_preseg_semantic.ply"
    elif kind == "hm3d":
        folders = sorted(glob.glob(str(root / "hm3d" / f"*{scene}*")))
        if not folders:
            raise FileNotFoundError(f"no folder matching *{scene}* under {root / 'hm3d'}")
        path = Path(folders[0]) / f"{scene}.basis.glb"
        if not path.exists():
            others = sorted(glob.glob(os.path.join(folders[0], f"*{scene}*.glb")))
            if others:
                path = Path(others[0])
    else:
        raise ValueError(f"unknown scene group {group}")
    if not path.exists():
        raise FileNotFoundError(path)
    return str(path)


# --------------------------------------------------------------------------- geometry
#
# A posture is IndoorUAV's [p0, p1, p2, a_deg]: p2 is the height, and the heading is
# (sin a, -cos a) in the (p0, p1) plane -- a grows when the drone turns right. In habitat's
# world frame (y up, a camera looks down -z) the same pose is x = p0, y = p2, z = p1 and a
# rotation of yaw = -radians(a) about +y. The model's waypoints are in the body frame at the
# decision pose: +forward, +lateral = left, +yaw = counter-clockwise (left), so they add to
# the habitat yaw directly.


def posture_to_pose(p):
    return {"x": float(p[0]), "y": float(p[2]), "z": float(p[1]), "yaw": -math.radians(float(p[3]))}


def pose_to_coords(pose):
    """The trajectory entry upstream's controller records: [p0, p1, p2, a_rad]."""
    return [pose["x"], pose["z"], pose["y"], -pose["yaw"]]


def apply_waypoint(pose, forward_m, lateral_m, yaw_rad):
    """The pose a body-frame waypoint, measured from ``pose``, puts the drone at (same height)."""
    th = pose["yaw"]
    fx, fz = -math.sin(th), -math.cos(th)  # habitat forward at heading th
    lx, lz = -math.cos(th), math.sin(th)  # habitat left at heading th
    return {
        "x": pose["x"] + forward_m * fx + lateral_m * lx,
        "y": pose["y"],
        "z": pose["z"] + forward_m * fz + lateral_m * lz,
        "yaw": th + yaw_rad,
    }


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def is_still(pose, target):
    """Upstream's rule: the new pose within 0.2 m and 15 deg of the pose it was asked at."""
    dist = math.sqrt(
        (target["x"] - pose["x"]) ** 2 + (target["y"] - pose["y"]) ** 2 + (target["z"] - pose["z"]) ** 2
    )
    return dist < STILL_M and abs(wrap_angle(target["yaw"] - pose["yaw"])) < STILL_YAW_RAD


def parse_waypoints(actions):
    """``[[forward, lateral, yaw], ...]`` from a ``next`` response's ``actions`` field."""
    if actions is None:
        return []
    rows = actions.get("actions", []) if isinstance(actions, dict) else actions
    if rows and isinstance(rows[0], (int, float)):
        rows = [rows[i : i + 3] for i in range(0, len(rows), 3)]
    return [[float(r[0]), float(r[1]), float(r[2])] for r in rows]


# --------------------------------------------------------------------------- rendering


def _scene_worker(path, gpu, conn):
    """One habitat-sim Simulator per scene, in its own process: habitat-sim keeps memory from
    every Simulator a process creates, so a long run would otherwise grow without bound."""
    import habitat_sim
    import magnum as mn
    import quaternion

    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = "rgb"
    spec.sensor_type = habitat_sim.SensorType.COLOR
    spec.resolution = [NATIVE_SIZE[1], NATIVE_SIZE[0]]
    spec.hfov = mn.Deg(HFOV_DEG)
    spec.position = mn.Vector3(0.0, 0.0, 0.0)
    spec.orientation = mn.Vector3(0.0, 0.0, 0.0)
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = path
    sim_cfg.enable_physics = False
    sim_cfg.gpu_device_id = gpu
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [spec]
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
    agent = sim.initialize_agent(0)
    conn.send(("ready", None))
    while True:
        kind, pose = conn.recv()
        if kind == "stop":
            sim.close()
            return
        try:
            state = habitat_sim.AgentState()
            state.position = np.array([pose["x"], pose["y"], pose["z"]], dtype=np.float32)
            half = float(pose["yaw"]) / 2.0
            state.rotation = quaternion.quaternion(math.cos(half), 0.0, math.sin(half), 0.0)
            agent.set_state(state, reset_sensors=True)
            rgb = np.asarray(sim.get_sensor_observations()["rgb"])[..., :3]
            small = Image.fromarray(np.ascontiguousarray(rgb)).resize(FRAME_SIZE, Image.BOX)
            buf = io.BytesIO()
            small.save(buf, format="JPEG", quality=JPEG_QUALITY)
            conn.send(("ok", buf.getvalue()))
        except Exception as error:  # noqa: BLE001 - reported to the parent
            conn.send(("error", repr(error)))


class Renderer:
    """Renders a pose of the current scene to JPEG bytes (640x360)."""

    def __init__(self, gpu=0):
        self.gpu = gpu
        self.path = None
        self.proc = None
        self.conn = None
        self.ctx = multiprocessing.get_context("spawn")

    def load(self, path):
        if path == self.path:
            return
        self.close()
        parent, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_scene_worker, args=(path, self.gpu, child), daemon=True)
        self.proc.start()
        if not parent.poll(600):
            raise RuntimeError(f"habitat-sim did not load {path} within 600 s")
        kind, _ = parent.recv()
        if kind != "ready":
            raise RuntimeError(f"habitat-sim failed to load {path}")
        self.conn, self.path = parent, path

    def render(self, pose):
        self.conn.send(("render", pose))
        kind, value = self.conn.recv()
        if kind != "ok":
            raise RuntimeError(f"render failed at {pose}: {value}")
        return value

    def close(self):
        if self.conn is not None:
            try:
                self.conn.send(("stop", None))
            except (BrokenPipeError, OSError):
                pass
        if self.proc is not None:
            self.proc.join(30)
            if self.proc.is_alive():
                self.proc.kill()
        self.proc = self.conn = self.path = None


# --------------------------------------------------------------------------- policy client


class LightNavClient:
    """One ``lightnav-serve`` session (docs/PROTOCOL.md): reset per route, next per frame."""

    def __init__(self, url, timeout_s=120.0, embodiment=None):
        import websocket  # websocket-client

        self.url, self.timeout_s, self.embodiment = url, timeout_s, embodiment
        self._websocket = websocket
        self.ws = None
        self.seq = 0
        self.connect()

    def connect(self):
        self.ws = self._websocket.create_connection(self.url, timeout=self.timeout_s, max_size=None)
        reply = self.call("login", {"clientId": f"indooruav-{uuid.uuid4().hex[:8]}-{os.getpid()}"})
        self.login = reply
        dt = reply.get("waypoint_dt_s")
        if dt is not None and abs(float(dt) - 0.1) > 1e-6:
            raise RuntimeError(f"expected a 10 Hz checkpoint (waypoint_dt_s 0.1), got {dt}")

    def call(self, action, data):
        self.ws.send(json.dumps({"action": action, "data": data}))
        reply = json.loads(self.ws.recv()).get("data", {})
        if reply.get("rc") != 0:
            raise RuntimeError(f"{action} failed: {reply.get('msg')}")
        return reply

    def reset(self):
        data = {"camera": "pinhole"}
        if self.embodiment is not None:
            data["embodiment"] = self.embodiment
        self.call("reset", data)
        self.seq = 0

    def send(self, jpeg, instruction):
        """A frame; with an instruction the model runs on it and the prediction is returned."""
        self.seq += 1
        return self.call(
            "next",
            {"seq": self.seq, "image": base64.b64encode(jpeg).decode("ascii"), "instruction": instruction},
        )

    def close(self):
        if self.ws is not None:
            self.ws.close()


# --------------------------------------------------------------------------- one route


def run_route(client, renderer, routes, scene_root, row, route, difficulty, split, history):
    posture = routes.read(route, "posture.json")
    instruction = str(routes.read(route, "instruction.json")["instruction"]).strip()
    group, scene, _ = route_parts(route)
    renderer.load(scene_file(scene_root, group, scene))
    client.reset()

    pose = posture_to_pose(posture[0])
    trajectory = [pose_to_coords(pose)]
    decisions, explicit_stop, stop_reason = 0, False, None
    reply = client.send(renderer.render(pose), instruction)
    while True:
        waypoints = parse_waypoints(reply.get("actions"))
        decisions += 1
        if reply.get("stop") or not waypoints:
            explicit_stop, stop_reason = True, "stop"
            break
        target = apply_waypoint(pose, *waypoints[-1])
        if is_still(pose, target):
            explicit_stop, stop_reason = True, "still"
            break
        if history:
            for wp in waypoints[:-1]:
                client.send(renderer.render(apply_waypoint(pose, *wp)), None)
        pose = target
        trajectory.append(pose_to_coords(pose))
        if decisions >= MAX_DECISIONS:
            break
        reply = client.send(renderer.render(pose), instruction)

    termination = "no_more_instructions" if explicit_stop else "max_steps"
    return {
        # Upstream's trajectory file (online_eval/vln_eval/vln_controller.py terminate_episode):
        # eval_metric/vln_metric.py reads episode_key, trajectory and termination_reason.
        "episode_key": f"{route}/instruction.json",
        "success": False,  # upstream's 0.1 m early-arrival flag; never used, see docs
        "steps": decisions,
        "trajectory": trajectory,
        "instructions": [instruction],
        "current_instruction_index": 0,
        "termination_reason": termination,
        "lightnav": {
            "split": split,
            "row": row,
            "difficulty": difficulty,
            "end": stop_reason or "max_decisions",
            "history_frames": bool(history),
            "embodiment": client.embodiment,
        },
    }


def output_name(route):
    return route.replace("/", "_").replace(":", "_").replace(" ", "_") + "_instruction.json.json"


def assign_shard(rows, num_shards, shard):
    """Whole scenes per shard (one scene load each), balanced by route count."""
    by_scene = {}
    for item in rows:
        group, scene, _ = route_parts(item[1])
        by_scene.setdefault(f"{group.split('_')[0]}/{scene}", []).append(item)
    loads = [0] * num_shards
    owner = {}
    for key in sorted(by_scene, key=lambda k: (-len(by_scene[k]), k)):
        i = min(range(num_shards), key=lambda j: (loads[j], j))
        owner[key] = i
        loads[i] += len(by_scene[key])
    return [item for key in sorted(by_scene) if owner[key] == shard for item in by_scene[key]]


def json_arg(value):
    if value is None or value == "":
        return None
    if value.endswith(".json") and os.path.isfile(value):
        with open(value) as f:
            return json.load(f)
    return json.loads(value)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-root", required=True, help="IndoorUAV dataset root (ModelScope valyentine/Indoor_UAV)")
    p.add_argument("--scene-root", default=None, help="scene_datasets/ (default: <data-root>/scene_datasets)")
    p.add_argument("--split", choices=("seen", "unseen"), required=True)
    p.add_argument("--server", default="ws://localhost:8050")
    p.add_argument("--out", required=True, help="directory for the per-route trajectory files")
    p.add_argument("--history", choices=("all", "none"), default="all",
                   help="all: also send the 9 in-between waypoint frames of every decision (default)")
    p.add_argument("--embodiment", default=None,
                   help="robot body sent with reset, inline JSON or .json (default: the server's)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="only the first N routes of the shard")
    p.add_argument("--gpu", type=int, default=0, help="habitat-sim GPU device id")
    p.add_argument("--timeout", type=float, default=300.0, help="per-request receive timeout (s)")
    a = p.parse_args(argv)

    scene_root = a.scene_root
    if scene_root is None:
        for cand in (Path(a.data_root) / "scene_datasets", Path(a.data_root) / "full" / "scene_datasets"):
            if cand.is_dir():
                scene_root = str(cand)
                break
        else:
            p.error("pass --scene-root (no scene_datasets/ under --data-root)")

    routes = Routes(a.data_root)
    rows = assign_shard(load_split(a.data_root, a.split), a.num_shards, a.shard)
    if a.limit is not None:
        rows = rows[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / output_name(r[1])).exists()]
    print(f"[indooruav] split={a.split} shard {a.shard}/{a.num_shards}: {len(rows)} routes, "
          f"{len(rows) - len(todo)} already done", flush=True)

    client = LightNavClient(a.server, a.timeout, json_arg(a.embodiment))
    renderer = Renderer(a.gpu)
    failures = 0
    try:
        for i, (row, route, difficulty) in enumerate(todo):
            t0 = time.time()
            for attempt in (1, 2):
                try:
                    result = run_route(
                        client, renderer, routes, scene_root, row, route, difficulty, a.split,
                        a.history == "all",
                    )
                    break
                except Exception as error:  # noqa: BLE001 - one retry on a fresh session
                    print(f"[indooruav] {route} attempt {attempt} failed: {error!r}", flush=True)
                    renderer.close()
                    try:
                        client.close()
                    except Exception:  # noqa: BLE001
                        pass
                    client = LightNavClient(a.server, a.timeout, json_arg(a.embodiment))
            else:
                failures += 1
                continue
            tmp = out / (output_name(route) + ".tmp")
            tmp.write_text(json.dumps(result, indent=2))
            tmp.replace(out / output_name(route))
            print(f"[indooruav] {i + 1}/{len(todo)} {route} {result['termination_reason']} "
                  f"decisions={result['steps']} {time.time() - t0:.1f}s", flush=True)
    finally:
        renderer.close()
        client.close()
    if failures:
        print(f"[indooruav] {failures} routes failed twice and were skipped", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
