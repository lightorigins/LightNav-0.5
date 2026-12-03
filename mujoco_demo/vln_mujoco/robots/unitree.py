"""Torque-driven G1/Go2 with pinned, pretrained velocity policies.

Only reset writes qpos. Every ordinary step runs ONNX -> joint PD
torques -> mj_step; the floating base is never driven or constrained.
Adapted from shaoan/vln_webmujoco for the LightNav-0.5 indoor scene and robot catalog.
See scripts/setup_robot_assets.py for policy and model provenance.
"""
from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..model import INDOOR, PHYSICS_DT, load_scene_xml
from .base import RobotState, VelocityLimits

POLICY_DT = 0.02
SUBSTEP_DT = 0.001
PREFIX = "unitree_"
G1_OBSERVATIONS = "base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,actions"
GO2_JOINTS = tuple(f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL")
                   for joint in ("hip", "thigh", "calf"))
POLICY_SHA256 = {
    "g1": "2a66ca6336eadb3c0b34b557763f3e06d01ff8fcf6260dd4cedbd69d6093fc28",
    "go2": "742e4554d8bdfb7548d7b30ead72c16f9df627ef9fe8fbee3b148fb925fd09a7",
}


def rotate_inverse(q, vector):
    xyz = q[1:]
    cross = 2 * np.cross(xyz, vector)
    return vector - q[0] * cross + np.cross(xyz, cross)


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class UnitreePolicy:
    """Explicit observation contracts; joint mapping uses names, never MJCF order."""

    def __init__(self, robot_id: str, path: Path, session=None):
        if robot_id not in ("g1", "go2"):
            raise ValueError(f"unsupported Unitree robot: {robot_id}")
        self.robot_id = robot_id
        if session is None:
            if hashlib.sha256(path.read_bytes()).hexdigest() != POLICY_SHA256[robot_id]:
                raise ValueError(f"{robot_id} policy does not match the supported pretrained checkpoint")
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(path), sess_options=options,
                                          providers=["CPUExecutionProvider"])
        self.session = session
        if robot_id == "g1":
            metadata = session.get_modelmeta().custom_metadata_map
            if metadata.get("observation_names") != G1_OBSERVATIONS:
                raise ValueError("G1 policy observation_names do not match the supported mjlab contract")
            self.joints = tuple(metadata.get("joint_names", "").split(","))
            if len(self.joints) != 29 or len(set(self.joints)) != 29:
                raise ValueError("G1 policy must name 29 distinct joints")

            def vector(key):
                values = np.asarray([float(v) for v in metadata[key].split(",")], dtype=np.float32)
                if values.shape != (29,) or not np.isfinite(values).all():
                    raise ValueError(f"invalid G1 metadata: {key}")
                return values

            self.default = vector("default_joint_pos")
            self.kp = vector("joint_stiffness")
            self.kd = vector("joint_damping")
            self.scale = vector("action_scale")
            self.limits = np.array([self._g1_limit(j) for j in self.joints])
            # Same motor reflected inertia as mjlab's 10 Hz position actuators.
            self.armature = self.kp / (20 * math.pi) ** 2
            self.obs_size, self.history_len = 98, 1
            self.action_clip = None
        else:
            # btx0424/unitree-deploy ckpt/go2/vanilla_ppo_rough/policy.yaml.
            self.joints = GO2_JOINTS
            self.default = np.array([-.1, .8, -1.5, .1, .8, -1.5,
                                     -.1, 1., -1.5, .1, 1., -1.5], dtype=np.float32)
            self.kp = np.full(12, 25., dtype=np.float32)
            self.kd = np.full(12, .5, dtype=np.float32)
            self.scale = np.tile([.125, .25, .25], 4).astype(np.float32)
            self.limits = np.tile([23.7, 23.7, 45.43], 4)
            self.armature = np.full(12, .01)
            self.obs_size, self.history_len = 225, 5
            self.action_clip = 10.
        self.n = len(self.joints)
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (len(inputs) != 1 or inputs[0].shape != [1, self.obs_size]
                or inputs[0].type != "tensor(float)" or len(outputs) != 1
                or outputs[0].shape != [1, self.n] or outputs[0].type != "tensor(float)"):
            raise ValueError(f"{robot_id} policy must be float32 [1,{self.obs_size}] -> [1,{self.n}]")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        self.reset()

    @staticmethod
    def _g1_limit(joint):
        if any(s in joint for s in ("hip_roll", "knee")):
            return 139.
        if any(s in joint for s in ("hip_pitch", "hip_yaw", "waist_yaw")):
            return 88.
        if any(s in joint for s in ("ankle", "waist_roll", "waist_pitch")):
            return 50.
        if any(s in joint for s in ("wrist_pitch", "wrist_yaw")):
            return 5.
        return 25.

    def reset(self):
        self.action = np.zeros(self.n, dtype=np.float32)
        self.target = self.default.copy()
        self.phase = 0.
        self.history = None

    def observation(self, gyro, gravity, command, position, velocity):
        terms = [np.asarray(gyro), np.asarray(gravity), np.asarray(command)]
        if self.robot_id == "g1":
            self.phase = (self.phase + POLICY_DT / .6) % 1.
            phase = [math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)]
            terms.append(phase if np.linalg.norm(command) >= .1 else [0., 0.])
        else:
            terms[0] = terms[0] * .25
            velocity = np.asarray(velocity) * .05
        terms.extend([np.asarray(position) - self.default, velocity, self.action.copy()])
        if self.history_len > 1:
            if self.history is None:
                self.history = [np.tile(t, (self.history_len, 1)).astype(np.float32) for t in terms]
            else:
                for history, term in zip(self.history, terms, strict=True):
                    history[:-1] = history[1:]
                    history[-1] = term
            # Term-major, oldest first WITHIN each term (not five whole frames).
            terms = [h.reshape(-1) for h in self.history]
        obs = np.concatenate(terms).astype(np.float32)
        if obs.shape != (self.obs_size,) or not np.isfinite(obs).all():
            raise RuntimeError("invalid Unitree policy observation")
        return obs

    def infer(self, *args):
        obs = self.observation(*args)
        result = np.asarray(self.session.run([self.output_name],
                            {self.input_name: obs[None]})[0], dtype=np.float32)
        if result.shape != (1, self.n) or not np.isfinite(result).all():
            raise RuntimeError("invalid Unitree policy action")
        self.action[:] = result[0]
        if self.action_clip is not None:
            np.clip(self.action, -self.action_clip, self.action_clip, out=self.action)
        self.target = self.default + self.scale * self.action


def build_model(robot_xml: Path, policy: UnitreePolicy, scene_source, spawn):
    root = ET.parse(robot_xml).getroot()
    compiler = root.find("compiler")
    meshdir = robot_xml.parent / compiler.get("meshdir", "")
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str((meshdir / mesh.attrib["file"]).resolve()))
    compiler.set("meshdir", "")
    # Discard demonstration keyframes and motors; install the matching policy's
    # torque motors and preserve each model's physical bodies/collision shapes.
    for tag in ("keyframe", "actuator"):
        for element in root.findall(tag):
            root.remove(element)
    actuator = ET.SubElement(root, "actuator")
    joints = {j.get("name"): j for j in root.findall(".//worldbody//joint")}
    for i, name in enumerate(policy.joints):
        if name not in joints:
            raise ValueError(f"Unitree model is missing policy joint {name}")
        joint = joints[name]
        joint.set("armature", str(policy.armature[i]))
        if policy.robot_id == "g1":
            joint.set("damping", "0")
            joint.set("frictionloss", "0")
        ET.SubElement(actuator, "motor", name=name, joint=name, gear="1",
                      ctrllimited="true", ctrlrange=f"{-policy.limits[i]} {policy.limits[i]}")
    base_name = "pelvis" if policy.robot_id == "g1" else "base_link"
    base = root.find(f".//body[@name='{base_name}']")
    if base is None:
        raise ValueError(f"Unitree model is missing {base_name}")
    base.find("freejoint").set("name", "floating_base_joint")
    z = .8 if policy.robot_id == "g1" else .34
    base.set("pos", f"{spawn[0]} {spawn[1]} {z}")
    base.set("quat", f"{math.cos(spawn[2]/2)} 0 0 {math.sin(spawn[2]/2)}")
    camera_body = root.find(".//body[@name='torso_link']") if policy.robot_id == "g1" else base
    ET.SubElement(camera_body, "camera", name="rgb", pos="0.10 0 0.40" if policy.robot_id == "g1" else "0.34 0 0.05",
                  xyaxes="0 -1 0 0 0 1", fovy="79.865")
    if policy.robot_id == "g1":
        for geom in root.findall(".//worldbody//geom"):
            name = geom.get("name", "")
            if name.endswith("_collision"):
                foot = "foot" in name
                geom.set("condim", "3" if foot else "1")
                if foot:
                    geom.set("friction", "0.6 0.005 0.0001")
    scene = mujoco.MjSpec.from_string(ET.tostring(load_scene_xml(scene_source), encoding="unicode"))
    robot = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    if policy.robot_id == "go2":
        scene.option.impratio = 100
    scene.attach(robot, prefix=PREFIX, frame=scene.worldbody.add_frame())
    model = scene.compile()
    model.opt.timestep = SUBSTEP_DT
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    return model


class UnitreeBackend:
    velocity_limits = VelocityLimits(linear=0.8, angular=1.0)
    camera_name = PREFIX + "rgb"

    def __init__(self, robot_id: str, assets: Path, scene_source=None, spawn=INDOOR.spawn):
        self.robot_id = robot_id
        self.name = "Unitree G1" if robot_id == "g1" else "Unitree Go2"
        self.spawn = spawn
        directory = Path(assets) / robot_id
        self.policy = UnitreePolicy(robot_id, directory / "policy.onnx")
        self.model = build_model(directory / "robot.xml", self.policy, scene_source, spawn)
        self.data = mujoco.MjData(self.model)
        self.base_body = self.model.body(PREFIX + ("pelvis" if robot_id == "g1" else "base_link")).id
        self.base_joint = self.model.joint(PREFIX + "floating_base_joint").id
        self.base_qpos = int(self.model.jnt_qposadr[self.base_joint])
        self.base_dof = int(self.model.jnt_dofadr[self.base_joint])
        self.qpos_ids = np.array([self.model.jnt_qposadr[self.model.joint(PREFIX+j).id] for j in self.policy.joints])
        self.dof_ids = np.array([self.model.jnt_dofadr[self.model.joint(PREFIX+j).id] for j in self.policy.joints])
        self.actuator_ids = np.array([self.model.actuator(PREFIX+j).id for j in self.policy.joints])
        self.reset()

    def reset(self):
        x, y, yaw = self.spawn
        mujoco.mj_resetData(self.model, self.data)
        self.policy.reset()
        self.steps = 0
        self.fallen = False
        self.fault = None
        self._fall_steps = 0
        self.command = np.zeros(3, dtype=np.float32)
        self._follow_yaw = yaw
        q = self.base_qpos
        self.data.qpos[q:q+7] = [x, y, .8 if self.robot_id == "g1" else .34,
                                 math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
        self.data.qpos[self.qpos_ids] = self.policy.default
        mujoco.mj_forward(self.model, self.data)

    def step(self, command):
        linear, angular = command
        if not np.isfinite(command).all():
            linear = angular = 0.
        self.command[:] = [np.clip(linear, -.5, .8), 0, np.clip(angular, -1., 1.)]
        # Simulation calls step at 200 Hz. Five 1 ms substeps keep that clock
        # unchanged while preserving the locomotion controller's 50 Hz rate.
        for _ in range(round(PHYSICS_DT / SUBSTEP_DT)):
            q = self.data.qpos[self.base_qpos+3:self.base_qpos+7]
            gravity = rotate_inverse(q, np.array([0., 0., -1.]))
            height = self.data.qpos[self.base_qpos+2]
            bad = gravity[2] > -.35 or height < (.35 if self.robot_id == "g1" else .12)
            self._fall_steps = self._fall_steps + 1 if bad else 0
            if self._fall_steps >= 200:
                self.fallen = True
            if self.fallen or self.fault:
                self.command.fill(0)
                torque = -self.policy.kd * self.data.qvel[self.dof_ids]
            else:
                if self.steps % round(POLICY_DT / SUBSTEP_DT) == 0:
                    try:
                        self.policy.infer(self.data.qvel[self.base_dof+3:self.base_dof+6], gravity,
                                          self.command, self.data.qpos[self.qpos_ids], self.data.qvel[self.dof_ids])
                    except Exception as exc:
                        self.fault = str(exc)
                        self.command.fill(0)
                torque = (self.policy.kp * (self.policy.target - self.data.qpos[self.qpos_ids])
                          - self.policy.kd * self.data.qvel[self.dof_ids])
                if self.fault:
                    torque = -self.policy.kd * self.data.qvel[self.dof_ids]
            self.data.ctrl[self.actuator_ids] = np.clip(torque, -self.policy.limits, self.policy.limits)
            mujoco.mj_step(self.model, self.data)
            self.steps += 1

    def state(self):
        q = self.data.qpos[self.base_qpos:self.base_qpos+7]
        velocity = rotate_inverse(q[3:], self.data.qvel[self.base_dof:self.base_dof+3])
        return RobotState(
            pose=(*map(float, q[:3]), yaw_of(q[3:])),
            velocity=(float(velocity[0]), float(self.data.qvel[self.base_dof+5])),
            telemetry={"dynamics": True, "policy_hz": 50, "physics_hz": 1000,
                       "fallen": self.fallen, "fault": self.fault,
                       "policy_command": {"linear": float(self.command[0]), "angular": float(self.command[2])},
                       "camera_height_m": float(self.data.cam_xpos[self.model.camera(self.camera_name).id][2])},
        )

    def third_person_camera(self, camera):
        yaw = self.state().pose[3]
        self._follow_yaw += .2 * math.atan2(math.sin(yaw-self._follow_yaw), math.cos(yaw-self._follow_yaw))
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.distance = 2.8 if self.robot_id == "g1" else 1.8
        camera.azimuth = math.degrees(self._follow_yaw)
        camera.elevation = -20
        camera.lookat[:] = self.data.xpos[self.base_body]
        return camera
