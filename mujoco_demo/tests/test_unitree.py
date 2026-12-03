import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from vln_mujoco.catalog import ASSET_DIR
from vln_mujoco.robots.unitree import UnitreeBackend, UnitreePolicy, rotate_inverse
from vln_mujoco.simulation import Simulation


class Go2Session:
    def get_inputs(self):
        return [SimpleNamespace(name="obs", shape=[1, 225], type="tensor(float)")]

    def get_outputs(self):
        return [SimpleNamespace(name="actions", shape=[1, 12], type="tensor(float)")]

    def run(self, names, inputs):
        return [np.zeros((1, 12), dtype=np.float32)]


def test_go2_term_major_history_uses_previous_actions_and_primes_reset():
    p = UnitreePolicy("go2", Path("unused"), Go2Session())
    q = p.default.copy()
    first = p.observation([4, 0, 0], [0, 0, -1], [.4, 0, .2], q, np.ones(12)*20)
    assert np.allclose(first[:15].reshape(5, 3), [1, 0, 0])
    assert np.allclose(first[30:45].reshape(5, 3), [.4, 0, .2])
    assert np.allclose(first[105:165], 1.)  # 5 x 12 scaled joint velocities
    p.action.fill(2.)
    second = p.observation([8, 0, 0], [0, 0, -1], [0, 0, 0], q, np.zeros(12))
    assert np.allclose(second[:15].reshape(5, 3)[:, 0], [1, 1, 1, 1, 2])
    assert np.allclose(second[165:].reshape(5, 12)[-1], 2)
    assert np.allclose(second[165:].reshape(5, 12)[:-1], 0)
    p.reset()
    assert p.history is None and not p.action.any()


def test_policy_rejects_wrong_shape_and_nonfinite_actions():
    s = Go2Session()
    s.get_inputs = lambda: [SimpleNamespace(name="obs", shape=[1, 45], type="tensor(float)")]
    with pytest.raises(ValueError, match="225"):
        UnitreePolicy("go2", Path("unused"), s)
    s = Go2Session()
    s.run = lambda *_: [np.full((1, 12), np.nan)]
    p = UnitreePolicy("go2", Path("unused"), s)
    with pytest.raises(RuntimeError, match="invalid.*action"):
        p.infer(np.zeros(3), [0, 0, -1], np.zeros(3), p.default, np.zeros(12))


def test_body_velocity_rotation_is_yaw_invariant():
    q = np.array([math.sqrt(.5), 0, 0, math.sqrt(.5)])
    assert np.allclose(rotate_inverse(q, [0, 1, 0]), [1, 0, 0])


@pytest.fixture(params=["g1", "go2"])
def dynamic_robot(request, tmp_path):
    if not (ASSET_DIR / request.param / "policy.onnx").is_file():
        pytest.skip(f"install {request.param} with scripts/setup_robot_assets.py")
    scene = tmp_path/"flat.xml"
    scene.write_text('<mujoco><worldbody><geom name="floor" type="plane" size="20 20 .1" '
                     'friction=".6 .005 .0001"/></worldbody></mujoco>')
    return UnitreeBackend(request.param, ASSET_DIR, scene, (0, 0, 0))


def advance(robot, seconds, command):
    for _ in range(round(seconds/.005)):
        robot.step(command)
    return robot.state()


def test_real_policy_walk_turn_stop_and_reset(dynamic_robot):
    r = dynamic_robot
    advance(r, 1, (0, 0))
    start = np.array(r.state().pose)
    s = advance(r, 3, (.4, 0))
    assert s.pose[0]-start[0] > .45
    assert not s.telemetry["fallen"] and s.telemetry["fault"] is None
    initial_yaw = s.pose[3]
    s = advance(r, 2, (.2, .5))
    assert math.atan2(math.sin(s.pose[3]-initial_yaw), math.cos(s.pose[3]-initial_yaw)) > .4
    s = advance(r, 2, (0, 0))
    assert abs(s.velocity[0]) < .12 and abs(s.velocity[1]) < .15
    assert not s.telemetry["fallen"]
    assert r.data.time == pytest.approx(8., abs=1e-8)
    assert np.all(np.abs(r.data.ctrl[r.actuator_ids]) <= r.policy.limits)
    r.reset()
    assert r.data.time == 0 and r.steps == 0 and r.policy.history is None
    assert r.state().pose[:2] == pytest.approx([0, 0])


def test_stop_preserves_momentum_and_gravity_moves_base(dynamic_robot):
    r = dynamic_robot
    simulation = Simulation(r)
    r.data.qvel[r.base_dof] = .3
    simulation.set_velocity(0, 0)
    assert r.data.qvel[r.base_dof] == pytest.approx(.3)
    # With no actuation, gravity really moves the free base.
    import mujoco
    r.reset()
    r.data.qpos[r.base_qpos+2] += 1.
    mujoco.mj_forward(r.model, r.data)
    z = r.state().pose[2]
    for _ in range(100):
        mujoco.mj_step(r.model, r.data)
    assert r.state().pose[2] < z-.03


def test_fall_is_latched_and_reset_recovers(dynamic_robot):
    r = dynamic_robot
    r.data.qpos[r.base_qpos+3:r.base_qpos+7] = [math.sqrt(.5), math.sqrt(.5), 0, 0]
    s = advance(r, .8, (.4, 0))
    assert s.telemetry["fallen"]
    assert s.telemetry["policy_command"]["linear"] == 0
    r.reset()
    assert not r.state().telemetry["fallen"]
