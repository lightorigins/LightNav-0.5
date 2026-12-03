"""HabitatVelocityPolicy: waypoints -> velocity_control actions, open-loop sub-steps."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import frame

from lightnav.agent import Prediction
from lightnav.habitat.policy import (
    HabitatVelocityPolicy,
    extract_instruction,
    select_action_waypoint,
)
from lightnav.traj_vocab import compose_to_abs

DT, LIN, ANG = 0.1, (0.0, 2.5), (-30.0, 30.0)


class FakeAgent:
    """Records what the policy feeds it and replays queued predictions (or raises them)."""

    H = 4

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.resets: list[tuple] = []
        self.frames: list = []
        self.predictions = 0

    def reset(self, instruction="", embodiment=None, camera=None):
        self.resets.append((instruction, embodiment, camera))

    def observe(self, rgb_frame):
        self.frames.append(rgb_frame)

    def predict(self) -> Prediction:
        self.predictions += 1
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        waypoints = compose_to_abs(np.asarray(output, dtype=np.float32))
        stop = not waypoints.any()
        return Prediction(waypoints, stop, [1, 2], "<act_l0_1><act_l1_2>", apos_id=5, latency_ms=3.0)


def _policy(agent, **kwargs) -> HabitatVelocityPolicy:
    return HabitatVelocityPolicy(agent, dt=DT, lin_vel_range=LIN, ang_vel_range=ANG, **kwargs)


def _lin_ang(action: dict) -> tuple[float, float]:
    """Commanded (m/s, deg/s) of a normalized velocity_control action."""
    args = action["action_args"]
    lin = LIN[0] + (args["linear_velocity"] + 1) / 2 * (LIN[1] - LIN[0])
    ang = ANG[0] + (args["angular_velocity"] + 1) / 2 * (ANG[1] - ANG[0])
    return lin, ang


OBS = {"rgb": frame(), "instruction": {"text": "go to the sofa"}}
STEPS = [[0.1, 0.0, 0.0], [0.2, 0.0, 0.02], [0.05, 0.0, -0.02], [0.1, 0.0, 0.0]]  # per-step deltas


def test_reset_starts_the_episode_with_the_instruction_body_and_camera():
    agent = FakeAgent()
    policy = _policy(agent, embodiment={"base_type": "quadruped"}, camera="panorama")

    policy.reset(OBS)

    assert agent.resets == [("go to the sofa", {"base_type": "quadruped"}, "panorama")]
    assert extract_instruction({"instruction": "plain"}) == "plain" and extract_instruction(None) == ""


def test_one_waypoint_per_inference_replans_every_step():
    agent = FakeAgent(STEPS, STEPS)
    policy = _policy(agent, exec_waypoints=1)
    policy.reset(OBS)

    for _ in range(2):
        assert _lin_ang(policy.act(OBS)) == pytest.approx((1.0, 0.0))
    assert agent.predictions == 2 and len(agent.frames) == 2
    info = policy.get_info()
    assert info["rvq_codes"] == [1, 2] and info["apos_id"] == 5 and info["exec_sub_step"] == 0


def test_queued_waypoints_run_open_loop_as_per_step_deltas():
    agent = FakeAgent(STEPS, STEPS)
    policy = _policy(agent, exec_waypoints=3)
    policy.reset(OBS)

    actions = [_lin_ang(policy.act(OBS)) for _ in range(4)]

    # Waypoints are cumulative poses; each sub-step commands the delta in the previous step's frame.
    assert actions[0] == pytest.approx((1.0, 0.0))
    assert actions[1] == pytest.approx((2.0, math.degrees(0.02) / DT), abs=1e-4)
    assert actions[2] == pytest.approx((0.5, -math.degrees(0.02) / DT), abs=1e-4)
    assert actions[3] == pytest.approx((1.0, 0.0))  # a new inference
    assert agent.predictions == 2
    assert len(agent.frames) == 4  # every frame enters the history, also on open-loop steps
    assert policy.get_info()["exec_sub_step"] == 0


def test_open_loop_chunk_is_cut_at_a_step_habitat_would_read_as_stop():
    still = [0.001, 0.0, math.radians(0.05)]
    agent = FakeAgent([STEPS[0], still, STEPS[0], STEPS[0]], STEPS)
    policy = _policy(agent, exec_waypoints=4)
    policy.reset(OBS)

    policy.act(OBS)
    policy.act(OBS)

    assert agent.predictions == 2  # nothing was queued behind the near-zero step


def test_open_loop_chunk_ends_at_the_horizon_and_skips_a_leading_origin_row():
    agent = FakeAgent([[0, 0, 0], [0, 0, 0], STEPS[0], STEPS[0]], STEPS)
    policy = _policy(agent, exec_waypoints=9)
    assert policy.exec_waypoints == FakeAgent.H
    policy.reset(OBS)

    assert _lin_ang(policy.act(OBS)) == pytest.approx((1.0, 0.0))  # the first row that moves
    assert policy.get_info()["action_waypoint_index"] == 2
    policy.act(OBS)  # row 3: the last one
    policy.act(OBS)
    assert agent.predictions == 2


def test_a_stop_prediction_is_a_zero_command_with_nothing_queued():
    agent = FakeAgent(np.zeros((4, 3)), STEPS)
    policy = _policy(agent, exec_waypoints=3)
    policy.reset(OBS)

    assert policy.act(OBS) == policy.stop_action()
    assert _lin_ang(policy.stop_action()) == pytest.approx((0.0, 0.0))
    assert policy.get_info()["is_stop"] is True
    policy.act(OBS)
    assert agent.predictions == 2


def test_a_decode_failure_stops_instead_of_guessing():
    agent = FakeAgent(ValueError("got 1 act levels, expected 2"))
    policy = _policy(agent, exec_waypoints=3)
    policy.reset(OBS)

    assert policy.act(OBS) == policy.stop_action()
    assert "expected 2" in policy.get_info()["raw_text"]


def test_reset_drops_the_previous_episodes_queue():
    agent = FakeAgent(STEPS, STEPS)
    policy = _policy(agent, exec_waypoints=3)
    policy.reset(OBS)
    policy.act(OBS)

    policy.reset(OBS)
    policy.act(OBS)

    assert agent.predictions == 2


def test_multiview_observations_pass_the_per_camera_frames():
    agent = FakeAgent(STEPS)
    policy = _policy(agent)
    views = [frame(), frame()]
    policy.reset(OBS)

    policy.act({"rgb": frame(), "rgb_views": views})

    assert agent.frames == [views]


@pytest.mark.parametrize("kwargs", [{"dt": 0.0}, {"exec_waypoints": 0}])
def test_bad_settings_are_rejected(kwargs):
    settings = {"dt": DT, "lin_vel_range": LIN, "ang_vel_range": ANG, **kwargs}
    with pytest.raises(ValueError):
        HabitatVelocityPolicy(FakeAgent(), **settings)


def test_select_action_waypoint_falls_back_to_the_first_row():
    index, waypoint = select_action_waypoint(np.zeros((3, 3)))
    assert index == 0 and not waypoint.any()
