"""run_habitat_eval: the episode loop, driven with a fake env and a fake agent."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import frame

from lightnav.agent import Prediction
from lightnav.habitat.runner import HabitatEvalConfig, build_velocity_policy, run_habitat_eval

VELOCITY_INFO = {"habitat_time_step": 0.1, "lin_vel_range": [0.0, 2.5], "ang_vel_range": [-30.0, 30.0]}


class FakeAgent:
    """Walks forward for ``moves`` predictions per episode, then stops."""

    H = 4

    def __init__(self, moves: int = 2):
        self.moves = moves
        self.resets: list[tuple] = []
        self.left = 0

    def reset(self, instruction="", embodiment=None, camera=None):
        self.resets.append((instruction, embodiment, camera))
        self.left = self.moves

    def observe(self, rgb_frame):
        pass

    def predict(self) -> Prediction:
        stop = self.left == 0
        self.left -= 1
        waypoints = np.zeros((4, 3), np.float32) if stop else np.cumsum(np.tile([[0.1, 0, 0]], (4, 1)), 0)
        return Prediction(waypoints.astype(np.float32), stop, [0, 0], "<act_l0_0><act_l1_0>")


class FakeEnv:
    """Episodes cycle like the real server's; a zero command (STOP) ends one successfully."""

    def __init__(self, episodes, extra_info=None):
        self.episodes = episodes
        self.extra_info = extra_info or {}
        self.index = -1
        self.actions: list[dict] = []
        self.closed = False

    def _info(self, **extra):
        episode = self.episodes[self.index % len(self.episodes)]
        return {**VELOCITY_INFO, **self.extra_info, "distance_to_goal": 5.0, **episode, **extra}

    def reset(self):
        self.index += 1
        return {"rgb": frame(), "instruction": {"text": f"route {self.index}"}}, self._info()

    def step(self, action):
        self.actions.append(action)
        stopped = action["action_args"]["linear_velocity"] == -1.0 and action["action_args"]["angular_velocity"] == 0.0
        info = self._info(distance_to_goal=1.0, success=1.0, spl=0.5, termination_reason="stop") if stopped else self._info()
        return {"rgb": frame(), "agent_position": [0.0, 0.0, 1.0]}, 0.0, stopped, False, info

    def close(self):
        self.closed = True


def _episodes(n: int, **extra):
    return [{"scene_id": "scene_a", "episode_id": str(i), **extra} for i in range(n)]


def _run(tmp_path, env, agent=None, **cfg):
    config = HabitatEvalConfig(model_path="ckpt", output_dir=str(tmp_path), exec_waypoints=1, **cfg)
    agent = agent or FakeAgent()
    results = run_habitat_eval(config, env_factory=lambda _: env, agent_factory=lambda _: agent)
    return results, agent


def test_full_split_runs_every_episode_once_and_writes_results(tmp_path):
    env = FakeEnv(_episodes(3))

    results, agent = _run(tmp_path, env)

    assert [r["habitat_episode_id"] for r in results] == ["0", "1", "2"]
    assert all(r["success"] == 1.0 and r["steps"] == 3 and r["min_distance"] == 1.0 for r in results)
    assert [reset[0] for reset in agent.resets] == ["route 0", "route 1", "route 2"]
    assert env.closed
    lines = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [line["episode_id"] for line in lines] == ["episode_000", "episode_001", "episode_002"]
    assert len((tmp_path / "trajectories.jsonl").read_text().splitlines()) == 3
    assert (tmp_path / "summary.json").is_file()


def test_episode_limit_stops_early(tmp_path):
    results, _ = _run(tmp_path, FakeEnv(_episodes(5)), episodes=2)
    assert len(results) == 2


def test_step_budget_fails_the_episode_unless_a_stop_is_forced(tmp_path):
    never_stops = FakeAgent(moves=10**6)
    results, _ = _run(tmp_path / "a", FakeEnv(_episodes(1)), agent=never_stops, max_steps=4)
    assert results[0]["success"] is False and results[0]["steps"] == 4 and not results[0]["forced_stop"]

    env = FakeEnv(_episodes(1))
    results, _ = _run(tmp_path / "b", env, agent=FakeAgent(moves=10**6), max_steps=4, force_stop_at_max_steps=True)
    assert results[0]["success"] == 1.0 and results[0]["forced_stop"]
    assert len(env.actions) == 4  # the STOP is the budget's last action


def test_language_filter_skips_episodes_without_counting_them(tmp_path):
    episodes = [
        {"scene_id": "s", "episode_id": str(i), "language": lang} for i, lang in enumerate(["en-US", "hi-IN", "en-IN"])
    ]

    results, agent = _run(tmp_path, FakeEnv(episodes), languages=["en-US", "en-IN"])

    assert [r["habitat_episode_id"] for r in results] == ["0", "2"]
    assert [r["episode_id"] for r in results] == ["episode_000", "episode_001"]
    assert len(agent.resets) == 2


def test_camera_comes_from_the_config_else_from_the_server(tmp_path):
    env = FakeEnv(_episodes(1), extra_info={"camera": "panorama"})
    _, agent = _run(tmp_path / "a", env, embodiment={"base_type": "quadruped"})
    assert agent.resets[0][1:] == ({"base_type": "quadruped"}, "panorama")

    _, agent = _run(tmp_path / "b", FakeEnv(_episodes(1), extra_info={"camera": "panorama"}), camera="fisheye")
    assert agent.resets[0][2] == "fisheye"


def test_policy_needs_the_envs_velocity_settings():
    cfg = HabitatEvalConfig(model_path="ckpt")
    with pytest.raises(KeyError, match="lin_vel_range"):
        build_velocity_policy(cfg, FakeAgent(), {"habitat_time_step": 0.1, "ang_vel_range": [-30, 30]})


def test_objectnav_results_use_the_object_goal_summary(tmp_path, capsys):
    results, _ = _run(tmp_path, FakeEnv(_episodes(2, object_category="chair")))

    assert all(r["object_category"] == "chair" for r in results)
    assert "chair" in capsys.readouterr().out
