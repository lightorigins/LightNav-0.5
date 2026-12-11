"""CPU tests of the IndoorUAV-VLN client's pose convention, end rules and scoring."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "indooruav"))

import indooruav_level_eval as iu  # noqa: E402


def close(a, b, tol=1e-9):
    return all(abs(a[k] - b[k]) < tol for k in a)


@pytest.mark.parametrize("a_deg", [0.0, 37.0, 90.0, -120.0, 200.0])
def test_forward_follows_posture_heading(a_deg):
    # IndoorUAV postures move along (sin a, -cos a) in the (p0, p1) plane when flying forward.
    start = iu.posture_to_pose([1.0, 2.0, 1.5, a_deg])
    moved = iu.pose_to_coords(iu.apply_waypoint(start, 1.0, 0.0, 0.0))
    a = math.radians(a_deg)
    assert moved[0] - 1.0 == pytest.approx(math.sin(a))
    assert moved[1] - 2.0 == pytest.approx(-math.cos(a))
    assert moved[2] == pytest.approx(1.5)  # altitude unchanged


def test_left_turn_lowers_posture_yaw_and_left_is_left():
    # In IndoorUAV's data a "turn left" lowers the posture heading a.
    start = iu.posture_to_pose([0.0, 0.0, 1.0, 30.0])
    turned = iu.apply_waypoint(start, 0.0, 0.0, math.radians(20))
    assert iu.pose_to_coords(turned)[3] == pytest.approx(math.radians(10.0))
    # A step to the left ends where a quarter left turn followed by a step forward ends.
    left = iu.apply_waypoint(start, 0.0, 1.0, 0.0)
    via_turn = iu.apply_waypoint(iu.apply_waypoint(start, 0.0, 0.0, math.pi / 2), 1.0, 0.0, 0.0)
    assert close({k: left[k] for k in "xyz"}, {k: via_turn[k] for k in "xyz"})


def test_pose_round_trip():
    p = [3.2, -1.1, 0.7, 75.0]
    coords = iu.pose_to_coords(iu.posture_to_pose(p))
    assert coords[:3] == pytest.approx(p[:3])
    assert coords[3] == pytest.approx(math.radians(p[3]))


def test_still_rule():
    pose = iu.posture_to_pose([0.0, 0.0, 1.0, 0.0])
    assert iu.is_still(pose, iu.apply_waypoint(pose, 0.15, 0.0, math.radians(10)))
    assert not iu.is_still(pose, iu.apply_waypoint(pose, 0.25, 0.0, 0.0))
    assert not iu.is_still(pose, iu.apply_waypoint(pose, 0.0, 0.0, math.radians(20)))


def test_parse_waypoints_shapes():
    rows = [[0.1, 0.0, 0.0], [0.2, 0.01, 0.02]]
    assert iu.parse_waypoints({"step": 3, "actions": rows}) == rows
    assert iu.parse_waypoints([0.1, 0.0, 0.0, 0.2, 0.01, 0.02]) == rows
    assert iu.parse_waypoints(None) == []


def test_shards_keep_scenes_whole_and_cover_every_route():
    rows = [(n, f"/hm3d_{n % 3}/scene{n % 7}/traj_{n}", "easy") for n in range(50)]
    shards = [iu.assign_shard(rows, 4, s) for s in range(4)]
    assert sorted(r for s in shards for r in s) == sorted(rows)
    scenes = [{iu.route_parts(r[1])[1] for r in s} for s in shards]
    assert all(not (scenes[i] & scenes[j]) for i in range(4) for j in range(i + 1, 4))


@pytest.mark.skipif(importlib.util.find_spec("fastdtw") is None, reason="needs fastdtw")
def test_score_route_matches_vln_metric_rules():
    import score_indooruav as sc

    posture = [[0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 1.0, 0.0], [0.0, -2.0, 1.0, 0.0], [0.0, -5.0, 1.0, 0.0]]
    record = {
        "episode_key": "/hm3d_1/x/traj_1/instruction.json",
        "trajectory": [[0.0, 0.0, 1.0, 0.0], [0.0, -2.0, 1.0, 0.0], [0.0, -3.5, 1.0, 0.0]],
        "termination_reason": "no_more_instructions",
        "steps": 3,
    }
    r = sc.score_route(record, posture)
    assert r["NE"] == pytest.approx(1.5)
    assert r["SR"] == 1 and r["OSR"] == 1 and r["official_valid"]
    assert 0.0 < r["nDTW"] <= 1.0
    assert sc.route_group(r) == "level"
    record["termination_reason"] = "max_steps"
    assert not sc.score_route(record, posture)["official_valid"]
