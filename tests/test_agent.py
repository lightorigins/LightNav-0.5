"""NavAgent and decode_prediction: tokens -> waypoints, per-episode body and camera."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import EMBODIMENT, FakeEngine, frame, write_motion_bundle, write_rvq_bundle

from lightnav import agent as agent_module
from lightnav.agent import NavAgent, build_agent, decode_prediction, resolve_action_tokenizer
from lightnav.camera import CameraPixels
from lightnav.inference.frame_preprocessing import NativeFrameSizer
from lightnav.prompts import TRACKING_PROMPT_TEMPLATE, VLN_TRAJ_PROMPT_TEMPLATE
from lightnav.slowfast import DEFAULT_SLOWFAST_TIERS_SPAN, validate_slowfast_tiers
from lightnav.vln_utils import APOS_STOP_ID

MOVE, MOVE_TURN, NEAR_ZERO = "<act_l0_1><act_l1_0>", "<act_l0_1><act_l1_1>", "<act_l0_2><act_l1_0>"


@pytest.fixture
def rvq(tmp_path):
    return write_motion_bundle(tmp_path / "rvq")


@pytest.fixture
def prior_rvq(tmp_path):
    return write_motion_bundle(tmp_path / "prior", representation="prior_se2_diff")


def _embod_engine(**bundle) -> FakeEngine:
    tiers = validate_slowfast_tiers(DEFAULT_SLOWFAST_TIERS_SPAN)
    return FakeEngine(slowfast_tiers=tiers, prompt_style="unified_traj_embod", embodiment=dict(EMBODIMENT), **bundle)


# -- decode_prediction -----------------------------------------------------------------


def test_decode_integrates_the_selected_codewords(rvq):
    pred = decode_prediction(f"<apos_5><opos_0>{MOVE}", rvq)

    assert pred.codes == [1, 0] and not pred.is_stop
    np.testing.assert_allclose(pred.waypoints, [[0.1 * (i + 1), 0, 0] for i in range(4)], atol=1e-6)
    assert (pred.apos_id, pred.opos_id, pred.apos_xy, pred.opos_xy) == (5, 0, None, None)


def test_decode_scales_prior_tokens_by_the_speed_limits(prior_rvq):
    slow = decode_prediction(MOVE_TURN, prior_rvq, prior=(1.0, 2.0))
    fast = decode_prediction(MOVE_TURN, prior_rvq, prior=(2.0, 4.0))

    # per step: 0.1 * v_max * dt forward, 0.05 * w_max * dt yaw (dt = 0.1 s)
    assert slow.waypoints[0] == pytest.approx([0.01, 0.0, 0.01])
    assert fast.waypoints[0] == pytest.approx([0.02, 0.0, 0.02])
    assert fast.waypoints[-1, 2] == pytest.approx(4 * 0.02)


def test_level0_stop_code_stops_older_bundles_whatever_the_residual(rvq):
    pred = decode_prediction("<act_l0_0><act_l1_1>", rvq)

    assert pred.is_stop and not pred.waypoints.any()
    assert pred.waypoints.shape == (4, 3) and pred.waypoints.dtype == np.float32


def test_prior_bundles_stop_on_the_whole_tuple(prior_rvq):
    assert decode_prediction("<act_l0_0><act_l1_0>", prior_rvq, prior=(2.0, 4.0)).is_stop
    turning = decode_prediction("<act_l0_0><act_l1_1>", prior_rvq, prior=(2.0, 4.0))
    assert not turning.is_stop and turning.waypoints[0, 2] == pytest.approx(0.02)


def test_a_decode_that_barely_moves_is_a_stop_with_exact_zeros(rvq):
    pred = decode_prediction(NEAR_ZERO, rvq)

    assert pred.is_stop and pred.codes == [2, 0]
    assert not pred.waypoints.any()


@pytest.mark.parametrize(
    ("text", "match"),
    [("<apos_5>", "No rvq action tokens"), ("<act_l0_1>", "expected 2"), ("<act_l0_3><act_l1_0>", "out of range")],
)
def test_malformed_action_tokens_raise(rvq, text, match):
    with pytest.raises(ValueError, match=match):
        decode_prediction(text, rvq)


def test_decode_reads_posxy_pointing_on_the_checkpoint_axis(rvq):
    pred = decode_prediction(f"<apos><pos_12><pos_34><opos><novis>{MOVE}", rvq, posxy_axis_bins=100)
    assert pred.apos_xy == (125, 345) and pred.opos_xy is None

    pred = decode_prediction(f"[stop],[400,500]{MOVE}", rvq, pointing_format="pairs")
    assert pred.apos_id == APOS_STOP_ID and pred.opos_xy == (400, 500)


# -- embodiment -------------------------------------------------------------------------


def test_prior_checkpoint_without_a_body_is_refused(prior_rvq):
    with pytest.raises(ValueError, match="pass an embodiment"):
        NavAgent(FakeEngine(), prior_rvq)


def test_checkpoint_body_scales_the_decode_and_fills_the_prompt(prior_rvq):
    agent = NavAgent(_embod_engine(texts=[MOVE]), prior_rvq)
    agent.reset("go to the door")
    agent.observe(frame())

    pred = agent.predict()

    assert agent.prior == (2.0, 4.0)
    assert pred.waypoints[0, 0] == pytest.approx(0.02) and pred.latency_ms == 1.0
    prompt = agent.engine.samples[0]["conversations"][0]["value"]
    assert "go to the door" in prompt
    assert "Your body: a point_turn robot, radius 0.18 m, height 0.88 m, max speed 2.00 m/s" in prompt


def test_an_episode_body_the_tokens_were_not_normalized_for_is_rejected(prior_rvq):
    agent = NavAgent(_embod_engine(), prior_rvq)

    with pytest.raises(ValueError, match="does not match"):
        agent.reset("x", embodiment={**EMBODIMENT, "max_lin_vel_mps": 1.0})
    with pytest.raises(ValueError, match="missing keys"):
        agent.reset("x", embodiment={"base_type": "quadruped"})


def test_episode_body_replaces_the_default_for_one_episode(tmp_path):
    quantiles = {"1": 1.0, "50": 2.0, "99": 4.0}
    rvq = write_motion_bundle(
        tmp_path,
        representation="prior_se2_diff",
        prior={"kind": "episode_max", "default": {"v_max_mps": 2.0, "w_max_radps": 4.0}, "dt_s": 0.1},
        stats={"prior_v_max_quantiles": quantiles, "prior_w_max_quantiles": quantiles},
    )
    agent = NavAgent(_embod_engine(texts=[MOVE]), rvq)

    agent.reset("x", embodiment={**EMBODIMENT, "base_type": "quadruped", "max_lin_vel_mps": 3.0})
    agent.observe(frame())
    assert agent.predict().waypoints[0, 0] == pytest.approx(0.03)
    assert "a quadruped robot" in agent.engine.samples[-1]["conversations"][0]["value"]

    agent.reset("x")
    agent.observe(frame())
    assert agent.predict().waypoints[0, 0] == pytest.approx(0.02)


def test_body_stays_out_of_a_prompt_that_has_no_slot_for_it(rvq):
    agent = NavAgent(FakeEngine(embodiment=dict(EMBODIMENT)), rvq)
    agent.reset("x", embodiment=dict(EMBODIMENT))

    assert agent.embodiment is None and agent.prior is None


# -- camera -----------------------------------------------------------------------------


def _native_engine(**bundle) -> FakeEngine:
    pixels = CameraPixels.parse({"panorama": [4096, 8192], "multiview": [4096, 8192]})
    return FakeEngine(frame_sizer=NativeFrameSizer(2048), camera_pixels=pixels, **bundle)


def test_wide_cameras_need_per_frame_native_sizing(rvq):
    agent = NavAgent(FakeEngine(), rvq)

    agent.reset("x", camera="pinhole")
    with pytest.raises(ValueError, match="native sizing"):
        agent.reset("x", camera="fisheye")
    with pytest.raises(ValueError, match="camera.model"):
        agent.reset("x", camera="lidar")


def test_a_camera_brings_its_own_pixel_range(rvq):
    agent = NavAgent(_native_engine(), rvq)

    agent.reset("x", camera="panorama")
    agent.observe(frame(64, 128))
    assert agent.frame_pixels == (4096, 8192)
    assert tuple(agent._get_video_tensor().shape[-2:]) == (64, 128)

    agent.reset("x")  # pinhole at the checkpoint default: 2048 px
    agent.observe(frame(64, 128))
    assert agent.frame_pixels is None
    assert np.prod(agent._get_video_tensor().shape[-2:]) <= 2048


def test_multiview_frames_are_stitched_into_one_canvas_per_step(rvq):
    agent = NavAgent(_native_engine(), rvq)
    rig = {"model": "multiview", "hfov_deg": 100, "yaws_deg": [0, 90, 180, -90]}
    views = [frame(48, 64, value=200)] * 4

    agent.reset("x", camera=rig)
    agent.observe(views)
    agent.observe(views)

    spec = agent._stitcher.spec
    assert spec.width * spec.height <= 8192
    assert tuple(agent._get_video_tensor().shape) == (2, 3, spec.height, spec.width)
    with pytest.raises(ValueError, match="list of per-camera frames"):
        agent.observe(views[0])
    with pytest.raises(ValueError, match="expected 4 camera frames"):
        agent.observe(views[:3])
    assert agent._buffer_len == 2

    agent.reset("x")
    with pytest.raises(ValueError, match="list of per-camera frames"):
        agent.observe(views)


# -- prediction ---------------------------------------------------------------------------


def test_predict_needs_a_frame_and_surfaces_a_decode_failure(rvq):
    agent = NavAgent(FakeEngine(texts=["<garbage>"]), rvq)
    agent.reset("x")

    with pytest.raises(RuntimeError, match="empty observation buffer"):
        agent.predict()
    agent.observe(frame())
    with pytest.raises(ValueError, match="No rvq action tokens"):
        agent.predict()


@pytest.mark.parametrize(("task", "template"), [("vlnce", VLN_TRAJ_PROMPT_TEMPLATE), ("tracking", TRACKING_PROMPT_TEMPLATE)])
def test_task_selects_the_prompt_family(rvq, task, template):
    agent = NavAgent(FakeEngine(), rvq, task=task)
    agent.reset("the task")
    agent.observe(frame())

    assert agent.build_sample()["conversations"][0]["value"] == template.format(task="the task")


def test_unknown_task_is_rejected(rvq):
    with pytest.raises(ValueError, match="task must be one of"):
        NavAgent(FakeEngine(), rvq, task="vln")


# -- finding the action tokenizer -------------------------------------------------------


def _checkpoint(tmp_path, tasks: dict, bundles: list[str]):
    model = tmp_path / "ckpt"
    model.mkdir(parents=True)
    for rel in bundles:
        write_rvq_bundle(model / rel)
    (model / "eval_config.json").write_text(json.dumps({"version": 1, "tasks": tasks}))
    return model


def _entry(path: str) -> dict:
    return {"action_tokenizer": {"method": "rvq", "bundle_path": path}}


def test_tokenizer_comes_from_the_tasks_own_eval_config_entry(tmp_path):
    model = _checkpoint(tmp_path, {"vlnce": _entry("at/nav"), "trackvla": _entry("at/track")}, ["at/nav", "at/track"])

    assert resolve_action_tokenizer(model, "vlnce") == model / "at/nav"
    assert resolve_action_tokenizer(model, "tracking") == model / "at/track"


def test_tokenizer_falls_back_to_another_task_then_to_the_shipped_directory(tmp_path):
    model = _checkpoint(tmp_path, {"vlnce": _entry("at/nav")}, ["at/nav"])
    assert resolve_action_tokenizer(model, "tracking") == model / "at/nav"

    shipped = _checkpoint(tmp_path / "b", {"vlnce": {}}, ["action_tokenizer"])
    assert resolve_action_tokenizer(shipped, "vlnce") == shipped / "action_tokenizer"


def test_missing_tokenizer_names_what_was_tried(tmp_path):
    model = _checkpoint(tmp_path, {"vlnce": _entry("at/missing")}, [])
    with pytest.raises(FileNotFoundError, match="at/missing"):
        resolve_action_tokenizer(model, "vlnce")


def test_build_agent_sizes_the_decode_cap_and_picks_the_available_task(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path, {"vlnce": _entry("at/nav")}, ["at/nav"])
    seen = {}

    def fake_build_engine(cfg, task_type, max_new_tokens):
        seen.update(cfg=cfg, task_type=task_type, max_new_tokens=max_new_tokens)
        return FakeEngine(), None

    monkeypatch.setattr(agent_module, "build_engine", fake_build_engine)

    agent = build_agent(str(model), task="tracking", backend="hf", max_new_tokens=4, embodiment=EMBODIMENT)

    assert agent.task == "tracking" and agent.H == 10
    assert seen["task_type"] == "vlnce"  # the only entry eval_config.json has
    assert seen["max_new_tokens"] == 3 + 16  # pointing prefix + one token per level + eos
    assert seen["cfg"].backend == "hf" and seen["cfg"].embodiment == EMBODIMENT
    with pytest.raises(TypeError, match="unknown InferenceConfig field"):
        build_agent(str(model), aspect_mode="keep")
