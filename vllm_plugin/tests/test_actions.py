import json

import numpy as np
import pytest

from vllm_lightnav.actions import (
    compose_to_abs,
    decode_prediction,
    load_rvq_bundle,
    parse_action_codes,
    parse_apos_id,
    parse_opos_id,
    parse_posxy,
)
from vllm_lightnav.config import LightNavConfig

WEIGHTS = np.array([2.0, 2.0, 4.0, 2.0, 2.0, 4.0], dtype=np.float32)
BODY = {"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88, "max_lin_vel_mps": 2.0, "max_ang_vel_radps": 5.0}


def config_for(bundle_path, embodiment=BODY):
    """A 2-step, 100-bin checkpoint contract around a synthetic bundle."""
    return LightNavConfig(
        video_fps=10,
        slowfast_tiers=[],
        prompt_style="unified_traj_embod",
        timestamp_relative=True,
        max_pixels_per_frame=122880,
        predict_horizon=2,
        embodiment=embodiment,
        action_bundle_path=str(bundle_path),
        posxy_axis_bins=100,
    )


def write_bundle(path, representation, codebooks, stop, prior=None, horizon=2):
    """A synthetic RVQ bundle in the on-disk format of the released ones."""
    files = []
    for level, cb in enumerate(codebooks):
        np.save(path / f"codebook_l{level}.npy", np.asarray(cb, dtype=np.float32))
        files.append(f"codebook_l{level}.npy")
    np.save(path / "jacobian_weights.npy", WEIGHTS)
    manifest = {
        "method": "rvq",
        "representation": representation,
        "horizon": horizon,
        "levels": [len(cb) for cb in codebooks],
        "feature_dim": 3 * horizon,
        "codebook_files": files,
        "jacobian_weights_file": "jacobian_weights.npy",
        "stop": stop,
    }
    if prior is not None:
        manifest["prior"] = prior
    (path / "manifest.json").write_text(json.dumps(manifest))
    return load_rvq_bundle(path, horizon)


def codebooks():
    """Level 0 code 1 + level 1 code 2 decode to per-step (1 m, 0, +90 deg) then (1 m, 0, 0)."""
    cb0 = np.zeros((4, 6))
    cb1 = np.zeros((3, 6))
    cb0[1] = np.array([1.0, 0.0, np.pi / 2, 0.5, 0.0, 0.0]) * WEIGHTS
    cb1[2] = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0]) * WEIGHTS
    return [cb0, cb1]


def test_compose_to_abs():
    out = compose_to_abs(np.array([[1.0, 0.0, np.pi / 2], [1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out, [[1.0, 0.0, np.pi / 2], [1.0, 1.0, np.pi / 2]], atol=1e-6)


def test_decode_se2_diff(tmp_path):
    bundle = write_bundle(tmp_path, "se2_diff", codebooks(), stop={"l0": 0})
    np.testing.assert_allclose(bundle.decode([1, 2]), [[1.0, 0.0, np.pi / 2], [1.0, 1.0, np.pi / 2]], atol=1e-6)


def test_decode_prior_se2_diff_scales_by_speed_limits(tmp_path):
    bundle = write_bundle(tmp_path, "prior_se2_diff", codebooks(), stop={"codes": [0, 0]}, prior={"dt_s": 0.1})
    # Normalized differentials times (v_max * dt, w_max * dt) = (0.2 m, 0.5 rad).
    expected = compose_to_abs(np.array([[0.2, 0.0, np.pi / 4], [0.2, 0.0, 0.0]]))
    np.testing.assert_allclose(bundle.decode([1, 2], prior=(2.0, 5.0)), expected, atol=1e-6)
    with pytest.raises(ValueError):
        bundle.decode([1, 2])


def test_load_rejects_horizon_mismatch(tmp_path):
    write_bundle(tmp_path, "se2_diff", codebooks(), stop={"l0": 0})
    with pytest.raises(ValueError):
        load_rvq_bundle(tmp_path, 10)


def test_parse_action_codes():
    assert parse_action_codes("<pos_43><pos_99><act_l0_233><act_l1_137><act_l2_207><|im_end|>") == [233, 137, 207]
    with pytest.raises(ValueError):
        parse_action_codes("<act_l0_1><act_l2_3>")
    with pytest.raises(ValueError):
        parse_action_codes("<pos_1><pos_2>")


@pytest.mark.parametrize(
    "text,points,ids",
    [
        # Unmarked: by slot, apos then opos; a sentinel slot has no point.
        ("<pos_43><pos_99><pos_44><pos_99><act_l0_1>", ((43, 99), (44, 99)), (None, None)),
        ("<pos_52><pos_56><novis><act_l0_1>", ((52, 56), None), (None, None)),
        ("<rotl><novis><act_l0_1>", (None, None), (None, None)),
        ("<apos_1300><novis><act_l0_1>", (None, None), (1300, None)),
        # Marked: by marker; <pstop> / <pwait> after <apos> read as the stop / wait ids.
        ("<apos><pos_1><pos_2><opos><novis>", ((1, 2), None), (None, None)),
        ("<opos><pos_7><pos_8><apos><pos_1><pos_2>", ((1, 2), (7, 8)), (None, None)),
        ("<apos><pstop><opos><pos_7><pos_8>", (None, (7, 8)), (1299, None)),
        ("<apos><pwait><opos><novis>", (None, None), (1300, None)),
        # Grid tokens.
        ("<apos_17><opos_5><act_l0_1>", (None, None), (17, 5)),
        ("<apos_1301><opos_1297>", (None, None), (None, None)),
        ("<act_l0_1>", (None, None), (None, None)),
    ],
)
def test_parse_pointing(text, points, ids):
    assert parse_posxy(text) == points
    assert (parse_apos_id(text), parse_opos_id(text)) == ids


def test_decode_prediction(tmp_path):
    bundle = write_bundle(tmp_path, "prior_se2_diff", codebooks(), stop={"codes": [0, 0]}, prior={"dt_s": 0.1})
    config = config_for(tmp_path)
    pred = decode_prediction("<pos_52><pos_56><novis><act_l0_1><act_l1_2><|im_end|>", config)
    assert not pred.is_stop and pred.codes == [1, 2]
    # A point on the 100-bin axis moves to its cell centre on the 0..999 axis.
    assert (pred.apos_id, pred.opos_id, pred.apos_xy, pred.opos_xy) == (None, None, (525, 565), None)
    np.testing.assert_allclose(pred.waypoints, bundle.decode([1, 2], prior=(2.0, 5.0)))

    stop = decode_prediction("<act_l0_0><act_l1_0>", config)
    assert stop.is_stop and not stop.waypoints.any()

    with pytest.raises(ValueError):
        decode_prediction("<act_l0_1>", config)
    with pytest.raises(ValueError):
        decode_prediction("<act_l0_9><act_l1_0>", config)


def test_decode_prediction_uses_the_request_embodiment(tmp_path):
    bundle = write_bundle(tmp_path, "prior_se2_diff", codebooks(), stop={"codes": [0, 0]}, prior={"dt_s": 0.1})
    slow = {**BODY, "max_lin_vel_mps": 1.0, "max_ang_vel_radps": 2.0}
    pred = decode_prediction("<act_l0_1><act_l1_2>", config_for(tmp_path), embodiment=slow)
    np.testing.assert_allclose(pred.waypoints, bundle.decode([1, 2], prior=(1.0, 2.0)))
    with pytest.raises(ValueError):
        decode_prediction("<act_l0_1><act_l1_2>", config_for(tmp_path, embodiment=None))


def test_decode_prediction_near_zero_is_stop(tmp_path):
    cbs = codebooks()
    cbs[0][3] = 1e-4 * WEIGHTS
    write_bundle(tmp_path, "se2_diff", cbs, stop={"l0": 0})
    pred = decode_prediction("<act_l0_3><act_l1_0>", config_for(tmp_path, embodiment=None))
    assert pred.is_stop and not pred.waypoints.any()
