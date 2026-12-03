"""RVQ bundle loading / decoding and the SE(2) composition it relies on (synthetic bundles)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from lightnav.traj_vocab import compose_to_abs, diff_from_abs, load_rvq_bundle, wrap_to_pi

LEVELS = [4, 8, 8]
HORIZON = 10
FEAT = 3 * HORIZON


def test_load_rvq_bundle_ok(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path)
    b = load_rvq_bundle(tmp_path, HORIZON)

    assert b.levels == LEVELS
    assert [c.shape for c in b.codebooks] == [(4, FEAT), (8, FEAT), (8, FEAT)]
    assert all(c.dtype == np.float32 for c in b.codebooks)
    assert b.jacobian_weights.shape == (FEAT,)
    assert b.horizon == HORIZON
    assert b.representation == "se2_diff" and not b.is_prior
    assert b.stop_l0 == 0 and b.prior is None


def test_load_accepts_a_string_path(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path)
    assert load_rvq_bundle(str(tmp_path), HORIZON).levels == LEVELS


def test_bundle_is_stop(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path)
    b = load_rvq_bundle(tmp_path, HORIZON)
    assert b.stop_l0 == 0
    assert b.is_stop([0, 3, 5]) is True  # level-0 code == stop_l0
    assert b.is_stop([1, 0, 0]) is False  # different coarse code
    b.stop_l0 = None
    assert b.is_stop([0, 0, 0]) is False  # no stop code declared


def test_no_stop_block_means_no_stop_code(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path, stop_l0=None)
    b = load_rvq_bundle(tmp_path, HORIZON)
    assert b.stop_l0 is None
    assert b.is_stop([0, 0, 0]) is False


def test_decode_waypoints_shape_and_level_check(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path)
    b = load_rvq_bundle(tmp_path, HORIZON)
    wp = b.decode_waypoints([0, 0, 0])  # levels [4,8,8] -> 3 codes
    assert wp.shape == (HORIZON, 3) and wp.dtype == np.float32
    assert wp.flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError):
        b.decode_waypoints([0, 0])  # wrong number of codes


def test_horizon_mismatch_raises(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path, horizon=HORIZON)
    with pytest.raises(RuntimeError):
        load_rvq_bundle(tmp_path, HORIZON + 1)


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rvq_bundle(tmp_path / "nope", HORIZON)


def test_non_rvq_method_raises(tmp_path, rvq_bundle_writer):
    man = rvq_bundle_writer(tmp_path)
    man["method"] = "flat"
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="rvq"):
        load_rvq_bundle(tmp_path, HORIZON)


def test_codebook_shape_mismatch_raises(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path)
    np.save(tmp_path / "codebook_l0.npy", np.zeros((4, FEAT + 1), np.float32))
    with pytest.raises(RuntimeError, match="codebook"):
        load_rvq_bundle(tmp_path, HORIZON)


def test_jacobian_shape_mismatch_raises(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path)
    np.save(tmp_path / "jacobian_weights.npy", np.ones(FEAT - 1, np.float32))
    with pytest.raises(RuntimeError, match="jacobian"):
        load_rvq_bundle(tmp_path, HORIZON)


# -- SE(2) composition ---------------------------------------------------------------


def test_wrap_to_pi():
    theta = np.array([0.0, np.pi, -np.pi, 3 * np.pi / 2, -3 * np.pi / 2, 2 * np.pi, 0.5])
    np.testing.assert_allclose(
        wrap_to_pi(theta), [0.0, -np.pi, -np.pi, -np.pi / 2, np.pi / 2, 0.0, 0.5], atol=1e-12
    )


def test_compose_to_abs_pure_forward_accumulates():
    deltas = np.tile(np.array([0.25, 0.0, 0.0]), (10, 1))
    out = compose_to_abs(deltas)
    assert out.dtype == np.float32 and out.shape == (10, 3)
    np.testing.assert_allclose(out[:, 0], 0.25 * np.arange(1, 11), rtol=1e-6)
    assert np.all(out[:, 1:] == 0)


def test_compose_to_abs_rotates_subsequent_steps():
    deltas = np.array([[1.0, 0.0, math.pi / 2], [1.0, 0.0, 0.0]])
    out = compose_to_abs(deltas)
    # First delta is wp1's ego pose directly; the second step moves along the new heading.
    np.testing.assert_allclose(out[0], [1.0, 0.0, math.pi / 2], atol=1e-6)
    np.testing.assert_allclose(out[1], [1.0, 1.0, math.pi / 2], atol=1e-6)


def test_compose_to_abs_wraps_heading_and_supports_batches():
    deltas = np.zeros((2, 4, 3))
    deltas[..., 2] = math.pi / 2  # four quarter turns -> back to 0 (wrapped)
    out = compose_to_abs(deltas)
    assert out.shape == (2, 4, 3)
    np.testing.assert_allclose(out[:, 1, 2], -math.pi, atol=1e-6)  # pi wraps to -pi
    np.testing.assert_allclose(out[:, 3, 2], 0.0, atol=1e-6)
    with pytest.raises(ValueError):
        compose_to_abs(np.zeros((5, 2)))


def test_compose_to_abs_accumulates_in_float64():
    deltas = np.full((1000, 3), 1e-3, dtype=np.float32)
    deltas[:, 1:] = 0.0
    out = compose_to_abs(deltas)
    assert out[-1, 0] == pytest.approx(1.0, rel=1e-6)


# -- decode math --------------------------------------------------------------------


def _forward_codebooks(h: int = HORIZON):
    feat = 3 * h
    cb0 = np.zeros((2, feat), np.float32)
    cb0[1] = np.tile([0.25, 0.0, 0.0], h)  # constant forward diff per step
    cb1 = np.zeros((2, feat), np.float32)
    cb1[1] = np.tile([0.0, 0.0, 0.1], h)  # constant per-step yaw
    return cb0, cb1


def test_decode_se2_diff_composes_the_codeword_sum(tmp_path, rvq_bundle_writer):
    cb0, cb1 = _forward_codebooks()
    rvq_bundle_writer(tmp_path, levels=(2, 2), codebooks=[cb0, cb1])
    b = load_rvq_bundle(tmp_path, HORIZON)

    wp = b.decode_waypoints([1, 0])
    np.testing.assert_allclose(wp[:, 0], 0.25 * np.arange(1, 11), rtol=1e-6)
    assert np.all(wp[:, 1:] == 0)

    wp2 = b.decode_waypoints([1, 1])
    np.testing.assert_allclose(wp2[:, 2], 0.1 * np.arange(1, 11), atol=1e-6)  # heading accumulates
    assert wp2[1, 1] > 0  # turning left bends the path to +y (+lateral = left)
    expected = compose_to_abs(((cb0[1] + cb1[1]) / b.jacobian_weights).reshape(HORIZON, 3))
    np.testing.assert_allclose(wp2, expected, atol=1e-6)

    assert not b.decode_waypoints([0, 0]).any()  # all-zero codewords -> stationary


def test_decode_ego_abs_is_a_passthrough(tmp_path, rvq_bundle_writer):
    cb0, cb1 = _forward_codebooks()
    rvq_bundle_writer(tmp_path, levels=(2, 2), codebooks=[cb0, cb1], representation="ego_abs")
    b = load_rvq_bundle(tmp_path, HORIZON)
    wp = b.decode_waypoints([1, 1])
    np.testing.assert_allclose(wp, (cb0[1] + cb1[1]).reshape(HORIZON, 3), atol=1e-7)
    assert wp.dtype == np.float32


def test_jacobian_weights_deweight_the_codeword_sum(tmp_path, rvq_bundle_writer):
    cb0, cb1 = _forward_codebooks()
    rvq_bundle_writer(
        tmp_path, levels=(2, 2), codebooks=[cb0, cb1], representation="ego_abs",
        jacobian=np.full(FEAT, 2.0, np.float32),
    )
    b = load_rvq_bundle(tmp_path, HORIZON)
    wp = b.decode_waypoints([1, 0])
    np.testing.assert_allclose(wp[:, 0], 0.125, atol=1e-7)


# -- prior-normalized bundles ----------------------------------------------------------


def test_prior_bundle_scales_the_differentials_by_the_speed_limits(tmp_path, rvq_bundle_writer):
    cb0, cb1 = _forward_codebooks()
    rvq_bundle_writer(tmp_path, levels=(2, 2), codebooks=[cb0, cb1], representation="prior_se2_diff")
    b = load_rvq_bundle(tmp_path, HORIZON)
    assert b.is_prior and b.prior["dt_s"] == 0.1

    # normalized 0.25 forward and 0.1 yaw per step, times (v_max, w_max) * dt
    wp = b.decode_waypoints([1, 1], prior=(2.0, 4.0))
    expected = compose_to_abs(np.tile([0.25 * 2.0 * 0.1, 0.0, 0.1 * 4.0 * 0.1], (HORIZON, 1)))
    np.testing.assert_allclose(wp, expected, atol=1e-6)
    np.testing.assert_allclose(b.decode_waypoints([1, 0], prior=(1.0, 4.0))[:, 0], 0.025 * np.arange(1, 11), atol=1e-6)

    with pytest.raises(ValueError, match="needs prior"):
        b.decode_waypoints([1, 1])
    with pytest.raises(ValueError, match="positive"):
        b.decode_waypoints([1, 1], prior=(0.0, 4.0))


def test_prior_bundle_stops_on_the_complete_stop_tuple_only(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path, representation="prior_se2_diff", stop_l0=2, stop_codes=[2, 5, 1])
    b = load_rvq_bundle(tmp_path, HORIZON)

    assert b.is_stop([2, 5, 1]) is True
    assert b.is_stop([2, 5, 0]) is False  # shares the coarse code, is not the stop


@pytest.mark.parametrize(
    "broken",
    [{"prior": {"kind": "source_spec", "default": {}}}, {"stop": {"l0": 0, "codes": [1, 0, 0]}}, {"stop": {"l0": 0}}],
)
def test_prior_bundle_needs_a_complete_prior_and_stop_tuple(tmp_path, rvq_bundle_writer, broken):
    man = rvq_bundle_writer(tmp_path, representation="prior_se2_diff")
    (tmp_path / "manifest.json").write_text(json.dumps({**man, **broken}))
    with pytest.raises(ValueError, match="prior"):
        load_rvq_bundle(tmp_path, HORIZON)


def test_unknown_representation_raises(tmp_path, rvq_bundle_writer):
    rvq_bundle_writer(tmp_path, representation="polar")
    with pytest.raises(ValueError, match="unknown representation"):
        load_rvq_bundle(tmp_path, HORIZON)


def test_diff_from_abs_inverts_compose_to_abs():
    deltas = np.random.default_rng(0).uniform(-0.3, 0.3, size=(HORIZON, 3)).astype(np.float32)
    np.testing.assert_allclose(diff_from_abs(compose_to_abs(deltas)), deltas, atol=1e-5)
