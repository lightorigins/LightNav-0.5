"""Embodiment block: the prompt sentence and the check against the tokenizer's prior."""

from __future__ import annotations

import pytest
from conftest import EMBODIMENT

from lightnav.embodiment import check_prior, embodiment_prior, render_prior_sentence

SOURCE_SPEC = {"prior": {"kind": "source_spec", "default": {"v_max_mps": 2.0, "w_max_radps": 4.0}}}
EPISODE_MAX = {
    "prior": {"kind": "episode_max"},
    "stats": {
        "prior_v_max_quantiles": {"1": 1.0, "50": 1.5, "99": 2.0},
        "prior_w_max_quantiles": {"1": 0.5, "50": 3.0, "99": 4.0},
    },
}


def test_sentence_is_the_training_time_wording():
    assert render_prior_sentence(EMBODIMENT) == (
        "Your body: a point_turn robot, radius 0.18 m, height 0.88 m, max speed 2.00 m/s, "
        "max yaw rate 4.00 rad/s. Trajectory tokens are normalized by these limits. "
    )
    assert embodiment_prior(EMBODIMENT) == (2.0, 4.0)


def test_incomplete_block_names_the_missing_keys():
    with pytest.raises(ValueError, match=r"missing keys \['height_m', 'max_ang_vel_radps'\]"):
        embodiment_prior({k: v for k, v in EMBODIMENT.items() if k not in ("height_m", "max_ang_vel_radps")})


def test_source_spec_bundle_accepts_only_its_own_limits():
    check_prior(EMBODIMENT, SOURCE_SPEC)
    check_prior({**EMBODIMENT, "radius_m": 0.4, "base_type": "quadruped"}, SOURCE_SPEC)  # prompt-only fields
    with pytest.raises(ValueError, match="max_lin_vel_mps=1.5 does not match"):
        check_prior({**EMBODIMENT, "max_lin_vel_mps": 1.5}, SOURCE_SPEC)
    with pytest.raises(ValueError, match="max_ang_vel_radps=3.0 does not match"):
        check_prior({**EMBODIMENT, "max_ang_vel_radps": 3.0}, SOURCE_SPEC)


@pytest.mark.parametrize(("v", "w", "ok"), [(1.5, 3.0, True), (0.96, 4.19, True), (0.9, 3.0, False), (1.5, 4.3, False)])
def test_episode_max_bundle_accepts_the_trained_range_with_a_margin(v, w, ok):
    body = {**EMBODIMENT, "max_lin_vel_mps": v, "max_ang_vel_radps": w}
    if ok:
        check_prior(body, EPISODE_MAX)
    else:
        with pytest.raises(ValueError, match="outside the training range"):
            check_prior(body, EPISODE_MAX)


def test_checkpoint_default_moves_out_of_range_limits_to_the_training_medians():
    from lightnav.embodiment import checkpoint_default

    body = {"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88,
            "max_lin_vel_mps": 2.0, "max_ang_vel_radps": 4.19}
    manifest = {
        "prior": {"kind": "episode_max"},
        "stats": {
            "prior_v_max_quantiles": {"1": 1.5, "50": 1.52, "99": 1.6},
            "prior_w_max_quantiles": {"1": 3.1, "50": 3.14, "99": 3.2},
        },
    }
    fixed = checkpoint_default(body, manifest)
    assert (fixed["max_lin_vel_mps"], fixed["max_ang_vel_radps"]) == (1.52, 3.14)
    in_range = {**body, "max_lin_vel_mps": 1.55, "max_ang_vel_radps": 3.15}
    assert checkpoint_default(in_range, manifest) is in_range
