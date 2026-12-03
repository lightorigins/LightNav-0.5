"""Embodiment prior: the robot-body sentence in the prompt and the limits the decoder scales by.

Prior-normalized checkpoints are told, in the prompt, what body they drive -- base type,
radius, height, max linear speed and max yaw rate -- and emit trajectory tokens normalized
by those two speed limits. The same ``(v_max, w_max)`` are multiplied back at decode, so the
prompt and the decoder must always read one embodiment block::

    {"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88,
     "max_lin_vel_mps": 1.52, "max_ang_vel_radps": 3.142}
"""

from __future__ import annotations

from typing import Any

REQUIRED_KEYS = ("base_type", "radius_m", "height_m", "max_lin_vel_mps", "max_ang_vel_radps")


def validate_embodiment(e: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in e]
    if missing:
        raise ValueError(f"embodiment block is missing keys {missing}; required: {list(REQUIRED_KEYS)}")


def embodiment_prior(e: dict[str, Any]) -> tuple[float, float]:
    """``(v_max, w_max)`` of an embodiment block."""
    validate_embodiment(e)
    return float(e["max_lin_vel_mps"]), float(e["max_ang_vel_radps"])


def render_prior_sentence(e: dict[str, Any]) -> str:
    """The sentence filling the prompt's ``{embodiment}`` slot (trailing space included).

    Byte-identical to the training-side renderer; do not reword.
    """
    v_max, w_max = embodiment_prior(e)
    return (
        f"Your body: a {e['base_type']} robot, radius {float(e['radius_m']):.2f} m, "
        f"height {float(e['height_m']):.2f} m, max speed {v_max:.2f} m/s, "
        f"max yaw rate {w_max:.2f} rad/s. Trajectory tokens are normalized by these limits. "
    )


def check_prior(e: dict[str, Any], manifest: dict[str, Any], tol: float = 0.05) -> None:
    """Are these the limits the checkpoint's labels were normalized by?

    ``source_spec`` bundles divided every label by ``prior.default``, so the embodiment must
    equal it. ``episode_max`` bundles normalized each episode by its own robust maximum, so
    the embodiment must fall inside the manifest's per-episode p1..p99 range (+-tol).
    """
    validate_embodiment(e)
    prior = manifest.get("prior") or {}
    if prior.get("kind") != "episode_max":
        default = prior.get("default") or {}
        for json_key, man_key in (("max_lin_vel_mps", "v_max_mps"), ("max_ang_vel_radps", "w_max_radps")):
            a, b = float(e[json_key]), float(default[man_key])
            if abs(a - b) > 1e-3 * max(abs(b), 1e-9):
                raise ValueError(
                    f"embodiment.{json_key}={a} does not match the action tokenizer's prior.default.{man_key}={b}; "
                    "the prompt would describe a different body than the trajectory tokens were normalized for"
                )
        return
    stats = manifest.get("stats") or {}
    for json_key, q_key in (("max_lin_vel_mps", "prior_v_max_quantiles"), ("max_ang_vel_radps", "prior_w_max_quantiles")):
        q = stats[q_key]
        lo, hi = float(q["1"]) * (1 - tol), float(q["99"]) * (1 + tol)
        if not lo <= float(e[json_key]) <= hi:
            raise ValueError(
                f"embodiment.{json_key}={e[json_key]} is outside the training range [{lo:.3f}, {hi:.3f}] "
                f"(median {q.get('50')}) of this action tokenizer"
            )


def checkpoint_default(e: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint's default body, with speed limits its action tokenizer was trained at.

    ``episode_max`` tokenizers normalized each training episode by its own speed limits; a
    default block stating limits outside that range is moved to the training medians, the
    limits the checkpoint was evaluated at. Explicitly passed bodies are never adjusted.
    """
    try:
        check_prior(e, manifest)
        return e
    except ValueError:
        if (manifest.get("prior") or {}).get("kind") != "episode_max":
            raise
    stats = manifest["stats"]
    return {
        **e,
        "max_lin_vel_mps": float(stats["prior_v_max_quantiles"]["50"]),
        "max_ang_vel_radps": float(stats["prior_w_max_quantiles"]["50"]),
    }
