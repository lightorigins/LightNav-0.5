"""Shared fixtures and fakes. CPU-only: no checkpoint, no GPU, no network."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lightnav.agent import load_action_tokenizer

EMBODIMENT = {
    "base_type": "point_turn",
    "radius_m": 0.18,
    "height_m": 0.88,
    "max_lin_vel_mps": 2.0,
    "max_ang_vel_radps": 4.0,
}


def pytest_pyfunc_call(pyfuncitem):
    """Run ``async def`` tests on a fresh event loop (no pytest plugin needed)."""
    if not inspect.iscoroutinefunction(pyfuncitem.obj):
        return None
    kwargs = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
    asyncio.run(pyfuncitem.obj(**kwargs))
    return True


def write_rvq_bundle(
    d: Path,
    *,
    levels=(4, 8, 8),
    horizon: int = 10,
    representation: str = "se2_diff",
    stop_l0: int | None = 0,
    stop_codes: list[int] | None = None,
    codebooks: list[np.ndarray] | None = None,
    jacobian: np.ndarray | None = None,
    prior: dict | None = None,
    stats: dict | None = None,
) -> dict:
    """Write a synthetic RVQ bundle directory (manifest + codebooks + Jacobian weights).

    Codebooks default to seeded noise. ``prior`` defaults, for ``prior_se2_diff``, to a
    ``source_spec`` block matching :data:`EMBODIMENT`.
    """
    d.mkdir(parents=True, exist_ok=True)
    levels = list(levels)
    feat = 3 * horizon
    rng = np.random.default_rng(0)
    if representation == "prior_se2_diff" and prior is None:
        prior = {"kind": "source_spec", "default": {"v_max_mps": 2.0, "w_max_radps": 4.0}, "dt_s": 0.1}
    man = {
        "method": "rvq",
        "horizon": horizon,
        "representation": representation,
        "levels": levels,
        "feature_dim": feat,
        "codebook_files": [f"codebook_l{i}.npy" for i in range(len(levels))],
        "jacobian_weights_file": "jacobian_weights.npy",
        "stop": None if stop_l0 is None else {"l0": stop_l0, "codes": stop_codes or [stop_l0] + [0] * (len(levels) - 1)},
    }
    if prior is not None:
        man["prior"] = prior
    if stats is not None:
        man["stats"] = stats
    for i, n in enumerate(levels):
        cb = rng.standard_normal((n, feat)) if codebooks is None else codebooks[i]
        np.save(d / f"codebook_l{i}.npy", np.asarray(cb, dtype=np.float32))
    np.save(d / "jacobian_weights.npy", np.ones(feat, np.float32) if jacobian is None else jacobian.astype(np.float32))
    (d / "manifest.json").write_text(json.dumps(man))
    return man


@pytest.fixture
def rvq_bundle_writer():
    """Factory fixture: ``rvq_bundle_writer(dir, levels=..., horizon=..., ...)`` -> manifest."""
    return write_rvq_bundle


def write_motion_bundle(d: Path, *, representation: str = "se2_diff", horizon: int = 4, **kwargs):
    """A two-level bundle with hand-made codes, loaded.

    Level 0: code 0 = zero motion (the stop code), code 1 = 0.1 forward per step, code 2 =
    1e-4 forward per step (decodes to "near zero"). Level 1: code 0 adds nothing, code 1 adds
    0.05 yaw per step.
    """

    def book(rows):
        return np.array([np.tile(row, horizon) for row in rows], dtype=np.float32)

    write_rvq_bundle(
        d,
        levels=(3, 2),
        horizon=horizon,
        representation=representation,
        codebooks=[book([[0, 0, 0], [0.1, 0, 0], [1e-4, 0, 0]]), book([[0, 0, 0], [0, 0, 0.05]])],
        **kwargs,
    )
    return load_action_tokenizer(d)


class FakeEngine:
    """Engine stand-in: returns queued texts (the last one repeats) and records samples."""

    backend = "hf"
    max_new_tokens = 16

    def __init__(self, texts=("<act_l0_1><act_l1_0>",), **bundle):
        fields = dict(
            num_history_frames=4,
            video_size=(32, 48),
            video_fps=10,
            slowfast_tiers=None,
            pool_enable=False,
            pool_spatial=1,
            pool_mode="avg",
            frame_sizer=None,
            camera_pixels=None,
            embodiment=None,
            prompt_style=None,
            action_method="rvq",
            posxy_axis_bins=1000,
            pointing_format="json",
        )
        fields.update(bundle)
        self.bundle = SimpleNamespace(**fields)
        self.texts = list(texts)
        self.samples: list[dict] = []

    def reset_episode_state(self) -> None:
        pass

    def generate(self, sample, max_new_tokens=None):
        self.samples.append(sample)
        return (self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]), 1.0


def frame(height: int = 32, width: int = 48, value: int = 0) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)
