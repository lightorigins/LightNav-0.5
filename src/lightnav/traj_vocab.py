"""RVQ action-tokenizer bundle loading and decoding, plus the SE(2) step integration.

An RVQ bundle is a directory with a ``manifest.json`` and the numpy arrays it names::

    {
        "method": "rvq",
        "horizon": 10,                        # H waypoints per chunk
        "levels": [256, 256, 256],            # codebook size per residual level (coarse -> fine)
        "feature_dim": 30,                    # == 3 * horizon
        "codebook_files": ["codebook_l0.npy", ...],   # each (levels[i], feature_dim) float32
        "jacobian_weights_file": "jacobian_weights.npy",  # (feature_dim,) per-dim weights
        "alpha_file": "alpha_per_source.json",
        "representation": "se2_diff" | "ego_abs" | "prior_se2_diff",
        "objective": "...", "encode": {...}, "feature_space": "...",
        "stop": {"l0": <int>, "codes": [..]}, # stop action: level-0 code (+ full tuple for prior bundles)
        "prior": {"kind": ..., "default": {"v_max_mps": .., "w_max_radps": ..}, "dt_s": 0.1}
    }

Decoding sums the selected codeword of every level, divides by the Jacobian weights,
reshapes to ``(H, 3)`` and -- for the ``*se2_diff`` representations -- integrates the
per-step SE(2) differentials into absolute ego waypoints with :func:`compose_to_abs`.

``prior_se2_diff`` bundles store differentials normalized by the robot's speed limits
(the embodiment prior), so one codebook serves bodies of different speeds: decoding
multiplies ``(v_max * dt, v_max * dt, w_max * dt)`` back before composing, with the same
``(v_max, w_max)`` the prompt's embodiment sentence states.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def wrap_to_pi(theta: np.ndarray) -> np.ndarray:
    """Wrap angles to (-pi, pi]."""
    return (theta + np.pi) % (2.0 * np.pi) - np.pi


def diff_from_abs(chunks: np.ndarray) -> np.ndarray:
    """Absolute ego waypoints ``(..., H, 3)`` -> per-step SE(2) differentials (inverse of
    :func:`compose_to_abs`); row 0 is wp1's ego pose (previous pose = origin)."""
    chunks = np.asarray(chunks, dtype=np.float64)
    if chunks.shape[-1] != 3:
        raise ValueError(f"expected last dim 3 (x,y,theta), got {chunks.shape[-1]}")
    prev = np.concatenate([np.zeros_like(chunks[..., :1, :]), chunks[..., :-1, :]], axis=-2)
    cdx, cdy = chunks[..., 0] - prev[..., 0], chunks[..., 1] - prev[..., 1]
    cos_p, sin_p = np.cos(prev[..., 2]), np.sin(prev[..., 2])
    return np.stack(
        [cos_p * cdx + sin_p * cdy, -sin_p * cdx + cos_p * cdy, wrap_to_pi(chunks[..., 2] - prev[..., 2])],
        axis=-1,
    ).astype(np.float32)


def compose_to_abs(deltas: np.ndarray) -> np.ndarray:
    """SE(2) step differentials -> absolute ego waypoints.

    A trajectory chunk is H future waypoints in the chunk-start ego frame, each a
    planar pose ``(x, y, theta)`` (x=forward, y=lateral, theta=heading [rad]). The
    chunk-start pose is the identity and is not stored; the deltas are the per-step
    relative transforms ``delta_j = T_{j-1}^{-1} . T_j`` in the previous step's local
    frame, so the first delta equals wp1's ego pose directly.

    Args:
        deltas: ``(..., H, 3)`` ``(dx_rel, dy_rel, dtheta_rel)``.

    Returns:
        ``(..., H, 3)`` absolute poses ``(x, y, theta)`` in the chunk-start frame
        (float32; accumulation in float64).
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    *batch, H, C = deltas.shape
    if C != 3:
        raise ValueError(f"expected last dim 3, got {C}")

    out = np.empty((*batch, H, 3), dtype=np.float64)
    x = np.zeros(batch, dtype=np.float64)
    y = np.zeros(batch, dtype=np.float64)
    th = np.zeros(batch, dtype=np.float64)
    for j in range(H):
        dx, dy, dth = deltas[..., j, 0], deltas[..., j, 1], deltas[..., j, 2]
        cos_t, sin_t = np.cos(th), np.sin(th)
        x = x + cos_t * dx - sin_t * dy
        y = y + sin_t * dx + cos_t * dy
        th = wrap_to_pi(th + dth)
        out[..., j, 0] = x
        out[..., j, 1] = y
        out[..., j, 2] = th
    return out.astype(np.float32)


PRIOR_REPRESENTATION = "prior_se2_diff"
KNOWN_REPRESENTATIONS = ("se2_diff", "ego_abs", PRIOR_REPRESENTATION)


@dataclass
class RVQBundle:
    """Loaded RVQ bundle: per-level codebooks in the manifest's ``feature_space`` plus the
    Jacobian weights needed to map a codeword sum back to waypoint units."""

    path: Path
    manifest: Dict[str, Any]
    levels: List[int]
    horizon: int
    representation: str
    codebooks: List[np.ndarray]
    jacobian_weights: np.ndarray
    stop_l0: Optional[int] = None  # level-0 code that 1:1 maps to the stationary (stop) tuple
    prior: Optional[Dict[str, Any]] = None  # manifest "prior" block (prior_se2_diff bundles only)

    @property
    def is_prior(self) -> bool:
        """True for bundles whose codes live in the embodiment-prior-normalized space."""
        return self.representation == PRIOR_REPRESENTATION

    def is_stop(self, codes) -> bool:
        """True iff ``codes`` is the explicit stop action.

        Prior bundles match the complete stop tuple (a residual code may share the stop's
        coarse code); older bundles match the level-0 code. The stop tuple's codeword sum
        is only *near* zero, so callers rely on this code match, not the decoded magnitude.
        """
        if self.is_prior:
            return [int(c) for c in codes] == self.manifest["stop"]["codes"]
        return self.stop_l0 is not None and int(codes[0]) == int(self.stop_l0)

    def decode_waypoints(self, codes, prior: Optional[Tuple[float, float]] = None) -> np.ndarray:
        """Decode D per-level codes -> ``(H, 3)`` absolute ego waypoints in metres / radians.

        ``prior=(v_max, w_max)`` is required for ``prior_se2_diff`` bundles and ignored otherwise.
        """
        if len(codes) != len(self.codebooks):
            raise ValueError(f"got {len(codes)} codes, expected {len(self.codebooks)} levels")
        recon = np.zeros(self.codebooks[0].shape[1], dtype=np.float32)
        for lvl, code in enumerate(codes):
            recon += self.codebooks[lvl][int(code)]
        feat = (recon / self.jacobian_weights).reshape(self.horizon, 3).astype(np.float64)
        if self.is_prior:
            if prior is None:
                raise ValueError("prior_se2_diff bundle: decode_waypoints needs prior=(v_max, w_max)")
            v_max, w_max = float(prior[0]), float(prior[1])
            if v_max <= 0 or w_max <= 0:
                raise ValueError(f"prior must be positive, got {prior}")
            dt = float(self.prior["dt_s"])
            feat[:, :2] *= v_max * dt
            feat[:, 2] *= w_max * dt
        if self.representation == "ego_abs":
            return np.ascontiguousarray(feat, dtype=np.float32)
        return np.ascontiguousarray(compose_to_abs(feat[None])[0], dtype=np.float32)


def load_rvq_bundle(bundle_path: Path, horizon: int) -> RVQBundle:
    """Load + validate an RVQ bundle directory (see the module docstring for the layout)."""
    bundle_path = Path(bundle_path)
    manifest_path = bundle_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"RVQ bundle manifest not found at {manifest_path}.")
    man = json.loads(manifest_path.read_text())
    if man.get("method") != "rvq":
        raise ValueError(f"{manifest_path}: manifest.method={man.get('method')!r}, expected 'rvq'.")
    if int(man["horizon"]) != int(horizon):
        raise RuntimeError(f"bundle horizon {man['horizon']} != requested horizon {horizon}.")
    representation = man["representation"]
    if representation not in KNOWN_REPRESENTATIONS:
        raise ValueError(f"{manifest_path}: unknown representation {representation!r}; known: {KNOWN_REPRESENTATIONS}.")

    levels = list(man["levels"])
    stop = man.get("stop") or {}
    prior_block = None
    if representation == PRIOR_REPRESENTATION:
        prior_block = man.get("prior")
        for key in ("kind", "default", "dt_s"):
            if not isinstance(prior_block, dict) or key not in prior_block:
                raise ValueError(f"{manifest_path}: prior_se2_diff bundle needs prior.{key}.")
        codes = stop.get("codes")
        if (
            not isinstance(codes, list)
            or len(codes) != len(levels)
            or any(not isinstance(c, int) or c < 0 or c >= n for c, n in zip(codes, levels))
            or codes[0] != stop.get("l0")
        ):
            raise ValueError(f"{manifest_path}: prior bundle needs valid stop.codes matching stop.l0.")

    feat_dim = int(man["feature_dim"])
    codebooks = []
    for i, fn in enumerate(man["codebook_files"]):
        c = np.load(bundle_path / fn).astype(np.float32)
        if c.shape != (levels[i], feat_dim):
            raise RuntimeError(f"codebook l{i} shape {c.shape} != ({levels[i]}, {feat_dim}).")
        codebooks.append(c)
    w = np.load(bundle_path / man["jacobian_weights_file"]).astype(np.float32)
    if w.shape != (feat_dim,):
        raise RuntimeError(f"jacobian_weights shape {w.shape} != ({feat_dim},).")

    stop_l0 = stop.get("l0")
    return RVQBundle(
        path=bundle_path,
        manifest=man,
        levels=levels,
        horizon=int(man["horizon"]),
        representation=representation,
        codebooks=codebooks,
        jacobian_weights=w,
        stop_l0=int(stop_l0) if stop_l0 is not None else None,
        prior=prior_block,
    )
