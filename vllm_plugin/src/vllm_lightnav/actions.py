"""Model output -> waypoints: the RVQ action decoder and the pointing prefix.

A vlnce answer is an optional pointing prefix followed by one ``<act_l{level}_{code}>``
token per RVQ level, coarse to fine, e.g.
``<pos_43><pos_99><pos_44><pos_99><act_l0_233><act_l1_137><act_l2_207>``.

An RVQ bundle is a directory with ``manifest.json`` and the arrays it names. Decoding sums
the chosen codeword of every level, divides by the Jacobian weights, reshapes to ``(H, 3)``
and, for the ``*se2_diff`` representations, integrates the per-step SE(2) differentials
into waypoints ``[forward_m, lateral_m (+left), yaw_rad (+ccw)]`` in the current robot
frame, ``1 / video_fps`` seconds apart. ``prior_se2_diff`` bundles store differentials
normalized by the robot's speed limits, which decoding multiplies back with the same
``(v_max, w_max)`` the prompt's body sentence states.
"""

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vllm_lightnav.config import LightNavConfig

# A decode whose every waypoint is within this of zero (m / rad) is a stop: the stop
# tuple's codeword sum is only near zero. Well below real motion (~0.1 m per step).
STOP_ATOL = 5e-3
POS_AXIS_BINS = 1000


def wrap_to_pi(theta: np.ndarray) -> np.ndarray:
    return (theta + np.pi) % (2.0 * np.pi) - np.pi


def compose_to_abs(deltas: np.ndarray) -> np.ndarray:
    """``(H, 3)`` per-step SE(2) differentials (each in the previous step's frame) ->
    ``(H, 3)`` poses in the chunk-start frame (float64 accumulation, float32 out)."""
    deltas = np.asarray(deltas, dtype=np.float64)
    out = np.empty_like(deltas)
    x = y = th = 0.0
    for j, (dx, dy, dth) in enumerate(deltas):
        c, s = np.cos(th), np.sin(th)
        x, y = x + c * dx - s * dy, y + s * dx + c * dy
        th = wrap_to_pi(th + dth)
        out[j] = (x, y, th)
    return out.astype(np.float32)


@dataclass
class RVQBundle:
    manifest: dict[str, Any]
    levels: list[int]
    horizon: int
    representation: str
    codebooks: list[np.ndarray]
    jacobian_weights: np.ndarray

    def is_stop(self, codes: list[int]) -> bool:
        stop = self.manifest.get("stop") or {}
        if self.representation == "prior_se2_diff":
            return list(codes) == stop["codes"]
        return stop.get("l0") is not None and codes[0] == int(stop["l0"])

    def decode(self, codes: list[int], prior: tuple[float, float] | None = None) -> np.ndarray:
        """Per-level codes -> ``(H, 3)`` waypoints in metres / radians."""
        recon = np.zeros(self.codebooks[0].shape[1], dtype=np.float32)
        for level, code in enumerate(codes):
            recon += self.codebooks[level][code]
        feat = (recon / self.jacobian_weights).reshape(self.horizon, 3).astype(np.float64)
        if self.representation == "prior_se2_diff":
            if prior is None:
                raise ValueError("a prior_se2_diff bundle decodes with prior=(v_max, w_max)")
            dt = float(self.manifest["prior"]["dt_s"])
            feat[:, :2] *= prior[0] * dt
            feat[:, 2] *= prior[1] * dt
        if self.representation == "ego_abs":
            return feat.astype(np.float32)
        return compose_to_abs(feat)


@functools.cache
def load_rvq_bundle(path: str | Path, horizon: int) -> RVQBundle:
    path = Path(path)
    man = json.loads((path / "manifest.json").read_text())
    if man.get("method") != "rvq":
        raise ValueError(f"{path}: manifest.method={man.get('method')!r}, expected 'rvq'")
    if int(man["horizon"]) != horizon:
        raise ValueError(f"{path}: bundle horizon {man['horizon']} != checkpoint horizon {horizon}")
    if man["representation"] not in ("se2_diff", "ego_abs", "prior_se2_diff"):
        raise ValueError(f"{path}: unknown representation {man['representation']!r}")
    levels = [int(n) for n in man["levels"]]
    dim = int(man["feature_dim"])
    codebooks = [np.load(path / f).astype(np.float32) for f in man["codebook_files"]]
    for level, cb in enumerate(codebooks):
        if cb.shape != (levels[level], dim):
            raise ValueError(f"{path}: codebook l{level} shape {cb.shape} != ({levels[level]}, {dim})")
    weights = np.load(path / man["jacobian_weights_file"]).astype(np.float32)
    if weights.shape != (dim,):
        raise ValueError(f"{path}: jacobian_weights shape {weights.shape} != ({dim},)")
    return RVQBundle(man, levels, int(man["horizon"]), man["representation"], codebooks, weights)


def parse_action_codes(text: str) -> list[int]:
    """``[c0, c1, ...]`` from the ``<act_l{level}_{code}>`` tokens of ``text``."""
    by_level = {int(m.group(1)): int(m.group(2)) for m in re.finditer(r"<act_l(\d+)_(\d+)>", text)}
    if not by_level:
        raise ValueError(f"no action tokens in {text!r}")
    missing = [lvl for lvl in range(max(by_level) + 1) if lvl not in by_level]
    if missing:
        raise ValueError(f"action levels {missing} missing in {text!r}")
    return [by_level[lvl] for lvl in range(len(by_level))]


# The pointing prefix, read as lightnav's ``parse_pointing_prefix`` reads it. Two channels,
# apos (where to go) then opos (the target): either one ``<apos_K>`` / ``<opos_K>`` grid
# token each, or ``<pos_x><pos_y>`` pairs on an ``axis_bins`` axis, with or without
# ``<apos>`` / ``<opos>`` markers, where a sentinel replaces a pair that has no point.
POS_AXIS_BINS = 1000
OPOS_VOCAB_SIZE = 1297  # 0 = not visible, 1..1296 grid cells
APOS_STOP_ID = 1299
APOS_WAIT_ID = 1300
POSXY_PAIR = re.compile(r"(?:<(apos|opos)>)?<pos_(\d+)><pos_(\d+)>")
UNMARKED_PREFIX = re.compile(
    r"(?:<pos_(\d+)><pos_(\d+)>|<rotl>|<rotr>|<stop>|<pstop>|<pwait>|<apos_1300>)(?:<pos_(\d+)><pos_(\d+)>|<novis>)"
)


def parse_apos_id(text: str) -> int | None:
    """The ``<apos_K>`` id; a marked ``<pstop>`` / ``<pwait>`` reads as the stop / wait id."""
    m = re.search(r"<apos_(\d+)>", text)
    if m is None:
        own = re.search(r"<apos><p(stop|wait)>", text)
        return None if own is None else {"stop": APOS_STOP_ID, "wait": APOS_WAIT_ID}[own.group(1)]
    aid = int(m.group(1))
    return aid if aid <= APOS_WAIT_ID else None


def parse_opos_id(text: str) -> int | None:
    """The ``<opos_K>`` id."""
    m = re.search(r"<opos_(\d+)>", text)
    if m is None:
        return None
    oid = int(m.group(1))
    return oid if oid < OPOS_VOCAB_SIZE else None


def parse_posxy(text: str) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """``(apos, opos)`` ``<pos_x><pos_y>`` points, each ``(x, y)`` or None.

    A marked prefix is read by its markers (first point of each channel), an unmarked one
    by slot, apos then opos. A sentinel or an absent channel is None.
    """
    if "<apos>" in text or "<opos>" in text:
        found: dict[str, tuple[int, int]] = {}
        for m in POSXY_PAIR.finditer(text):
            x, y = int(m.group(2)), int(m.group(3))
            if m.group(1) and m.group(1) not in found and x < POS_AXIS_BINS and y < POS_AXIS_BINS:
                found[m.group(1)] = (x, y)
        return found.get("apos"), found.get("opos")
    m = UNMARKED_PREFIX.search(text)
    if m is None:
        return None, None

    def point(x: str | None, y: str | None) -> tuple[int, int] | None:
        if x is None:
            return None
        x, y = int(x), int(y)
        return (x, y) if x < POS_AXIS_BINS and y < POS_AXIS_BINS else None

    return point(m.group(1), m.group(2)), point(m.group(3), m.group(4))


def on_full_axis(xy: tuple[int, int] | None, axis_bins: int) -> tuple[int, int] | None:
    """A point on an ``axis_bins`` axis as the 0..999 bin holding its cell centre."""
    if xy is None:
        return None
    step = POS_AXIS_BINS // axis_bins
    return xy[0] * step + step // 2, xy[1] * step + step // 2


@dataclass
class Prediction:
    """One decoded step, with the fields of ``lightnav.agent.Prediction``."""

    waypoints: np.ndarray  # (H, 3) float32; exact zeros for a stop
    is_stop: bool
    codes: list[int]
    text: str
    # Pointing prefix: grid ids (or the stop / turn / wait sentinel ids) and points on the
    # 0..999 axis of the current image.
    apos_id: int | None = None
    opos_id: int | None = None
    apos_xy: tuple[int, int] | None = None
    opos_xy: tuple[int, int] | None = None


def decode_prediction(text: str, config: LightNavConfig, embodiment: dict[str, Any] | None = None) -> Prediction:
    """The generated text of one step -> a :class:`Prediction`.

    ``embodiment`` is the robot body given to ``build_request``, if any: ``prior_se2_diff``
    bundles scale the trajectory by its speed limits.
    """
    if config.action_bundle_path is None:
        raise ValueError("the checkpoint's eval_config.json names no action_tokenizer.bundle_path")
    bundle = load_rvq_bundle(config.action_bundle_path, config.predict_horizon)
    body = embodiment or config.embodiment
    prior = None if body is None else (body["max_lin_vel_mps"], body["max_ang_vel_radps"])
    codes = parse_action_codes(text)
    if len(codes) != len(bundle.levels):
        raise ValueError(f"got {len(codes)} action levels, the bundle has {len(bundle.levels)}: {text!r}")
    for level, code in enumerate(codes):
        if not 0 <= code < bundle.levels[level]:
            raise ValueError(f"<act_l{level}_{code}> is outside the level's {bundle.levels[level]} codes")
    is_stop = bundle.is_stop(codes)
    waypoints = np.zeros((bundle.horizon, 3), dtype=np.float32)
    if not is_stop:
        decoded = bundle.decode(codes, prior)
        is_stop = bool(np.all(np.abs(decoded) <= STOP_ATOL))
        if not is_stop:
            waypoints = decoded
    apos_xy, opos_xy = (on_full_axis(xy, config.posxy_axis_bins) for xy in parse_posxy(text))
    return Prediction(waypoints, is_stop, codes, text, parse_apos_id(text), parse_opos_id(text), apos_xy, opos_xy)
