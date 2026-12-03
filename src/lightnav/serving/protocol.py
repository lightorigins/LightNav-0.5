"""Response payloads of the WebSocket protocol (see docs/PROTOCOL.md)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from lightnav.agent import Prediction
from lightnav.vln_utils import (
    APOS_ROTL_ID,
    APOS_ROTR_ID,
    APOS_STOP_ID,
    APOS_WAIT_ID,
    POS_AXIS_BINS,
    decode_point_pixel_center,
    decode_posxy_center,
    decode_target_pos,
    point_cell_is_clamped,
    safe_parse_tpos_token,
)

# raw_text is model output: bounded by the decode cap in practice, never trusted to be.
RAW_TEXT_MAX_CHARS = 256

# Why a channel has no pixel, in wire-neutral names: the same states are spelled as grid ids
# (<apos_1297..1300>, <opos_0>), posxy sentinels (<rotl> ... <novis>) or text ([left] ...).
_APOS_ID_STATE = {APOS_ROTL_ID: "rot_left", APOS_ROTR_ID: "rot_right", APOS_STOP_ID: "stop", APOS_WAIT_ID: "wait"}
_APOS_SENTINEL_STATE = {"rotl": "rot_left", "rotr": "rot_right", "stop": "stop", "pstop": "stop", "pwait": "wait"}
_APOS_SENTINEL_RE = re.compile(r"<(rotl|rotr|stop|pstop|pwait)>")
_PAIRS_OPOS_NONE_RE = re.compile(r"^\s*\[[^\[\]]*\]\s*,\s*\[\s*none\s*\]", re.IGNORECASE)
_GRID_RE = re.compile(r"<[ao]pos_\d+>")


def _channel(
    xy: tuple[int, int] | None, grid_id: int | None, width: int, height: int, axis_bins: int
) -> tuple[list[float] | None, bool]:
    """``(pixel, clamped)`` of one pointing channel in a ``width x height`` frame."""
    if xy is not None:
        u, v = decode_posxy_center(xy[0], xy[1], width, height)
        # The encoder clamps before binning, so an edge bin means "at that edge or beyond it".
        step = POS_AXIS_BINS // axis_bins
        clamped = any(c < step or c >= POS_AXIS_BINS - step for c in xy)
        return [round(u, 2), round(v, 2)], clamped
    center = decode_point_pixel_center(grid_id, width, height) if grid_id else None
    if center is None:
        return None, False
    return [round(center[0], 2), round(center[1], 2)], point_cell_is_clamped(grid_id)


def pointing_payload(pred: Prediction, *, width: int, height: int, axis_bins: int = POS_AXIS_BINS) -> dict | None:
    """Pointing of one prediction as pixels in the ``width x height`` frame the model saw.

    None when the output carries no pointing prefix. ``*_state`` says what a channel holds:
    ``point`` (``*_px`` is set), an apos directive (``rot_left`` / ``rot_right`` / ``stop`` /
    ``wait``), an opos ``not_visible``, or ``none`` when the channel is absent.
    """
    prefix = pred.text.split("<act_l", 1)[0]
    apos_px, apos_clamped = _channel(pred.apos_xy, pred.apos_id, width, height, axis_bins)
    opos_px, opos_clamped = _channel(pred.opos_xy, pred.opos_id, width, height, axis_bins)

    sentinel = _APOS_SENTINEL_RE.search(prefix)
    if apos_px is not None:
        apos_state = "point"
    elif pred.apos_id in _APOS_ID_STATE:
        apos_state = _APOS_ID_STATE[pred.apos_id]
    elif sentinel is not None:
        apos_state = _APOS_SENTINEL_STATE[sentinel.group(1)]
    else:
        apos_state = "none"

    if opos_px is not None:
        opos_state = "point"
    elif pred.opos_id == 0 or "<novis>" in prefix or _PAIRS_OPOS_NONE_RE.match(prefix):
        opos_state = "not_visible"
    else:
        opos_state = "none"

    if apos_state == "none" and opos_state == "none":
        return None
    return {
        "mode": "grid" if _GRID_RE.search(prefix) else "posxy",
        "frame_size": [int(width), int(height)],
        "apos_id": pred.apos_id,
        "opos_id": pred.opos_id,
        "apos_px": apos_px,
        "opos_px": opos_px,
        "apos_clamped": apos_clamped,
        "opos_clamped": opos_clamped,
        "apos_state": apos_state,
        "opos_state": opos_state,
    }


def _visible(pred: Prediction, pointing: dict | None) -> bool | None:
    """Target visibility: a ``<tpos_K>`` token's own bit, else the opos channel, else unknown."""
    tpos_id = safe_parse_tpos_token(pred.text)
    if tpos_id is not None:
        return bool(decode_target_pos(tpos_id)["visible"])
    state = pointing["opos_state"] if pointing else "none"
    return {"point": True, "not_visible": False}.get(state)


def prediction_payload(
    pred: Prediction,
    *,
    seq: int,
    step: int,
    frame_size: tuple[int, int],
    waypoint_dt_s: float,
    axis_bins: int = POS_AXIS_BINS,
) -> dict[str, Any]:
    """The ``data`` object of a successful ``next`` response.

    ``frame_size`` is ``(width, height)`` of the image the model saw: the client's own frame,
    or the stitched canvas for a multiview camera.
    """
    pointing = pointing_payload(pred, width=frame_size[0], height=frame_size[1], axis_bins=axis_bins)
    text = pred.text
    data: dict[str, Any] = {
        "rc": 0,
        "seq": int(seq),
        "actions": {"step": int(step), "actions": np.asarray(pred.waypoints, dtype=np.float32).tolist()},
        "waypoint_dt_s": float(waypoint_dt_s),
        "stop": bool(pred.is_stop),
        "visible": _visible(pred, pointing),
        "latency_ms": float(pred.latency_ms),
        "timings_ms": dict(pred.timings),
        "raw_text": text if len(text) <= RAW_TEXT_MAX_CHARS else text[:RAW_TEXT_MAX_CHARS] + "...",
    }
    if pointing is not None:
        data["pointing"] = pointing
    return data
