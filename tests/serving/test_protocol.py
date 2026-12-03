"""Response payloads: waypoints, stop / visible flags and pointing pixels."""

from __future__ import annotations

import numpy as np
import pytest

from lightnav.agent import Prediction
from lightnav.serving.protocol import pointing_payload, prediction_payload
from lightnav.vln_utils import APOS_ROTL_ID, encode_point_pixel, parse_pointing_prefix

ACT = "<act_l0_1><act_l1_2>"


def _pred(prefix: str = "", *, stop: bool = False, axis_bins: int = 1000, pointing_format: str = "json") -> Prediction:
    text = prefix + ACT
    waypoints = np.zeros((2, 3), np.float32) if stop else np.array([[0.5, 0, 0], [1.0, 0.25, 0.125]], np.float32)
    pointing = parse_pointing_prefix(text, axis_bins=axis_bins, pointing_format=pointing_format)
    return Prediction(waypoints, stop, [1, 2], text, *pointing, latency_ms=12.5, timings={"llm_ms": 8.0})


def _states(prefix: str, **kwargs) -> tuple[str, str]:
    payload = pointing_payload(_pred(prefix, **kwargs), width=640, height=480)
    return payload["apos_state"], payload["opos_state"]


def test_prediction_payload_is_the_wire_contract():
    data = prediction_payload(_pred(), seq=7, step=3, frame_size=(640, 480), waypoint_dt_s=0.1)

    assert data == {
        "rc": 0,
        "seq": 7,
        "actions": {"step": 3, "actions": [[0.5, 0.0, 0.0], [1.0, 0.25, 0.125]]},
        "waypoint_dt_s": 0.1,
        "stop": False,
        "visible": None,
        "latency_ms": 12.5,
        "timings_ms": {"llm_ms": 8.0},
        "raw_text": ACT,
    }


def test_raw_text_is_bounded():
    pred = _pred()
    pred.text = "x" * 1000
    data = prediction_payload(pred, seq=0, step=1, frame_size=(64, 48), waypoint_dt_s=0.1)
    assert data["raw_text"] == "x" * 256 + "..."


def test_grid_pointing_is_the_cell_centre_in_the_frame_the_model_saw():
    apos = encode_point_pixel(325, 245, 640, 480)
    payload = pointing_payload(_pred(f"<apos_{apos}><opos_0>"), width=640, height=480)

    assert payload == {
        "mode": "grid",
        "frame_size": [640, 480],
        "apos_id": apos,
        "opos_id": 0,
        "apos_px": [326.67, 240.0],
        "opos_px": None,
        "apos_clamped": False,
        "opos_clamped": False,
        "apos_state": "point",
        "opos_state": "not_visible",
    }


def test_posxy_pointing_scales_to_the_frame_and_flags_edge_bins():
    payload = pointing_payload(
        _pred("<apos><pos_50><pos_25><opos><pos_99><pos_40>", axis_bins=100), width=640, height=480, axis_bins=100
    )

    assert payload["mode"] == "posxy" and payload["apos_id"] is None
    assert payload["apos_px"] == pytest.approx([323.52, 122.64])
    assert payload["apos_clamped"] is False
    assert payload["opos_clamped"] is True  # bin 99 of 100: at the right edge or beyond it


@pytest.mark.parametrize(
    ("prefix", "kwargs", "states"),
    [
        (f"<apos_{APOS_ROTL_ID}><opos_5>", {}, ("rot_left", "point")),
        ("<apos_1298><opos_0>", {}, ("rot_right", "not_visible")),
        ("<apos_1299>", {}, ("stop", "none")),
        ("<apos_1300><opos_0>", {}, ("wait", "not_visible")),
        ("<apos_0><opos_9>", {}, ("none", "point")),
        ("<apos><rotl><opos><novis>", {}, ("rot_left", "not_visible")),
        ("<apos><pstop><opos><pos_1><pos_2>", {}, ("stop", "point")),
        ("<apos><pwait><opos><novis>", {}, ("wait", "not_visible")),
        ("<rotr><novis>", {}, ("rot_right", "not_visible")),  # no channel markers
        ("<opos><pos_1><pos_2>", {}, ("none", "point")),  # tracking: opos only
        ("[left],[none]", {"pointing_format": "pairs"}, ("rot_left", "not_visible")),
        ("[10,20],[30,40]", {"pointing_format": "pairs"}, ("point", "point")),
    ],
)
def test_pointing_states_name_what_each_channel_holds(prefix, kwargs, states):
    assert _states(prefix, **kwargs) == states


def test_no_pointing_prefix_means_no_pointing_object():
    data = prediction_payload(_pred(), seq=0, step=1, frame_size=(64, 48), waypoint_dt_s=0.1)
    assert "pointing" not in data


@pytest.mark.parametrize(
    ("prefix", "visible"),
    [("<opos_7>", True), ("<opos_0>", False), ("<apos><pos_1><pos_2><opos><novis>", False), ("<tpos_0>", False), ("<tpos_5>", True), ("<apos_5>", None)],
)
def test_visible_follows_the_target_channel(prefix, visible):
    data = prediction_payload(_pred(prefix), seq=0, step=1, frame_size=(64, 48), waypoint_dt_s=0.1)
    assert data["visible"] is visible


def test_stop_reports_the_decoded_action_not_the_pointing_directive():
    moving = prediction_payload(_pred("<apos_1299>"), seq=0, step=1, frame_size=(64, 48), waypoint_dt_s=0.1)
    stopped = prediction_payload(_pred(stop=True), seq=0, step=1, frame_size=(64, 48), waypoint_dt_s=0.1)

    assert moving["stop"] is False and moving["pointing"]["apos_state"] == "stop"
    assert stopped["stop"] is True and stopped["actions"]["actions"] == [[0.0, 0.0, 0.0]] * 2
