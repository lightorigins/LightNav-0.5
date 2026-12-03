"""Multi-view stitching: rig geometry, canvas sizing and the warp."""

from __future__ import annotations

import numpy as np
import pytest

from lightnav.multiview import MultiviewRig, MultiviewStitcher, fit_canvas

IMAGE_HW = (48, 64)


def _views(rig: MultiviewRig, colours) -> list[np.ndarray]:
    return [np.full((*IMAGE_HW, 3), c, dtype=np.uint8) for c, _ in zip(colours, rig.yaws_deg)]


def test_ring_uses_the_fewest_cameras_that_overlap_enough():
    rig = MultiviewRig.ring(hfov_deg=110.0, overlap_deg=14.0, radius_m=0.2, height_m=1.0)

    assert rig.yaws_deg == (0.0, 90.0, -180.0, -90.0)  # 360 / (110 - 14) -> 4 cameras
    assert len(MultiviewRig.ring(hfov_deg=74.0, overlap_deg=14.0).yaws_deg) == 6
    # Each camera sits on the ring along its own heading (x right, y up, -z forward; +yaw = left).
    np.testing.assert_allclose(rig.positions()[0], [0.0, 1.0, -0.2], atol=1e-12)
    np.testing.assert_allclose(rig.positions()[1], [-0.2, 1.0, 0.0], atol=1e-12)


def test_rig_round_trips_through_its_payload():
    rig = MultiviewRig(90.0, (0.0, 120.0, -120.0), height_m=0.5, pitch_deg=-10.0, canvas_pixels=65536)
    assert MultiviewRig.from_dict(rig.payload()) == rig


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"hfov_deg": 90}, "needs hfov_deg and yaws_deg"),
        ({"hfov_deg": 90, "yaws_deg": [0]}, ">= 2 yaws"),
        ({"hfov_deg": 180, "yaws_deg": [0, 90]}, "hfov_deg < 180"),
        ({"hfov_deg": 90, "yaws_deg": [0, 90], "roll_deg": 1}, "unknown multiview camera keys"),
    ],
)
def test_bad_rigs_are_rejected(raw, match):
    with pytest.raises(ValueError, match=match):
        MultiviewRig.from_dict(raw)


@pytest.mark.parametrize("pixels", [8192, 20000, 65536])
def test_canvas_sides_are_multiples_of_32_within_the_budget(pixels):
    spec = fit_canvas(MultiviewRig.ring(110.0), IMAGE_HW, pixels)

    assert spec.width % 32 == 0 and spec.height % 32 == 0
    assert spec.width * spec.height <= pixels
    assert spec.az_half == 180.0 and spec.el_top > 0 > spec.el_bottom


def test_canvas_covers_only_what_a_partial_rig_sees_at_no_more_than_native_resolution():
    rig = MultiviewRig(60.0, (30.0, -30.0), radius_m=0.0)
    spec = fit_canvas(rig, IMAGE_HW, 10**6)

    assert spec.az_half == pytest.approx(60.0, abs=1.0)
    native_px_per_deg = (IMAGE_HW[1] / 2) / np.tan(np.radians(30.0)) * np.pi / 180
    assert spec.width <= 120 * native_px_per_deg + 32  # the budget alone would allow far more


def test_constant_colour_views_stitch_to_that_colour():
    rig = MultiviewRig.ring(110.0)
    canvas = MultiviewStitcher(rig, IMAGE_HW, 16384)(_views(rig, [137] * 4))

    assert canvas.dtype == np.uint8 and canvas.shape[2] == 3
    assert canvas.shape[0] * canvas.shape[1] <= 16384
    # Seams blend to the same colour; only the corners between two cameras' views stay black.
    band = canvas[canvas.shape[0] // 4 : -canvas.shape[0] // 4].astype(int)
    assert np.all(np.abs(band - 137) <= 1)
    assert canvas.max() <= 138


def test_heading_is_at_the_canvas_centre_and_left_is_left():
    rig = MultiviewRig(100.0, (0.0, 90.0, 180.0, -90.0))  # front, left, back, right
    canvas = MultiviewStitcher(rig, IMAGE_HW, 16384)(_views(rig, [10, 80, 150, 220]))

    row = canvas[canvas.shape[0] // 2, :, 0].astype(int)
    width = len(row)
    assert abs(row[width // 2] - 10) <= 1  # front
    assert abs(row[width // 4] - 80) <= 1  # left camera, left of centre
    assert abs(row[3 * width // 4] - 220) <= 1  # right camera
    assert abs(row[2] - 150) <= 1 and abs(row[-3] - 150) <= 1  # the back wraps around the edges


def test_wrong_frame_count_or_size_is_rejected():
    rig = MultiviewRig.ring(110.0)
    stitcher = MultiviewStitcher(rig, IMAGE_HW, 16384)
    views = _views(rig, [0] * 4)

    with pytest.raises(ValueError, match="expected 4 camera frames, got 3"):
        stitcher(views[:3])
    with pytest.raises(ValueError, match="rig was built for"):
        stitcher(views[:3] + [np.zeros((32, 64, 3), dtype=np.uint8)])
