"""Camera specs and per-camera pixel ranges."""

from __future__ import annotations

import json

import pytest

from lightnav.camera import CameraPixels, CameraSpec, parse_camera
from lightnav.multiview import MultiviewRig

RIG = {"model": "multiview", "hfov_deg": 100.0, "yaws_deg": [0.0, 90.0, 180.0, -90.0]}


@pytest.mark.parametrize("raw", [None, ""])
def test_no_camera_means_the_checkpoint_default(raw):
    assert parse_camera(raw) is None


@pytest.mark.parametrize(
    ("raw", "model"),
    [("fisheye", "fisheye"), ("Pano", "panorama"), ("erp", "panorama"), ('{"model": "pinhole"}', "pinhole"), ({}, "pinhole")],
)
def test_camera_is_a_name_an_alias_or_an_object(raw, model):
    assert parse_camera(raw) == CameraSpec(model)


def test_multiview_carries_its_rig_from_an_object_a_json_string_or_a_file(tmp_path):
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(RIG))

    specs = [parse_camera(RIG), parse_camera(json.dumps(RIG)), parse_camera(str(path))]

    assert specs[0].rig == MultiviewRig(100.0, (0.0, 90.0, 180.0, -90.0))
    assert specs[0] == specs[1] == specs[2]
    assert specs[0].payload() == {**RIG, "height_m": 0.88, "radius_m": 0.10, "pitch_deg": 0.0}
    assert parse_camera(specs[0]) is specs[0]


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("lidar", "camera.model must be one of"),
        ({"model": "fisheye", "hfov_deg": 190}, "only apply to model 'multiview'"),
        (7, "model name or an object"),
        ("multiview", "needs hfov_deg and yaws_deg"),
    ],
)
def test_bad_cameras_are_rejected(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_camera(raw)


def test_camera_pixels_gives_each_camera_its_range():
    pixels = CameraPixels.parse('{"fisheye": [196608, 204800], "pano": [196608, 307200]}')

    assert pixels.for_camera(CameraSpec("fisheye")) == (196608, 204800)
    assert pixels.for_camera(CameraSpec("panorama")) == (196608, 307200)
    assert pixels.for_camera(CameraSpec("multiview")) is None  # no entry: checkpoint default
    assert pixels.for_camera(None) is None
    assert CameraPixels.parse(None).ranges == {}


@pytest.mark.parametrize(
    "raw", [{"lidar": [1024, 2048]}, {"fisheye": [2048, 1024]}, {"fisheye": [100, 2048]}, {"fisheye": 2048}]
)
def test_bad_camera_pixels_are_rejected(raw):
    with pytest.raises(ValueError, match="camera_pixels"):
        CameraPixels.parse(raw)
