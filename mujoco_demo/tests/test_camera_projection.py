import io
import math

import mujoco
import numpy as np
import pytest
from PIL import Image
from vln_mujoco.server import VlnMujocoServer
from vln_mujoco.simulation import CameraFrame, Simulation, camera_projection


@pytest.mark.parametrize("pitch", [0, 0.4])
def test_projection_uses_renderer_pose_frustum_and_mono_camera(pitch):
    model = mujoco.MjModel.from_xml_string(f'''
    <mujoco><worldbody>
      <geom type="plane" size="10 10 .1"/>
      <body pos="1 2 0.5" euler="0 {pitch} 0">
        <camera name="rgb" pos=".09 0 .165" xyaxes="0 -1 0 0 0 1" fovy="80"/>
      </body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    scene = mujoco.MjvScene(model, maxgeom=10)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = 0
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, camera,
                         mujoco.mjtCatBit.mjCAT_ALL, scene)
    projection = camera_projection(scene)
    rotation = data.cam_xmat[0].reshape(3, 3)
    assert projection["position"] == pytest.approx(data.cam_xpos[0], abs=1e-6)
    assert projection["forward"] == pytest.approx(-rotation[:, 2], abs=1e-6)
    assert projection["up"] == pytest.approx(rotation[:, 1], abs=1e-6)
    assert projection["top"] / projection["near"] == pytest.approx(math.tan(math.radians(40)))
    assert projection["width"] == 480
    assert projection["height"] == 270
    # Metadata must remain a copy even when the render scene changes.
    position = projection["position"][:]
    scene.camera[0].pos[:] = np.zeros(3)
    assert projection["position"] == position


def test_camera_response_keeps_calibration_and_jpeg_in_the_same_response():
    frame = CameraFrame(123, b"rgb", b"jpeg", (1, 2, 0), projection={"near": 0.1})
    response = VlnMujocoServer.camera_response(frame)
    assert response.body == b"jpeg"
    assert response.headers["X-Camera-Projection"] == '{"near":0.1}'


def test_high_resolution_view_keeps_navigation_pixel_coordinates():
    rgb = np.zeros((540, 960, 3), dtype=np.uint8)
    frame = Simulation._encode_frame(1, rgb, (0, 0, 0), projection={"width": 960})
    response = VlnMujocoServer.camera_response(frame)
    with Image.open(io.BytesIO(response.body)) as viewer:
        assert viewer.size == (960, 540)
    with Image.open(io.BytesIO(frame.jpeg)) as navigation:
        assert navigation.size == (480, 270)
    assert len(frame.rgb) == 480 * 270 * 3
