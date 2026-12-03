"""Non-pinhole evaluation cameras: fisheye, panorama and a multi-view pinhole rig.

The benchmark's own forward pinhole is the default. With ``--camera`` the variant's
sensors are attached to the agent and rendered at its current pose on every step:

``fisheye``    one double-sphere lens (circular image, 190 deg by default), rendered at 2x
               and area-downsampled; pixels outside the lens circle are black.
``panorama``   a levelled equirectangular panorama, heading at the image centre.
``multiview``  a ring of identical pinhole cameras. The server returns every view
               (``obs["rgb_views"]``, rig order) and the rig calibration (``info["camera"]``);
               stitching happens on the model side (``lightnav.multiview``).

Body frame: x right, y up, -z forward; yaw > 0 turns left, pitch > 0 looks up. All cameras
sit ``height_m`` above the floor. A spec is a model name or a JSON object overriding the
defaults below.
"""

import json
import math
from typing import Any, Dict, List

import numpy as np

UUID_PREFIX = "camera__"

DEFAULTS: Dict[str, Dict[str, Any]] = {
    # Double-sphere intrinsics of a 190 deg circular lens at the 960x960 render size
    # (f in pixels; the principal point is the image centre).
    "fisheye": {"height_m": 0.88, "pitch_deg": 0.0, "render_size": 960, "out_size": 480,
                "f": 517.1633780581216, "xi": 0.8596565849671498, "alpha": 0.7566459326091108,
                "circle_radius": 451.2},
    "panorama": {"height_m": 0.88, "pitch_deg": 0.0, "render_hw": [1024, 2048], "out_hw": [384, 768]},
    "multiview": {"height_m": 0.88, "pitch_deg": 0.0, "hfov_deg": 110.0, "yaws_deg": [0.0, 90.0, 180.0, -90.0],
                  "radius_m": 0.10, "image_hw": [432, 768]},
}
_ALIASES = {"pano": "panorama", "erp": "panorama", "mv": "multiview"}


def parse_camera(text: str) -> Dict[str, Any]:
    """``--camera`` value (model name, inline JSON or a .json path) -> full spec."""
    text = text.strip()
    if text.endswith(".json"):
        with open(text) as f:
            user = json.load(f)
    elif text.startswith("{"):
        user = json.loads(text)
    else:
        user = {"model": text}
    model = _ALIASES.get(str(user.get("model", "")).lower(), str(user.get("model", "")).lower())
    if model not in DEFAULTS:
        raise ValueError("camera model must be one of %s, got %r" % (sorted(DEFAULTS), user.get("model")))
    unknown = sorted(set(user) - {"model"} - set(DEFAULTS[model]))
    if unknown:
        raise ValueError("unknown %s camera keys %s; allowed: %s" % (model, unknown, sorted(DEFAULTS[model])))
    return {"model": model, **DEFAULTS[model], **{k: v for k, v in user.items() if k != "model"}}


class CameraRig:
    """Attach a camera variant's sensors to the simulator and render them."""

    def __init__(self, spec: Dict[str, Any]):
        self.spec = spec
        self.model = spec["model"]
        self._mask = None
        self._sensor_specs = self._build_sensor_specs()

    @property
    def client_spec(self) -> Dict[str, Any]:
        """What the model side needs to know about the frames (``info["camera"]``)."""
        if self.model != "multiview":
            return {"model": self.model}
        return {"model": "multiview", **{k: self.spec[k] for k in ("hfov_deg", "yaws_deg", "height_m", "radius_m", "pitch_deg")}}

    def _build_sensor_specs(self) -> List[Any]:
        import habitat_sim

        s, h, pitch = self.spec, float(self.spec["height_m"]), math.radians(float(self.spec["pitch_deg"]))

        def finish(sp, uuid, hw, position, yaw_deg):
            sp.uuid = UUID_PREFIX + uuid
            sp.sensor_type = habitat_sim.SensorType.COLOR
            sp.resolution = [int(hw[0]), int(hw[1])]
            sp.position = [float(v) for v in position]
            sp.orientation = [pitch, math.radians(float(yaw_deg)), 0.0]
            return sp

        if self.model == "fisheye":
            n = int(s["render_size"])
            sp = habitat_sim.FisheyeSensorDoubleSphereSpec()
            sp.sensor_subtype = habitat_sim.SensorSubType.FISHEYE
            sp.sensor_model_type = habitat_sim.FisheyeSensorModelType.DOUBLE_SPHERE
            sp.focal_length = [float(s["f"]), float(s["f"])]
            sp.principal_point_offset = [n / 2.0, n / 2.0]
            sp.xi, sp.alpha = float(s["xi"]), float(s["alpha"])
            sp.cubemap_size = n
            return [finish(sp, "fisheye", (n, n), (0.0, h, 0.0), 0.0)]
        if self.model == "panorama":
            return [finish(habitat_sim.EquirectangularSensorSpec(), "panorama", s["render_hw"], (0.0, h, 0.0), 0.0)]
        out, r = [], float(s["radius_m"])
        for i, yaw in enumerate(s["yaws_deg"]):
            a = math.radians(float(yaw))
            sp = habitat_sim.CameraSensorSpec()
            sp.hfov = float(s["hfov_deg"])
            out.append(finish(sp, "view_%d" % i, s["image_hw"], (-r * math.sin(a), h, -r * math.cos(a)), yaw))
        return out

    def _attach(self, sim) -> None:
        # A scene change rebuilds the agent's sensors from its config and drops ours.
        have = getattr(sim, "_sensors", {})
        for sp in self._sensor_specs:
            if sp.uuid not in have:
                sim.add_sensor(sp, 0)

    def render(self, sim) -> Dict[str, Any]:
        """``{"rgb": HxWx3}`` (+ ``"rgb_views"`` for a multiview rig) at the agent's current pose."""
        import cv2

        self._attach(sim)
        images = []
        for sp in self._sensor_specs:
            sensor = sim._sensors[sp.uuid]
            sensor.draw_observation()
            images.append(np.ascontiguousarray(np.asarray(sensor.get_observation())[..., :3]))
        if self.model == "multiview":
            return {"rgb": images[0], "rgb_views": images}
        img = images[0]
        if self.model == "fisheye":
            n = img.shape[0]
            if self._mask is None:
                yy, xx = np.mgrid[:n, :n]
                c = (n - 1) / 2.0
                self._mask = np.hypot(xx - c, yy - c) > float(self.spec["circle_radius"])
            img = img.copy()
            img[self._mask] = 0
            size = int(self.spec["out_size"])
            return {"rgb": np.ascontiguousarray(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))}
        oh, ow = (int(v) for v in self.spec["out_hw"])
        return {"rgb": np.ascontiguousarray(cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA))}
