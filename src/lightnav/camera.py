"""Camera inputs: which camera a frame stream comes from, and the ViT budget its frames get.

The model takes one image per time step, whatever the camera. Four camera models are
supported and none of them changes the prompt:

``pinhole``    a single forward camera, any aspect ratio (the default).
``fisheye``    a single fisheye image (image circle inside a square frame).
``panorama``   a levelled 2:1 equirectangular panorama, heading at the image centre.
``multiview``  N identical, precisely calibrated pinhole cameras; their frames are stitched
               into one equirectangular canvas by :mod:`lightnav.multiview` before entering
               the model.

Wide cameras were trained with a larger per-frame pixel budget than pinhole frames, so each
camera model may carry its own ``(min, max)`` pixel range -- ``common.camera_pixels`` in the
checkpoint's ``eval_config.json`` or ``InferenceConfig.camera_pixels``::

    {"fisheye": [196608, 204800], "panorama": [196608, 307200], "multiview": [196608, 307200]}

A camera without an entry uses the checkpoint's default range. Per-camera ranges only
exist for checkpoints with per-frame native sizing (``native_resize_per_frame``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

CAMERA_MODELS = ("pinhole", "fisheye", "panorama", "multiview")
_ALIASES = {"pano": "panorama", "erp": "panorama", "equirectangular": "panorama", "mv": "multiview"}


@dataclass(frozen=True)
class CameraSpec:
    """One episode's camera. ``rig`` (multiview only) is a :class:`lightnav.multiview.MultiviewRig`."""

    model: str = "pinhole"
    rig: Any = None

    def payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"model": self.model}
        if self.rig is not None:
            out.update(self.rig.payload())
        return out


def parse_camera(raw: Any) -> CameraSpec | None:
    """A camera given as a model name, a JSON string, a JSON file path or a mapping.

    ``None`` / ``""`` -> None (pinhole at the checkpoint default). A multiview mapping
    carries the rig calibration next to ``model`` (see :class:`MultiviewRig`).
    """
    if raw is None or raw == "":
        return None
    if isinstance(raw, CameraSpec):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("{"):
            raw = json.loads(text)
        elif text.endswith(".json"):
            with open(text) as f:
                raw = json.load(f)
        else:
            raw = {"model": text}
    if not isinstance(raw, Mapping):
        raise ValueError(f"camera must be a model name or an object, got {type(raw).__name__}")
    model = str(raw.get("model", "pinhole")).lower()
    model = _ALIASES.get(model, model)
    if model not in CAMERA_MODELS:
        raise ValueError(f"camera.model must be one of {list(CAMERA_MODELS)}, got {raw.get('model')!r}")
    extra = {k: v for k, v in raw.items() if k != "model"}
    if model != "multiview":
        if extra:
            raise ValueError(f"camera keys {sorted(extra)} only apply to model 'multiview'")
        return CameraSpec(model)
    from lightnav.multiview import MultiviewRig

    return CameraSpec(model, MultiviewRig.from_dict(extra))


def _pixel_pair(value: Any, where: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where} must be [min, max], got {value!r}")
    lo, hi = int(value[0]), int(value[1])
    if not 32 * 32 <= lo <= hi:
        raise ValueError(f"{where} needs 1024 <= min <= max, got {value!r}")
    return lo, hi


@dataclass(frozen=True)
class CameraPixels:
    """Per-camera-model ``(min, max)`` per-frame pixel ranges."""

    ranges: Mapping[str, tuple[int, int]]

    @classmethod
    def parse(cls, raw: Any = None) -> "CameraPixels":
        if isinstance(raw, CameraPixels):
            return raw
        if isinstance(raw, str):
            raw = json.loads(raw) if raw.strip() else None
        ranges = {}
        for name, value in (raw or {}).items():
            model = _ALIASES.get(str(name).lower(), str(name).lower())
            if model not in CAMERA_MODELS:
                raise ValueError(f"camera_pixels: unknown camera {name!r}; known: {list(CAMERA_MODELS)}")
            ranges[model] = _pixel_pair(value, f"camera_pixels.{name}")
        return cls(ranges)

    def for_camera(self, camera: CameraSpec | None) -> tuple[int, int] | None:
        """The camera's own range, or None for the checkpoint default."""
        return None if camera is None else self.ranges.get(camera.model)
