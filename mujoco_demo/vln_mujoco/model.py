from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco

SCENE_NAME = "val_2"
SCENE_ID = "procthor-val-2"
SCENE_DATASET = "MolmoSpaces ProcTHOR 10K val"
CAMERA_WIDTH = 480
CAMERA_HEIGHT = 270
PHYSICS_DT = 0.005


def scene_path() -> Path:
    return (
        Path(__file__).resolve().parent
        / "assets"
        / "scenes"
        / "procthor-10k-val"
        / "val_2_ceiling.xml"
    )


@dataclass(frozen=True)
class Scene:
    id: str
    name: str
    dataset: str
    source: Path
    spawn: tuple[float, float, float]  # world x, y (m), yaw (rad)
    freeze_objects: bool = True
    viewer_size: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT)


INDOOR = Scene(SCENE_ID, SCENE_NAME, SCENE_DATASET, scene_path(),
               (8.2, 13.6, math.radians(-85)))
SOCCER_DIR = scene_path().parent.parent / "soccer"
SOCCER = Scene("soccer", "Mini soccer pitch", "MicroDuck",
               SOCCER_DIR / "pitch.xml", (-0.32, 0.0, 0.0),
               freeze_objects=False, viewer_size=(960, 540))


def _freeze_environment(root: ET.Element) -> None:
    for parent in root.iter():
        for child in tuple(parent):
            if child.tag in {"joint", "freejoint"}:
                parent.remove(child)


def _absolute_asset_paths(root: ET.Element, source: Path) -> None:
    asset_root = source.parents[2].resolve()
    for element in root.iter():
        filename = element.get("file")
        if not filename:
            continue
        resolved = (source.parent / filename).resolve()
        try:
            resolved.relative_to(asset_root)
        except ValueError as exc:
            raise RuntimeError(
                f"scene asset escapes the bundled asset root: {filename}"
            ) from exc
        if not resolved.is_file():
            raise FileNotFoundError(f"bundled scene asset is missing: {resolved}")
        element.set("file", str(resolved))


def load_scene_xml(
    source: Path | None = None,
    *,
    freeze_objects: bool = True,
    viewer_size: tuple[int, int] = (CAMERA_WIDTH, CAMERA_HEIGHT),
) -> ET.Element:
    source = (source or scene_path()).resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"bundled MolmoSpaces scene is missing: {source}. "
            "Run scripts/vendor_molmospaces_scene.py during development."
        )
    root = ET.parse(source).getroot()
    if source == SOCCER.source:
        from .soccer import populate_pitch

        populate_pitch(root)
    elif freeze_objects:
        _freeze_environment(root)
    _absolute_asset_paths(root, source)

    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(0, option)
    option.set("timestep", str(PHYSICS_DT))

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    global_visual.set("offwidth", str(viewer_size[0]))
    global_visual.set("offheight", str(viewer_size[1]))
    return root


def compile_model(root: ET.Element) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
