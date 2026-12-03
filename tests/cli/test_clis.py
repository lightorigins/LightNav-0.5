"""Console scripts, the example client's requests and the offline predictor's wiring."""

from __future__ import annotations

import importlib
import tomllib
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from conftest import EMBODIMENT, FakeEngine, frame, write_motion_bundle
from PIL import Image

from lightnav.agent import NavAgent
from lightnav.cli import _frames, predict, ws_client

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_every_console_script_resolves(name):
    module_name, func_name = SCRIPTS[name].split(":")
    assert callable(getattr(importlib.import_module(module_name), func_name))


def _write_frames(directory: Path, count: int, value: int = 0) -> None:
    directory.mkdir(parents=True)
    for i in range(count):
        Image.fromarray(frame(value=value + i)).save(directory / f"{i:03d}.png")


def test_frame_directory_is_read_in_name_order(tmp_path):
    _write_frames(tmp_path / "clip", 3)
    (tmp_path / "clip" / "notes.txt").write_text("not a frame")

    frames = _frames.load_frames(Namespace(video=None, frames=str(tmp_path / "clip"), fps=None), fps=10)

    assert [int(f[0, 0, 0]) for f in frames] == [0, 1, 2]


def test_multiview_frames_come_from_one_directory_per_camera(tmp_path):
    _write_frames(tmp_path / "clip" / "cam0", 2, value=10)
    _write_frames(tmp_path / "clip" / "cam1", 2, value=20)
    args = Namespace(video=None, frames=str(tmp_path / "clip"), fps=None)

    steps = _frames.load_frames(args, fps=10)

    assert [[int(view[0, 0, 0]) for view in step] for step in steps] == [[10, 20], [11, 21]]
    _write_frames(tmp_path / "clip" / "cam2", 1)
    with pytest.raises(SystemExit, match="different numbers of frames"):
        _frames.load_frames(args, fps=10)


def test_empty_frame_source_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no frames"):
        _frames.load_frames(Namespace(video=None, frames=str(tmp_path), fps=None), fps=10)


def test_client_requests_carry_the_episode_setup_and_the_frames():
    assert ws_client.reset_request() == {"action": "reset", "data": {}}
    assert ws_client.reset_request(EMBODIMENT, "panorama")["data"] == {"embodiment": EMBODIMENT, "camera": "panorama"}

    single = ws_client.next_request(3, frame(), "go")["data"]
    multi = ws_client.next_request(4, [frame(), frame()], "go")["data"]
    assert set(single) == {"seq", "instruction", "image"} and single["seq"] == 3
    assert set(multi) == {"seq", "instruction", "images"} and len(multi["images"]) == 2


def test_predict_runs_the_clip_through_the_agent(tmp_path, monkeypatch, capsys):
    _write_frames(tmp_path / "clip", 3)
    engine = FakeEngine(texts=["<apos_5><opos_0><act_l0_1><act_l1_0>"])
    seen = {}

    def fake_build_agent(model_path, **kwargs):
        seen.update(kwargs)
        return NavAgent(engine, write_motion_bundle(tmp_path / "rvq"), task=kwargs["task"])

    monkeypatch.setattr(predict, "build_agent", fake_build_agent)

    argv = ["--model_path", "ckpt", "--frames", str(tmp_path / "clip"), "--instruction", "go to the door"]
    assert predict.main([*argv, "--predict_every", "1", "--embodiment", '{"base_type": "quadruped"}']) == 0

    out = capsys.readouterr().out
    assert seen["embodiment"] == {"base_type": "quadruped"} and seen["task"] == "vlnce"
    assert len(engine.samples) == 3  # after frames 1 and 2, then the final prediction
    assert "go to the door" in engine.samples[-1]["conversations"][0]["value"]
    assert "0.1 s apart" in out and "apos: id=5" in out
    assert np.array2string(np.float32(0.4)) in out  # the last waypoint's forward distance
