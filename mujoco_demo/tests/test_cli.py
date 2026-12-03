from pathlib import Path

import pytest
from vln_mujoco.__main__ import parse_args, simulation_from_args
from vln_mujoco.catalog import DemoCatalog


def test_default_selection_follows_scene():
    assert parse_args([]).robot == "turtlebot"
    assert parse_args(["--scene", "soccer"]).robot == "microduck"


@pytest.mark.parametrize("robot", ["turtlebot", "g1", "go2"])
def test_only_microduck_can_enter_soccer(robot):
    with pytest.raises(SystemExit, match="Unsupported scene/robot"):
        simulation_from_args(parse_args(["--scene", "soccer", "--robot", robot]))


def test_catalog_lists_only_installed_assets_as_available(tmp_path: Path):
    catalog = DemoCatalog(tmp_path)
    assert [r["id"] for r in catalog.options()["indoor"]] == ["turtlebot", "g1", "go2"]
    assert [r["id"] for r in catalog.options()["indoor"] if r["available"]] == ["turtlebot"]
    with pytest.raises(ValueError, match="Install MicroDuck"):
        catalog.build("soccer", "microduck")
