"""The two scenes and their supported robot models."""
from dataclasses import dataclass
from pathlib import Path

from .model import SOCCER
from .robots.microduck import MicroDuckBackend
from .robots.turtlebot import TurtleBotBackend
from .robots.unitree import UnitreeBackend

ROBOT_NAMES = {"turtlebot": "TurtleBot", "microduck": "MicroDuck", "g1": "Unitree G1", "go2": "Unitree Go2"}
SCENE_ROBOTS = {"indoor": ("turtlebot", "g1", "go2"), "soccer": ("microduck",)}
ASSET_DIR = Path(__file__).resolve().parents[1] / "robot_assets"


@dataclass(frozen=True)
class DemoCatalog:
    assets: Path = ASSET_DIR
    duck_model: Path | None = None
    duck_policy: Path | None = None

    def files(self, robot: str) -> tuple[Path, ...]:
        if robot == "turtlebot":
            return ()
        directory = self.assets / robot
        if robot == "microduck":
            return self.duck_model or directory / "robot.xml", self.duck_policy or directory / "policy.onnx"
        return directory / "robot.xml", directory / "policy.onnx"

    def options(self):
        return {
            scene: [{"id": robot, "name": ROBOT_NAMES[robot],
                     "available": all(path.is_file() for path in self.files(robot))}
                    for robot in robots]
            for scene, robots in SCENE_ROBOTS.items()
        }

    def build(self, scene: str, robot: str):
        if scene not in SCENE_ROBOTS or robot not in SCENE_ROBOTS[scene]:
            raise ValueError(f"Unsupported scene/robot combination: {scene} / {robot}")
        files = self.files(robot)
        if any(not path.is_file() for path in files):
            raise ValueError(f"Install {ROBOT_NAMES[robot]} assets using scripts/setup_robot_assets.py {robot}")
        if robot == "microduck":
            return MicroDuckBackend(*files, scene_config=SOCCER)
        if robot == "turtlebot":
            return TurtleBotBackend()
        return UnitreeBackend(robot, self.assets)
