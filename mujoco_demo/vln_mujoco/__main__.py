from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from aiohttp import web

from .catalog import ASSET_DIR, ROBOT_NAMES, SCENE_ROBOTS, DemoCatalog
from .server import VlnMujocoServer
from .simulation import Simulation


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the vln_mujoco simulator")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--vln-server", default="")
    parser.add_argument(
        "--robot",
        choices=tuple(ROBOT_NAMES),
    )
    parser.add_argument("--scene", choices=tuple(SCENE_ROBOTS), default="indoor")
    parser.add_argument("--robot-model", type=Path)
    parser.add_argument("--walking-policy", type=Path)
    parser.add_argument("--robot-assets", type=Path, default=ASSET_DIR)
    args = parser.parse_args(argv)
    if args.robot is None:
        args.robot = SCENE_ROBOTS[args.scene][0]
    return args


def catalog_from_args(args: argparse.Namespace) -> DemoCatalog:
    return DemoCatalog(args.robot_assets, args.robot_model, args.walking_policy)


def simulation_from_args(args: argparse.Namespace) -> Simulation:
    try:
        return Simulation(catalog_from_args(args).build(args.scene, args.robot))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def main() -> None:
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    server = VlnMujocoServer(
        default_vln_server=args.vln_server,
        simulation=simulation_from_args(args),
        catalog=catalog_from_args(args), robot_id=args.robot,
    )
    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    print(f"vln_mujoco ready: http://{display_host}:{args.port}", flush=True)
    web.run_app(server.app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
