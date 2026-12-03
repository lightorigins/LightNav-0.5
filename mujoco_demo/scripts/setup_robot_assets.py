"""Install the pinned MJCFs, referenced meshes and walking policies for this demo."""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urljoin
from urllib.request import urlopen

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "robot_assets"


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    model: str
    policy: str
    policy_sha256: str


SOURCES = {
    "microduck": Source(
        "pollen-robotics/microduck_rl", "29e887ecfbf5d37144759e5a9f8a176dfb83d547",
        "src/mjlab_microduck/robot/microduck/robot_allcollisions.xml",
        "https://huggingface.co/pollen-robotics/microduck-policies/resolve/"
        "236d1835b03ac7b45d962efbf2fe3a6940206112/alpha_walking.onnx",
        "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c"),
    "g1": Source(
        "unitreerobotics/unitree_rl_mjlab", "1425b15f73bd4095f0df53709d7c389c3eb9e790",
        "src/assets/robots/unitree_g1/xmls/g1.xml",
        "deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx",
        "2a66ca6336eadb3c0b34b557763f3e06d01ff8fcf6260dd4cedbd69d6093fc28"),
    "go2": Source(
        "btx0424/unitree-deploy", "c335932495e07fa58a2027380fb7c733bd07dcf5",
        "src/unitree_deploy/robot_model/go2/go2.xml",
        "ckpt/go2/vanilla_ppo_rough/policy_10000.onnx",
        "742e4554d8bdfb7548d7b30ead72c16f9df627ef9fe8fbee3b148fb925fd09a7"),
}


def install(robot: str, destination: Path) -> None:
    source = SOURCES[robot]
    base_url = f"https://raw.githubusercontent.com/{source.repo}/{source.revision}/"
    model_url = urljoin(base_url, source.model)
    target = destination / robot
    manifest = target / "SOURCE.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text())
        if (saved.get("revision") == source.revision and saved.get("files", {}).get("policy.onnx") == source.policy_sha256
                and all((target / name).is_file() and hashlib.sha256((target / name).read_bytes()).hexdigest() == digest
                        for name, digest in saved["files"].items())):
            print(f"{robot}: verified {target}", flush=True)
            return
    if target.exists():
        raise SystemExit(f"Incomplete or different assets at {target}. Move that directory aside and retry.")

    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination, prefix=f".{robot}-") as staging:
        output = Path(staging) / robot
        output.mkdir()

        def fetch(job):
            name, url = job
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=60) as response:
                        data = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return name, hashlib.sha256(data).hexdigest()

        hashes = dict([fetch(("robot.xml", model_url))])
        xml = ET.parse(output / "robot.xml")
        meshdir = xml.find("compiler").get("meshdir", "")
        meshes = sorted({str(Path(meshdir) / mesh.attrib["file"]) for mesh in xml.findall("asset/mesh")})
        jobs = [(path, urljoin(model_url, quote(path))) for path in meshes]
        jobs.append(("policy.onnx", urljoin(base_url, source.policy)))
        with ThreadPoolExecutor(max_workers=4) as workers:
            hashes.update(workers.map(fetch, jobs))
        if hashes["policy.onnx"] != source.policy_sha256:
            raise ValueError(f"{robot}: policy checksum mismatch")
        (output / "SOURCE.json").write_text(json.dumps({
            "repository": source.repo, "revision": source.revision, "model": model_url,
            "policy": jobs[-1][1], "files": hashes,
        }, indent=2) + "\n")
        output.rename(target)
    print(f"{robot}: installed {len(hashes)} verified-source files under {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robots", nargs="*", metavar="ROBOT", help="microduck, g1, go2 (default: all)")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    for robot in args.robots or SOURCES:
        if robot not in SOURCES:
            parser.error(f"unknown robot {robot!r}")
        install(robot, args.destination.resolve())
