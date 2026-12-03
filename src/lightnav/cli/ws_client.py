#!/usr/bin/env python3
"""``lightnav-ws-client``: example client of ``lightnav-serve`` (docs/PROTOCOL.md).

Replays a video or a frame directory against a running server and prints each response::

    lightnav-ws-client --server ws://localhost:8050 \
        --video clip.mp4 --instruction "walk down the hallway and stop at the door"

``--embodiment`` and ``--camera`` are sent with ``reset`` and hold for the episode.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import uuid
from typing import Any

import numpy as np
from PIL import Image

from lightnav.cli._frames import add_frame_args, load_frames
from lightnav.cli.eval_habitat import json_arg


def encode_jpeg_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def reset_request(embodiment: dict | None = None, camera: Any = None) -> dict:
    data = {key: value for key, value in (("embodiment", embodiment), ("camera", camera)) if value is not None}
    return {"action": "reset", "data": data}


def next_request(seq: int, frame: Any, instruction: str) -> dict:
    """``frame``: one RGB frame, or the per-camera list of them for a multiview camera."""
    data: dict[str, Any] = {"seq": seq, "instruction": instruction}
    if isinstance(frame, list):
        data["images"] = [encode_jpeg_b64(view) for view in frame]
    else:
        data["image"] = encode_jpeg_b64(frame)
    return {"action": "next", "data": data}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lightnav-ws-client", description="Example lightnav-serve client.")
    p.add_argument("--server", default="ws://localhost:8050", help="Server URL.")
    p.add_argument("--instruction", required=True)
    add_frame_args(p)
    p.add_argument("--embodiment", default=None, help="Robot body as inline JSON or a .json path.")
    p.add_argument(
        "--camera",
        default=None,
        help="Camera of the frames: pinhole (default), fisheye, panorama, or a multiview rig as JSON.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    from websockets.sync.client import connect

    args = build_parser().parse_args(argv)
    with connect(args.server, max_size=64 * 1024 * 1024) as ws:

        def call(request: dict) -> dict:
            ws.send(json.dumps(request))
            data = json.loads(ws.recv())["data"]
            if data["rc"] != 0:
                raise SystemExit(f"{request['action']} failed: {data}")
            return data

        login = call({"action": "login", "data": {"clientId": f"example_{uuid.uuid4().hex[:8]}"}})
        frames = load_frames(args, fps=1.0 / login["waypoint_dt_s"])
        print(f"[client] {len(frames)} frames -> {args.server} (task={login['task']}, horizon={login['horizon']})")
        call(reset_request(json_arg(args.embodiment), json_arg(args.camera)))
        for seq, frame in enumerate(frames):
            data = call(next_request(seq, frame, args.instruction))
            pointing = data.get("pointing") or {}
            print(
                f"[seq {seq:>3}] {data['latency_ms']:6.1f} ms  stop={data['stop']}  "
                f"wp0={[round(v, 3) for v in data['actions']['actions'][0]]}  "
                f"apos={pointing.get('apos_state')} opos={pointing.get('opos_state')}  raw={data['raw_text']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
