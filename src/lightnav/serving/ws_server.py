#!/usr/bin/env python3
"""``lightnav-serve``: WebSocket inference server.

One shared engine serves every connection; concurrent ``next`` requests are micro-batched
(:class:`NavService`). Each connection owns one session -- a frame buffer plus the robot
body and camera of its current episode -- and nothing persists across connections.

Protocol (JSON text frames, one response per request; docs/PROTOCOL.md has the details):

    login {clientId?}                 -> {rc:0, msg, task, horizon, waypoint_dt_s}
    reset {embodiment?, camera?}      -> {rc:0, msg}
    next  {seq, image | images, instruction, embodiment?, camera?}
                                      -> {rc:0, seq, actions:{step, actions}, waypoint_dt_s, stop,
                                          visible, latency_ms, timings_ms, raw_text, [pointing]}

Usage::

    lightnav-serve --model_path /path/to/checkpoint --task vlnce --port 8050
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import math
import os
import signal
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from websockets.exceptions import ConnectionClosed

from lightnav.agent import TASKS, NavAgent, build_agent
from lightnav.cli.eval_habitat import json_arg
from lightnav.inference.config import InferenceConfig
from lightnav.serving.protocol import prediction_payload
from lightnav.serving.service import NavService

logger = logging.getLogger("lightnav.serve")

_WARMUP_INSTRUCTION = "walk forward through the corridor and stop"
_EPISODE_KEYS = ("embodiment", "camera")


class RequestError(Exception):
    """A request the client got wrong (rc 400)."""


def _decode_image(b64: Any) -> np.ndarray:
    """Base64 JPEG / PNG -> HWC uint8 RGB."""
    if not isinstance(b64, str) or not b64:
        raise RequestError("missing image")
    try:
        with Image.open(io.BytesIO(base64.b64decode(b64, validate=True))) as image:
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise RequestError(f"bad image: {exc}") from exc


def _parse_seq(data: Mapping) -> int:
    seq = data.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, (int, float)) or not math.isfinite(seq) or seq != int(seq):
        raise RequestError("missing seq" if "seq" not in data else "seq must be an integer")
    return int(seq)


def _episode_config(data: Mapping) -> dict[str, Any]:
    """The ``embodiment`` / ``camera`` a request carries, shape-checked."""
    given = {key: data[key] for key in _EPISODE_KEYS if key in data}
    embodiment, camera = given.get("embodiment"), given.get("camera")
    if embodiment is not None and not isinstance(embodiment, Mapping):
        raise RequestError("embodiment must be an object")
    # A wire camera is a model name or an object; lightnav.camera would read anything else
    # as inline JSON or a file path on this host.
    if camera is not None and not isinstance(camera, Mapping) and not (isinstance(camera, str) and camera.isalpha()):
        raise RequestError("camera must be a model name or an object")
    return given


class Connection:
    """One WebSocket connection: its session and the episode setup the client reported."""

    def __init__(self, service: NavService) -> None:
        self.service = service
        self.client_id: str | None = None
        self._agent: NavAgent | None = None
        self._config: dict[str, Any] = dict.fromkeys(_EPISODE_KEYS)
        self._config_error: str | None = None

    @property
    def agent(self) -> NavAgent:
        if self._agent is None:
            self._agent = self.service.make_session(self.client_id)
        return self._agent

    def _begin_episode(self, config: dict[str, Any]) -> None:
        self._config = config
        try:
            self.agent.reset("", embodiment=config["embodiment"], camera=config["camera"])
        except (ValueError, TypeError) as exc:
            # The session stays unusable until a reset succeeds: driving a robot with another
            # body's scaling is worse than refusing.
            self._config_error = str(exc)
            raise RequestError(self._config_error) from exc
        self._config_error = None

    def _login(self, data: Mapping) -> dict:
        client_id = data.get("clientId")
        if client_id is not None and not isinstance(client_id, str):
            raise RequestError("clientId must be a string")
        self.client_id = client_id
        agent = self.agent
        agent.client_id = client_id
        bundle = agent.engine.bundle
        return {"rc": 0, "msg": "ok", "task": agent.task, "horizon": agent.H, "waypoint_dt_s": 1.0 / bundle.video_fps}

    def _reset(self, data: Mapping) -> dict:
        self._begin_episode({**dict.fromkeys(_EPISODE_KEYS), **_episode_config(data)})
        return {"rc": 0, "msg": "ok"}

    async def _next(self, data: Mapping, seq: int) -> dict:
        instruction = data.get("instruction") or ""
        if not isinstance(instruction, str):
            raise RequestError("instruction must be a string")
        if "images" in data:
            if not isinstance(data["images"], list) or not data["images"]:
                raise RequestError("images must be a non-empty list")
            frame: Any = [_decode_image(b64) for b64 in data["images"]]
        else:
            frame = _decode_image(data.get("image"))

        agent = self.agent
        given = _episode_config(data)
        if any(given[key] != self._config[key] for key in given):
            if agent._buffer_len:
                raise RequestError("embodiment / camera are fixed for the episode; send reset to change them")
            self._begin_episode({**self._config, **given})
        if self._config_error is not None:
            raise RequestError(f"the episode setup was rejected ({self._config_error}); send a valid reset")
        try:
            agent.observe(frame)
        except ValueError as exc:
            raise RequestError(str(exc)) from exc
        if not instruction:
            return {"rc": 0, "seq": seq, "msg": "image received"}

        agent.instruction = instruction
        pred = await self.service.predict(agent)
        if agent._stitcher is not None:
            frame_size = (agent._stitcher.spec.width, agent._stitcher.spec.height)
        else:
            frame_size = (frame.shape[1], frame.shape[0])
        bundle = agent.engine.bundle
        return prediction_payload(
            pred,
            seq=seq,
            step=agent._buffer_len,
            frame_size=frame_size,
            waypoint_dt_s=1.0 / bundle.video_fps,
            axis_bins=int(bundle.posxy_axis_bins),
        )

    async def handle(self, message: str | bytes) -> dict:
        """One request -> its response. Errors become ``rc`` 400 / 500 responses."""
        action, seq = "error", None
        try:
            try:
                payload = json.loads(message)
            except (ValueError, TypeError) as exc:
                raise RequestError(f"bad json: {exc}") from exc
            if not isinstance(payload, Mapping):
                raise RequestError("payload must be an object")
            if isinstance(payload.get("action"), str) and payload["action"]:
                action = payload["action"]
            data = payload.get("data", {})
            if not isinstance(data, Mapping):
                raise RequestError("data must be an object")
            if action == "login":
                body = self._login(data)
            elif action == "reset":
                body = self._reset(data)
            elif action == "next":
                seq = _parse_seq(data)
                body = await self._next(data, seq)
            else:
                raise RequestError(f"unknown action: {action!r}")
        except Exception as exc:
            rc = 400 if isinstance(exc, RequestError) else 500
            logger.log(
                logging.WARNING if rc == 400 or isinstance(exc, ValueError) else logging.ERROR,
                "request failed rc=%d action=%s seq=%s: %s: %s",
                rc, action, seq, type(exc).__name__, exc,
                exc_info=rc == 500 and not isinstance(exc, ValueError),
            )
            body = {"rc": rc, "msg": str(exc)}
            if seq is not None:
                body["seq"] = seq
        return {"action": action, "data": body}


def make_handler(service: NavService):
    """The per-connection ``websockets`` handler around a shared ``service``."""

    async def handler(websocket, path=None):
        connection = Connection(service)
        logger.info("client connected: %s", getattr(websocket, "remote_address", "?"))
        try:
            while True:
                # A response that cannot be delivered ends the connection: it is never retried.
                await websocket.send(json.dumps(await connection.handle(await websocket.recv())))
        except ConnectionClosed:
            pass
        finally:
            logger.info("client disconnected: client_id=%s", connection.client_id or "-")

    return handler


async def warmup(service: NavService) -> None:
    """One synthetic frame through the full predict path, so "listening" means "ready".

    A decode ``ValueError`` on the blank frame is expected and ignored; any other failure is
    a broken engine and propagates.
    """
    agent = service.make_session()
    agent.reset(_WARMUP_INSTRUCTION)
    height, width = (int(v) for v in agent.engine.bundle.video_size)
    agent.observe(np.zeros((height, width, 3), dtype=np.uint8))
    t0 = time.monotonic()
    try:
        await service.predict(agent)
    except ValueError as exc:
        logger.warning("warm-up output did not decode (%s); continuing", exc)
    logger.info("warm-up done in %.0f ms", (time.monotonic() - t0) * 1000.0)


def build_service(args: argparse.Namespace) -> NavService:
    config = InferenceConfig(
        model_path=args.model_path,
        backend=args.backend,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_batch_size,
        max_model_len=args.max_model_len,
        quantization=args.quantization,
        vit_cache_entries=args.vit_cache_entries,
        embodiment=json_arg(args.embodiment),
        camera_pixels=json_arg(args.camera_pixels),
        num_history_frames=args.num_history_frames,
        pool_spatial=args.pool_spatial,
    )
    agent = build_agent(args.model_path, task=args.task, action_tokenizer=args.action_tokenizer, config=config)
    return NavService(agent, max_batch_size=args.max_batch_size, max_wait_ms=args.max_wait_ms)


async def serve_forever(args: argparse.Namespace) -> None:
    """Build the engine, warm it up, bind the port and run until SIGTERM / SIGINT."""
    from websockets import serve

    service = build_service(args)
    await service.start()
    ready_file = Path(args.ready_file) if args.ready_file else None
    try:
        if not args.no_warmup:
            await warmup(service)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        async with serve(make_handler(service), args.host, args.port, max_size=64 * 1024 * 1024):
            logger.info(
                "READY host=%s port=%d task=%s backend=%s model_path=%s",
                args.host, args.port, args.task, args.backend, args.model_path,
            )
            if ready_file is not None:
                ready_file.parent.mkdir(parents=True, exist_ok=True)
                ready_file.touch()
            try:
                await stop.wait()
            finally:
                if ready_file is not None:
                    ready_file.unlink(missing_ok=True)
    finally:
        await service.stop()


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lightnav-serve", description="WebSocket inference server.")
    p.add_argument("--model_path", required=True, help="Checkpoint directory.")
    p.add_argument(
        "--task",
        choices=sorted(TASKS),
        default=os.environ.get("TASK", "vlnce"),
        help="Prompt family: vlnce (instruction / object-goal navigation) or tracking. Env: TASK.",
    )
    p.add_argument(
        "--action_tokenizer",
        default=None,
        help="RVQ action tokenizer directory (default: the one the checkpoint ships or references).",
    )
    p.add_argument(
        "--embodiment",
        default=None,
        help="Default robot body as inline JSON or a .json path: base_type, radius_m, height_m, "
        "max_lin_vel_mps, max_ang_vel_radps (default: the checkpoint's eval_config block). "
        "A client may report its own body per episode.",
    )
    p.add_argument(
        "--camera_pixels",
        default=None,
        help='Per-camera ViT pixel ranges as JSON, e.g. {"panorama": [196608, 307200]}.',
    )
    p.add_argument("--backend", choices=["hf", "vllm_local"], default="vllm_local")
    p.add_argument("--device", default="cuda", help="Torch device (hf backend).")
    p.add_argument(
        "--gpu_memory_utilization", type=float, default=0.85, help="vLLM GPU memory fraction (vllm_local)."
    )
    p.add_argument(
        "--max_model_len",
        type=int,
        default=None,
        help="vLLM context length (default: sized for pinhole frames; wide cameras need more, e.g. 4096).",
    )
    p.add_argument(
        "--quantization",
        choices=["fp8_llm_only"],
        default=os.environ.get("VLLM_QUANT") or None,
        help="fp8 LLM weights with a bf16 vision tower (vllm_local). Env: VLLM_QUANT.",
    )
    p.add_argument(
        "--vit_cache_entries",
        type=int,
        default=_env_int("VLN_VIT_CACHE_ENTRIES"),
        help="ViT tubelet cache capacity per session (speed only). Env: VLN_VIT_CACHE_ENTRIES.",
    )
    p.add_argument("--num_history_frames", type=int, default=None, help="History window override.")
    p.add_argument("--pool_spatial", type=int, default=None, help="Spatial pooling override.")
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=64,
        help="Per-step decode cap; generation normally ends at eos well before it.",
    )
    p.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"), help="Env: HOST.")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8050")), help="Env: PORT.")
    p.add_argument("--ready_file", default=None, help="Touched once the server is listening.")
    p.add_argument(
        "--max_batch_size",
        type=int,
        default=int(os.environ.get("MAX_BATCH_SIZE", "8")),
        help="Sessions decoded together per batch (also the vLLM max_num_seqs). Env: MAX_BATCH_SIZE.",
    )
    p.add_argument(
        "--max_wait_ms",
        type=float,
        default=float(os.environ.get("MAX_WAIT_MS", "8")),
        help="Longest wait to fill a batch. Env: MAX_WAIT_MS.",
    )
    p.add_argument("--no_warmup", action="store_true", help="Skip the warm-up inference before binding.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import torch

    torch.set_grad_enabled(False)
    asyncio.run(serve_forever(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
