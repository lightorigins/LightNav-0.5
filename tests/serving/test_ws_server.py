"""lightnav-serve: the wire protocol, end to end over a loopback socket, with a fake engine."""

from __future__ import annotations

import base64
import io
import json
from argparse import Namespace

import numpy as np
import pytest
from conftest import EMBODIMENT, FakeEngine, frame, write_motion_bundle
from PIL import Image
from websockets import connect, serve

from lightnav.agent import NavAgent
from lightnav.camera import CameraPixels
from lightnav.inference.frame_preprocessing import NativeFrameSizer
from lightnav.serving import ws_server
from lightnav.serving.service import NavService
from lightnav.slowfast import DEFAULT_SLOWFAST_TIERS_SPAN, validate_slowfast_tiers

MOVE = "<act_l0_1><act_l1_0>"
RIG = {"model": "multiview", "hfov_deg": 100, "yaws_deg": [0, 90, 180, -90]}


def _jpeg(height: int = 48, width: int = 64) -> str:
    buf = io.BytesIO()
    Image.fromarray(frame(height, width, value=90)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Client:
    """A LightNav-0-style client: one JSON request, one JSON response."""

    def __init__(self, ws):
        self.ws = ws
        self.seq = -1

    async def call(self, action: str, data: dict | None = None) -> dict:
        await self.ws.send(json.dumps({"action": action} if data is None else {"action": action, "data": data}))
        response = json.loads(await self.ws.recv())
        assert response["action"] == action
        return response["data"]

    async def next(self, instruction: str | None = "walk to the door", **extra) -> dict:
        self.seq += 1
        data = {"seq": self.seq, "instruction": instruction, **extra}
        if "images" not in extra:
            data.setdefault("image", _jpeg())
        return await self.call("next", data)


async def _serve(engine, rvq, scenario, task="vlnce"):
    service = NavService(NavAgent(engine, rvq, task=task), max_batch_size=2, max_wait_ms=1)
    await service.start()
    try:
        async with serve(ws_server.make_handler(service), "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                return await scenario(Client(ws))
    finally:
        await service.stop()


@pytest.fixture
def rvq(tmp_path):
    return write_motion_bundle(tmp_path / "rvq")


def _prior_setup(tmp_path, texts=(MOVE,)):
    """A prior-normalized checkpoint trained on bodies with v_max in 1..4 m/s."""
    quantiles = {"1": 1.0, "50": 2.0, "99": 4.0}
    rvq = write_motion_bundle(
        tmp_path / "prior",
        representation="prior_se2_diff",
        prior={"kind": "episode_max", "default": {"v_max_mps": 2.0, "w_max_radps": 4.0}, "dt_s": 0.1},
        stats={"prior_v_max_quantiles": quantiles, "prior_w_max_quantiles": quantiles},
    )
    engine = FakeEngine(
        texts=texts,
        slowfast_tiers=validate_slowfast_tiers(DEFAULT_SLOWFAST_TIERS_SPAN),
        prompt_style="unified_traj_embod",
        embodiment=dict(EMBODIMENT),
    )
    return engine, rvq


# -- the LightNav-0 flow --------------------------------------------------------------------


async def test_login_reset_next_round_trip(rvq):
    engine = FakeEngine(texts=[MOVE])

    async def scenario(client):
        login = await client.call("login", {"clientId": "robot-1"})
        reset = await client.call("reset")  # older clients send no data object
        buffered = [await client.next(instruction) for instruction in ("", None)]
        return login, reset, buffered, await client.next()

    login, reset, buffered, data = await _serve(engine, rvq, scenario)

    assert login == {"rc": 0, "msg": "ok", "task": "vlnce", "horizon": 4, "waypoint_dt_s": 0.1}
    assert reset == {"rc": 0, "msg": "ok"}
    assert buffered == [{"rc": 0, "seq": 0, "msg": "image received"}, {"rc": 0, "seq": 1, "msg": "image received"}]
    assert data["rc"] == 0 and data["seq"] == 2
    assert data["actions"]["step"] == 3  # frames buffered since the reset
    assert np.asarray(data["actions"]["actions"]).shape == (4, 3)
    assert data["actions"]["actions"][0] == pytest.approx([0.1, 0.0, 0.0])
    assert data["stop"] is False and data["visible"] is None and data["waypoint_dt_s"] == 0.1
    assert data["raw_text"] == MOVE and data["latency_ms"] > 0 and data["timings_ms"]["batch_size"] == 1.0
    assert "pointing" not in data
    assert "walk to the door" in engine.samples[0]["conversations"][0]["value"]


async def test_tracking_server_uses_the_tracking_prompt(rvq):
    engine = FakeEngine(texts=[MOVE])

    async def scenario(client):
        return await client.call("login", {}), await client.next("follow the person in red")

    login, data = await _serve(engine, rvq, scenario, task="tracking")

    assert login["task"] == "tracking" and data["rc"] == 0
    assert "person-tracking" in engine.samples[0]["conversations"][0]["value"]


async def test_pointing_pixels_are_in_the_clients_own_frame(rvq):
    engine = FakeEngine(texts=[f"<apos><pos_50><pos_25><opos><novis>{MOVE}"], posxy_axis_bins=100)

    async def scenario(client):
        return await client.next(image=_jpeg(48, 64))

    pointing = (await _serve(engine, rvq, scenario))["pointing"]

    assert pointing["frame_size"] == [64, 48]
    assert pointing["apos_px"] == pytest.approx([32.35, 12.26], abs=0.01)
    assert (pointing["apos_state"], pointing["opos_state"]) == ("point", "not_visible")


async def test_reset_starts_a_new_episode(rvq):
    async def scenario(client):
        await client.next()
        await client.next()
        await client.call("reset", {})
        return await client.next()

    assert (await _serve(FakeEngine(), rvq, scenario))["actions"]["step"] == 1


# -- per-episode robot body ---------------------------------------------------------------------


async def test_a_clients_body_scales_its_episode(tmp_path):
    engine, rvq = _prior_setup(tmp_path)
    fast = {**EMBODIMENT, "base_type": "quadruped", "max_lin_vel_mps": 3.0}

    async def scenario(client):
        default = await client.next()
        await client.call("reset", {"embodiment": fast})
        with_reset = await client.next()
        await client.call("reset")
        with_first_frame = await client.next(embodiment=fast)
        repeated = await client.next(embodiment=fast)
        return default, with_reset, with_first_frame, repeated

    default, with_reset, with_first_frame, repeated = await _serve(engine, rvq, scenario)

    # normalized 0.1 forward per step, times v_max * dt
    assert default["actions"]["actions"][0][0] == pytest.approx(0.02)
    assert with_reset["actions"]["actions"][0][0] == pytest.approx(0.03)
    assert with_first_frame["actions"]["actions"][0][0] == pytest.approx(0.03)
    assert repeated["rc"] == 0 and repeated["actions"]["step"] == 2
    assert "a quadruped robot" in engine.samples[-1]["conversations"][0]["value"]


async def test_a_rejected_body_blocks_the_episode_until_a_valid_reset(tmp_path):
    engine, rvq = _prior_setup(tmp_path)
    too_fast = {**EMBODIMENT, "max_lin_vel_mps": 9.0}

    async def scenario(client):
        rejected = await client.call("reset", {"embodiment": too_fast})
        blocked = await client.next()
        incomplete = await client.call("reset", {"embodiment": {"base_type": "quadruped"}})
        not_an_object = await client.call("reset", {"embodiment": "quadruped"})
        await client.call("reset", {})
        return rejected, blocked, incomplete, not_an_object, await client.next()

    rejected, blocked, incomplete, not_an_object, recovered = await _serve(engine, rvq, scenario)

    assert rejected["rc"] == 400 and "outside the training range" in rejected["msg"]
    assert blocked["rc"] == 400 and "send a valid reset" in blocked["msg"] and blocked["seq"] == 0
    assert incomplete["rc"] == 400 and "missing keys" in incomplete["msg"]
    assert not_an_object == {"rc": 400, "msg": "embodiment must be an object"}
    assert recovered["rc"] == 0 and recovered["actions"]["step"] == 1
    assert len(engine.samples) == 1  # the blocked frame never reached the model


async def test_body_and_camera_are_fixed_once_the_episode_has_frames(tmp_path):
    engine, rvq = _prior_setup(tmp_path)

    async def scenario(client):
        await client.next()
        changed = await client.next(embodiment={**EMBODIMENT, "max_lin_vel_mps": 3.0})
        camera = await client.next(camera="pinhole")
        return changed, camera, await client.next()

    changed, camera, after = await _serve(engine, rvq, scenario)

    assert changed["rc"] == 400 and "fixed for the episode" in changed["msg"]
    assert camera["rc"] == 400
    assert after["rc"] == 0 and after["actions"]["step"] == 2  # rejected requests buffered nothing


# -- per-episode camera ---------------------------------------------------------------------------


def _native_engine(**bundle) -> FakeEngine:
    pixels = CameraPixels.parse({"multiview": [4096, 8192]})
    return FakeEngine(frame_sizer=NativeFrameSizer(2048), camera_pixels=pixels, **bundle)


async def test_multiview_takes_one_image_per_camera_and_points_into_the_canvas(rvq):
    engine = _native_engine(texts=[f"<apos><pos_500><pos_500><opos><novis>{MOVE}"])
    views = [_jpeg()] * 4

    async def scenario(client):
        await client.call("reset", {"camera": RIG})
        ok = await client.next(images=views)
        short = await client.next(images=views[:3])
        single = await client.next()
        return ok, short, single, await client.next(images=views)

    ok, short, single, again = await _serve(engine, rvq, scenario)

    width, height = ok["pointing"]["frame_size"]
    assert width % 32 == 0 and height % 32 == 0 and width * height <= 8192
    assert tuple(engine.samples[0]["video_segments"][0]["video"].shape[-2:]) == (height, width)
    assert ok["pointing"]["apos_px"] == pytest.approx([width / 2, height / 2], abs=0.1)
    assert short["rc"] == 400 and "expected 4 camera frames, got 3" in short["msg"]
    assert single["rc"] == 400 and "list of per-camera frames" in single["msg"]
    assert again["rc"] == 0 and again["actions"]["step"] == 2


@pytest.mark.parametrize(
    ("camera", "match"),
    [
        ("lidar", "camera.model must be one of"),
        ("fisheye", "native sizing"),  # this checkpoint has no per-camera sizing
        ({"model": "multiview", "hfov_deg": 100}, "needs hfov_deg and yaws_deg"),
        ({"model": "multiview", "hfov_deg": "wide", "yaws_deg": [0, 90]}, "could not convert"),
        ("/etc/rig.json", "model name or an object"),  # never a path on the server
        ('{"model": "pinhole"}', "model name or an object"),
        (7, "model name or an object"),
    ],
)
async def test_bad_cameras_are_protocol_errors(rvq, camera, match):
    async def scenario(client):
        return await client.call("reset", {"camera": camera}), await client.call("reset", {"camera": "pinhole"})

    rejected, accepted = await _serve(FakeEngine(), rvq, scenario)

    assert rejected["rc"] == 400 and match in rejected["msg"]
    assert accepted == {"rc": 0, "msg": "ok"}


# -- errors -------------------------------------------------------------------------------------


async def test_undecodable_model_output_is_a_500_and_the_session_continues(rvq):
    engine = FakeEngine(texts=["<act_l0_1>", MOVE])

    async def scenario(client):
        return await client.next(), await client.next()

    failed, ok = await _serve(engine, rvq, scenario)

    assert failed == {"rc": 500, "seq": 0, "msg": failed["msg"]} and "expected 2" in failed["msg"]
    assert ok["rc"] == 0 and ok["actions"]["step"] == 2


@pytest.mark.parametrize(
    ("message", "action", "msg"),
    [
        ("not json", "error", "bad json"),
        ("[1, 2]", "error", "payload must be an object"),
        ('{"action": "next", "data": []}', "next", "data must be an object"),
        ('{"action": "fly", "data": {}}', "fly", "unknown action: 'fly'"),
        ('{"action": 3}', "error", "unknown action: 'error'"),
        ('{"action": "login", "data": {"clientId": 5}}', "login", "clientId must be a string"),
        ('{"action": "next", "data": {"image": "x"}}', "next", "missing seq"),
        ('{"action": "next", "data": {"seq": true, "image": "x"}}', "next", "seq must be an integer"),
        ('{"action": "next", "data": {"seq": 1.5, "image": "x"}}', "next", "seq must be an integer"),
        ('{"action": "next", "data": {"seq": 1}}', "next", "missing image"),
        ('{"action": "next", "data": {"seq": 1, "image": "!!!"}}', "next", "bad image"),
        ('{"action": "next", "data": {"seq": 1, "images": []}}', "next", "images must be a non-empty list"),
        ('{"action": "next", "data": {"seq": 1, "image": "%s", "instruction": 7}}' % _jpeg(8, 8), "next", "instruction must be a string"),
    ],
)
async def test_malformed_requests_are_400s_that_keep_the_connection(rvq, message, action, msg):
    async def scenario(client):
        await client.ws.send(message)
        return json.loads(await client.ws.recv()), await client.next()

    response, after = await _serve(FakeEngine(), rvq, scenario)

    assert response["action"] == action
    assert response["data"]["rc"] == 400 and msg in response["data"]["msg"]
    assert ("seq" in response["data"]) == ('"seq": 1' in message and "1.5" not in message)
    assert after["rc"] == 0 and after["actions"]["step"] == 1


async def test_an_integral_float_seq_is_accepted(rvq):
    async def scenario(client):
        return await client.call("next", {"seq": 4.0, "image": _jpeg(), "instruction": "go"})

    assert (await _serve(FakeEngine(), rvq, scenario))["seq"] == 4


# -- startup ------------------------------------------------------------------------------------


def test_parser_defaults_and_env(monkeypatch):
    for name in ("TASK", "PORT", "HOST", "MAX_BATCH_SIZE", "MAX_WAIT_MS", "VLLM_QUANT", "VLN_VIT_CACHE_ENTRIES"):
        monkeypatch.delenv(name, raising=False)
    args = ws_server.build_parser().parse_args(["--model_path", "ckpt"])
    assert (args.task, args.port, args.backend, args.quantization, args.vit_cache_entries) == (
        "vlnce", 8050, "vllm_local", None, None,
    )

    monkeypatch.setenv("TASK", "tracking")
    monkeypatch.setenv("PORT", "9001")
    monkeypatch.setenv("VLLM_QUANT", "fp8_llm_only")
    monkeypatch.setenv("VLN_VIT_CACHE_ENTRIES", "1024")
    args = ws_server.build_parser().parse_args(["--model_path", "ckpt"])
    assert (args.task, args.port, args.quantization, args.vit_cache_entries) == ("tracking", 9001, "fp8_llm_only", 1024)
    with pytest.raises(SystemExit):
        ws_server.build_parser().parse_args(["--model_path", "ckpt", "--quantization", "fp8"])


def test_flags_reach_the_inference_config(tmp_path, rvq, monkeypatch):
    body = tmp_path / "body.json"
    body.write_text(json.dumps(EMBODIMENT))
    seen = {}

    def fake_build_agent(model_path, *, task, action_tokenizer, config):
        seen.update(model_path=model_path, task=task, action_tokenizer=action_tokenizer, config=config)
        return NavAgent(FakeEngine(), rvq, task=task)

    monkeypatch.setattr(ws_server, "build_agent", fake_build_agent)
    args = ws_server.build_parser().parse_args(
        [
            "--model_path", "ckpt", "--task", "tracking", "--action_tokenizer", "rvq_dir",
            "--embodiment", str(body), "--camera_pixels", '{"panorama": [196608, 307200]}',
            "--max_model_len", "4096", "--quantization", "fp8_llm_only", "--vit_cache_entries", "1024",
            "--max_batch_size", "4", "--gpu_memory_utilization", "0.5",
        ]
    )  # fmt: skip

    service = ws_server.build_service(args)

    config = seen["config"]
    assert service.task == "tracking" and seen["action_tokenizer"] == "rvq_dir"
    assert config.embodiment == EMBODIMENT and config.camera_pixels == {"panorama": [196608, 307200]}
    assert (config.max_model_len, config.quantization, config.vit_cache_entries) == (4096, "fp8_llm_only", 1024)
    assert (config.max_num_seqs, config.gpu_memory_utilization, config.backend) == (4, 0.5, "vllm_local")


async def test_warmup_tolerates_an_undecodable_blank_frame_but_not_a_broken_engine(rvq):
    async def warm(engine):
        service = NavService(NavAgent(engine, rvq))
        await service.start()
        try:
            await ws_server.warmup(service)
        finally:
            await service.stop()

    engine = FakeEngine(texts=["<garbage>"])
    await warm(engine)
    assert len(engine.samples) == 1

    broken = FakeEngine()
    broken.generate = lambda sample, max_new_tokens=None: 1 / 0
    with pytest.raises(ZeroDivisionError):
        await warm(broken)


async def test_ready_file_exists_only_while_serving(tmp_path, rvq, monkeypatch):
    import asyncio
    import os
    import signal

    ready = tmp_path / "state" / "server.ready"
    monkeypatch.setattr(ws_server, "build_service", lambda args: NavService(NavAgent(FakeEngine(), rvq)))
    args = Namespace(ready_file=str(ready), no_warmup=False, host="127.0.0.1", port=0, task="vlnce", backend="hf", model_path="ckpt")

    server = asyncio.create_task(ws_server.serve_forever(args))
    while not ready.exists():
        await asyncio.sleep(0.01)
    os.kill(os.getpid(), signal.SIGTERM)
    await server

    assert not ready.exists()
