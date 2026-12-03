import asyncio
import base64

import pytest
from aiohttp import web
from vln_mujoco.vln_client import VlnClient


class NullLogger:
    def info(self, _message: str) -> None:
        pass

    def warning(self, _message: str) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pointing_response",
    [{}, {"pointing": None}, {"pointing": []}, {"pointing": {"apos_px": [12, 34]}}],
    ids=["missing-pointing", "null-pointing", "non-object-pointing", "valid-pointing"],
)
async def test_vln_login_next_and_result(
    unused_tcp_port: int, pointing_response: dict
) -> None:
    requests = []
    allow_response = asyncio.Event()

    async def websocket(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        reset_received = False
        async for message in socket:
            request_data = message.json()
            if request_data["action"] == "login":
                await socket.send_json({"data": {"rc": 0}})
            elif request_data["action"] == "next":
                assert reset_received
                requests.append(request_data["data"])
                await allow_response.wait()
                await socket.send_json(
                    {
                        "data": {
                            "rc": 0,
                            "seq": request_data["data"]["seq"],
                            "actions": {"step": 1, "actions": [[0.6, 0.1, 0.2]]},
                            "stop": False,
                            "visible": True,
                            **pointing_response,
                        }
                    }
                )
            elif request_data["action"] == "reset":
                assert request_data == {"action": "reset"}
                if reset_received:
                    break
                reset_received = True
                await socket.send_json({"data": {"rc": 0}})
        return socket

    app = web.Application()
    app.router.add_get("/ws", websocket)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", unused_tcp_port)
    await site.start()
    client = VlnClient(NullLogger(), f"ws://127.0.0.1:{unused_tcp_port}/ws")
    try:
        client.start("go to the refrigerator")
        for _ in range(100):
            if client.snapshot().connected:
                break
            await asyncio.sleep(0.02)
        assert client.snapshot().connected
        assert client.offer_frame(123, b"jpeg")
        assert client.take_results() == []
        allow_response.set()
        results = []
        for _ in range(100):
            results = client.take_results()
            if results:
                break
            await asyncio.sleep(0.02)
        assert results[0].sequence == 1
        assert results[0].waypoints == ((0.6, 0.1, 0.2),)
        assert results[0].visible is True
        assert results[0].stop is False
        assert results[0].apos_px == (
            (12.0, 34.0) if isinstance(pointing_response.get("pointing"), dict) else None
        )
        assert results[0].opos_px is None
        assert results[0].apos_state is None
        assert results[0].opos_state is None
        assert set(requests[0]) == {"seq", "image", "instruction"}
        assert requests[0]["image"] == base64.b64encode(b"jpeg").decode("ascii")
        assert requests[0]["instruction"] == "go to the refrigerator"
        assert client.offer_frame(456, b"next jpeg")
        results = []
        for _ in range(100):
            results = client.take_results()
            if results:
                break
            await asyncio.sleep(0.02)
        assert results[0].stamp_ns == 456
        assert results[0].sequence == 2
        assert requests[1]["instruction"] == requests[0]["instruction"]
        client.stop()
    finally:
        allow_response.set()
        client.close()
        await runner.cleanup()
