import asyncio
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from vln_mujoco.robots.base import VelocityLimits
from vln_mujoco.server import VlnMujocoServer
from vln_mujoco.simulation import CameraFrame
from vln_mujoco.vln_client import InferenceResult


@pytest.fixture
def server(monkeypatch):
    client = Mock()
    client.snapshot.return_value = SimpleNamespace(error="")
    client.offer_frame.return_value = True
    client.take_results.return_value = []
    monkeypatch.setattr("vln_mujoco.server.VlnClient", lambda *args: client)
    tracker = Mock()
    tracker.command = (0.2, 0.0)
    tracker.poll.return_value = None
    monkeypatch.setattr("vln_mujoco.server.MpcTracker", lambda **kwargs: tracker)
    simulation = Mock()
    simulation.velocity_limits = VelocityLimits(0.4, 1.0)
    simulation.frame.return_value = CameraFrame(1, b"", b"jpeg", (6, 12, math.pi / 2), 0.25)
    instance = VlnMujocoServer(simulation=simulation)
    instance.result = AsyncMock()
    instance.broadcast = AsyncMock()
    instance.runtime_signature = lambda: ()
    return instance


async def tick():
    await asyncio.sleep(0.04)


@pytest.mark.asyncio
async def test_retired_step_request_does_not_start_mpc(server):
    await server.handle_message(object(), {
        "type": "set_vln", "enabled": True, "instruction": "go forward", "execution_mode": "step",
    })
    assert server.result.call_args.args[1] is False
    server.vln.start.assert_not_called()


@pytest.mark.asyncio
async def test_continuous_mode_exports_world_path_using_capture_pose(server):
    owner = object()
    await server.handle_message(owner, {
        "type": "set_vln", "enabled": True, "instruction": "go forward",
    })
    server.simulation.snapshot.return_value = {"pose": {"x": 6, "y": 12, "yaw": math.pi / 2}}
    loop = asyncio.create_task(server.update_loop())
    try:
        await tick()
        result = InferenceResult(1, 1, ((1, 0, 0),), False, True,
                                 None, None, None, None, 20)
        server.vln.take_results.side_effect = [[result], [], [], [], [], []]
        await tick()
        assert server.world_waypoints[0] == pytest.approx((6, 13, math.pi / 2))
        assert server.path_origin == (6, 12, math.pi / 2)
        server.mpc.set_body_path.assert_called_once_with(result.waypoints, server.path_origin)
        server.mpc.submit.assert_called()
    finally:
        loop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loop
