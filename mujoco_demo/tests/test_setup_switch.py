from unittest.mock import AsyncMock, Mock

import pytest
from vln_mujoco.catalog import DemoCatalog
from vln_mujoco.model import INDOOR
from vln_mujoco.robots.base import VelocityLimits
from vln_mujoco.server import VlnMujocoServer


@pytest.mark.asyncio
async def test_rejected_switch_preserves_the_active_simulation(tmp_path):
    simulation = Mock(scene=INDOOR, velocity_limits=VelocityLimits(0.4, 1.0))
    server = VlnMujocoServer(simulation=simulation, catalog=DemoCatalog(tmp_path))
    server.broadcast = AsyncMock()
    socket = Mock(closed=False, send_json=AsyncMock())
    try:
        for scene, robot in (("soccer", "g1"), ("indoor", "microduck"), ("indoor", "go2")):
            await server.select_setup(socket, {"scene": scene, "robot": robot})
            assert socket.send_json.await_args.args[0]["ok"] is False
            assert server.simulation is simulation
            assert server.generation == 0
            assert server.switching is False
            simulation.stop.assert_not_called()
    finally:
        server.vln.close()
        server.mpc.close()
