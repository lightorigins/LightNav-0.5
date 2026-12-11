# Working on LightNav-0.5

- `src/lightnav/` contains checkpoint configuration, camera and embodiment handling, inference, CLIs and the WebSocket service. Keep the root Python 3.11 environment separate from the simulator and Habitat environments.
- `habitat_server/`, `evt_bench/` and `indooruav/` contain their respective evaluation integrations. Deployment, supported tasks, and server message formats are documented under [docs](docs).
- `mujoco_demo/` is a standalone uv project. Run it from this checkout. See its [README](mujoco_demo/README.md) and [AGENTS.md](mujoco_demo/AGENTS.md) for the scene matrix, asset preparation and test commands.
- Run `make check` for static checks. After installing the root package with the test extra, run `make test` for the CPU inference suite. GPU inference tests require a compatible checkpoint and GPU.
- For changes to the inference protocol, update [docs/PROTOCOL.md](docs/PROTOCOL.md) and exercise both the server and its clients. Preserve the episode reset, frame sequence, action and STOP semantics.
- Keep per-component licences with their source, update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) when adding assets or vendored code, and keep user-downloaded robot policies and model checkpoints out of Git.

## Bring up a navigation episode

1. Prepare the Python 3.11 inference environment and a local LightNav-0.5 checkpoint using the [getting-started guide](docs/GETTING_STARTED.md).
2. On the GPU host run `lightnav-serve --task vlnce --model_path checkpoints/LightNav-0.5 --port 8050` and wait for `READY`.
3. In a separate shell, run `cd mujoco_demo`, then `python3 scripts/setup_robot_assets.py microduck` and `./run.sh --scene soccer --vln-server ws://GPU_HOST:8050`.
4. Open the simulator URL, start a text instruction, verify that the first-person observation produces waypoints or STOP, then stop navigation before switching to the indoor scene. For local-only viewer checks, omit the server URL and take manual control.
