# LightNav-0.5 MuJoCo demo

Drive a robot in a browser or connect its first-person camera to a LightNav-0.5 instruction-following server. The simulator runs locally on CPU. Each scene ships with the repository.

| Scene | Robots | What you see |
| --- | --- | --- |
| `indoor` (default) | TurtleBot (default), Unitree G1, Unitree Go2 | The same MolmoSpaces ProcTHOR `val_2` apartment, ceiling and calibrated floor plan as LightNav-0 |
| `soccer` | MicroDuck | A procedural grass pitch, field markings, goals, nets and a physical football. The initial instruction is “Kick the ball into the goal.” |

<div align="center">
  <img src="../docs/assets/microduck-soccer.gif" alt="MicroDuck approaches the ball and kicks it into the goal, with its first-person camera in the lower right."/>
  <br/>
  <em>Recorded in MuJoCo with the instruction “Kick the ball into the goal.”</em>
</div>

## First run

Install uv and Python 3.11 or newer. From the repository root, prepare the simulator environment and robot assets once while online.

```bash
cd mujoco_demo
uv sync --frozen --extra microduck
python3 scripts/setup_robot_assets.py
./run.sh --scene soccer
```

Open [the local console](http://127.0.0.1:8088). Use **Scene** and **Robot** to switch in the running console. Switching starts a fresh simulation for all connected tabs. Stop active navigation before switching. Choose **Take control** to drive with WASD, **Stop** to halt, or **Reset** to return to the spawn pose. MicroDuck's pitch slider controls its policy's head-pitch command. It defaults to −30° on the soccer pitch at startup and on reset.

TurtleBot is defined in code and can run immediately after the Python environment is installed. To download a single walking robot, use `python3 scripts/setup_robot_assets.py microduck`, `g1` or `go2`. The script pins the model and policy revisions, checks the ONNX digest and writes per-file checksums in `robot_assets/<robot>/SOURCE.json`. Running it again verifies the installed files. Downloaded files stay outside Git. See the [asset sources and licence terms](THIRD_PARTY_NOTICES.md).

## Run offline

After setup, run the installed executable directly. Both environments, the web viewer and the walking controllers use local files. Manual driving works with the inference server disconnected.

```bash
.venv/bin/vln-mujoco --scene indoor --robot go2
# Or start on the pitch using a different HTTP port
.venv/bin/vln-mujoco --scene soccer --port 8091
```

For a shared local asset directory, use the same path with `setup_robot_assets.py --destination PATH` and `vln-mujoco --robot-assets PATH`.

## Connect LightNav-0.5

On the GPU host, install the inference environment and prepare the checkpoint as described in the [deployment guide](../docs/DEPLOYMENT.md). Start the text-navigation service there.

```bash
lightnav-serve --model_path checkpoints/LightNav-0.5 --task vlnce --port 8050
```

In the demo's **VLN Server WebSocket** field, save `ws://GPU_HOST:8050`, enter an instruction and choose **Start VLN**. You can also pass the URL to `./run.sh --vln-server ws://GPU_HOST:8050`. The client uses the inference server’s default robot configuration for all four simulated robots. The reset request uses the server’s default camera configuration. Each inference request carries the first-person image and instruction.

MPC continuously follows the predicted waypoints. A STOP prediction ends the episode.

Both scenes show the other camera in a resizable inset. The first-person feed carries the navigation path and APOS/OPOS markers in either layout. On the pitch the live viewer draws local geometry in WebGL. Navigation uses the simulated robot camera. See the [wire protocol](../docs/PROTOCOL.md) and [demo maintenance notes](AGENTS.md).
