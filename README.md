<div id="top" align="center">

<h1 align="center">LightNav-0.5</h1>

<h3 align="center">Scaling Real2Sim2Real with Code as World, Toward General Navigation in the Wild</h3>

<p align="center"><b>Light Origins Team</b></p>

[![LightNav-0](https://img.shields.io/badge/Previous-LightNav--0-9c403d?style=flat)](https://github.com/lightorigins/LightNav-0)
[![Project Page](https://img.shields.io/badge/Project%20Page-9c403d?style=flat)](https://www.lightorigins.com/en/blog/lightnav-0.5)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LightNav--0.5-FFD21E?style=flat)](https://huggingface.co/LightOriginsHQ/LightNav-0.5)
[![License](https://img.shields.io/badge/License-Light_License-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)

</div>

## 🏡 About

[LightNav-0](https://github.com/lightorigins/LightNav-0) showed that aligned experience
synthesized at scale in simulation lets a navigation model generalize zero-shot across
embodiments, tasks, and scenes, and its scaling study found that what keeps improving the
model is new training environments rather than more episodes in existing ones. **Light World
Engine** removes that bottleneck by adding procedural scene generation to Real2Sim2Real
alongside scan-based reconstruction: in three months, training environments grew from 2,000+
to more than ten thousand, and post-training data from 4,000+ hours to approximately 20,000
hours across millions of navigation episodes. **LightNav-0.5** is our navigation model trained
on this data. It sets a new state of the art on R2R (79.5% SR), RxR (85.3%), MP3D object-goal
navigation (65.8%) and the Unseen split of HM3D-OVON (58.0%), raises the average success rate
on LightWorld-Bench from 22.9% to 72.6% and on INSIGHT-Bench v2 from 58.4% to 69.6%, and
completes long-range outdoor routes on real robots without human guidance or high-definition
maps. The same model works across camera configurations, travel speeds, and robot embodiments.

## 🏆 Benchmarks

One set of weights, no per-benchmark fine-tuning. LightNav-0.5 is reported with a single
forward pinhole camera and with a panoramic camera. The **RGB** column gives each method's sensing
configuration, since panoramic and multi-camera methods observe several directions at once.
Bold marks the best value in each column.

### Instruction Following (VLN-CE)

Val-unseen splits of R2R and the longer-horizon RxR.

| Method | RGB | R2R NE↓ | R2R OS↑ | R2R SR↑ | R2R SPL↑ | RxR NE↓ | RxR SR↑ | RxR SPL↑ | RxR nDTW↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SPAN-Nav | 4 view | 4.07 | 75.3 | 66.3 | 59.3 | 4.20 | 69.7 | 60.1 | 67.9 |
| NavFoM | 4 view | 4.61 | 72.1 | 61.7 | 55.3 | 4.74 | 64.4 | 56.2 | 65.8 |
| Qwen-RobotNav-4B | 4 view | 3.80 | 77.2 | 69.5 | 63.6 | 3.80 | 75.2 | 65.0 | 71.9 |
| Qwen-RobotNav-8B | 4 view | 3.53 | 78.5 | 72.1 | 66.6 | 3.58 | 76.5 | 65.7 | 72.5 |
| ABot-N1 | 3 view | 3.91 | 71.7 | 68.3 | 66.6 | 3.43 | 70.9 | 61.4 | — |
| DualVLN | 1 view | 4.05 | 70.7 | 64.3 | 58.5 | 4.58 | 61.4 | 51.8 | 70.0 |
| InternVLA-N1 | 1 view | 4.83 | 63.3 | 58.2 | 54.0 | 5.91 | 53.5 | 46.1 | 65.3 |
| Qwen-RobotNav-4B | 1 view | 4.22 | 73.6 | 66.9 | 60.5 | 4.15 | 71.3 | 61.5 | 68.6 |
| Qwen-RobotNav-8B | 1 view | 4.36 | 72.7 | 65.7 | 59.6 | 4.16 | 73.4 | 63.5 | 69.9 |
| LightNav-0 | 1 view | 3.91 | 73.7 | 68.5 | 62.8 | 3.66 | 73.6 | 64.5 | 67.4 |
| SimpleVLN | 1 view | **2.63** | **84.1** | 76.7 | 72.6 | 2.51 | 80.1 | 69.9 | **79.8** |
| **LightNav-0.5** | panorama | 2.82 | 83.5 | **79.5** | **74.4** | **2.30** | **85.3** | **74.0** | 78.5 |
| **LightNav-0.5** | pinhole | 3.12 | 80.1 | 76.0 | 70.0 | 2.66 | 82.2 | 70.8 | 75.3 |

### Object-Goal Navigation

| Method | RGB | MP3D SR↑ | MP3D SPL↑ | HM3D v1 SR↑ | HM3D v1 SPL↑ | HM3D v2 SR↑ | HM3D v2 SPL↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VLFM | 1 view | 36.4 | 17.5 | 52.5 | 30.4 | 63.6 | 32.5 |
| OpenFMNav | 1 view | 37.2 | 15.7 | 52.5 | 24.1 | — | — |
| SG-Nav | 1 view | 40.2 | 16.0 | 54.0 | 24.9 | 49.6 | 25.5 |
| TriHelper | 1 view | — | — | 56.5 | 25.3 | — | — |
| WMNav | 1 view | 45.4 | 17.2 | 58.1 | 31.2 | — | — |
| FiLM-Nav | 1 view | — | — | 61.7 | 37.3 | 77.0 | 41.3 |
| CogNav | 1 view | 46.6 | 16.1 | 72.5 | 26.2 | — | — |
| Uni-NaVid | 1 view | — | — | 73.7 | 37.1 | — | — |
| VLingNav | 1 view | 58.9 | 26.5 | 79.1 | 42.9 | 83.0 | 40.5 |
| Qwen-RobotNav-4B | 4 view | 52.2 | 16.0 | — | — | 75.6 | 30.6 |
| Qwen-RobotNav-8B | 4 view | 48.8 | 17.7 | — | — | 71.2 | 33.0 |
| LightNav-0 | 1 view | 53.3 | 21.2 | 74.5 | 43.9 | 79.5 | 43.7 |
| **LightNav-0.5** | panorama | **65.8** | **28.9** | **80.1** | **51.6** | **83.8** | **45.6** |
| **LightNav-0.5** | pinhole | 62.2 | 27.9 | 78.6 | 47.4 | 82.3 | 42.0 |

### Open-Vocabulary Object Navigation (HM3D-OVON)

Category names never seen in training, as synonyms and as entirely unseen classes.

| Method | RGB | Seen SR↑ | Seen SPL↑ | Syn. SR↑ | Syn. SPL↑ | Unseen SR↑ | Unseen SPL↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VLFM | 1 view | 35.2 | 18.6 | 32.4 | 17.3 | 35.2 | 19.6 |
| DAgRL+OD | 1 view | 38.5 | 21.1 | 39.0 | 21.4 | 37.1 | 19.8 |
| MTU3D | 1 view | 55.0 | 23.6 | 45.0 | 14.7 | 40.8 | 12.1 |
| Uni-NaVid | 1 view | 41.3 | 21.1 | 43.9 | 21.8 | 39.5 | 19.8 |
| NavFoM | 4 view | 37.7 | 25.5 | 43.3 | 29.9 | 43.6 | 31.3 |
| ABot-N0 | 3 view | 55.3 | 32.1 | 55.4 | 33.2 | 54.0 | 30.5 |
| VLingNav | 1 view | 59.3 | 29.7 | 56.8 | 30.1 | 50.1 | 24.6 |
| Qwen-RobotNav-4B | 4 view | 57.7 | 24.4 | 60.1 | 25.1 | 53.1 | 20.9 |
| Qwen-RobotNav-8B | 4 view | 56.1 | 28.5 | 57.8 | 28.8 | 51.2 | 24.0 |
| LightNav-0 | 1 view | 55.3 | 30.4 | 54.6 | 29.6 | 47.0 | 24.6 |
| **LightNav-0.5** | panorama | **63.0** | **38.9** | **65.3** | **37.8** | **58.0** | **34.8** |
| **LightNav-0.5** | pinhole | 60.3 | 35.3 | 61.3 | 34.0 | 53.8 | 29.6 |

<details>
<summary><b>StopWatch protocol</b></summary>

<br>

Success rate under the evaluation protocol of [StopWatch](https://arxiv.org/pdf/2610.23841):
the clean HM3D-OVON val-unseen subset (2,309 episodes) and open-vocabulary MP3D (1,193 episodes).

| Method | HM3D-OVON val-unseen (clean) | MP3D-OV |
| :--- | :---: | :---: |
| VLFM | 52.8 | 30.8 |
| Nav-R² | 34.0 | 28.3 |
| DAgRL | 26.0 | 23.0 |
| Uni-NaVid | 41.0 | 30.3 |
| LightNav-0 | 60.8 | 44.3 |
| StopWatch (4B perception + 2B policy) | 69.6 | 49.9 |
| **LightNav-0.5** (panorama) | **76.1** | **58.5** |

</details>

### Embodied Visual Tracking (EVT-Bench)

STT is single-target tracking; DT adds distractors that look like the target.

| Method | RGB | STT SR↑ | STT TR↑ | STT CR↓ | DT SR↑ | DT TR↑ | DT CR↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CoMaTrack | 3 view | **92.1** | 90.3 | **0.90** | 74.2 | 80.5 | **2.1** |
| VLingNav | 1 view | 88.4 | 81.2 | 2.07 | 67.6 | 73.5 | 5.51 |
| TrackVLA++ | 4 view | 86.0 | 81.0 | 2.10 | 66.5 | 68.8 | 4.71 |
| NavFoM | 4 view | 86.0 | 80.5 | — | 61.4 | 68.2 | — |
| TrackVLA | 1 view | 85.1 | 78.6 | 1.65 | 57.6 | 63.2 | 5.80 |
| Uni-NaVid | 1 view | 53.3 | 67.2 | 12.6 | 31.9 | 50.1 | 21.3 |
| ReferTrack | 1 view | 89.4 | **92.5** | 1.60 | 73.3 | 81.8 | 7.6 |
| Qwen-RobotNav-4B | 4 view | 77.4 | 90.0 | 6.40 | — | — | — |
| Qwen-RobotNav-8B | 4 view | 78.6 | 89.7 | 5.70 | — | — | — |
| ABot-N0 | 3 view | 86.9 | 87.6 | 8.54 | 66.7 | 75.4 | 11.6 |
| ABot-N1 | 3 view | 87.0 | 86.9 | 6.83 | 65.2 | 72.7 | 14.7 |
| LightNav-0 | 1 view | 91.7 | 87.7 | 1.87 | 82.6 | 80.1 | 4.62 |
| **LightNav-0.5** | panorama | 91.2 | 87.0 | 1.57 | **82.8** | **82.2** | 4.34 |
| **LightNav-0.5** | pinhole | 90.6 | 85.1 | 1.64 | 81.7 | 80.0 | 2.99 |

### INSIGHT-Bench v2

INSIGHT-Bench separates the abilities that a single success rate compresses: five atomic ways
of specifying a goal, crossed with five kinds of spaces. Columns under *Instruction* and
*Scene* are success rates (%).

| Method | Base | Direction | Relation | Extremum | Ordinal | Apartment | House | Commercial | Institution | Outdoor | SR↑ | SPL↑ | NE↓ (m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uni-NaVid | 33 | 30 | 21 | 21 | 15 | 39 | 31 | 24 | 15 | 13 | 25.0 | 21.7 | 4.78 |
| InternVLA-N1 | 17 | 14 | 16 | 9 | 13 | 21 | 22 | 15 | 6 | 5 | 13.7 | 13.2 | 5.06 |
| JanusVLN | 29 | 29 | 31 | 23 | 27 | 38 | 38 | 29 | 17 | 16 | 27.7 | 25.6 | 4.82 |
| NavGPT-3 | 48 | 39 | 29 | 27 | 26 | 47 | 36 | 37 | 25 | 24 | 31.7 | 32.9 | 3.69 |
| SimpleVLN | 60 | 52 | 54 | 38 | 36 | 53 | 52 | 47 | 39 | 50 | 48.3 | 45.9 | 2.84 |
| LightNav-0 | 56 | 73 | 57 | 50 | 53 | 71 | 69 | 51 | 51 | 48 | 58.4 | 56.5 | 3.01 |
| **LightNav-0.5** | **65** | **84** | **67** | **67** | **62** | **79** | **76** | **65** | **58** | **68** | **69.6** | **68.9** | **2.49** |

### LightWorld-Bench

Success rate (%) on the nine LightWorld-Bench task groups.

| Method | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NaVid | 7.5 | 21.3 | 18.2 | 15.3 | 8.0 | 0.0 | 0.0 | 0.0 | 7.6 | 8.7 |
| Uni-NaVid | 5.0 | 21.9 | 17.6 | 5.6 | 8.0 | 0.0 | 0.0 | 0.0 | 6.5 | 7.2 |
| InternVLA-N1 | 7.5 | 26.0 | 12.3 | 11.3 | 3.2 | 0.0 | 0.0 | 0.0 | 4.1 | 7.2 |
| NavGPT-3 | 10.6 | 42.0 | 20.3 | 15.3 | 15.2 | 1.9 | 0.0 | 0.0 | 20.6 | 14.0 |
| SimpleVLN | 17.5 | 42.0 | 37.4 | 53.2 | 36.8 | 6.7 | 0.0 | 0.5 | 30.6 | 25.0 |
| LightNav-0 | 6.2 | 42.6 | 52.9 | 36.3 | 45.6 | 1.0 | 0.0 | 0.0 | 21.8 | 22.9 |
| **LightNav-0.5** | **72.5** | **62.7** | **84.0** | **71.8** | **70.4** | **86.7** | **65.4** | **84.9** | **55.3** | **72.6** |

This repository ships the VLN-CE / ObjectNav / HM3D-OVON and EVT-Bench harnesses.
INSIGHT-Bench and LightWorld-Bench run on a separate evaluation platform and are not
reproducible from this repository.

## ⚡ Quick Start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[vllm,video]"
```

A checkpoint is a Hugging Face directory (`config.json`, weights, tokenizer, processor
config) with an `eval_config.json` and an RVQ action tokenizer (`action_tokenizer/`) next
to it; nothing else has to be passed on the command line.

```bash
lightnav-predict --model_path checkpoints/LightNav-0.5 \
    --video clip.mp4 --fps 10 \
    --instruction "Walk past the kitchen, turn right into the living room and stop by the red chair."
```

```python
from lightnav.agent import build_agent

agent = build_agent("checkpoints/LightNav-0.5", task="vlnce")   # or task="tracking"
agent.reset("Walk past the kitchen, turn right into the living room and stop by the red chair.")
for frame in frames:                     # HWC uint8 RGB, any resolution
    agent.observe(frame)
pred = agent.predict()
pred.waypoints                           # (10, 3): forward_m, lateral_m (+left), yaw_rad (+ccw)
pred.is_stop, pred.apos_xy, pred.opos_xy
```

Serve it to a robot (several robots can share one server):

```bash
PORT=8050 lightnav-serve --task vlnce --model_path checkpoints/LightNav-0.5
lightnav-ws-client --server ws://localhost:8050 --video clip.mp4 --fps 10 \
    --instruction "Walk past the kitchen, turn right into the living room and stop by the red chair."
```

## 📡 Communication Protocol

Include `instruction` in the `data` object of every [WebSocket](docs/PROTOCOL.md) `next`
request. Keep the text unchanged for instruction following and tracking. For PointNav,
**update the coordinates in `instruction` before every request**.

| Instruction type | Instruction format | Example `data` excerpt |
|---|---|---|
| Instruction following | Describe the route or destination in plain language. | `{"instruction": "Walk down the hallway and stop at the red door."}` |
| PointNav | Use the prompt `Go to the point [x, y, z].` where `[x, y, z]` is the 3D position of the goal relative to the robot in the current frame. | `{"instruction": "Go to the point [2.00, 0.00, 0.00]."}` |
| Tracking | Describe the person to follow using visible features. | `{"instruction": "Follow the person in the red jacket."}` |

The WebSocket server supports two tasks. Use `lightnav-serve --task vlnce` for
both **instruction following** and **PointNav**, and `--task tracking` for **tracking**.

The [hosted HTTP API](https://platform-docs.lightorigins.cn/zh-cn/models/navigation/schema/)
uses `"task": "vln"` (default) or `"task": "tracking"` and requires the same
`instruction` throughout an episode.

For **PointNav**, keep the goal fixed in the odometry frame. Use the robot's odometry
at image capture time to transform the goal into the robot's current base frame.
Express the coordinates in metres (x forward, y left, z up) and round to two decimal places.
For example, if the robot moves 0.50 m straight ahead from the pose in the table,
the next request sends
`{"instruction": "Go to the point [1.50, 0.00, 0.00]."}`.

## MuJoCo browser demo

Drive MicroDuck on a procedural soccer pitch, or switch between TurtleBot (default), Unitree G1
and Go2 in the original LightNav-0 apartment. The scenes and viewer ship in this checkout.
TurtleBot works after Python setup. The other robots use a one-time model and policy download.

<div align="center">
  <img src="docs/assets/microduck-soccer.gif" alt="MicroDuck approaches the ball and kicks it into the goal, with its first-person camera in the lower right."/>
  <br/>
  <em>Recorded in MuJoCo with the instruction “Kick the ball into the goal.”</em>
</div>

```bash
cd mujoco_demo
python3 scripts/setup_robot_assets.py microduck
./run.sh --scene soccer
```

Open [the local console](http://127.0.0.1:8088) to drive, change scenes or connect the
LightNav-0.5 WebSocket service for instruction following. See the
[simulator guide](mujoco_demo/README.md) for all robots, offline setup and controls.

## 🔌 vLLM Plugin

`vllm_plugin/` registers LightNav as a model in stock [vLLM](https://github.com/vllm-project/vllm)
0.34, without patching vLLM. It is separate from the `vllm` extra above and needs its own
environment:

```bash
python3.12 -m venv .venv-vllm && source .venv-vllm/bin/activate
pip install ./vllm_plugin
```

It currently supports offline inference with `LLM.generate`, for instruction following with
one pinhole camera. See [vllm_plugin/README.md](vllm_plugin/README.md).

## 🤖 Robot Body and Camera

Both are fixed per episode and both default to what the checkpoint was evaluated with.

```python
agent.reset(
    "Walk down the hallway, turn left at the second door and stop in front of the sofa.",
    embodiment={"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88,
                "max_lin_vel_mps": 1.52, "max_ang_vel_radps": 3.14},
    camera="panorama",                   # pinhole | fisheye | panorama | multiview rig
)
```

A multi-view rig is given by its calibration, and each step takes one frame per camera:

```python
agent.reset(
    "Exit the bedroom, go down the stairs and wait next to the dining table.",
    camera={"model": "multiview", "hfov_deg": 110, "yaws_deg": [0, 90, 180, -90],
            "radius_m": 0.10, "height_m": 0.88},
)
agent.observe([front, left, back, right])
```

See [docs/CAMERAS.md](docs/CAMERAS.md) and [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## 📊 Evaluation

R2R-CE, RxR-CE, HM3D ObjectNav v1 / v2, MP3D ObjectNav and the three HM3D-OVON splits run
through one script (env servers in the Habitat conda env, model clients in this venv):

```bash
MODEL_PATH=checkpoints/LightNav-0.5 BENCH=r2r bash scripts/eval_habitat.sh
MODEL_PATH=checkpoints/LightNav-0.5 BENCH=ovon CAMERA=panorama bash scripts/eval_habitat.sh
```

[docs/EVAL_HABITAT.md](docs/EVAL_HABITAT.md) has the protocol of every benchmark;
[docs/EVAL_EVT_BENCH.md](docs/EVAL_EVT_BENCH.md) covers tracking, and
[docs/EVAL_INDOORUAV.md](docs/EVAL_INDOORUAV.md) the zero-shot drone evaluation on
IndoorUAV-VLN (the ground model flown at a fixed altitude).

## 📚 Documentation

- [Getting started](docs/GETTING_STARTED.md) -- installation, checkpoints, first run
- [Configuration](docs/CONFIGURATION.md) -- `eval_config.json` and every flag
- [Cameras](docs/CAMERAS.md) -- camera models, pixel budgets, multi-view stitching
- [WebSocket protocol](docs/PROTOCOL.md) and [deployment](docs/DEPLOYMENT.md)
- [Habitat evaluation](docs/EVAL_HABITAT.md) and the [env server](docs/HABITAT_SERVER.md)
- [vLLM plugin](vllm_plugin/README.md) -- running LightNav on stock vLLM

## 🔗 Citation

If you find this work helpful, please consider citing:

```bibtex
@misc{lightorigins2026lightnav05,
  title  = {LightNav-0.5: Scaling Real2Sim2Real with Code as World, Toward General Navigation in the Wild},
  author = {{Light Origins}},
  year   = {2026},
  month  = dec
}
```

## 🙏 Acknowledgements

Built on [Qwen](https://github.com/QwenLM), [vLLM](https://github.com/vllm-project/vllm),
[Habitat](https://github.com/facebookresearch/habitat-lab), [VLN-CE](https://github.com/jacobkrantz/VLN-CE)
and [EVT-Bench / TrackVLA](https://github.com/wsakobe/TrackVLA). Third-party code and licences are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 📄 License

This project is released under the [LightNav-0.5 Model License](LICENSE) (Light License).
LightNav-0.5 and works derived from it are free to use, modify, fine-tune, redistribute and
sell. A separate written commercial license from Light Origins
(business@lightorigins.com) is required before commercial use by you and your affiliates
exceeds 50 physical devices or USD 100,000 in cumulative revenue. Internal non-commercial
research, teaching, testing and evaluation are not subject to these limits. See the
[LICENSE](LICENSE) for the full terms.

Third-party components keep their own licenses, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). EVT-Bench itself is CC BY-NC-SA 4.0 and is
not redistributed here.

## 💬 Community

Questions, deployment notes and release news — join us on
[Discord](https://discord.gg/zwZuD9JG), or add our official WeChat account `LightOrigins` to contact the team:

<div align="center">
  <img src="docs/assets/wechat_official_contact.jpg" alt="Add LightOrigins on WeChat to contact the team" width="280"/>
</div>
