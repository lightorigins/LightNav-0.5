# Third-party notices

This repository is licensed under the LightNav-0.5 Model License (see `LICENSE`).
It contains or interoperates with the third-party work listed below. Where code was
adapted, the original licence continues to apply to that code.

## Vendored / adapted code

### VLN-CE (MIT)

`habitat_server/lightnav_habitat/vlnce_extensions/` (the `VLN-CE-v1` dataset loader
and the `PathLength`, `OracleSuccess`, `StepsTaken` and `NDTW` measures) is adapted
from **VLN-CE: Vision-and-Language Navigation in Continuous Environments**
(Krantz et al., 2020), https://github.com/jacobkrantz/VLN-CE.

```
MIT License

Copyright (c) 2020 Jacob Krantz

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Habitat-Lab (MIT)

`habitat_server/lightnav_habitat/objectnav_extensions/objectnav_dataset.py` is a
tolerant re-implementation of the `ObjectNav-v1` dataset loader from
**Habitat-Lab** (Meta Platforms, Inc. and its affiliates),
https://github.com/facebookresearch/habitat-lab, distributed under the MIT License.
Habitat-Lab and Habitat-Sim themselves are not redistributed here; the habitat
server installs them into a conda environment (see `docs/HABITAT_SERVER.md`).

### MuJoCo simulator and Three.js

The simulator under `mujoco_demo/` incorporates Apache-2.0 LightNav-0 demo code, the procedural soccer scene and the G1/Go2 backend. It vendors Three.js 0.164.1, copyright 2010–2024 three.js authors, under MIT. See the [demo notices](mujoco_demo/THIRD_PARTY_NOTICES.md), [simulator licence](mujoco_demo/LICENSE) and [Three.js licence](mujoco_demo/vln_mujoco/web/vendor/three-LICENSE.txt).

### MolmoSpaces ProcTHOR scene assets (CC BY 4.0)

`mujoco_demo/vln_mujoco/assets/` redistributes the ProcTHOR validation scene
`val_2` and only the THOR meshes, textures, metadata, and scene files that it
references:

- Creator: Allen Institute for AI (Ai2)
- Source: [MolmoSpaces](https://github.com/allenai/molmospaces)
- Pinned revision: `c89e1f5481af56fd25ef4efb76bdced9b726ec6a`
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Attribution: Scene and models by the Allen Institute for AI (Ai2), licensed
  under CC BY 4.0.
- Changes: only the files referenced by `val_2_ceiling.xml` were copied; the
  ceiling scene variant is used; environment joints are frozen at runtime.

MolmoSpaces distributes its Objaverse subsets under ODC-BY 1.0 and all other
data subsets under CC BY 4.0. The bundled asset closure contains THOR assets
and **no Objaverse assets** (verified against the manifest: every entry lives
under `objects/thor/` or `scenes/`), so CC BY 4.0 applies. The upstream project
asks users to follow
[Ai2's Responsible Use Guidelines](https://allenai.org/responsible-use).
The exact bundled file list and checksums are recorded in
`mujoco_demo/vln_mujoco/assets/manifest.json`.

## Interoperability only (not redistributed)

### EVT-Bench / TrackVLA (CC BY-NC-SA 4.0)

**EVT-Bench** (the tracking benchmark shipped with TrackVLA,
https://github.com/wsakobe/TrackVLA) — its Habitat-Lab fork, task configs,
`run.py`, `analyze_results.py`, humanoid assets and episode data — is released
under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
License and is **not** redistributed in this repository. Users clone it themselves.

The files under `evt_bench/` are integration glue for that benchmark:

- `evt_bench/trackvla_client_agent.py` — the per-episode evaluation loop
  (`evaluate_agent`) is adapted from EVT-Bench's own evaluation driver
  (`baseline_agent.py`) so that the scores it produces follow the benchmark's published
  protocol. Those adapted portions are therefore provided under CC BY-NC-SA 4.0, not
  under this repository's licence (the file header says so); the WebSocket client class
  and the payload parsing in the same file are original code.
- `evt_bench/run_py.patch` — a small unified diff against upstream `run.py` adding a
  `trackvla` model branch.
- `evt_bench/patch_task_config.py` — writes a patched copy of a benchmark task yaml.

Please observe the NonCommercial and ShareAlike terms of CC BY-NC-SA 4.0 when using
EVT-Bench or results derived from it. See `docs/EVAL_EVT_BENCH.md`.

### IndoorUAV / IndoorUAV-Agent

**IndoorUAV** (Liu et al., AAAI 2026; dataset on ModelScope `valyentine/Indoor_UAV`, evaluation
code at https://github.com/valyentinee/IndoorUAV-Agent) is **not** redistributed in this
repository. Its dataset card states Apache-2.0; its scenes come from HM3D, Matterport3D,
Gibson and Replica under their own terms. The files under `indooruav/` are original code that
follows the evaluation rules of IndoorUAV-Agent's online VLN evaluation
(`online_eval/vln_eval/`) and its metric script (`eval_metric/vln_metric.py`), so that its
scores can be compared with the published ones. See `docs/EVAL_INDOORUAV.md`.

### Downloadable robot models and walking policies

The MuJoCo asset installer obtains MicroDuck from Pollen Robotics, G1 from Unitree Robotics and Go2 from btx0424/unitree-deploy. The meshes and policies remain separate downloads. See the [demo notices](mujoco_demo/THIRD_PARTY_NOTICES.md) for the licences, pinned sources and rights holders.

### Benchmark datasets

R2R / RxR (VLN-CE episodes), Matterport3D, HM3D, HM3D-OVON and ObjectNav episode
data are governed by their own licences and terms of use. None of them are
redistributed here; `docs/EVAL_HABITAT.md` describes where they are expected on disk.

## Python dependencies

The package builds on, among others: PyTorch (BSD-3), Hugging Face `transformers`,
`tokenizers`, `safetensors` (Apache-2.0), vLLM (Apache-2.0), NumPy (BSD-3),
Pillow (MIT-CMU), PyYAML (MIT), `websockets` (BSD-3), `pyzmq` (BSD-3 / LGPL for
libzmq). `lightnav.processing.VLNQwen3VLProcessor` subclasses
`transformers`' `Qwen3VLProcessor`; `lightnav.inference.vllm_utils` patches
two vLLM 0.19.x internals at runtime. Model weights are supplied by the user and are
subject to the licence of the checkpoint they came from.

The MuJoCo demo (`mujoco_demo/`) additionally depends on MuJoCo (Apache-2.0),
CasADi (LGPL-3.0-or-later) with Ipopt (EPL-2.0) used through it, aiohttp
(Apache-2.0/MIT), and Pillow (MIT-CMU), plus ONNX Runtime (MIT) when the optional
`microduck` extra is installed — all installed by the user, none redistributed
here.
