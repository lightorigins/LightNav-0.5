# Third-party notices

## Simulator code

The simulator integrates the Light Origins LightNav-0 demo and the procedural MicroDuck pitch from [vln_mujoco_demo](https://gitlab.lrcorp.ai/xiaoyang/vln_mujoco_demo) at `b41f789`. The G1 and Go2 walking backend is adapted from [vln_webmujoco](https://gitlab.lrcorp.ai/shaoan/vln_webmujoco) at `0675337b58b205cbb9905af3dcfc4ca229fc10db`. This integration changes scene and robot selection, local asset installation and the LightNav-0.5 navigation client. The upstream simulator code is distributed under the [Apache License 2.0](LICENSE).

The TurtleBot geometry and soccer field geometry are defined in code. Separate notices apply to the bundled apartment, browser library and downloadable robots.

### MolmoSpaces ProcTHOR scene assets (CC BY 4.0)

`vln_mujoco/assets/` redistributes the ProcTHOR validation scene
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
`vln_mujoco/assets/manifest.json`.

### MicroDuck robot model and walking policies (Pollen Robotics)

The installer downloads the MJCF, its meshes and the walking policy directly from the publishers.

- **Robot model** — the MJCF `robot_allcollisions.xml` and the STL meshes it
  references, from [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl).
  The repository's code and MJCF are Apache-2.0; its README states that the 3D
  model files are licensed under **Creative Commons BY-NC-SA**. Users of the downloaded assets must observe the NonCommercial and ShareAlike terms
  for the meshes.
- **Walking policy** — `alpha_walking.onnx` from
  [pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies)
  on the Hugging Face Hub (Apache-2.0; also vendored in the `policies/`
  directory of [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck)).

The [soccer demo recording](../docs/assets/microduck-soccer.gif) shows the MicroDuck 3D model by Pollen Robotics, credited above, in the simulator’s procedural pitch.

### Downloaded G1 and Go2 models and policies

The installer fetches the G1 model and velocity policy from [Unitree Robotics, unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790) and the Go2 model and walking policy from [btx0424, unitree-deploy](https://github.com/btx0424/unitree-deploy/tree/c335932495e07fa58a2027380fb7c733bd07dcf5). These upstream snapshots do not specify a repository-wide licence for the combined robot meshes and policy weights. Use and redistribution of downloaded files are subject to the respective rights holders' terms.

The exact MJCF and policy revisions, upstream paths and expected policy SHA-256 hashes for all three downloaded robots are in [the installer](scripts/setup_robot_assets.py). Each local install records its source URLs and per-file checksums in `robot_assets/<robot>/SOURCE.json`.

## Python dependencies

The MuJoCo demo (`mujoco_demo/`) additionally depends on MuJoCo (Apache-2.0),
CasADi (LGPL-3.0-or-later) with Ipopt (EPL-2.0) used through it, aiohttp
(Apache-2.0/MIT), and Pillow (MIT-CMU), plus ONNX Runtime (MIT) when the optional
`microduck` extra is installed — all installed by the user, none redistributed
here.

### Three.js (MIT)

The procedural pitch viewer includes Three.js 0.164.1 in
`vln_mujoco/web/vendor/`. The distribution includes the
[MIT license](vln_mujoco/web/vendor/three-LICENSE.txt).
