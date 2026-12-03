# Getting started

## 1. Inference environment (Python 3.11, CUDA GPU)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[vllm,video,habitat]"
```

`pip install -e .` alone gives the `hf` backend and the WebSocket server. The `vllm` extra
adds the in-process vLLM backend (`--backend vllm_local`, the default and the fastest);
`video` adds mp4 decoding for the CLIs; `habitat` the ZMQ client for evaluation; `test` the
CPU test suite (`make test`).

Verified combination: torch 2.10.0 (cu12.9 wheels), transformers 5.9.0, vLLM 0.19.1. vLLM
is pinned exactly because the embedding path binds its private APIs; a runtime guard fails
on any other version.

On Blackwell `sm_103` GPUs install the cu12.9 torch wheels explicitly -- PyPI's default
build cannot JIT for them:

```bash
pip install --index-url https://download.pytorch.org/whl/cu129 "torch==2.10.0+cu129" "torchvision==0.25.0+cu129"
```

## 2. Checkpoint

A checkpoint directory holds:

```text
config.json, model*.safetensors, tokenizer*, processor_config.json, chat_template.jinja
eval_config.json          processing parameters, default robot body, camera pixel budgets
action_tokenizer/         RVQ bundle(s): manifest.json, codebook_l*.npy, jacobian_weights.npy
```

`eval_config.json` references the action tokenizer per task
(`tasks.<task>.action_tokenizer.bundle_path`, relative to the checkpoint directory); see
[CONFIGURATION.md](CONFIGURATION.md).

## 3. First prediction

```bash
lightnav-predict --model_path checkpoints/LightNav-0.5 \
    --video clip.mp4 --fps 10 --instruction "walk to the red chair and stop"
```

The model expects frames at the checkpoint's `video_fps` (10 Hz). The output is ten
waypoints `[forward_m, lateral_m, yaw_rad]` in the robot frame of the last input frame,
0.1 s apart, plus the pointing prefix (where the model wants to go and where it sees the
goal) and a stop flag.

Python API:

```python
from lightnav.agent import build_agent

agent = build_agent("checkpoints/LightNav-0.5", task="vlnce", backend="vllm_local")
agent.reset("walk to the red chair and stop")
agent.observe(frame)          # once per 0.1 s; HWC uint8 RGB
pred = agent.predict()
```

`task="vlnce"` covers instruction following and object-goal navigation ("Find the chair.");
`task="tracking"` selects the person-following entry of the checkpoint.

## 4. Driving a robot

```bash
PORT=8050 lightnav-serve --task vlnce --model_path checkpoints/LightNav-0.5
```

The robot runs a thin WebSocket client that streams JPEG frames with the instruction and
executes the returned waypoints: command `v = forward / dt`, `w = yaw / dt` for the first
waypoint, or track the first few waypoints open-loop and re-query. State the robot's real
body in the `reset` message -- the model scales its trajectory to the speed limits it is
told. See [PROTOCOL.md](PROTOCOL.md) and [DEPLOYMENT.md](DEPLOYMENT.md).

## 5. Evaluation

The Habitat benchmarks need a second, Python 3.9 conda environment for the simulator
([HABITAT_SERVER.md](HABITAT_SERVER.md)); then:

```bash
MODEL_PATH=checkpoints/LightNav-0.5 BENCH=r2r bash scripts/eval_habitat.sh
```

[EVAL_HABITAT.md](EVAL_HABITAT.md) lists the benchmarks and their protocol;
[EVAL_EVT_BENCH.md](EVAL_EVT_BENCH.md) covers tracking.
