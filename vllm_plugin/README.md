# LightNav vLLM Plugin

Runs LightNav-0.5 on stock [vLLM](https://github.com/vllm-project/vllm) 0.34, without
patching vLLM. It currently supports offline inference with `LLM.generate`, for
instruction following with one pinhole camera.

## Install

From the repository root. It is separate from the `vllm` extra of the `lightnav` package
and needs its own environment:

```bash
python3.12 -m venv .venv-vllm && source .venv-vllm/bin/activate
pip install ./vllm_plugin
```

## Quick Start

```bash
python vllm_plugin/examples/offline_predict.py --model_path checkpoints/LightNav-0.5 \
    --video clip.mp4 \
    --instruction "Walk past the kitchen, turn right into the living room and stop by the red chair."
```

```python
from vllm import LLM

from vllm_lightnav.actions import decode_prediction
from vllm_lightnav.config import load_config
from vllm_lightnav.inputs import build_request, engine_kwargs
from vllm_lightnav.sampling import sampling_params

model = "checkpoints/LightNav-0.5"
config = load_config(model)
llm = LLM(model=model, max_model_len=4096, **engine_kwargs(config))

instruction = "Walk past the kitchen, turn right into the living room and stop by the red chair."
# frames: every frame so far at 10 fps, (T, H, W, 3) uint8 RGB, any resolution
request = build_request(frames, instruction, config, llm.get_tokenizer())
output = llm.generate(request, sampling_params())[0]
pred = decode_prediction(output.outputs[0].text, config)
pred.waypoints                           # (10, 3): forward_m, lateral_m (+left), yaw_rad (+ccw)
pred.is_stop, pred.apos_xy, pred.opos_xy
```

## Robot Body

The robot body defaults to what the checkpoint was evaluated with. For another robot,
pass it to both calls:

```python
body = {"base_type": "quadruped", "radius_m": 0.3, "height_m": 0.8,
        "max_lin_vel_mps": 2.0, "max_ang_vel_radps": 2.0}
request = build_request(frames, instruction, config, llm.get_tokenizer(), embodiment=body)
output = llm.generate(request, sampling_params())[0]
pred = decode_prediction(output.outputs[0].text, config, embodiment=body)
```

## Limitations

- **Offline only.** `vllm serve` is not supported yet. To serve a robot, use
  `lightnav-serve` from the [main README](../README.md).
- **Instruction following with one pinhole camera.** Tracking, fisheye, panorama and
  multi-view rigs need the `lightnav` package.
