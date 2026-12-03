# Configuration

What a checkpoint directory carries, and every flag of the serving and prediction tools.
`lightnav-eval-habitat` is covered in [EVAL_HABITAT.md](EVAL_HABITAT.md).

## Checkpoint

```text
config.json, model*.safetensors, tokenizer*, processor_config.json, chat_template.jinja
eval_config.json          processing parameters, default robot body, camera pixel budgets
action_tokenizer/         RVQ bundle(s): manifest.json, codebook_l*.npy, jacobian_weights.npy
```

`--model_path` is this directory, or a directory containing it as `hf_ckpt/`.

## `eval_config.json`

Looked up in the checkpoint directory and up to four parents. It records what the model was
trained with; inference reads it instead of asking for flags.

```json
{
  "version": 1,
  "common": {"pool_enable": true, "pool_spatial": 2, "pool_mode": "avg", "pool_stage": "post_vit",
             "think_wrapper": "masked", "posxy_axis_bins": 100,
             "camera_pixels": {"panorama": [196608, 307200]}},
  "tasks": {
    "vlnce": {
      "num_history_frames": 64, "predict_horizon": 10, "video_fps": 10,
      "slowfast_tiers": [...], "prompt_style": "unified_traj_embod", "timestamp_relative": true,
      "native_resize_per_frame": true, "native_max_pixels_per_frame": 122880,
      "action_tokenizer": {"method": "rvq", "bundle_path": "action_tokenizer/vlnce"},
      "embodiment": {"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88,
                     "max_lin_vel_mps": 1.52, "max_ang_vel_radps": 3.142}
    },
    "trackvla": {"...": "same keys"}
  }
}
```

`tasks` is keyed by task: `vlnce` for `--task vlnce` (instruction and object-goal
navigation), `trackvla` for `--task tracking`. A task entry overrides `common` key by key.

| key | meaning |
|---|---|
| `video_fps` | frame rate of the input and time base of the output: waypoints are `1 / video_fps` s apart |
| `num_history_frames`, `slowfast_tiers` | history window; SlowFast checkpoints keep the whole episode at several rates |
| `predict_horizon` | waypoints per prediction |
| `native_resize_per_frame`, `native_max_pixels_per_frame` | each frame keeps its aspect ratio under a pixel budget; without it frames are resized to `video_size` |
| `camera_pixels` | pixel range per wide camera model, see [CAMERAS.md](CAMERAS.md) |
| `pool_*` | spatial pooling of vision tokens |
| `prompt_style`, `timestamp_relative`, `think_wrapper` | prompt layout the checkpoint was trained with |
| `posxy_axis_bins`, `pointing_format` | encoding of the pointing prefix |
| `action_tokenizer.bundle_path` | RVQ bundle; a relative path is taken from the directory of `eval_config.json` |
| `embodiment` | default robot body |

Without the file, built-in defaults apply (16 history frames, 224x320, no pooling) and will
not match a trained checkpoint.

## Action tokenizer

The model emits one `<act_l{level}_{code}>` token per RVQ level. The bundle's codebooks turn
the codes into `H` waypoints. It is found, in order: `--action_tokenizer`, the task's
`action_tokenizer.bundle_path`, another task's, `<checkpoint>/action_tokenizer/<task>`,
`<checkpoint>/action_tokenizer`.

## Robot body

```json
{"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88,
 "max_lin_vel_mps": 1.52, "max_ang_vel_radps": 3.142}
```

Prior-normalized checkpoints (bundle `representation: prior_se2_diff`) emit trajectories
normalized by the robot's speed limits. The body is stated in the prompt and the same two
limits scale the decoded waypoints, so it must describe the robot actually driven and lie
within what the checkpoint was trained on:

- bundle `prior.kind: source_spec` -- the limits must equal the bundle's `prior.default`;
- bundle `prior.kind: episode_max` -- each limit must lie within the bundle's trained range
  (1st to 99th percentile, 5 % margin).

The body comes from, in order: the episode (`NavAgent.reset(embodiment=)`, the WebSocket
`reset`), `--embodiment`, the checkpoint's `eval_config.json`. A body the checkpoint was not
trained for is an error, at start-up for the default one.

## `lightnav-serve`

| flag | env | default | meaning |
|---|---|---|---|
| `--model_path` | | required | checkpoint directory |
| `--task` | `TASK` | `vlnce` | `vlnce` or `tracking` |
| `--action_tokenizer` | | from the checkpoint | RVQ bundle directory |
| `--embodiment` | | from the checkpoint | default robot body: inline JSON or a `.json` path |
| `--camera_pixels` | | from the checkpoint | per-camera pixel ranges, JSON |
| `--backend` | | `vllm_local` | `vllm_local` or `hf` |
| `--device` | | `cuda` | torch device (`hf`) |
| `--gpu_memory_utilization` | | `0.85` | vLLM GPU memory fraction |
| `--max_model_len` | | auto | vLLM context length; panorama and multiview input needs about 4096 |
| `--quantization` | `VLLM_QUANT` | none (bf16) | `fp8_llm_only`: fp8 language model, bf16 vision tower |
| `--vit_cache_entries` | `VLN_VIT_CACHE_ENTRIES` | auto | ViT cache capacity per session; affects speed only |
| `--max_batch_size` | `MAX_BATCH_SIZE` | `8` | sessions decoded together; `1` is strictly serial |
| `--max_wait_ms` | `MAX_WAIT_MS` | `8` | longest wait to fill a batch (a lone request waits 2 ms) |
| `--num_history_frames`, `--pool_spatial` | | from the checkpoint | overrides; normally unset |
| `--max_new_tokens` | | `64` | per-step decode cap; generation normally ends at `eos` well before it |
| `--host`, `--port` | `HOST`, `PORT` | `0.0.0.0`, `8050` | bind address |
| `--ready_file` | | none | touched once the port is bound, removed on shutdown |
| `--no_warmup` | | off | skip the warm-up inference before binding |

`scripts/start_servers.sh` starts several servers (N GPUs x K per GPU) and reads
`MODEL_PATH`, `TASK`, `ACTION_TOKENIZER`, `EMBODIMENT`, `CAMERA_PIXELS`, `MAX_MODEL_LEN`,
`BACKEND`, `GPU_MEM_UTIL`, `MAX_BATCH_SIZE`; its header lists the rest.

## `lightnav-predict` and `lightnav-ws-client`

| flag | tool | meaning |
|---|---|---|
| `--video` / `--frames` | both | a video file, or a directory of frames (for a multiview camera: one sub-directory per camera, in rig order) |
| `--fps` | both | rate a video is subsampled to; default: the checkpoint's `video_fps` |
| `--instruction` | both | navigation instruction or target description |
| `--embodiment` | both | robot body for the episode |
| `--camera` | both | `pinhole`, `fisheye`, `panorama`, or a multiview rig as JSON |
| `--model_path`, `--task`, `--backend`, `--action_tokenizer`, `--camera_pixels`, `--gpu_memory_utilization`, `--max_model_len` | predict | as for the server |
| `--predict_every N` | predict | also predict after every N frames |
| `--server` | ws-client | server URL, default `ws://localhost:8050` |

## Engine environment variables

| variable | default | meaning |
|---|---|---|
| `VLN_KV_CACHE_GIB` | auto | vLLM KV cache size; scales with `max_num_seqs`, at least 2 GiB |
| `VLN_VLLM_ENFORCE_EAGER` | `0` | `1` skips CUDA graph capture: faster start, slower steps |
| `LIGHTNAV_ATTN` | `sdpa` | attention kernel of the `hf` backend, e.g. `flash_attention_2` |
| `VLN_EVAL_TEMPERATURE`, `VLN_EVAL_TOP_P`, `VLN_EVAL_TOP_K` | greedy | sampling; reported numbers use greedy decoding |

## GPU memory

A 4B checkpoint takes about 10 GB of weights in bf16 plus the KV cache and CUDA graphs. The
engine sets the KV cache size explicitly, so `--gpu_memory_utilization` is only the ceiling
vLLM checks against free memory at start: lower it when the GPU is shared, and raise
`VLN_KV_CACHE_GIB` for a larger cache.
