# Deployment

The model runs on a GPU host as a WebSocket server; the robot streams camera frames and
receives waypoints. The wire format is in [PROTOCOL.md](PROTOCOL.md), every flag in
[CONFIGURATION.md](CONFIGURATION.md).

## Start the server

```bash
# instruction / object-goal navigation
lightnav-serve --model_path /path/to/checkpoint --task vlnce --port 8050

# following a person
lightnav-serve --model_path /path/to/checkpoint --task tracking --port 8050

# several servers: NUM_GPUS x SERVERS_PER_GPU, on consecutive ports
MODEL_PATH=/path/to/checkpoint TASK=vlnce NUM_GPUS=2 bash scripts/start_servers.sh
```

The server runs one warm-up inference, then binds the port and logs `READY`
(`--ready_file` gives launchers a file to wait for). `SIGTERM` shuts it down cleanly.

`--embodiment` sets the robot body used when a client reports none. Start-up fails if that
default body is not one the checkpoint was trained for. Panorama and multiview input needs
`--max_model_len 4096`.

## Robot client loop

1. `login` once per connection. The reply carries `waypoint_dt_s`: send one frame per
   `waypoint_dt_s` seconds (0.1 s for a 10 Hz checkpoint).
2. `reset` at every episode start, with the robot's `embodiment` and `camera`. A rejected
   body or camera returns `rc` 400 and the episode does not start.
3. Every tick: send `next` with the frame and the instruction. A `next` with an empty
   instruction only buffers the frame.
4. Read `actions.actions`, the `(H, 3)` waypoints `[forward_m, lateral_m, yaw_rad]` in the
   robot frame of the frame just sent, `waypoint_dt_s` apart. `stop: true` means the model
   chose to stop: halt and end the episode.

Waypoints to velocity: rows are cumulative poses, so the first row over one interval is

```text
v = forward_m / waypoint_dt_s        w = yaw_rad / waypoint_dt_s
```

and later rows are a look-ahead a tracking controller can follow. Re-planning every frame
uses row 0 only; executing a few rows open-loop between predictions (the Habitat evaluation
runs three) tolerates a slower server. Convert consecutive rows into per-step motions with
`lightnav.traj_vocab.diff_from_abs`. Clip to the platform's limits, and keep them consistent
with the `embodiment` sent: the decoded distances scale with its speed limits.

On an error (`rc` 400 or 500) keep the connection, and stop the robot or reuse the last
command. Configure the client's WebSocket library for large messages; many default to 1 MiB.

`lightnav-ws-client` replays a video or a frame directory through the same loop and is the
quickest check of a server from the robot's network:

```bash
lightnav-ws-client --server ws://gpu-host:8050 --video clip.mp4 \
    --instruction "walk down the hallway and stop at the door" \
    --embodiment '{"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88,
                   "max_lin_vel_mps": 1.52, "max_ang_vel_radps": 3.142}'
```

## Notes

- **Sessions** live and die with the connection; after a reconnect the history is empty.
  Keep one outstanding request per connection.
- **Several robots per GPU.** Sessions are batched; set `--max_batch_size` to the number of
  concurrent robots.
- **Pointing** pixels refer to the image the client sent (`pointing.frame_size`), or to the
  stitched canvas for a multiview camera.
- **Quantization.** `--quantization fp8_llm_only` stores the language model in fp8 and keeps
  the vision tower in bf16, for memory- or bandwidth-limited GPUs.

## In-process use

Without a server, `NavAgent` is the same pipeline as a Python object:

```python
from lightnav.agent import build_agent

agent = build_agent("/path/to/checkpoint", task="vlnce", backend="vllm_local")
agent.reset("walk down the hallway and stop at the door", embodiment=body, camera="pinhole")
agent.observe(frame)                  # HWC uint8 RGB, once per 1 / video_fps seconds
pred = agent.predict()                # pred.waypoints (H, 3), pred.is_stop, pred.apos_xy, ...
```
