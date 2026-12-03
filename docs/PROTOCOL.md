# WebSocket protocol

`lightnav-serve` speaks JSON over WebSocket: one text message per request, exactly one
response per request. The reference client is `lightnav-ws-client`
(`src/lightnav/cli/ws_client.py`); `evt_bench/trackvla_client_agent.py` speaks the same
protocol. Requests may be up to 64 MiB.

A LightNav-0 client works unchanged: `embodiment`, `camera`, `images` and the new response
fields are additions.

## Session model

- One connection is one session: a frame buffer (the last `num_history_frames` frames, or
  the whole episode for SlowFast checkpoints), the robot body and camera of the current
  episode, and a ViT cache. Nothing persists across connections; `clientId` is log metadata.
- `reset` starts an episode: it clears the buffer and fixes the body and the camera. Send
  it at every episode boundary.
- Send frames at the checkpoint's frame rate, `1 / waypoint_dt_s` (reported by `login`).
- Concurrent sessions are micro-batched onto one engine.

## Requests

```json
{"action": "login", "data": {"clientId": "robot-1"}}
{"action": "reset", "data": {"embodiment": {...}, "camera": "panorama"}}
{"action": "next",  "data": {"seq": 17, "image": "<base64 JPEG>", "instruction": "walk to the door"}}
```

| field | in | meaning |
|---|---|---|
| `clientId` | `login` | optional string |
| `embodiment` | `reset`, `next` | optional robot body, see below |
| `camera` | `reset`, `next` | optional camera, see below |
| `seq` | `next` | integer, echoed back |
| `image` | `next` | base64 JPEG or PNG at the camera's native resolution |
| `images` | `next` | multiview cameras only, instead of `image`: one base64 image per camera, in rig order |
| `instruction` | `next` | the full instruction, on every step. Empty or `null`: the frame is buffered and acknowledged, the model is not run |

`data` may be omitted for `reset`.

### Robot body and camera

Both hold for one episode. Give them in `reset`, or in the `next` that carries the episode's
first frame. Repeating the same values on later steps is allowed; changing them once the
episode has frames is an error (`rc` 400) -- send `reset` first. A `reset` without them
returns to the server defaults.

`embodiment` describes the robot being driven:

```json
{"base_type": "point_turn", "radius_m": 0.18, "height_m": 0.88,
 "max_lin_vel_mps": 1.52, "max_ang_vel_radps": 3.142}
```

All five keys are required. Prior-normalized checkpoints state this body in the prompt and
scale the decoded trajectory by the two speed limits, so the limits must be ones the
checkpoint was trained with: a body outside that range is rejected. Checkpoints without the
body prompt ignore the field. Default: the server's `--embodiment`, else the checkpoint's
own body.

`camera` is a model name -- `pinhole` (default), `fisheye`, `panorama` -- or, for N
identical calibrated pinhole cameras, the rig:

```json
{"model": "multiview", "hfov_deg": 110, "yaws_deg": [0, 90, 180, -90],
 "radius_m": 0.10, "height_m": 0.88, "pitch_deg": 0}
```

The server stitches the N images of each step into one canvas. Camera models, rig keys and
pixel budgets are described in [CAMERAS.md](CAMERAS.md). Wide cameras need a checkpoint
with per-frame native sizing.

A rejected body or camera leaves the session without an episode: every `next` returns `rc`
400 until a `reset` succeeds.

## Responses

```json
{"action": "login", "data": {"rc": 0, "msg": "ok", "task": "vlnce", "horizon": 10, "waypoint_dt_s": 0.1}}
{"action": "reset", "data": {"rc": 0, "msg": "ok"}}
{"action": "next",  "data": {"rc": 0, "seq": 17, "msg": "image received"}}
```

The last one answers a `next` without an instruction. A prediction:

```json
{
  "action": "next",
  "data": {
    "rc": 0,
    "seq": 17,
    "actions": {"step": 12, "actions": [[0.14, 0.0, 0.02], [0.29, 0.01, 0.05], "... H rows"]},
    "waypoint_dt_s": 0.1,
    "stop": false,
    "visible": null,
    "latency_ms": 143.2,
    "timings_ms": {"batch_size": 1.0, "queue_wait_ms": 0.4, "vit_ms": 61.0, "llm_ms": 70.1},
    "raw_text": "<apos><pos_50><pos_71><opos><novis><act_l0_186><act_l1_12><act_l2_97>",
    "pointing": {"...": "see below"}
  }
}
```

| field | meaning |
|---|---|
| `actions.actions` | `H` waypoints `[forward_m, lateral_m, yaw_rad]`, see *Waypoints* |
| `actions.step` | frames in the session buffer, this one included |
| `waypoint_dt_s` | seconds between consecutive waypoints (`1 / video_fps` of the checkpoint) |
| `stop` | the model chose the stop action; the waypoints are all zero |
| `visible` | whether the target is in view, from the `opos` channel (`null` when the output has none) |
| `latency_ms` | server time for this request, queueing included |
| `timings_ms` | stage timings; informational, may change |
| `raw_text` | the model output, cut to 256 characters |
| `pointing` | only when the output carries a pointing prefix |

### Waypoints

Each row is a pose in the robot frame at the current frame: `forward_m`, `lateral_m`
(+ left), `yaw_rad` (+ counter-clockwise). Rows are cumulative along the chunk and
`waypoint_dt_s` apart, so row 0 is where the robot should be one frame interval from now.

### Pointing

Where the model points, as pixels in the image it saw: the image the client sent, or the
stitched canvas for a multiview camera (`frame_size` tells which size).

```json
{"mode": "posxy", "frame_size": [640, 480],
 "apos_id": null, "opos_id": null,
 "apos_px": [323.52, 343.44], "apos_clamped": false, "apos_state": "point",
 "opos_px": null, "opos_clamped": false, "opos_state": "not_visible"}
```

| field | meaning |
|---|---|
| `mode` | `grid` (one `<apos_K>` / `<opos_K>` token over a 48x27 cell grid) or `posxy` (x / y axis tokens, or text coordinates) |
| `frame_size` | `[width, height]` the pixels refer to |
| `apos_px`, `opos_px` | `[u, v]` of the affordance point (where to go) and the target object, or `null` |
| `apos_state` | `point`, `rot_left`, `rot_right`, `stop`, `wait`, or `none` (channel absent) |
| `opos_state` | `point`, `not_visible`, or `none` |
| `*_clamped` | the point sits on the frame's edge cell: at that edge or beyond it |
| `apos_id`, `opos_id` | the grid token id or directive id (1297 left, 1298 right, 1299 stop, 1300 wait), else `null` |

`apos_state` is the model's stated intent; `stop` reports the decoded action and is the
field to act on.

## Errors

```json
{"action": "next", "data": {"rc": 400, "seq": 17, "msg": "expected 4 camera frames, got 3"}}
```

| rc | when |
|---|---|
| 400 | the request is wrong: malformed JSON or fields, a rejected body or camera, a frame that does not fit the episode's camera |
| 500 | the server failed, including a model output that is not a well-formed action |

`seq` is present when it was parsed. `action` echoes the request's action, or `"error"`
when there was none. The connection stays open after an error and the failed request leaves
no frame in the buffer, except for `rc` 500 on `next`, whose frame was already buffered.

## Minimal client

```python
import base64, json
from websockets.sync.client import connect

with connect("ws://localhost:8050", max_size=64 * 1024 * 1024) as ws:
    def call(action, data):
        ws.send(json.dumps({"action": action, "data": data}))
        return json.loads(ws.recv())["data"]

    dt = call("login", {"clientId": "demo"})["waypoint_dt_s"]
    assert call("reset", {})["rc"] == 0
    for seq, jpeg_bytes in enumerate(frames):  # one frame every dt seconds
        data = call("next", {"seq": seq, "image": base64.b64encode(jpeg_bytes).decode(),
                             "instruction": "walk down the hallway and stop at the door"})
        if data["rc"] == 0 and not data["stop"]:
            forward, lateral, yaw = data["actions"]["actions"][0]
```
