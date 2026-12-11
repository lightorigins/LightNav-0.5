# Evaluating on IndoorUAV-VLN (ground model, fixed altitude)

[IndoorUAV](https://github.com/valyentinee/IndoorUAV-Agent) (AAAI 2026) scores a drone that
follows a long instruction through HM3D, MP3D, Gibson and Replica scenes. LightNav-0.5 is a
ground navigation model: it has no vertical output and has never seen drone data. The
"zero-shot" rows of the report's aerial figure fly it on IndoorUAV-VLN at a fixed altitude,
and this page is that protocol. `indooruav/` holds the client and the scorer, and
`scripts/eval_indooruav.sh` runs both.

```
indooruav_level_eval.py (py3.9, habitat-sim)  --ws://localhost:PORT-->  lightnav-serve (py3.11, GPU)
   renders the pose (640x360 JPEG)                                     --task vlnce
   10 waypoints [fwd, lat, yaw] -> pose 1 s ahead, same altitude
score_indooruav.py -> SR / OSR / NE / nDTW as eval_metric/vln_metric.py
```

## Protocol

Upstream's online VLN evaluation (`online_eval/vln_eval/`, commit 4626bbe) drives its pi0
policy through three file-watching processes. The client here runs the same loop in one
process, for a LightNav server instead of pi0:

| | Upstream (pi0) | Here (LightNav, ground model) |
| :--- | :--- | :--- |
| Routes | `test_seen` / `test_unseen` | the 1,030 rows of `test_seen.csv` / `test_unseen.csv` |
| Start, goal | first and last posture of `posture.json` | same |
| Instruction | sub-instructions, one at a time (IndoorUAV-Agent) or the whole sentence (the paper's pi0 baseline) | the route's whole `instruction.json` sentence, at every decision |
| Observation | habitat-sim camera at the pose, level, HFOV 90 | same, rendered at 1280x720 and box-downscaled to 640x360 (the screenshot size); pinhole camera |
| One decision | pi0 predicts 10 absolute poses; the 10th is flown | the model predicts 10 waypoints `[forward_m, lateral_m, yaw_rad]` over 1 s, body frame of the decision pose; the 10th is flown with up = 0 |
| Motion | teleport, no physics, no collision | same |
| History | -- | the 9 poses before the 10th are rendered and sent as history-only frames (`instruction: null`), so the model sees frames 0.1 s apart as in training (`--history none` turns this off) |
| End | the new pose within 0.2 m and 15 deg of the pose it was asked at (holding still) finishes the instruction; after 60 decisions the episode ends | same rule (a STOP is holding still); 60 decisions |
| Success | final position within 2 m (3-D) of the last posture, STOP not required | same |

**Altitude.** The drone keeps the height of the route's first posture for the whole route; the
model only chooses forward, lateral and yaw. A route whose goal is 2 m or more above or below
its start therefore cannot succeed: about 38% of either split. `score_indooruav.py` reports
the groups separately (`level`: the route's height varies by less than 5 cm; `goal_dz_lt_2m`;
`goal_dz_ge_2m`).

**Two averages.** Upstream's `eval_metric/vln_metric.py` averages only the routes whose
`termination_reason` is `no_more_instructions`, that is, the routes where the model held still
on the last instruction. Routes that used up the 60 decisions are left out of every average.
The scorer prints this `official` figure and the figure over `all` routes, which scores a route
that ran out of decisions where it ended. LightNav stops on almost every route, so the two
are close; a policy that rarely stops (SimpleVLN, for example) gets a much higher `official`
number from far fewer routes, and the report used `all` for it.

**Not carried over.** Upstream's controller also ends an episode as `success` when the drone is
within 0.1 m and 45 deg of the goal. Such routes are then dropped by `vln_metric.py` because
their reason is not `no_more_instructions`. The client never ends a route that way, so the
success is scored like any other.

**Robot body.** The server's default body is used unless `CLIENT_EMBODIMENT` (or the client's
`--embodiment`) sends one with every `reset`. The body's speed limits scale the decoded
waypoints, so they set how far one decision can fly; state them with any number you report.

## 1. Data and environments

Download the IndoorUAV dataset from ModelScope
([`valyentine/Indoor_UAV`](https://modelscope.cn/datasets/valyentine/Indoor_UAV)). The client
needs, under one root (`INDOORUAV_DATA`), in any of the layouts below:

- `test_seen.csv`, `test_unseen.csv` (at the root, or under `sample/meta/`)
- `without_screenshot.zip` (at the root or under `full/`), or its extracted `without_screenshot/`
  folder: every route's `posture.json` and `instruction.json`
- `scene_datasets/{hm3d,mp3d,gibson,replica}` (at the root or under `full/`; `SCENE_ROOT`
  overrides). Scene files are located as upstream's `utils.get_glb_path` does.

The client runs in a habitat-sim environment (habitat-sim 0.3.x, Python >= 3.9), which also
needs:

```bash
pip install websocket-client fastdtw numpy-quaternion
```

The model server runs in this repository's Python 3.11 environment (see
[GETTING_STARTED.md](GETTING_STARTED.md)).

## 2. Run

```bash
MODEL_PATH=checkpoints/LightNav-0.5 \
INDOORUAV_DATA=/data/Indoor_UAV \
HABITAT_PYTHON=$HOME/miniconda3/envs/habitat/bin/python \
NUM_GPUS=4 \
bash scripts/eval_indooruav.sh
```

`scripts/eval_indooruav.sh` starts the servers with `scripts/start_servers.sh`, runs `SHARDS`
client processes per split (whole scenes per shard; shard `i` talks to server
`i % servers` and renders on its GPU), then scores each split into
`OUTPUT_ROOT/<split>/metrics.json` and `OUTPUT_ROOT/<split>_metrics.txt`. Finished routes are
skipped when the script is rerun with the same `OUTPUT_ROOT`. To spread one evaluation over
several machines, give each one the same `OUTPUT_ROOT` and `SHARDS` and its own
`SHARD_START` / `SHARD_END`, then score once. `LIMIT=3` runs three routes per shard as a smoke
test. The header of the script lists every knob.

Single pieces, by hand:

```bash
lightnav-serve --task vlnce --model_path checkpoints/LightNav-0.5 --port 8050   # wait for READY
python indooruav/indooruav_level_eval.py --data-root /data/Indoor_UAV --split unseen \
    --server ws://localhost:8050 --out runs/indooruav/unseen
python indooruav/score_indooruav.py --data-root /data/Indoor_UAV --runs runs/indooruav/unseen --split unseen
```

The trajectory files use upstream's format (`episode_key`, `trajectory` as
`[p0, p1, p2, yaw_rad]`, `termination_reason`), so upstream's `vln_metric.py` reads them too
once its hard-coded `trajectories_dir` and posture root are pointed at them.

## 3. Expected numbers

`scripts/eval_indooruav.sh` with its defaults (`HISTORY=all`, the server's default body, 1,030
routes per split), the released checkpoint
[`LightOriginsHQ/LightNav-0.5`](https://huggingface.co/LightOriginsHQ/LightNav-0.5) at revision
`2f5524f492214654855180ee17fdc7bd86ec6180` (default body: point-turn, 1.52 m/s, 3.142 rad/s),
one L20 per server:

| Split | Average | Routes | NE (m) | SR | OSR | nDTW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| test_unseen | official | 884 | 4.79 | 34.4 | 45.6 | 28.5 |
| test_unseen | all | 1,030 | 5.05 | 29.6 | 39.7 | 26.2 |
| test_seen | official | 871 | 4.54 | 37.4 | 48.8 | 29.7 |
| test_seen | all | 1,030 | 4.91 | 31.7 | 41.8 | 27.3 |

SR by route height (all routes), unseen / seen: `level` 51.4 / 46.8 (72 / 77 routes),
`goal_dz_lt_2m` 47.7 / 52.6, `goal_dz_ge_2m` 0.0 / 0.0.

With this body a decision flies at most about 1.5 m, so 146 unseen and 159 seen routes use up
the 60 decisions; they are left out of the official average, which is why it sits well above
the all-routes one. The report's zero-shot rows come from an internal checkpoint with a faster
default body (2.0 m/s); this script reproduces them within about 1.5 SR points (unseen all
28.7 and seen all 27.5 here, against 27.3 and 28.6 in the report).

## Frames and conventions

An IndoorUAV posture is `[p0, p1, p2, a_deg]`: `p2` is the height, and flying forward moves
along `(sin a, -cos a)` in the `(p0, p1)` plane, so `a` grows when the drone turns right. In
habitat-sim's world frame (y up, the camera looks down -z) the same pose is `x = p0`,
`y = p2`, `z = p1`, rotated by `-radians(a)` about +y. LightNav waypoints are in the body frame
at the decision pose: +forward, +lateral = left, +yaw = counter-clockwise (left). Both
conventions are checked against IndoorUAV's own data in `tests/test_indooruav.py`.
