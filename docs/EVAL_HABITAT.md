# Habitat evaluation

Closed-loop evaluation runs as pairs of processes: a Habitat **env server** (Python 3.9
conda env, [HABITAT_SERVER.md](HABITAT_SERVER.md)) that owns the simulator and the metrics,
and a **model client** (`lightnav-eval-habitat`, this venv) that sends velocity commands
over ZMQ. `scripts/eval_habitat.sh` starts one pair per shard on the local GPUs, waits for
the servers, runs the clients and merges the shards.

## Benchmarks

| `BENCH` | benchmark | split | episodes | success radius | navmesh |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `r2r` | R2R-CE | val_unseen | 1,839 | 3.0 m | re-baked |
| `rxr` | RxR-CE (en-US + en-IN) | val_unseen | 3,669 | 3.0 m | re-baked |
| `objn` | HM3D ObjectNav v1 | val | 2,000 | 0.1 m to a viewpoint | shipped |
| `objn_v2` | HM3D ObjectNav v2 | val | 1,000 | 0.1 m to a viewpoint | re-baked |
| `mp3d` | MP3D ObjectNav | val | 2,195 | 0.1 m to a viewpoint | shipped |
| `ovon` | HM3D-OVON | val_unseen | 3,000 | 0.25 m | re-baked |
| `ovon_seen` | HM3D-OVON | val_seen | 3,000 | 0.25 m | re-baked |
| `ovon_syn` | HM3D-OVON | val_seen_synonyms | 3,000 | 0.25 m | re-baked |

All benchmarks use a 480x270 forward camera with a 120 degree horizontal FOV, 0.88 m above
the floor, continuous velocity control, and a 500-step budget.

"Re-baked" navmeshes are recomputed per scene at `cell_height = 0.05 m` and
`max_climb = 0.25 m`. The navmeshes shipped with the scenes use a 0.20 m cell height, which
splits floors with small steps into islands (2.7 % of RxR val_unseen is then unreachable for
every model) and offsets the HM3D-Semantics v0.2 viewpoints from the walkable surface;
HM3D ObjectNav v1 and MP3D ObjectNav are aligned with the shipped navmesh and keep it.

## Running

```bash
MODEL_PATH=checkpoints/LightNav-0.5 BENCH=r2r bash scripts/eval_habitat.sh
MODEL_PATH=... BENCH=rxr GPU_IDS="0 1" bash scripts/eval_habitat.sh
MODEL_PATH=... BENCH=ovon STACKS_PER_GPU=2 GPU_MEM_UTIL=0.45 bash scripts/eval_habitat.sh
```

The yaml configs read datasets from `data/` relative to the working directory; point
`DATA_PATH` / `SCENES_DIR` elsewhere when needed ([HABITAT_SERVER.md](HABITAT_SERVER.md)
describes the layout). Every knob is documented at the top of the script; the ones that
change results:

| variable | default | meaning |
| :--- | :--- | :--- |
| `EXEC_WAYPOINTS` | 3 | waypoints executed per inference |
| `EMBODIMENT` | checkpoint's | robot body the prompt states and the decoder scales by |
| `CAMERA` | pinhole | `fisheye`, `panorama` or `multiview` ([CAMERAS.md](CAMERAS.md)) |
| `NAVMESH_CELL_HEIGHT` | per benchmark | `""` evaluates on the shipped navmesh |
| `EPISODES` | -1 | per shard; -1 runs the whole shard |

Outputs: `OUTPUT_ROOT/shard_<i>/results.jsonl` (one record per episode, appended as it
finishes) and `trajectories.jsonl`, the merged `OUTPUT_ROOT/results.jsonl` and
`summary.json`, and per-process logs under `logs/`.

## Protocol details

- **Control.** Each waypoint is `[forward_m, lateral_m, yaw_rad]`; a step commands
  `v = forward / dt` and `w = yaw / dt` through Habitat's `velocity_control`, which clips to
  the benchmark's ranges. With `EXEC_WAYPOINTS = K` the first K waypoints of a chunk are
  executed on consecutive env steps (each as the SE(2) delta from the previous one) and
  every rendered frame enters the model's history, then the model is queried again. The
  chunk is cut early at a step too small to register as motion.
- **Stopping.** The model's stop action is a dedicated token tuple, decoded to an exact
  zero-velocity command, which `velocity_control` reads as STOP. An episode that never stops
  is truncated at the step budget and scored as a failure; `--force_stop` instead sends STOP
  as the last action of the budget.
- **Decoding** is greedy.
- **Sharding.** Episodes are sorted by scene and dealt round-robin to the shards, so every
  shard sees every scene.
- **Metrics** come from Habitat's own measures: SR, OSR, SPL, nDTW and navigation error for
  VLN-CE; SR, SPL and SoftSPL for ObjectNav.

## Running the pieces by hand

```bash
# Habitat env (conda)
HABITAT_SIM_GPU_ID=0 python -m lightnav_habitat.serve --task vlnce \
    --config habitat_server/configs/vlnce_r2r.yaml --split val_unseen \
    --navmesh-cell-height 0.05 --port 5555

# inference venv
lightnav-eval-habitat --model_path checkpoints/LightNav-0.5 \
    --server tcp://localhost:5555 --episodes 20 --output_dir output/r2r_debug --verbose
lightnav-eval-merge output/run/shard_* --output output/run
```
