# Cameras

The model takes one image per time step. Which camera produced it never appears in the
prompt; the camera only decides how many pixels the image gets inside the vision tower and,
for a multi-camera rig, how the views are combined into that one image.

## Camera models

| model | input per step | notes |
| :--- | :--- | :--- |
| `pinhole` (default) | one RGB frame | any aspect ratio (16:9, 4:3, 1:1, 1:2 ...) |
| `fisheye` | one RGB frame | image circle inside a square frame, black outside the circle |
| `panorama` | one RGB frame | levelled 2:1 equirectangular image, heading at the image centre |
| `multiview` | N RGB frames | identical, precisely calibrated pinhole cameras; stitched by the framework |

A camera is fixed for an episode: pass it to `NavAgent.reset(..., camera=...)`, in the
WebSocket `reset` message, or with `--camera` on the CLIs. A frame whose size changes
mid-episode is rejected -- a camera change needs a reset.

## Pixel budgets

Checkpoints with per-frame native sizing (`native_resize_per_frame` in `eval_config.json`)
resize every frame, keeping its aspect ratio, to the multiple-of-32 size that fits a pixel
range. The default range is `(1024, native_max_pixels_per_frame)`; wide cameras carry more
of the scene and were trained with a larger range, declared per camera model:

```json
"common": {
  "camera_pixels": {"fisheye": [196608, 204800], "panorama": [196608, 307200], "multiview": [196608, 307200]}
}
```

`--camera_pixels` (or `InferenceConfig.camera_pixels`) overrides the checkpoint's value. A
camera without an entry uses the default range. Examples with the ranges above:

| camera frame | ViT input | visual tokens for the current frame pair |
| :--- | :--- | :--- |
| pinhole 480x270 | 480x256 | 120 |
| pinhole 480x360 | 384x288 | 108 |
| fisheye 480x480 | 448x448 | 196 |
| panorama 768x384 | 768x384 | 288 |
| 4-camera ring canvas | 1184x256 | 296 |

Older history frames are pooled 2x or 4x, exactly as for pinhole input.

## Multi-view rigs

Supported: N identical pinhole cameras (same resolution and horizontal FOV, square pixels,
no distortion) on a horizontal ring, with exact extrinsics.

```json
{"model": "multiview", "hfov_deg": 110, "yaws_deg": [0, 90, 180, -90],
 "radius_m": 0.10, "height_m": 0.88, "pitch_deg": 0}
```

- `yaws_deg` -- heading of each camera, in the order its frames are sent; positive = left.
- `radius_m` -- distance of every optical centre from the body's vertical axis, along the
  camera's own heading. `height_m` -- above the floor. `pitch_deg` -- shared, positive = up.
- `canvas_pixels` (optional) -- pixel budget of the stitched canvas; defaults to the upper
  end of the `multiview` pixel range.

The views are warped into an equirectangular canvas around the rig's centre: heading at the
canvas centre, azimuth increasing to the right, so a full ring puts the seam behind the
robot at the left and right edges. The canvas spans exactly the elevation band and azimuth
range the rig covers. Because the cameras are not co-located, each canvas ray is assumed to
end on the floor (within 4 m) or on a 3 m sphere; each pixel comes from the camera that sees
it closest to its image centre, cross-faded over 1.5 degrees at the seams.

Pointing outputs (`apos` / `opos`) are in canvas coordinates.

Not supported: rigs with differing cameras, fisheye rigs, and roughly calibrated rigs.

## Evaluating with a camera in Habitat

The env server renders the variant and reports it to the client, so one variable is enough:

```bash
MODEL_PATH=... BENCH=r2r CAMERA=panorama bash scripts/eval_habitat.sh
MODEL_PATH=... BENCH=r2r CAMERA=fisheye bash scripts/eval_habitat.sh
MODEL_PATH=... BENCH=r2r CAMERA=multiview bash scripts/eval_habitat.sh
```

`CAMERA` also accepts a JSON object overriding the server-side defaults (lens intrinsics,
render sizes, ring layout); see `habitat_server/lightnav_habitat/cameras.py`. For a
multi-view rig the server sends the raw views and the stitching runs on the model side,
the same code path a real robot uses.
