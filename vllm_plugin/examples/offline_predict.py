"""Offline LightNav prediction: a camera video and an instruction in, waypoints out.

    python examples/offline_predict.py --model_path checkpoints/LightNav-0.5 --video clip.mp4 \\
        --instruction "Walk past the kitchen, turn right into the living room and stop by the red chair."

The video is the robot's forward camera from the start of the episode, and the prediction
is for its last frame. Frames are resampled to the checkpoint's ``video_fps``. The answer
is decoded into ``predict_horizon`` waypoints ``[forward m, left m, yaw rad]`` in the
current robot frame, ``1 / video_fps`` s apart.
"""

import argparse
import time

import cv2
import numpy as np

from vllm import LLM

from vllm_lightnav.actions import decode_prediction
from vllm_lightnav.config import load_config
from vllm_lightnav.inputs import build_request, engine_kwargs
from vllm_lightnav.sampling import sampling_params


def read_video(path: str, fps: float) -> np.ndarray:
    """``(T, H, W, 3)`` uint8 RGB at ``fps``: the source frame nearest each tick."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames or src_fps <= 0:
        raise ValueError(f"{path}: decoded {len(frames)} frames at fps {src_fps}")
    n = int((len(frames) - 1) * fps / src_fps) + 1
    idx = np.minimum(np.round(np.arange(n) * src_fps / fps).astype(int), len(frames) - 1)
    return np.stack([frames[i] for i in idx])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_path", required=True, help="checkpoint directory or Hub repo")
    p.add_argument("--video", required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    args = p.parse_args()

    config = load_config(args.model_path)
    frames = read_video(args.video, config.video_fps)
    llm = LLM(
        model=args.model_path,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        **engine_kwargs(config),
    )
    start = time.perf_counter()
    request = build_request(frames, args.instruction, config, llm.get_tokenizer())
    out = llm.generate(request, sampling_params())[0]
    pred = decode_prediction(out.outputs[0].text, config)
    latency_ms = (time.perf_counter() - start) * 1000

    # The same report as lightnav-predict.
    print(f"[frame {len(frames):>4}] {latency_ms:6.1f} ms  stop={pred.is_stop}  raw={pred.text.strip()}")
    print(f"\nwaypoints (H, 3): forward_m, lateral_m (+left), yaw_rad (+ccw); {1.0 / config.video_fps:g} s apart")
    with np.printoptions(precision=4, suppress=True):
        print(pred.waypoints)
    for name, point_id, xy in (("apos", pred.apos_id, pred.apos_xy), ("opos", pred.opos_id, pred.opos_xy)):
        if point_id is not None or xy is not None:
            print(f"{name}: id={point_id} xy(0..999)={xy}")


if __name__ == "__main__":
    main()
