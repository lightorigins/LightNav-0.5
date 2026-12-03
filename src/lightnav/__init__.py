"""lightnav: standalone inference for trajectory-token vision-language navigation models.

Given a checkpoint and its RVQ action tokenizer, turn (video frames + instruction) into
trajectory tokens and decode them into an ``(H, 3)`` waypoint chunk in the robot-local frame
``[forward_m, lateral_m, yaw_rad]``. See :mod:`lightnav.agent`.

Backends: ``hf`` (transformers ``generate``) and ``vllm_local`` (in-process vLLM).
"""

__version__ = "0.1.0"
