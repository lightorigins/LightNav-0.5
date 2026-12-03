"""The prompt text, byte for byte as lightnav renders it. Do not reword."""

from typing import Any

from vllm_lightnav.config import LightNavConfig

PROMPT_STYLES = {
    "unified_traj": (
        "You are a mobile robot. You are given visual observations over time, "
        "ordered from earliest to most recent: {videos}. "
        "Your assigned task is: <navigation_task>{task}</navigation_task>. "
        "You may be at the beginning, middle, or end of the task. "
        "Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens. "
    ),
    "unified_traj_embod": (
        "You are a mobile robot. You are given visual observations over time, "
        "ordered from earliest to most recent: {videos}. "
        "Your assigned task is: <navigation_task>{task}</navigation_task>. "
        "You may be at the beginning, middle, or end of the task. "
        "{embodiment}"
        "Predict your future trajectory as a sequence of coarse-to-fine trajectory tokens. "
    ),
}

VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
# Qwen3.5's chat template renders an empty think block before the answer; lightnav puts it
# in the generation prompt.
GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def render_embodiment(e: dict[str, Any]) -> str:
    """The body sentence (trailing space included)."""
    return (
        f"Your body: a {e['base_type']} robot, radius {float(e['radius_m']):.2f} m, "
        f"height {float(e['height_m']):.2f} m, max speed {float(e['max_lin_vel_mps']):.2f} m/s, "
        f"max yaw rate {float(e['max_ang_vel_radps']):.2f} rad/s. Trajectory tokens are normalized by these limits. "
    )


def user_message(
    config: LightNavConfig, instruction: str, num_videos: int, embodiment: dict[str, Any] | None = None
) -> str:
    """The user turn with one ``<video>`` marker per segment."""
    template = PROMPT_STYLES[config.prompt_style]
    body = ""
    if "{embodiment}" in template:
        body = render_embodiment(embodiment or config.embodiment)
    return template.format(
        task=instruction,
        videos=" ".join(["<video>"] * num_videos),
        embodiment=body,
    )


def render_prompt(tokenizer, message: str) -> str:
    """Chat-formatted prompt text, videos as ``<|vision_start|><|video_pad|><|vision_end|>``.

    lightnav's processor splits the message at each ``<video>``, strips every text piece
    and drops the empty ones, so the separators between videos and the spaces around them
    are not in the prompt.
    """
    content = []
    for i, piece in enumerate(message.split("<video>")):
        if i:
            content.append({"type": "video"})
        if piece.strip():
            content.append({"type": "text", "text": piece.strip()})
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False)
    return text + GENERATION_PROMPT
