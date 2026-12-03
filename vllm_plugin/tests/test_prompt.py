from vllm_lightnav.config import LightNavConfig
from vllm_lightnav.prompt import GENERATION_PROMPT, render_embodiment, render_prompt, user_message

# lightnav's default body (src/lightnav/embodiment.py).
EMBODIMENT = {
    "base_type": "point_turn",
    "max_lin_vel_mps": 1.52,
    "max_ang_vel_radps": 3.142,
    "radius_m": 0.18,
    "height_m": 0.88,
}
CONFIG = LightNavConfig(
    video_fps=10,
    slowfast_tiers=[],
    prompt_style="unified_traj_embod",
    timestamp_relative=True,
    max_pixels_per_frame=122880,
    predict_horizon=10,
    embodiment=EMBODIMENT,
    action_bundle_path=None,
    posxy_axis_bins=100,
)
INSTRUCTION = "Walk forward with the wall on your left. Stop in front of the sink."


def test_render_embodiment():
    assert render_embodiment(EMBODIMENT) == (
        "Your body: a point_turn robot, radius 0.18 m, height 0.88 m, max speed 1.52 m/s, "
        "max yaw rate 3.14 rad/s. Trajectory tokens are normalized by these limits. "
    )


def test_user_message_matches_lightnav():
    # The user turn lightnav builds for a 5-segment step.
    assert user_message(CONFIG, INSTRUCTION, 5) == (
        "You are a mobile robot. You are given visual observations over time, ordered from earliest to most "
        "recent: <video> <video> <video> <video> <video>. Your assigned task is: <navigation_task>"
        + INSTRUCTION
        + "</navigation_task>. You may be at the beginning, middle, or end of the task. Your body: a point_turn "
        "robot, radius 0.18 m, height 0.88 m, max speed 1.52 m/s, max yaw rate 3.14 rad/s. Trajectory tokens "
        "are normalized by these limits. Predict your future trajectory as a sequence of coarse-to-fine "
        "trajectory tokens. "
    )


class RecordingTokenizer:
    def apply_chat_template(self, messages, tokenize):
        self.messages = messages
        return "<chat>"


def test_render_prompt_splits_at_videos():
    tok = RecordingTokenizer()
    assert render_prompt(tok, user_message(CONFIG, INSTRUCTION, 3)) == "<chat>" + GENERATION_PROMPT
    (message,) = tok.messages
    kinds = [item["type"] for item in message["content"]]
    # The spaces between videos are dropped, and the text pieces around them stripped.
    assert kinds == ["text", "video", "video", "video", "text"]
    assert message["content"][0]["text"].endswith("most recent:")
    assert message["content"][-1]["text"].startswith(". Your assigned task")
