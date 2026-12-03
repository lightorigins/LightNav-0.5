"""Prompt expansion: placeholder ranges of the video items."""

import pytest

from vllm_lightnav.processing import video_placeholders

S, V, E = 100, 101, 102


def test_video_placeholders():
    tokens = [7, S, V, V, E, 8, S, V, E, S, V, V, E, 9]
    first, second = video_placeholders(tokens, [2, 1], S, E, V)
    assert (first.item_idx, first.start_idx, first.tokens) == (0, 1, tokens[1:9])
    assert first.is_embed.tolist() == [t == V for t in tokens[1:9]]
    assert (second.item_idx, second.start_idx, second.tokens) == (1, 9, tokens[9:13])


def test_video_placeholders_counts_frames():
    with pytest.raises(ValueError):
        video_placeholders([S, V, E], [2], S, E, V)
