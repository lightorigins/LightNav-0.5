"""Shard selection of the Habitat server (pure function; habitat itself is not needed)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "habitat_server") not in sys.path:
    sys.path.insert(0, str(ROOT / "habitat_server"))

from lightnav_habitat.vlnce import shard_episodes  # noqa: E402


def _episodes():
    # Scene-sorted, as the env passes them: 5 episodes in scene a, 3 in b, 4 in c.
    return [SimpleNamespace(scene_id=s, episode_id=i) for s, n in (("a", 5), ("b", 3), ("c", 4)) for i in range(n)]


def _keys(episodes):
    return [f"{ep.scene_id}{ep.episode_id}" for ep in episodes]


def test_stride_with_rotated_scene_order():
    episodes = _episodes()
    assert _keys(shard_episodes(episodes, 0, 4)) == ["a0", "a4", "c0"]
    assert _keys(shard_episodes(episodes, 1, 4)) == ["b0", "c1", "a1"]
    assert _keys(shard_episodes(episodes, 2, 4)) == ["c2", "a2", "b1"]
    # Rotation offset wraps: 3 % 3 scenes == 0.
    assert _keys(shard_episodes(episodes, 3, 4)) == ["a3", "b2", "c3"]


def test_shards_partition_the_split():
    episodes = _episodes()
    served = [key for i in range(5) for key in _keys(shard_episodes(episodes, i, 5))]
    assert sorted(served) == sorted(_keys(episodes))
