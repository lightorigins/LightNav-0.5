import pytest

from vllm_lightnav.slowfast import max_segment_frames, slowfast_segments, validate_slowfast_tiers

# lightnav's DEFAULT_SLOWFAST_TIERS_SPAN (src/lightnav/slowfast.py).
TIERS = validate_slowfast_tiers(
    [
        {"name": "current", "age_lo": 0, "age_hi": 1, "mode": "dense", "pool_spatial": 1},
        {"name": "fast", "age_lo": 2, "age_hi": 17, "mode": "dense", "pool_spatial": 2},
        {"name": "mid", "age_lo": 18, "age_hi": 89, "mode": "burst", "pair_stride": 6, "pool_spatial": 2},
        {"name": "long", "age_lo": 90, "age_hi": 1000000, "mode": "span", "num_pairs": 14, "pool_spatial": 4},
        {"name": "anchor", "age_lo": 0, "age_hi": 0, "mode": "anchor", "num_frames": 2, "pool_spatial": 4},
    ]
)


def segments(n):
    return [(s["frame_ids"], s["pool_spatial"]) for s in slowfast_segments(n - 1, n, TIERS)]


def test_segments_early_in_episode():
    # lightnav's slowfast_segments at the 12th frame of an episode.
    assert segments(12) == [(list(range(10)), 2), ([10, 11], 1)]


def test_segments_with_all_tiers():
    # lightnav's slowfast_segments at the 120th frame.
    span = [2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29]
    mid = [34, 35, 40, 41, 46, 47, 52, 53, 58, 59, 64, 65, 70, 71, 76, 77, 82, 83, 88, 89, 94, 95, 100, 101]
    assert segments(120) == [
        ([0, 1], 4),
        (span, 4),
        (mid, 2),
        (list(range(102, 118)), 2),
        ([118, 119], 1),
    ]


@pytest.mark.parametrize("name,frames", [("current", 2), ("fast", 16), ("mid", 24), ("long", 28), ("anchor", 2)])
def test_max_segment_frames(name, frames):
    (tier,) = [t for t in TIERS if t["name"] == name]
    assert max_segment_frames(tier) == frames


def test_segments_never_exceed_tier_bound():
    bound = {t["name"]: max_segment_frames(t) for t in TIERS}
    for n in range(1, 400, 7):
        for s in slowfast_segments(n - 1, n, TIERS):
            assert len(s["frame_ids"]) <= bound[TIERS[s["tier"]]["name"]]
