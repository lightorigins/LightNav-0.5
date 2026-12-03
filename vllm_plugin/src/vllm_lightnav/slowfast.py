"""SlowFast history: which past frames enter the prompt, grouped into pooled segments.

A tier set (``eval_config.json`` ``slowfast_tiers``) samples frames by *age* (0 = the
current frame, counting back in native frames):

- ``dense``:  every frame in [age_lo, age_hi]
- ``burst``:  adjacent pairs (a, a+1) every ``pair_stride`` frames from age_lo
- ``span``:   ``num_pairs`` adjacent pairs spread over [age_lo, reachable_hi], the oldest
              pair anchored to the episode start when within reach
- ``anchor``: the episode's first ``num_frames`` frames

Each tier becomes one video segment pooled by its ``pool_spatial``. The layout is
lightnav's, bit for bit: absolute frame ids, oldest segment first, dense frames win
over anchor frames, burst / span pairs that hit an anchored frame drop whole, and an odd
segment repeats its newest frame.
"""

from typing import Any


def validate_slowfast_tiers(tiers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalized copy of a tier list (``pool_mode`` and ``name`` filled in)."""
    if not isinstance(tiers, list) or not tiers:
        raise ValueError("slowfast_tiers must be a non-empty list of tier dicts")
    norm = []
    prev_hi = -1
    for i, t in enumerate(tiers):
        lo, hi = int(t["age_lo"]), int(t["age_hi"])
        mode = str(t["mode"])
        pool = int(t["pool_spatial"])
        if mode not in {"dense", "burst", "span", "anchor"}:
            raise ValueError(f"tier[{i}].mode must be dense, burst, span or anchor, got {mode!r}")
        if pool < 1:
            raise ValueError(f"tier[{i}].pool_spatial must be >= 1, got {pool}")
        entry = {
            "name": str(t.get("name", f"tier{i}")),
            "age_lo": lo,
            "age_hi": hi,
            "mode": mode,
            "pool_spatial": pool,
            "pool_mode": str(t.get("pool_mode", "avg")),
        }
        if mode == "anchor":
            entry["num_frames"] = int(t.get("num_frames", 2))
            norm.append(entry)
            continue
        if lo < 0 or hi < lo:
            raise ValueError(f"tier[{i}] needs 0 <= age_lo <= age_hi, got [{lo},{hi}]")
        if lo <= prev_hi:
            raise ValueError(f"tier[{i}] age_lo={lo} overlaps the previous tier (age_hi={prev_hi})")
        if mode == "burst":
            entry["pair_stride"] = int(t.get("pair_stride", 2))
        elif mode == "span":
            entry["num_pairs"] = int(t.get("num_pairs", 1))
        norm.append(entry)
        prev_hi = hi
    return norm


def span_pair_starts(age_lo: int, age_hi: int, num_pairs: int, n_available: int) -> list[int]:
    """Pair-start ages of a span tier, at least 2 apart so pairs never share a frame."""
    reachable_hi = min(age_hi, n_available - 2)
    if reachable_hi < age_lo:
        return []
    if num_pairs <= 1 or reachable_hi == age_lo:
        return [reachable_hi]
    span = reachable_hi - age_lo
    raw = sorted({age_lo + round(i * span / (num_pairs - 1)) for i in range(num_pairs)})
    starts: list[int] = []
    for s in raw:
        if not starts or s - starts[-1] >= 2:
            starts.append(s)
    return starts


def tier_ages(tier: dict[str, Any], n_available: int) -> list[int]:
    """Ages a dense / burst / span tier keeps among the ``n_available`` observed frames."""
    lo, hi = tier["age_lo"], tier["age_hi"]
    if tier["mode"] == "span":
        ages: list[int] = []
        for a in span_pair_starts(lo, hi, tier["num_pairs"], n_available):
            ages.extend((a, a + 1))
        return ages
    if tier["mode"] == "dense":
        return [a for a in range(lo, hi + 1) if a < n_available]
    ages = []
    for a in range(lo, hi + 1, tier["pair_stride"]):
        if a + 1 < n_available:
            ages.extend((a, a + 1))
    return ages


def slowfast_segments(current_abs: int, n_available: int, tiers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Segments of one step, oldest first: ``{"frame_ids", "pool_spatial", "pool_mode", "tier"}``.

    ``current_abs`` is the current frame's index in the episode and ``n_available`` how many
    frames back from it exist (``current_abs + 1`` from the episode start).
    """
    dense_ids: set[int] = set()
    for tier in tiers:
        if tier["mode"] == "dense":
            dense_ids.update(current_abs - a for a in tier_ages(tier, n_available))
    anchor_ids: set[int] = set()
    for tier in tiers:
        if tier["mode"] == "anchor":
            anchor_ids.update(i for i in range(tier["num_frames"]) if i <= current_abs and i not in dense_ids)

    segments = []
    for ti, tier in enumerate(tiers):
        mode = tier["mode"]
        if mode == "anchor":
            ids = sorted(i for i in anchor_ids if i < tier["num_frames"])
        elif mode == "dense":
            ids = sorted(current_abs - a for a in tier_ages(tier, n_available))
        else:
            ages = tier_ages(tier, n_available)
            ids = []
            for k in range(0, len(ages), 2):
                f0, f1 = current_abs - ages[k], current_abs - ages[k + 1]
                if f0 in anchor_ids or f1 in anchor_ids:
                    continue
                ids.extend((f0, f1))
            ids.sort()
        if not ids:
            continue
        if len(ids) % 2 == 1:
            ids.append(ids[-1])
        segments.append(
            {"frame_ids": ids, "pool_spatial": tier["pool_spatial"], "pool_mode": tier["pool_mode"], "tier": ti}
        )
    if not segments:
        raise ValueError(f"no SlowFast segment for current_abs={current_abs}, n_available={n_available}")
    segments.sort(key=lambda s: s["frame_ids"][0])
    return segments


def max_segment_frames(tier: dict[str, Any]) -> int:
    """Most frames a tier's segment can hold (even, as segments are padded to whole tubelets)."""
    mode = tier["mode"]
    if mode == "dense":
        n = tier["age_hi"] - tier["age_lo"] + 1
    elif mode == "burst":
        n = 2 * len(range(tier["age_lo"], tier["age_hi"] + 1, tier["pair_stride"]))
    elif mode == "span":
        n = 2 * tier["num_pairs"]
    else:
        n = tier["num_frames"]
    return n + n % 2
