#!/usr/bin/env python3
"""Score IndoorUAV-VLN trajectory files the way IndoorUAV-Agent's eval_metric/vln_metric.py does.

    python indooruav/score_indooruav.py --data-root /data/Indoor_UAV --runs runs/indooruav_unseen \
        [--split unseen] [--out runs/indooruav_unseen/metrics.json]

Per route (vln_metric.py process_episode): NE is the 3-D distance from the final position to the
route's last posture; success (SR) when NE <= 2 m (the heading threshold is 2*pi, i.e. ignored);
oracle success (OSR) when any recorded position, the start included, is within 2 m;
nDTW = exp(-DTW / (10 L)) between the recorded positions and every posture of the route, with DTW
from FastDTW (``fastdtw`` package, radius 1, Euclidean) and L the route's length.

Two averages are reported:

- ``official``: vln_metric.py's -- only routes whose ``termination_reason`` is
  ``no_more_instructions`` (the model held still / stopped); routes that ran out of decisions are
  left out of every average.
- ``all``: every route, a route that ran out of decisions scored where it ended.

Needs numpy and fastdtw (``pip install fastdtw``); the trajectories are the files written by
indooruav_level_eval.py (or by upstream's controller).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from indooruav_level_eval import Routes, load_split  # noqa: E402

SUCCESS_DIST_M = 2.0
ALPHA = 10.0


def euclidean(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def ndtw(flown, reference):
    from fastdtw import fastdtw

    if not flown or not reference:
        return 0.0
    distance, _ = fastdtw(np.array(flown, dtype=float), np.array(reference, dtype=float), dist=euclidean)
    length = sum(euclidean(reference[i], reference[i - 1]) for i in range(1, len(reference)))
    return math.exp(-distance / (ALPHA * max(length, 1e-5)))


def score_route(record, posture):
    goal = [float(v) for v in posture[-1][:3]]
    reference = [[float(v) for v in p[:3]] for p in posture]
    flown = [[float(v) for v in p[:3]] for p in record["trajectory"]]
    ne = euclidean(flown[-1], goal)
    return {
        "episode_key": record["episode_key"].lstrip("/"),
        "termination_reason": record.get("termination_reason"),
        "official_valid": record.get("termination_reason") == "no_more_instructions",
        "NE": ne,
        "SR": int(ne <= SUCCESS_DIST_M),
        "OSR": int(any(euclidean(p, goal) <= SUCCESS_DIST_M for p in flown)),
        "nDTW": ndtw(flown, reference),
        "decisions": record.get("steps"),
        # Route groups of the report: level (the route's height varies < 5 cm), climbing with the
        # goal < 2 m above/below the start (reachable at a fixed altitude), and the rest.
        "height_range_m": max(p[2] for p in reference) - min(p[2] for p in reference),
        "goal_height_change_m": goal[2] - reference[0][2],
    }


def route_group(r):
    if r["height_range_m"] < 0.05:
        return "level"
    return "goal_dz_lt_2m" if abs(r["goal_height_change_m"]) < SUCCESS_DIST_M else "goal_dz_ge_2m"


def average(rows):
    n = len(rows)
    if not n:
        return {"episodes": 0}
    return {
        "episodes": n,
        "NE": sum(r["NE"] for r in rows) / n,
        "SR": 100.0 * sum(r["SR"] for r in rows) / n,
        "OSR": 100.0 * sum(r["OSR"] for r in rows) / n,
        "nDTW": 100.0 * sum(r["nDTW"] for r in rows) / n,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-root", required=True)
    p.add_argument("--runs", required=True, help="directory of trajectory files")
    p.add_argument("--split", choices=("seen", "unseen"), default=None,
                   help="also report routes of test_<split>.csv that have no trajectory file")
    p.add_argument("--out", default=None, help="metrics json (default: <runs>/metrics.json)")
    a = p.parse_args(argv)

    routes = Routes(a.data_root)
    per_route = []
    for path in sorted(Path(a.runs).glob("*.json")):
        if path.name == "metrics.json":
            continue
        record = json.loads(path.read_text())
        if "trajectory" not in record:
            continue
        route = record["episode_key"].rsplit("/", 1)[0]
        per_route.append(score_route(record, routes.read(route, "posture.json")))

    missing = []
    if a.split:
        done = {r["episode_key"].rsplit("/", 1)[0] for r in per_route}
        missing = [route.strip("/") for _, route, _ in load_split(a.data_root, a.split) if route.strip("/") not in done]

    summary = {
        "official": average([r for r in per_route if r["official_valid"]]),
        "all": average(per_route),
        "ran_out_of_decisions": sum(1 for r in per_route if not r["official_valid"]),
        "groups_all_routes": {
            g: average([r for r in per_route if route_group(r) == g])
            for g in ("level", "goal_dz_lt_2m", "goal_dz_ge_2m")
        },
        "missing_routes": len(missing),
    }
    out = Path(a.out) if a.out else Path(a.runs) / "metrics.json"
    out.write_text(json.dumps({"summary": summary, "missing": missing, "per_route": per_route}, indent=2))

    o, al = summary["official"], summary["all"]
    print(f"routes scored: {len(per_route)}  missing: {len(missing)}  ran out of decisions: {summary['ran_out_of_decisions']}")
    if o.get("episodes"):
        print(f"official (vln_metric.py, {o['episodes']} routes): NE {o['NE']:.2f}  SR {o['SR']:.1f}  OSR {o['OSR']:.1f}  nDTW {o['nDTW']:.1f}")
    if al.get("episodes"):
        print(f"all routes ({al['episodes']}):            NE {al['NE']:.2f}  SR {al['SR']:.1f}  OSR {al['OSR']:.1f}  nDTW {al['nDTW']:.1f}")
    for g, m in summary["groups_all_routes"].items():
        if m.get("episodes"):
            print(f"  {g:14s} ({m['episodes']:4d} routes): SR {m['SR']:.1f}  nDTW {m['nDTW']:.1f}")
    print(f"metrics -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
