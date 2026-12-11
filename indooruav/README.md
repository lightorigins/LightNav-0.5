# IndoorUAV-VLN integration files

A ground LightNav checkpoint on [IndoorUAV](https://github.com/valyentinee/IndoorUAV-Agent)'s
VLN test splits, flown at a fixed altitude. The protocol, the data layout and the commands are
in [docs/EVAL_INDOORUAV.md](../docs/EVAL_INDOORUAV.md).

| File | Purpose |
|------|---------|
| `indooruav_level_eval.py` | Evaluation client: renders each route in habitat-sim, talks to a running `lightnav-serve`, writes one upstream-format trajectory file per route. Python 3.9+, needs `habitat_sim`, `numpy`, `Pillow`, `websocket-client`. |
| `score_indooruav.py` | SR / OSR / NE / nDTW with the rules of upstream's `eval_metric/vln_metric.py`, as its own average (stopped routes only) and over all routes, plus per route-height group. Needs `fastdtw`. |

`scripts/eval_indooruav.sh` starts the servers, runs the client in shards and scores the result.

Neither IndoorUAV-Agent's code nor the IndoorUAV data is redistributed here. The client
implements upstream's evaluation rules (start and goal postures, 60 decisions, the 10th predicted
pose flown, the hold-still end rule, the 2 m success radius) and its scene-file lookup; see
`THIRD_PARTY_NOTICES.md`.
