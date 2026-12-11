#!/usr/bin/env bash
# IndoorUAV-VLN with a ground model flown at a fixed altitude (docs/EVAL_INDOORUAV.md):
#   1. start NUM_GPUS x SERVERS_PER_GPU lightnav-serve processes (scripts/start_servers.sh)
#   2. wait until every server has written its .ready file
#   3. run indooruav/indooruav_level_eval.py over SHARDS shards of each split, in parallel,
#      shard i talking to server i % TOTAL_SERVERS and rendering on that server's GPU
#   4. score each split with indooruav/score_indooruav.py
# Servers are killed on exit (trap). Finished routes are skipped on a rerun with the same
# OUTPUT_ROOT, so an interrupted evaluation can be resumed.
#
# Knobs (env vars):
#   MODEL_PATH        checkpoint dir (required)
#   INDOORUAV_DATA    IndoorUAV dataset root: test_{seen,unseen}.csv, without_screenshot.zip
#                     (or without_screenshot/) and scene_datasets/ (required)
#   SCENE_ROOT        scene_datasets/ if it is not under INDOORUAV_DATA
#   SPLITS            "unseen seen" (default) or one of them
#   HABITAT_PYTHON    python of the habitat-sim env, with websocket-client, Pillow, fastdtw
#                     (default: python)
#   HISTORY           all (default) | none: send the 9 in-between frames of each decision
#   CLIENT_EMBODIMENT robot body sent with every reset (JSON); default: the server's
#   NUM_GPUS          default 1
#   SERVERS_PER_GPU   default 1
#   SHARDS            shards of each split (default: 4 x servers); one client process each
#   SHARD_START, SHARD_END  run only shards [SHARD_START, SHARD_END) of the SHARDS, to spread
#                     one evaluation over several machines writing to one OUTPUT_ROOT
#                     (default: all); score once every machine is done
#   BASE_PORT         default 8050
#   LIMIT             routes per shard (smoke test), default all
#   OUTPUT_ROOT       default runs/indooruav_<timestamp>
#   READY_TIMEOUT_S   default 1800
#   BACKEND, EMBODIMENT, GPU_MEM_UTIL, INFER_VENV, ... are passed to start_servers.sh
#
# Example:
#   MODEL_PATH=checkpoints/LightNav-0.5 INDOORUAV_DATA=/data/Indoor_UAV \
#   HABITAT_PYTHON=$HOME/miniconda3/envs/habitat/bin/python NUM_GPUS=4 \
#   bash scripts/eval_indooruav.sh
set -euo pipefail

TAG="[eval_indooruav]"
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the checkpoint dir}
INDOORUAV_DATA=${INDOORUAV_DATA:?set INDOORUAV_DATA to the IndoorUAV dataset root}
SCENE_ROOT=${SCENE_ROOT:-}
SPLITS=${SPLITS:-"unseen seen"}
HABITAT_PYTHON=${HABITAT_PYTHON:-python}
HISTORY=${HISTORY:-all}
CLIENT_EMBODIMENT=${CLIENT_EMBODIMENT:-}
NUM_GPUS=${NUM_GPUS:-1}
SERVERS_PER_GPU=${SERVERS_PER_GPU:-1}
BASE_PORT=${BASE_PORT:-8050}
TOTAL_SERVERS=$((NUM_GPUS * SERVERS_PER_GPU))
SHARDS=${SHARDS:-$((TOTAL_SERVERS * 4))}
SHARD_START=${SHARD_START:-0}
SHARD_END=${SHARD_END:-$SHARDS}
LIMIT=${LIMIT:-}
READY_TIMEOUT_S=${READY_TIMEOUT_S:-1800}
OUTPUT_ROOT=${OUTPUT_ROOT:-runs/indooruav_$(date +%Y%m%d_%H%M%S)}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export STATE_DIR=${STATE_DIR:-$REPO_ROOT}
PID_FILE="$STATE_DIR/.servers.pids"
READY_DIR="$STATE_DIR/.servers_ready"

"$HABITAT_PYTHON" -c "import habitat_sim, magnum, quaternion, websocket, PIL, fastdtw" || {
    echo "$TAG ERROR: $HABITAT_PYTHON needs habitat_sim, websocket-client, Pillow and fastdtw" >&2
    echo "$TAG   $HABITAT_PYTHON -m pip install websocket-client fastdtw" >&2
    exit 1; }
mkdir -p "$OUTPUT_ROOT/logs"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd)"

cleanup() {
    echo "$TAG stopping servers..."
    if [ -f "$PID_FILE" ]; then
        while read -r pid _ _; do [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null || true; done <"$PID_FILE"
        sleep 1
        while read -r pid _ _; do [ -n "${pid:-}" ] && kill -9 "$pid" 2>/dev/null || true; done <"$PID_FILE"
    fi
    rm -f "$READY_DIR"/*.ready 2>/dev/null || true
}
trap cleanup EXIT INT TERM

NUM_GPUS=$NUM_GPUS SERVERS_PER_GPU=$SERVERS_PER_GPU BASE_PORT=$BASE_PORT \
    MODEL_PATH="$MODEL_PATH" TASK=vlnce LOG_DIR="$OUTPUT_ROOT/logs/servers" \
    bash "$REPO_ROOT/scripts/start_servers.sh"

echo "$TAG waiting for $TOTAL_SERVERS servers (timeout ${READY_TIMEOUT_S}s)..."
DEADLINE=$((SECONDS + READY_TIMEOUT_S))
until [ "$(find "$READY_DIR" -maxdepth 1 -name '*.ready' 2>/dev/null | wc -l)" -ge "$TOTAL_SERVERS" ]; do
    [ $SECONDS -lt $DEADLINE ] || { echo "$TAG ERROR: servers not ready; see $OUTPUT_ROOT/logs/servers" >&2; exit 1; }
    sleep 5
done
echo "$TAG all servers ready"

extra=()
[ -n "$SCENE_ROOT" ] && extra+=(--scene-root "$SCENE_ROOT")
[ -n "$CLIENT_EMBODIMENT" ] && extra+=(--embodiment "$CLIENT_EMBODIMENT")
[ -n "$LIMIT" ] && extra+=(--limit "$LIMIT")

for SPLIT in $SPLITS; do
    OUT="$OUTPUT_ROOT/$SPLIT"
    mkdir -p "$OUT"
    echo "$TAG split=$SPLIT shards [$SHARD_START, $SHARD_END) of $SHARDS -> $OUT"
    pids=()
    for ((i = SHARD_START; i < SHARD_END; i++)); do
        S=$(((i - SHARD_START) % TOTAL_SERVERS))
        GPU=$((S / SERVERS_PER_GPU))
        "$HABITAT_PYTHON" "$REPO_ROOT/indooruav/indooruav_level_eval.py" \
            --data-root "$INDOORUAV_DATA" --split "$SPLIT" --out "$OUT" \
            --server "ws://localhost:$((BASE_PORT + S))" --gpu "$GPU" \
            --num-shards "$SHARDS" --shard "$i" --history "$HISTORY" ${extra[@]+"${extra[@]}"} \
            >"$OUTPUT_ROOT/logs/${SPLIT}_shard$i.log" 2>&1 &
        pids+=($!)
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    [ $rc -eq 0 ] || echo "$TAG WARN: some shards of $SPLIT failed; rerun to retry the missing routes"
    if [ "$SHARD_START" -ne 0 ] || [ "$SHARD_END" -ne "$SHARDS" ]; then
        echo "$TAG partial run: score after every machine finishes:"
        echo "  $HABITAT_PYTHON $REPO_ROOT/indooruav/score_indooruav.py --data-root $INDOORUAV_DATA --runs $OUT --split $SPLIT"
        continue
    fi
    "$HABITAT_PYTHON" "$REPO_ROOT/indooruav/score_indooruav.py" \
        --data-root "$INDOORUAV_DATA" --runs "$OUT" --split "$SPLIT" | tee "$OUTPUT_ROOT/${SPLIT}_metrics.txt"
done
echo "$TAG done: $OUTPUT_ROOT"
