#!/usr/bin/env bash
# Parallel Habitat evaluation on the local GPUs, STACKS_PER_GPU shards per GPU:
#   1. start one Habitat env server per shard (habitat conda env), each serving a
#      disjoint shard of the split (--split-id i --split-num N)
#   2. wait until every server has written its .ready file
#   3. start one eval client per shard (the lightnav env; model on the same GPU)
#   4. merge the shards' results.jsonl into OUTPUT_ROOT/summary.json
# Servers and clients are killed on exit (trap).
#
# Knobs (env vars):
#   # ---- model ----
#   MODEL_PATH           checkpoint dir (required)
#   BACKEND              vllm_local | hf (default vllm_local)
#   GPU_MEM_UTIL         vLLM GPU memory fraction for the client (default 0.65 — the
#                        simulator renders on the same GPU)
#   ACTION_TOKENIZER     RVQ action tokenizer dir (default: resolved from eval_config.json)
#   EMBODIMENT           robot body, inline JSON or .json path (default: eval_config.json)
#   EXEC_WAYPOINTS       waypoints executed per inference (default 3)
#   CAMERA               camera spec for server AND client: fisheye | panorama | multiview
#                        (default pinhole; see docs/CAMERAS.md)
#   CAMERA_PIXELS        per-camera ViT pixel ranges as JSON (default: eval_config.json)
#   CLIENT_ARGS          extra lightnav-eval-habitat flags, e.g. "--verbose"
#   # ---- benchmark ----
#   BENCH                r2r | rxr | objn | objn_v2 | mp3d | ovon | ovon_seen | ovon_syn:
#                        presets TASK / HABITAT_CONFIG / SPLIT / SUCCESS_DISTANCE /
#                        NAVMESH_CELL_HEIGHT / LANGUAGES (each still overridable)
#   TASK                 vlnce | objectnav (default vlnce)
#   HABITAT_CONFIG       yaml (default habitat_server/configs/vlnce_r2r.yaml)
#   SPLIT                dataset split (default: vlnce -> val_unseen; objectnav -> yaml)
#   SUCCESS_DISTANCE     e.g. 0.25 for HM3D-OVON (default: env default)
#   NAVMESH_CELL_HEIGHT  re-bake navmeshes at this cell_height (the BENCH presets set
#                        0.05 for r2r / rxr / objn_v2 / ovon*; "" = shipped navmesh)
#   DATA_PATH, SCENES_DIR  optional dataset path overrides (see docs/HABITAT_SERVER.md)
#   LANGUAGES            RxR only, e.g. "en-US en-IN"
#   EPISODES             per shard; -1 = whole shard (default -1)
#   MAX_STEPS            default 500
#   SERVER_ARGS          extra lightnav_habitat.serve flags
#   # ---- topology ----
#   GPU_IDS              GPUs to use, e.g. "0 1 3" (default: all visible GPUs)
#   NUM_GPUS             alternative to GPU_IDS: use GPUs 0..NUM_GPUS-1
#   STACKS_PER_GPU       server+client pairs per GPU (default 1; 2 fits a 46 GB card at
#                        GPU_MEM_UTIL=0.45)
#   NUM_SHARDS           total shards of the split when several hosts share one run
#                        (default: the local shard count); with SHARD_OFFSET this host
#                        serves shards SHARD_OFFSET .. SHARD_OFFSET + local - 1, all hosts
#                        write to one OUTPUT_ROOT, and the merge step covers what is there
#   BASE_PORT            first ZMQ port (default 5555)
#   READY_TIMEOUT_S      max wait for the servers (default 900)
#   # ---- environments ----
#   HABITAT_CONDA_ENV    conda env with habitat-sim + lightnav_habitat (default habitat), or
#   HABITAT_PYTHON       explicit interpreter for the env server (overrides HABITAT_CONDA_ENV)
#   INFER_VENV           lightnav virtualenv (default <repo>/.venv), or
#   CLIENT_PYTHON        explicit interpreter for the eval client
#   # ---- output ----
#   OUTPUT_ROOT          default output/habitat_<task>_<timestamp>; shards in shard_<i>/
#   LOG_DIR              default $OUTPUT_ROOT/logs
#
# Examples:
#   MODEL_PATH=/path/to/checkpoint BENCH=r2r bash scripts/eval_habitat.sh       # R2R on every GPU
#   MODEL_PATH=... BENCH=rxr GPU_IDS="0 1" bash scripts/eval_habitat.sh         # RxR on 2 GPUs
#   MODEL_PATH=... BENCH=ovon STACKS_PER_GPU=2 GPU_MEM_UTIL=0.45 bash scripts/eval_habitat.sh
#   MODEL_PATH=... BENCH=r2r CAMERA=panorama bash scripts/eval_habitat.sh       # panoramic input
set -euo pipefail

TAG="[eval_habitat]"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ── model ────────────────────────────────────────────────────────────────────
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the checkpoint dir}
[ -d "$MODEL_PATH" ] || { echo "$TAG ERROR: MODEL_PATH does not exist: $MODEL_PATH" >&2; exit 1; }
BACKEND=${BACKEND:-vllm_local}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.65}
ACTION_TOKENIZER=${ACTION_TOKENIZER:-}
EMBODIMENT=${EMBODIMENT:-}
EXEC_WAYPOINTS=${EXEC_WAYPOINTS:-3}
CAMERA=${CAMERA:-}
CAMERA_PIXELS=${CAMERA_PIXELS:-}
CLIENT_ARGS=${CLIENT_ARGS:-}

# ── benchmark ────────────────────────────────────────────────────────────────
CFG_DIR="$REPO_ROOT/habitat_server/configs"
case "${BENCH:-}" in
    "") ;;
    r2r) : "${TASK:=vlnce}" "${HABITAT_CONFIG:=$CFG_DIR/vlnce_r2r.yaml}" "${SPLIT=val_unseen}" "${NAVMESH_CELL_HEIGHT=0.05}" ;;
    rxr) : "${TASK:=vlnce}" "${HABITAT_CONFIG:=$CFG_DIR/vlnce_rxr.yaml}" "${SPLIT=val_unseen}" "${NAVMESH_CELL_HEIGHT=0.05}" "${LANGUAGES=en-US en-IN}" ;;
    objn) : "${TASK:=objectnav}" "${HABITAT_CONFIG:=$CFG_DIR/objectnav_hm3d_v1.yaml}" "${SPLIT=val}" ;;
    objn_v2) : "${TASK:=objectnav}" "${HABITAT_CONFIG:=$CFG_DIR/objectnav_hm3d_v2.yaml}" "${SPLIT=val}" "${NAVMESH_CELL_HEIGHT=0.05}" ;;
    mp3d) : "${TASK:=objectnav}" "${HABITAT_CONFIG:=$CFG_DIR/objectnav_mp3d.yaml}" "${SPLIT=val}" ;;
    ovon|ovon_seen|ovon_syn)
        : "${TASK:=objectnav}" "${HABITAT_CONFIG:=$CFG_DIR/objectnav_ovon.yaml}" "${SUCCESS_DISTANCE=0.25}" "${NAVMESH_CELL_HEIGHT=0.05}"
        case "$BENCH" in ovon) : "${SPLIT=val_unseen}" ;; ovon_seen) : "${SPLIT=val_seen}" ;; *) : "${SPLIT=val_seen_synonyms}" ;; esac ;;
    *) echo "$TAG ERROR: unknown BENCH '$BENCH'" >&2; exit 1 ;;
esac
TASK=${TASK:-vlnce}
case "$TASK" in vlnce|objectnav) ;; *) echo "$TAG ERROR: TASK must be vlnce or objectnav" >&2; exit 1;; esac
HABITAT_CONFIG=${HABITAT_CONFIG:-$REPO_ROOT/habitat_server/configs/vlnce_r2r.yaml}
[ -f "$HABITAT_CONFIG" ] || { echo "$TAG ERROR: HABITAT_CONFIG not found: $HABITAT_CONFIG" >&2; exit 1; }
HABITAT_CONFIG="$(cd "$(dirname "$HABITAT_CONFIG")" && pwd)/$(basename "$HABITAT_CONFIG")"
if [ -z "${SPLIT+x}" ]; then
    [ "$TASK" = "vlnce" ] && SPLIT=val_unseen || SPLIT=""
fi
SUCCESS_DISTANCE=${SUCCESS_DISTANCE:-}
NAVMESH_CELL_HEIGHT=${NAVMESH_CELL_HEIGHT:-}
DATA_PATH=${DATA_PATH:-}
SCENES_DIR=${SCENES_DIR:-}
LANGUAGES=${LANGUAGES:-}
EPISODES=${EPISODES:--1}
MAX_STEPS=${MAX_STEPS:-500}
SERVER_ARGS=${SERVER_ARGS:-}

# ── topology ─────────────────────────────────────────────────────────────────
if [ -n "${GPU_IDS:-}" ]; then
    read -ra GPUS <<< "$GPU_IDS"
elif [ -n "${NUM_GPUS:-}" ]; then
    GPUS=(); for ((i = 0; i < NUM_GPUS; i++)); do GPUS+=("$i"); done
else
    DETECTED=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
    [ "${DETECTED:-0}" -ge 1 ] || { echo "$TAG ERROR: no GPU detected; set GPU_IDS or NUM_GPUS" >&2; exit 1; }
    GPUS=(); for ((i = 0; i < DETECTED; i++)); do GPUS+=("$i"); done
fi
STACKS_PER_GPU=${STACKS_PER_GPU:-1}
SHARD_GPUS=()
for g in "${GPUS[@]}"; do for ((k = 0; k < STACKS_PER_GPU; k++)); do SHARD_GPUS+=("$g"); done; done
GPUS=("${SHARD_GPUS[@]}")
N=${#GPUS[@]}
NUM_SHARDS=${NUM_SHARDS:-$N}
SHARD_OFFSET=${SHARD_OFFSET:-0}
[ $((SHARD_OFFSET + N)) -le "$NUM_SHARDS" ] || { echo "$TAG ERROR: SHARD_OFFSET + local shards exceeds NUM_SHARDS" >&2; exit 1; }
BASE_PORT=${BASE_PORT:-5555}
READY_TIMEOUT_S=${READY_TIMEOUT_S:-900}

# ── interpreters ─────────────────────────────────────────────────────────────
# Habitat side: `conda activate` only prepends PATH, so use the absolute
# $CONDA_PREFIX/bin/python afterwards and put the env's own libs first for habitat-sim.
HABITAT_CONDA_ENV=${HABITAT_CONDA_ENV:-habitat}
HABITAT_PYTHON=${HABITAT_PYTHON:-}
if [ -z "$HABITAT_PYTHON" ]; then
    CONDA_SH="${CONDA_SH:-}"
    if [ -z "$CONDA_SH" ]; then
        for candidate in \
            "${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh}" \
            "$HOME/miniconda3/etc/profile.d/conda.sh" \
            "$HOME/anaconda3/etc/profile.d/conda.sh" \
            "$HOME/miniforge3/etc/profile.d/conda.sh" \
            "/opt/conda/etc/profile.d/conda.sh"; do
            if [ -n "$candidate" ] && [ -f "$candidate" ]; then CONDA_SH="$candidate"; break; fi
        done
    fi
    [ -n "$CONDA_SH" ] || {
        echo "$TAG ERROR: cannot locate conda.sh; set CONDA_SH=/path/to/etc/profile.d/conda.sh or HABITAT_PYTHON=/path/to/python" >&2
        exit 1; }
    set +u   # conda's activate scripts reference unset variables
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$HABITAT_CONDA_ENV" || {
        echo "$TAG ERROR: conda activate $HABITAT_CONDA_ENV failed; available envs:" >&2
        conda env list >&2
        exit 1; }
    set -u
    HABITAT_PYTHON="$CONDA_PREFIX/bin/python"
    HABITAT_LD="$CONDA_PREFIX/lib"
    conda deactivate || true
else
    HABITAT_LD=""
fi
[ -x "$HABITAT_PYTHON" ] || { echo "$TAG ERROR: HABITAT_PYTHON is not executable: $HABITAT_PYTHON" >&2; exit 1; }
PYTHONPATH="$REPO_ROOT/habitat_server${PYTHONPATH:+:$PYTHONPATH}" "$HABITAT_PYTHON" \
    -c "import habitat, habitat_sim, lightnav_habitat.serve" 2>/dev/null || {
    echo "$TAG ERROR: $HABITAT_PYTHON cannot import habitat / habitat_sim / lightnav_habitat (see docs/HABITAT_SERVER.md)" >&2; exit 1; }

# Model side: the lightnav virtualenv.
CLIENT_PYTHON=${CLIENT_PYTHON:-}
INFER_VENV="${INFER_VENV:-$REPO_ROOT/.venv}"
CLIENT_LD=${CLIENT_LD:-}
if [ -z "$CLIENT_PYTHON" ]; then
    if [ -x "$INFER_VENV/bin/python" ]; then
        CLIENT_PYTHON="$INFER_VENV/bin/python"
        # torch wheels need their own bundled nvJitLink first on LD_LIBRARY_PATH.
        CLIENT_LD=$(echo "$INFER_VENV"/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr ' ' ':')
    else
        echo "$TAG WARN: $INFER_VENV not found; using PATH python for the client."
        CLIENT_PYTHON="python"
    fi
fi
PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$CLIENT_PYTHON" -c "import lightnav.cli.eval_habitat, zmq" 2>/dev/null || {
    echo "$TAG ERROR: $CLIENT_PYTHON cannot import lightnav (+ pyzmq): pip install -e '.[habitat]'" >&2; exit 1; }

# ── output ───────────────────────────────────────────────────────────────────
TS=$(date +%Y%m%d_%H%M%S)
OUTPUT_ROOT=${OUTPUT_ROOT:-$REPO_ROOT/output/habitat_${BENCH:-$TASK}_${TS}}
LOG_DIR=${LOG_DIR:-$OUTPUT_ROOT/logs}
READY_DIR="$OUTPUT_ROOT/.ready"
mkdir -p "$OUTPUT_ROOT" "$LOG_DIR" "$READY_DIR"
for ((i = 0; i < N; i++)); do rm -f "$READY_DIR/shard$((SHARD_OFFSET + i)).ready"; done

echo "$TAG task=$TASK config=$HABITAT_CONFIG split=${SPLIT:-<yaml>} model=$MODEL_PATH backend=$BACKEND"
echo "$TAG gpus=(${GPUS[*]}) shards=$SHARD_OFFSET..$((SHARD_OFFSET + N - 1)) of $NUM_SHARDS base_port=$BASE_PORT output=$OUTPUT_ROOT"

# ── cleanup ──────────────────────────────────────────────────────────────────
SERVER_PIDS=()
CLIENT_PIDS=()
cleanup() {
    echo "$TAG cleaning up..."
    for pid in "${CLIENT_PIDS[@]:-}" "${SERVER_PIDS[@]:-}"; do
        [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
    done
    sleep 1
    for pid in "${CLIENT_PIDS[@]:-}" "${SERVER_PIDS[@]:-}"; do
        [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

# ── 1. env servers ───────────────────────────────────────────────────────────
server_args=(--task "$TASK" --config "$HABITAT_CONFIG" --max-steps "$MAX_STEPS")
[ -n "$SPLIT" ] && server_args+=(--split "$SPLIT")
[ -n "$SUCCESS_DISTANCE" ] && server_args+=(--success-distance "$SUCCESS_DISTANCE")
[ -n "$NAVMESH_CELL_HEIGHT" ] && server_args+=(--navmesh-cell-height "$NAVMESH_CELL_HEIGHT")
[ -n "$DATA_PATH" ] && server_args+=(--data-path "$DATA_PATH")
[ -n "$SCENES_DIR" ] && server_args+=(--scenes-dir "$SCENES_DIR")
[ -n "$CAMERA" ] && server_args+=(--camera "$CAMERA")
# shellcheck disable=SC2206
[ -n "$SERVER_ARGS" ] && server_args+=($SERVER_ARGS)

for ((i = 0; i < N; i++)); do
    g=${GPUS[$i]}
    port=$((BASE_PORT + i))
    sid=$((SHARD_OFFSET + i))
    log="$LOG_DIR/server_shard${sid}.log"
    echo "$TAG server shard $sid/$NUM_SHARDS on GPU $g -> tcp://localhost:$port  (log: $log)"
    HABITAT_SIM_GPU_ID=$g PYTHONUNBUFFERED=1 \
    PYTHONPATH="$REPO_ROOT/habitat_server${PYTHONPATH:+:$PYTHONPATH}" \
    LD_LIBRARY_PATH="${HABITAT_LD}${HABITAT_LD:+:}${LD_LIBRARY_PATH:-}" \
        "$HABITAT_PYTHON" -m lightnav_habitat.serve "${server_args[@]}" \
            --port "$port" --split-id "$sid" --split-num "$NUM_SHARDS" \
            --ready-file "$READY_DIR/shard${sid}.ready" >"$log" 2>&1 &
    SERVER_PIDS+=("$!")
done

# ── 2. wait for ready ────────────────────────────────────────────────────────
DEADLINE=$((SECONDS + READY_TIMEOUT_S))
LAST=-1
while :; do
    READY=0
    for ((i = 0; i < N; i++)); do [ -f "$READY_DIR/shard$((SHARD_OFFSET + i)).ready" ] && READY=$((READY + 1)); done
    [ "$READY" -ne "$LAST" ] && { echo "$TAG   $READY/$N servers ready"; LAST=$READY; }
    [ "$READY" -ge "$N" ] && break
    for pid in "${SERVER_PIDS[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "$TAG ERROR: an env server exited before becoming ready; last log lines:" >&2
            for f in "$LOG_DIR"/server_*.log; do echo "--- $f ---" >&2; tail -15 "$f" >&2; done
            exit 1
        fi
    done
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
        echo "$TAG ERROR: only $READY/$N servers ready after ${READY_TIMEOUT_S}s" >&2
        for f in "$LOG_DIR"/server_*.log; do echo "--- $f ---" >&2; tail -15 "$f" >&2; done
        exit 1
    fi
    sleep 3
done

# ── 3. eval clients ──────────────────────────────────────────────────────────
client_args=(--model_path "$MODEL_PATH" --backend "$BACKEND" --episodes "$EPISODES" \
             --max_steps "$MAX_STEPS" --gpu_memory_utilization "$GPU_MEM_UTIL" \
             --exec_waypoints "$EXEC_WAYPOINTS")
[ -n "$ACTION_TOKENIZER" ] && client_args+=(--action_tokenizer "$ACTION_TOKENIZER")
[ -n "$EMBODIMENT" ] && client_args+=(--embodiment "$EMBODIMENT")
[ -n "$CAMERA_PIXELS" ] && client_args+=(--camera_pixels "$CAMERA_PIXELS")
# shellcheck disable=SC2206
[ -n "$LANGUAGES" ] && client_args+=(--languages $LANGUAGES)
# shellcheck disable=SC2206
[ -n "$CLIENT_ARGS" ] && client_args+=($CLIENT_ARGS)

for ((i = 0; i < N; i++)); do
    g=${GPUS[$i]}
    port=$((BASE_PORT + i))
    sid=$((SHARD_OFFSET + i))
    shard_dir="$OUTPUT_ROOT/shard_$sid"
    log="$LOG_DIR/client_shard${sid}.log"
    echo "$TAG client shard $sid/$NUM_SHARDS on GPU $g -> $shard_dir  (log: $log)"
    CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 LIGHTNAV_GDN_PREFILL_BACKEND="${LIGHTNAV_GDN_PREFILL_BACKEND:-triton}" \
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    LD_LIBRARY_PATH="${CLIENT_LD}${CLIENT_LD:+:}${LD_LIBRARY_PATH:-}" \
        "$CLIENT_PYTHON" -m lightnav.cli.eval_habitat "${client_args[@]}" \
            --server "tcp://localhost:$port" --output_dir "$shard_dir" >"$log" 2>&1 &
    CLIENT_PIDS+=("$!")
done

FAILED=0
for ((i = 0; i < N; i++)); do
    if wait "${CLIENT_PIDS[$i]}"; then
        echo "$TAG shard $((SHARD_OFFSET + i)) finished"
    else
        echo "$TAG WARN: shard $((SHARD_OFFSET + i)) client exited with an error (see $LOG_DIR/client_shard$((SHARD_OFFSET + i)).log)" >&2
        FAILED=$((FAILED + 1))
    fi
done

# ── 4. merge ─────────────────────────────────────────────────────────────────
PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$CLIENT_PYTHON" -m lightnav.cli.eval_merge "$OUTPUT_ROOT"/shard_* --output "$OUTPUT_ROOT" \
    | tee "$OUTPUT_ROOT/merge.log"
echo "$TAG done: $OUTPUT_ROOT/summary.json  (failed shards: $FAILED)"
[ "$FAILED" -eq 0 ]
