#!/usr/bin/env bash
# Start N inference WebSocket servers, K per GPU, on consecutive ports.
#
# Knobs (env vars):
#   NUM_GPUS                 number of GPUs to use (default 1)
#   SERVERS_PER_GPU          servers per GPU (default 1: one shared engine per GPU)
#   BASE_PORT                first port (default 8050)
#   MODEL_PATH               checkpoint dir (required)
#   TASK                     vlnce | tracking (default vlnce)
#   ACTION_TOKENIZER         RVQ action tokenizer dir (default: resolved from eval_config.json)
#   EMBODIMENT               default robot body, inline JSON or .json path (default: eval_config.json)
#   CAMERA_PIXELS            per-camera ViT pixel ranges as JSON (default: eval_config.json)
#   MAX_MODEL_LEN            vLLM context length (wide cameras need more, e.g. 4096)
#   NUM_HISTORY_FRAMES       history window override (optional)
#   BACKEND                  hf | vllm_local (default vllm_local)
#   POOL_SPATIAL             spatial pooling override (optional)
#   MAX_BATCH_SIZE           micro-batch width per server (optional; server default 8)
#   GPU_MEM_UTIL             vLLM gpu_memory_utilization (default 0.85 / SERVERS_PER_GPU)
#   LOG_DIR                  server log dir (default logs/servers)
#   INFER_VENV               virtualenv to run from (default $REPO_ROOT/.venv, else PATH python)
#   CPU_PIN                  1 (default) pins each server to a core range with taskset; 0 disables
#
# Example:
#   NUM_GPUS=2 \
#   MODEL_PATH=/path/to/hf_ckpt \
#   bash scripts/start_servers.sh
set -euo pipefail

NUM_GPUS=${NUM_GPUS:-1}
SERVERS_PER_GPU=${SERVERS_PER_GPU:-1}
BASE_PORT=${BASE_PORT:-8050}
MODEL_PATH=${MODEL_PATH:?MODEL_PATH must be set to the checkpoint dir}
TASK=${TASK:-vlnce}
BACKEND=${BACKEND:-vllm_local}
LOG_DIR=${LOG_DIR:-logs/servers}

# vLLM gpu_memory_utilization: each instance grabs this fraction of free GPU
# memory at init. With multiple servers per GPU it must shrink accordingly,
# otherwise the 2nd+ instance fails with "No available memory for the cache
# blocks". Heuristic: leave ~15% headroom for ViT activations / cudaMalloc.
if [ -z "${GPU_MEM_UTIL:-}" ]; then
    if [ "$BACKEND" = "vllm_local" ]; then
        # 0.85 / SERVERS_PER_GPU, floor 0.10
        GPU_MEM_UTIL=$(awk -v n="$SERVERS_PER_GPU" 'BEGIN { v = 0.85 / n; if (v < 0.10) v = 0.10; printf "%.2f", v }')
    else
        GPU_MEM_UTIL=0.85
    fi
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER_MODULE="lightnav.serving.ws_server"
STATE_DIR=${STATE_DIR:-$REPO_ROOT}
PID_FILE="$STATE_DIR/.servers.pids"
READY_DIR="$STATE_DIR/.servers_ready"
export PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}"

# Pick the Python interpreter. Override with INFER_VENV=/path/to/venv; defaults
# to $REPO_ROOT/.venv, else PATH `python`.
INFER_VENV="${INFER_VENV:-$REPO_ROOT/.venv}"
if [ -x "$INFER_VENV/bin/python" ]; then
    PY="$INFER_VENV/bin/python"
    # cu12.9 torch wheels need nvJitLink 12.9 symbols; prepend the venv's bundled
    # nvidia libs over any older system libnvJitLink.so.12. Without this
    # `import torch` can fail with an undefined nvJitLink symbol.
    NV_LIBS=$(echo "$INFER_VENV"/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr ' ' ':')
    [ -n "$NV_LIBS" ] && export LD_LIBRARY_PATH="$NV_LIBS:${LD_LIBRARY_PATH:-}"
else
    echo "[start_servers] WARN: $INFER_VENV not found; using PATH python."
    PY="python"
fi

mkdir -p "$LOG_DIR" "$READY_DIR"
find "$READY_DIR" -name '*.ready' -delete
: > "$PID_FILE"

# Optional flags: forwarded only when the variable is set.
extra_args=()
add_flag() { [ -z "$2" ] || extra_args+=("$1" "$2"); }
add_flag --action_tokenizer "${ACTION_TOKENIZER:-}"
add_flag --embodiment "${EMBODIMENT:-}"
add_flag --camera_pixels "${CAMERA_PIXELS:-}"
add_flag --max_model_len "${MAX_MODEL_LEN:-}"
add_flag --num_history_frames "${NUM_HISTORY_FRAMES:-}"
add_flag --pool_spatial "${POOL_SPATIAL:-}"
add_flag --max_batch_size "${MAX_BATCH_SIZE:-}"

TOTAL=$((NUM_GPUS * SERVERS_PER_GPU))

# CPU pinning + per-server thread caps avoid the contention seen when several
# servers (or simulator workers) share a node: without this every server's
# BLAS/video/ViT preprocessing fans out across all cores and N servers stomp on
# the same pool -- typical symptom: per-step latency jitters 100-500 ms instead
# of a stable ~150 ms, with GPU util waiting on CPU.
#
# CPU_PIN=0 disables the taskset bind (e.g. a single server, or a node shared
# with other CPU-heavy workloads that need elasticity).
CPU_PIN=${CPU_PIN:-1}
NPROC=$(nproc 2>/dev/null || echo 0)
if [ "$NPROC" -gt 0 ] && [ "$TOTAL" -gt 0 ]; then
    CORES_PER_SERVER=$((NPROC / TOTAL))
    [ "$CORES_PER_SERVER" -lt 1 ] && CORES_PER_SERVER=1
else
    CORES_PER_SERVER=4  # safe fallback
fi

# Cap BLAS/OMP threads well below the pinned core count: small per-step CPU ops
# (video patchify, embed assembly) are dominated by thread-launch overhead when
# fanned across ~96 threads -- measured 6-10x slower than ~32. Never exceed the
# cores actually pinned to the server (clamp below).
THREAD_CAP=32
[ "$THREAD_CAP" -gt "$CORES_PER_SERVER" ] && THREAD_CAP=$CORES_PER_SERVER

echo "Starting $TOTAL inference servers"
echo "  MODEL_PATH=$MODEL_PATH"
echo "  TASK=$TASK  BACKEND=$BACKEND  SERVERS_PER_GPU=$SERVERS_PER_GPU  GPU_MEM_UTIL=$GPU_MEM_UTIL"
echo "  CPU_PIN=$CPU_PIN  NPROC=$NPROC  CORES_PER_SERVER=$CORES_PER_SERVER  THREAD_CAP=$THREAD_CAP"
URLS=()
IDX=0
for ((g = 0; g < NUM_GPUS; g++)); do
    for ((s = 0; s < SERVERS_PER_GPU; s++)); do
        PORT=$((BASE_PORT + IDX))
        LOG="$LOG_DIR/server_gpu${g}_port${PORT}.log"
        READY="$READY_DIR/port${PORT}.ready"

        # taskset bind (server IDX -> cores [IDX*N, (IDX+1)*N - 1])
        if [ "$CPU_PIN" = "1" ] && [ "$NPROC" -gt 0 ]; then
            CPU_START=$((IDX * CORES_PER_SERVER))
            CPU_END=$((CPU_START + CORES_PER_SERVER - 1))
            CPU_PREFIX=(taskset --cpu-list "${CPU_START}-${CPU_END}")
            CPU_DESC=" CPUS ${CPU_START}-${CPU_END}"
        else
            CPU_PREFIX=()
            CPU_DESC=""
        fi
        echo "  GPU $g  PORT $PORT${CPU_DESC}  LOG $LOG"

        # Per-port inductor cache dir avoids concurrent-write races on the shared
        # default cache that produce noisy (but harmless) warnings on cold starts.
        TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER:-root}_port${PORT}" \
        CUDA_VISIBLE_DEVICES=$g PORT=$PORT PYTHONUNBUFFERED=1 LIGHTNAV_GDN_PREFILL_BACKEND="${LIGHTNAV_GDN_PREFILL_BACKEND:-triton}" \
        OMP_NUM_THREADS=$THREAD_CAP \
        MKL_NUM_THREADS=$THREAD_CAP \
        OPENBLAS_NUM_THREADS=$THREAD_CAP \
        NUMEXPR_NUM_THREADS=$THREAD_CAP \
            nohup "${CPU_PREFIX[@]}" "$PY" -u -m "$SERVER_MODULE" \
                --model_path "$MODEL_PATH" \
                --task "$TASK" \
                --backend "$BACKEND" \
                --gpu_memory_utilization "$GPU_MEM_UTIL" \
                --port "$PORT" \
                --ready_file "$READY" \
                "${extra_args[@]}" \
                >"$LOG" 2>&1 &
        echo "$! $PORT $g" >> "$PID_FILE"
        URLS+=("ws://localhost:$PORT")
        IDX=$((IDX + 1))
    done
done

cat <<EOF

PIDs  -> $PID_FILE   (one line per server: "pid port gpu")
Logs  -> $LOG_DIR
Ready -> $READY_DIR  (one .ready file per server, created once its port is bound)

Wait for all servers to be ready (check ready files):
  until [ \$(find $READY_DIR -name '*.ready' | wc -l) -eq $TOTAL ]; do sleep 2; done && echo "all $TOTAL servers ready"

Or check log lines:
  grep -c 'lightnav.serve INFO READY' $LOG_DIR/*.log | awk -F: '{s+=\$2} END {print s}'

Stop them:
  awk '{print \$1}' $PID_FILE | xargs -r kill

Then drive any of them with the reference client:
  lightnav-ws-client --server ${URLS[0]} \\
      --video clip.mp4 --instruction "walk down the hallway and stop at the door"

Server URLs: ${URLS[*]}
EOF
