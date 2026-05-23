#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR" checkpoints

# ── Tuning knobs ─────────────────────────────────────────────────────
# CPU: 8 cores / GPU: ~18GB. With BC warm-start + self-play, workers are cheap — scale N_ENVS freely.
# 8 workers * 16 envs = 128 envs ≈ 1750 sps on this machine.
N_ENVS="${N_ENVS:-128}"
N_WORKERS="${N_WORKERS:-8}"
STEPS_PER_ENV="${STEPS_PER_ENV:-256}"
TOTAL_UPDATES="${TOTAL_UPDATES:-10000}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"

# ── Environment variables ────────────────────────────────────────────
# Keep thread counts low: workers run in parallel, over-subscription hurts.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=2
export NUMBA_CACHE_DIR="${SCRIPT_DIR}/.numba_cache"
export MELDMASTER_TORCH_COMPILE=1
export NUMBA_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$SCRIPT_DIR"

# ── Python interpreter ───────────────────────────────────────────────
if command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=(uv run --group train python)
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD=(python)
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD=(python3)
else
    echo "Error: no Python interpreter found." >&2
    exit 1
fi

# ── Helpers ──────────────────────────────────────────────────────────
_get_pid() {
    local pid=""
    if [[ -f "$LOG_DIR/latest_training.pid" ]]; then
        pid="$(cat "$LOG_DIR/latest_training.pid" 2>/dev/null || true)"
        if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
            echo "$pid"
            return
        fi
    fi
    pgrep -f 'examples/train.py' | head -1 || true
}

# ── Subcommands ──────────────────────────────────────────────────────
cmd_start() {
    local FRESH=false
    local RESUME_PATH=""
    local NO_CURRICULUM=false
    local EXTRA_ARGS=()

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --fresh)         FRESH=true; shift ;;
            --resume)        shift; RESUME_PATH="${1:-}"; shift ;;
            --no-curriculum) NO_CURRICULUM=true; shift ;;
            *)               EXTRA_ARGS+=("$1"); shift ;;
        esac
    done

    if [[ "$FRESH" == false && -z "$RESUME_PATH" ]]; then
        local latest
        latest="$(ls -t checkpoints/*.pt 2>/dev/null | head -1 || true)"
        if [[ -n "$latest" ]]; then
            RESUME_PATH="$latest"
        fi
    fi

    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    if [[ "$NO_CURRICULUM" == true ]]; then
        RUN_NAME="rummy_nocurriculum_${TIMESTAMP}"
    else
        RUN_NAME="rummy_${TIMESTAMP}"
    fi
    LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

    TRAIN_ARGS=(
        --n-envs "$N_ENVS"
        --n-workers "$N_WORKERS"
        --steps-per-env "$STEPS_PER_ENV"
        --updates "$TOTAL_UPDATES"
        --hidden-dim "$HIDDEN_DIM"
        --run-name "$RUN_NAME"
        --save-dir checkpoints
        --wandb
        --seed 42
    )

    if [[ "$NO_CURRICULUM" == true ]]; then
        TRAIN_ARGS+=(--no-curriculum)
        echo "Mode: no-curriculum ablation (fixed opponents, no self-play)"
    fi

    if [[ -n "$RESUME_PATH" ]]; then
        TRAIN_ARGS+=(--resume "$RESUME_PATH")
        echo "Resuming from: $RESUME_PATH"
    else
        echo "Starting fresh training"
    fi

    echo "Run: $RUN_NAME  Log: $LOG_FILE"

    nohup "${PYTHON_CMD[@]}" examples/train.py \
        "${TRAIN_ARGS[@]}" \
        "${EXTRA_ARGS[@]}" \
        > "$LOG_FILE" 2>&1 &

    PID=$!
    echo "$PID" > "${LOG_DIR}/${RUN_NAME}.pid"
    echo "$PID" > "${LOG_DIR}/latest_training.pid"
    echo "$RUN_NAME" > "${LOG_DIR}/latest_training.run"
    echo "$LOG_FILE" > "${LOG_DIR}/latest_training.log"

    sleep 2
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "Failed to start. Last log:" >&2
        tail -n 40 "$LOG_FILE" >&2 || true
        exit 1
    fi

    echo "PID: $PID"
    echo "Monitor: tail -f $LOG_FILE"
    echo "Stop:    ./train.sh stop"
}

cmd_stop() {
    local pid
    pid=$(_get_pid)
    if [[ -z "$pid" ]]; then
        echo "No training process found."
        exit 0
    fi
    echo "Stopping PID $pid..."
    kill -INT "$pid" 2>/dev/null || true
    for i in $(seq 1 20); do
        kill -0 "$pid" 2>/dev/null || { echo "Stopped."; return; }
        sleep 1
    done
    kill -TERM "$pid" 2>/dev/null || true
    sleep 5
    kill -KILL "$pid" 2>/dev/null || true
    echo "Killed."
}

cmd_status() {
    local pid
    pid=$(_get_pid)
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        echo "RUNNING (PID $pid)"
        local log_file=""
        [[ -f "$LOG_DIR/latest_training.log" ]] && log_file="$(cat "$LOG_DIR/latest_training.log")"
        [[ -n "$log_file" && -f "$log_file" ]] && tail -n 5 "$log_file"
    else
        echo "STOPPED"
    fi
}

# ── Main ─────────────────────────────────────────────────────────────
case "${1:-}" in
    start)  shift; cmd_start "$@" ;;
    stop)   cmd_stop ;;
    status) cmd_status ;;
    *)      echo "Usage: ./train.sh {start|stop|status} [--fresh|--resume PATH|--no-curriculum] [extra train.py args...]"; exit 1 ;;
esac
