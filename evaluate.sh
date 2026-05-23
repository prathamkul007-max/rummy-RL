#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="$SCRIPT_DIR"
export NUMBA_CACHE_DIR="${SCRIPT_DIR}/.numba_cache"

if command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=(uv run --group train python)
elif [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_CMD=("$SCRIPT_DIR/.venv/bin/python")
else
    echo "Error: no Python interpreter found." >&2
    exit 1
fi

# Split args: leading positional args are checkpoints, rest are flags.
# Usage: ./evaluate.sh ckpt1.pt [ckpt2.pt ...] [--games N] [--opponents ...] [...]
CKPTS=()
FLAGS=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == --* || "$1" == -h ]]; then
        FLAGS+=("$@")
        break
    fi
    CKPTS+=("$1")
    shift
done

if [[ ${#CKPTS[@]} -eq 0 ]]; then
    exec "${PYTHON_CMD[@]}" examples/evaluate_checkpoints.py --help
fi

# Extract --games value from FLAGS for output file naming (default 1000).
GAMES=1000
for ((i=0; i<${#FLAGS[@]}; i++)); do
    if [[ "${FLAGS[$i]}" == --games && $((i+1)) -lt ${#FLAGS[@]} ]]; then
        GAMES="${FLAGS[$((i+1))]}"
    fi
done

# Build output name from checkpoint stems.
# Single: stem_games  Multiple: stem1+N_games
FIRST_STEM="$(basename "${CKPTS[0]%.pt}")"
if [[ ${#CKPTS[@]} -eq 1 ]]; then
    NAME="${FIRST_STEM}_${GAMES}"
else
    EXTRA=$(( ${#CKPTS[@]} - 1 ))
    NAME="${FIRST_STEM}+${EXTRA}_${GAMES}"
fi

mkdir -p "$SCRIPT_DIR/evals"
FLAGS+=(--csv "$SCRIPT_DIR/evals/${NAME}.csv" --json "$SCRIPT_DIR/evals/${NAME}.json")

exec "${PYTHON_CMD[@]}" examples/evaluate_checkpoints.py \
    --checkpoints "${CKPTS[@]}" "${FLAGS[@]}"
