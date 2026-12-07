#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/venv/bin/python"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
else
  PYTHON="python3"
fi

RUN_DIR="${CHESSBOT_RUN:?set CHESSBOT_RUN to the run directory}"
STEP="${CHESSBOT_STEP:?set CHESSBOT_STEP to the checkpoint step}"
DEVICE="${CHESSBOT_DEVICE:-auto}"
MAX_SIMS="${CHESSBOT_MAX_SIMS:-4194304}"
MAX_PENDING="${CHESSBOT_MAX_PENDING:-128}"
CACHE_LOG2="${CHESSBOT_CACHE_LOG2:-22}"
MAX_MOVETIME="${CHESSBOT_MAX_MOVETIME:-45000}"

ARGS=(
  -u -m uci
  --run "$RUN_DIR"
  --step "$STEP"
  --max-sims "$MAX_SIMS"
  --max-pending "$MAX_PENDING"
  --cache-log2 "$CACHE_LOG2"
  --move-overhead 500
  --max-movetime "$MAX_MOVETIME"
)
if [[ "$DEVICE" != "auto" ]]; then
  ARGS+=(--device "$DEVICE")
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$REPO_ROOT/runs/lichess/inductor_cache}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
exec "$PYTHON" "${ARGS[@]}"
