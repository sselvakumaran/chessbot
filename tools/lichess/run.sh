#!/usr/bin/env bash
# Run sselvakumaran-bot on Lichess using LICHESS.env (APIKEY="...").
#
# Usage:
#   bash tools/lichess/run.sh RUN_DIR STEP [DEVICE]
# Example (local Mac):
#   bash tools/lichess/run.sh ~/dev/apps/chessbot_ablations/91_final_run/ckpts/final-extend 80000 mps
# Example (Vast.ai CUDA):
#   bash tools/lichess/run.sh runs/lichess/final-extend 80000 cuda
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: bash tools/lichess/run.sh RUN_DIR STEP [DEVICE]" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUN_DIR="$(cd "$1" && pwd)"
STEP="$2"
DEVICE="${3:-auto}"

ENV_FILE="${LICHESS_ENV:-$REPO_ROOT/LICHESS.env}"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "missing $ENV_FILE (expected APIKEY=\"...\")" >&2
  exit 1
fi

# Clone & pin lichess-bot locally (gitignored)
LICHESS_BOT_COMMIT="a31b965a8eda79f3a8ec76b49ef9349fbf6c63bd"
BOT_DIR="$SCRIPT_DIR/lichess-bot"
if [[ ! -d "$BOT_DIR" ]]; then
  git clone --no-checkout https://github.com/lichess-bot-devs/lichess-bot.git "$BOT_DIR"
  git -C "$BOT_DIR" checkout -q "$LICHESS_BOT_COMMIT"
fi

if [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/venv/bin/python"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
else
  PYTHON="python3"
fi

if ! "$PYTHON" -c "import chess, yaml, requests, backoff, rich" 2>/dev/null; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYTHON" -r "$BOT_DIR/requirements.txt"
  else
    "$PYTHON" -m pip install -q -r "$BOT_DIR/requirements.txt"
  fi
fi

chmod +x "$SCRIPT_DIR/engine.sh"
mkdir -p "$SCRIPT_DIR/pgns" "$REPO_ROOT/runs/lichess/inductor_cache"

# Read APIKEY directly from ENV_FILE inside Python so the secret never appears in argv / ps
RUNTIME_CFG="$SCRIPT_DIR/config.runtime.yml"
umask 077
python3 - "$SCRIPT_DIR/config.yml" "$RUNTIME_CFG" "$SCRIPT_DIR" "$SCRIPT_DIR/pgns" "$ENV_FILE" << 'PY'
import re, sys
src, dst, eng_dir, pgn_dir, env_file = sys.argv[1:]
env_txt = open(env_file).read()
m = re.search(r'APIKEY\s*=\s*"?([^"\s\n]+)"?', env_txt)
if not m:
  sys.exit(f"APIKEY not found in {env_file}")
token = m.group(1)
txt = open(src).read()
txt = txt.replace("__LICHESS_TOKEN__", token)
txt = txt.replace("__ENGINE_DIR__", eng_dir)
txt = txt.replace("__PGN_DIR__", pgn_dir)
open(dst, "w").write(txt)
PY

export CHESSBOT_RUN="$RUN_DIR"
export CHESSBOT_STEP="$STEP"
export CHESSBOT_DEVICE="$DEVICE"
export CHESSBOT_MAX_SIMS="${CHESSBOT_MAX_SIMS:-4194304}"
export CHESSBOT_MAX_PENDING="${CHESSBOT_MAX_PENDING:-128}"
export CHESSBOT_CACHE_LOG2="${CHESSBOT_CACHE_LOG2:-22}"
export CHESSBOT_MAX_MOVETIME="${CHESSBOT_MAX_MOVETIME:-30000}"

echo "Starting lichess-bot with $RUN_DIR @ $STEP (device=$DEVICE, max_sims=$CHESSBOT_MAX_SIMS, mp=$CHESSBOT_MAX_PENDING, cache=2^$CHESSBOT_CACHE_LOG2)"
exec "$PYTHON" -u "$BOT_DIR/lichess-bot.py" --config "$RUNTIME_CFG"
