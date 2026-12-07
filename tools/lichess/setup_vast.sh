#!/usr/bin/env bash
# Setup script to run on a fresh Vast.ai GPU box (as root):
#   bash setup_vast.sh CKPT_TAR_GZ RUN_NAME STEP
# Expects:
#   - /root/LICHESS.env (APIKEY="...")
#   - /root/<CKPT_TAR_GZ> containing <RUN_NAME>/config.json and <RUN_NAME>/checkpoints/<STEP>/state.pt
#   - /root/src_overlay.tar.gz (optional, for local uncommitted src/uci.py, src/search/v11_gumbel_cpp/*, tools/lichess/*)
# Environment:
#   - BRANCH: git branch to clone (default: audit-bug-fixes)
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: bash setup_vast.sh CKPT_TAR_GZ RUN_NAME STEP" >&2
  exit 1
fi

CKPT_TAR="$1"
RUN_NAME="$2"
STEP="$3"
REPO=/root/chessbot

{ command -v git && command -v tmux && command -v c++ && command -v curl && ls /usr/include/python3.*/Python.h; } >/dev/null 2>&1 ||
  { apt-get update -qq && apt-get install -yqq git tmux build-essential curl python3-dev >/dev/null; }

[ -d "$REPO" ] || git clone -q -b "${BRANCH:-lichess-uci-bot}" https://github.com/sselvakumaran/chessbot.git "$REPO"
cd "$REPO"

if [[ -f /root/src_overlay.tar.gz ]]; then
  tar -xzf /root/src_overlay.tar.gz -C "$REPO"
fi

mkdir -p "$REPO/runs/lichess"
tar -xzf "$CKPT_TAR" -C "$REPO/runs/lichess"
cp /root/LICHESS.env "$REPO/LICHESS.env"
chmod 600 "$REPO/LICHESS.env"

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
export PATH="$HOME/.local/bin:$PATH"
if [[ ! -d venv ]]; then
  if python3 -c 'import sys; assert sys.version_info >= (3, 11)' 2>/dev/null; then
    uv venv -q --python "$(command -v python3)" venv
  else
    uv venv -q --python 3.11 venv
  fi
fi
uv pip install -q --python venv/bin/python torch==2.13.0 numpy==2.4.6 tornado -e .
make -s

# Verify required UCI search symbols are compiled into libchess.so (fail loud rather than silently disabling ponder)
for sym in v11_gumbel_cpp_pv v11_gumbel_cpp_finalize v11_gumbel_cpp_root_top2; do
  if ! nm -D lib/libchess.so | grep -q " $sym\$"; then
    echo "error: missing $sym in lib/libchess.so — check BRANCH or src_overlay.tar.gz" >&2
    exit 1
  fi
done

tmux kill-session -t lichess 2>/dev/null || true
tmux new-session -d -s lichess -c "$REPO" \
  "while true; do CUDA_VISIBLE_DEVICES=0 bash tools/lichess/run.sh runs/lichess/$RUN_NAME $STEP cuda 2>&1 | tee -a runs/lichess/lichess.log; echo \"[watchdog] lichess-bot exited at \$(date), restarting in 10s...\" | tee -a runs/lichess/lichess.log; sleep 10; done"

echo "Lichess bot started in tmux session 'lichess' (log: $REPO/runs/lichess/lichess.log)"
