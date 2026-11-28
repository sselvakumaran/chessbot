"""play loss of a run's checkpoints on positions with Stockfish labels: the expected-score loss (x100, lower = better)
of the move the bot's play search picks. Every run plays with the recipe's play settings at `sims` simulations, so runs
differ only by their weights.
  python -m tune.score [--out FILE] SWEEP_CONFIG RUN_DIR STEP [STEP ...]"""
from bot_base import load_bot
from engine.game import GameBatch, GameResult
from pathlib import Path
import argparse
import json
import sys

import numpy as np

PROMOTION = {3: "n", 4: "b", 5: "r", 6: "q"}

def uci(row: np.ndarray, k: int, black: bool) -> str:
  "move k of a lane's encoded legal moves"
  f, t, kind = (int(x) for x in row[k, :3])
  if black: f, t = f ^ 56, t ^ 56
  return "".join(chr(97 + s % 8) + str(s // 8 + 1) for s in (f, t)) + PROMOTION.get(kind, "")

def main() -> None:
  parser = argparse.ArgumentParser(prog="python -m tune.score")
  parser.add_argument("--out", help="write JSON results atomically to this path (in addition to stdout)")
  parser.add_argument("sweep")
  parser.add_argument("run_dir")
  parser.add_argument("steps", nargs="+")
  args = parser.parse_args()

  sweep, run_dir = json.loads(Path(args.sweep).read_text()), Path(args.run_dir).resolve()
  s = sweep["score"]
  positions = {r["id"]: r["moves"] for r in map(json.loads, Path(s["positions"]).expanduser().read_text().splitlines())}
  labels = sorted(map(json.loads, Path(s["labels"]).expanduser().read_text().splitlines()), key=lambda r: r["id"])
  games = [positions[r["id"]] for r in labels]
  recipe = json.loads(Path(sweep["recipe"]).read_text())
  play = {k: v for k, v in recipe.items() if k not in ("version", "model", "train")}
  device = json.loads((run_dir / "config.json").read_text())["device"] # scored on the device the run trained on
  play.update(n_lanes=s["lanes"], n_sims=s["sims"], device=device, node_cap=max(recipe["node_cap"], s["sims"] + 1))

  # one lane per game, replayed to the end of its move list
  batch = GameBatch(len(games), sim_cap=play["node_cap"])
  for ply in range(max(map(len, games))):
    *_, moves, counts = batch.encode()
    black = batch.to_moves() == 1
    # a game the engine already ended (e.g. insufficient material) is not replayed further
    mask = np.array([ply < len(game) for game in games]) & (batch.results() == int(GameResult.ONGOING))
    actions = [
      next(k for k in range(counts[i]) if uci(moves[i], k, black[i]) == game[ply]) if live else 0
      for i, (game, live) in enumerate(zip(games, mask))
    ]
    batch.play_batch(np.array(actions, np.int32), mask=mask)
  *_, moves, counts = batch.encode()
  black = batch.to_moves() == 1
  legal = [[uci(moves[i], k, black[i]) for k in range(counts[i])] for i in range(len(games))]
  live = batch.results() == int(GameResult.ONGOING) # finished games: every move is equal, loss 0

  expected = lambda cp: 1 / (1 + np.exp(-0.00368208 * cp)) # expected score from centipawns (Lichess)
  out = {}
  for step in args.steps:
    bot = load_bot(run_dir.name, step, configs_dir=run_dir.parent, runs_dir=run_dir.parent, overrides=play)
    batch.reset_trees()
    bot.refresh()
    chosen, _ = bot.select_moves(batch, mask=live)
    losses = []
    unlabeled = 0
    for i, r in enumerate(labels):
      if not live[i]:
        losses.append(0.0)
        continue
      u = legal[i][int(chosen[i])]
      best_cp = max(r["cp"].values())
      if u in r["cp"]:
        losses.append(expected(best_cp) - expected(r["cp"][u]))
      else:
        # penalize unlabeled moves as worst labeled move instead of silently dropping them with nanmean
        unlabeled += 1
        losses.append(expected(best_cp) - expected(min(r["cp"].values())))
    if unlabeled:
      print(f"warning: step {step} picked {unlabeled}/{len(labels)} unlabeled moves", file=sys.stderr, flush=True)
    out[step] = float(np.mean(losses) * 100)
  payload = json.dumps(out)
  if args.out:
    dest = Path(args.out)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(payload)
    tmp.replace(dest)
  print(payload)

if __name__ == "__main__":
  main()
