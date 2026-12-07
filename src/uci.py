"""UCI (Universal Chess Interface) engine wrapper for chessbot-rewrite.

Run directly or point lichess-bot at:
  venv/bin/python -u -m uci --run RUN_DIR --step STEP [--device cuda|mps|cpu]

Supports standard UCI commands including Pondering:
  uci, isready, setoption, ucinewgame, position startpos [moves ...],
  go [ponder] [wtime btime winc binc movestogo movetime nodes], ponderhit, stop, quit
"""
from __future__ import annotations

import argparse
import functools
import math
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from bot_base import load_bot
from bots.v11_muon_metal.policy import M_BUCKETS
from engine.game import GameBatch, GameResult, MAX_MOVES_CAPACITY
from tune.score import uci as move_to_uci


def value_to_cp(v: float) -> int:
  """Convert root value in [-1, 1] to centipawns (inverse of Lichess win-prob formula)."""
  p = max(1e-4, min(1.0 - 1e-4, 0.5 * (float(v) + 1.0)))
  return int(round(-math.log((1.0 - p) / p) / 0.00368208))


class UCIEngine:
  def __init__(
    self,
    run_dir: Path,
    step: str,
    device: str,
    max_sims: int = 4194304,
    min_sims: int = 32,
    default_sims: int = 2048,
    max_pending: int = 128,
    vl_mode: int = 2,
    virtual_loss: float = 0.60,
    sync_phases: bool = True,
    cache_log2: int = 22,
    move_overhead_ms: int = 500,
    max_movetime_ms: int = 45000,
    autocast: bool = True,
    fused: bool = True,
    compile_cuda: bool = True,
    ponder: bool = True,
    early_stop: bool = True,
    name: str | None = None,
  ):
    self.run_dir = run_dir.resolve()
    self.step = str(step)
    self.device = device
    self.max_sims = max_sims
    self.min_sims = min_sims
    self.default_sims = min(default_sims, max_sims)
    self.max_pending = max_pending
    self.vl_mode = vl_mode
    self.virtual_loss = virtual_loss
    self.sync_phases = sync_phases
    self.cache_log2 = cache_log2
    self.move_overhead_ms = move_overhead_ms
    self.max_movetime_ms = max_movetime_ms
    self.autocast = autocast
    self.fused = fused
    self.compile_cuda = compile_cuda
    self.ponder_enabled = ponder
    self.early_stop = early_stop
    self.name = name or f"Chessbot ({self.run_dir.name}@{self.step})"

    self.bot = None
    self.batch: GameBatch | None = None
    self.played_moves: list[str] = []
    self._position_valid: bool = True
    self._last_root_val: float | None = None
    self.warmup_sims_per_sec: float = 1000.0
    self.sims_per_sec: float = 1000.0
    self._compiled_active: bool = False
    self._loaded: bool = False

    # Single persistent GPU worker thread so CUDA graphs / torch.compile TLS always stays on one thread
    self._cond = threading.Condition()
    self._searching: bool = False
    self._is_pondering: bool = False
    self._stop_requested: bool = False
    self._ponderhit_received: bool = False
    self._ponderhit_time: float | None = None
    self._out_lock = threading.Lock()
    self._q: queue.Queue = queue.Queue()
    self._worker = threading.Thread(target=self._worker_loop, daemon=True)
    self._worker.start()

  def _emit(self, line: str) -> None:
    with self._out_lock:
      print(line, flush=True)

  def _run_on_worker_sync(self, fn, *args) -> None:
    done = threading.Event()
    self._q.put(("sync", fn, args, done))
    done.wait()

  def _worker_loop(self) -> None:
    while True:
      item = self._q.get()
      kind = item[0]
      if kind == "quit":
        return
      if kind == "sync":
        _, fn, args, done = item
        try:
          fn(*args)
        except Exception:
          traceback.print_exc(file=sys.stderr)
          sys.stderr.flush()
        finally:
          done.set()
      elif kind == "go":
        _, go_args, is_ponder = item
        self._search_worker(go_args, is_ponder)

  def _setup_cuda_compile(self) -> None:
    assert self.bot is not None
    if self.device != "cuda" or not self.compile_cuda or not torch.cuda.is_available():
      return
    try:
      torch.set_float32_matmul_precision("high")
      torch._dynamo.config.recompile_limit = 32
      compiled = torch.compile(self.bot._network, mode="reduce-overhead", dynamic=False)
      mp = self.max_pending
      # Multi-row CUDA graphs avoid padding small collision/drain batches up to 128 rows
      row_buckets = tuple(sorted({r for r in (32, 64, mp) if r <= mp}))
      m_buckets = M_BUCKETS

      # Pre-allocate pinned host + static GPU buffers per (Bp, M) for zero-alloc H2D transfers
      host_bufs: dict[tuple[int, int], torch.Tensor] = {}
      host_np: dict[tuple[int, int], np.ndarray] = {}
      gpu_bufs: dict[tuple[int, int], torch.Tensor] = {}
      for Bp in row_buckets:
        for M in m_buckets:
          cols = 67 + 4 * M
          hb = torch.zeros((Bp, cols), dtype=torch.uint8, pin_memory=True)
          host_bufs[(Bp, M)] = hb
          host_np[(Bp, M)] = hb.numpy()
          gpu_bufs[(Bp, M)] = torch.empty((Bp, cols), dtype=torch.uint8, device="cuda")

      priors_buf = np.zeros((mp, MAX_MOVES_CAPACITY), np.float32)

      @torch.inference_mode()
      def eval_compiled(batch: GameBatch, lanes: np.ndarray, states: np.ndarray):
        N = len(lanes)
        board, castling, ep, _, _, moves, counts = batch.encode(lanes, states)
        max_m = max(int(counts.max()), 1)
        M = next(m for m in m_buckets if m >= max_m)
        Bp = next(r for r in row_buckets if r >= N)

        arr = host_np[(Bp, M)]
        arr[:N, 0:64] = board
        arr[:N, 64] = castling
        # ep is int8 (-1 -> 0, 0..63 -> 1..64 via uint8 wraparound)
        np.add(ep.view(np.uint8), 1, out=arr[:N, 65])
        arr[:N, 66] = counts
        # C++ encode zero-pads moves past counts[i] up to MAX_MOVES_CAPACITY
        arr[:N, 67:] = moves[:, :M, :].reshape(N, 4 * M)
        if Bp > N:
          arr[N:Bp] = arr[0]

        gpu = gpu_bufs[(Bp, M)]
        gpu.copy_(host_bufs[(Bp, M)], non_blocking=True)
        torch.compiler.cudagraph_mark_step_begin()
        out = compiled(gpu, M)
        host = out[:N].cpu().numpy()
        p_out = priors_buf[:N]
        p_out[:, :M] = host[:, :M]
        return p_out, np.ascontiguousarray(host[:, -1])

      # Pre-warm every (Bp, M) bucket during isready so zero graph captures stall the game clock
      with torch.inference_mode():
        for Bp in row_buckets:
          for M in m_buckets:
            arr = host_np[(Bp, M)]
            arr.fill(0)
            arr[:, 66] = 1  # num_moves = 1
            gpu = gpu_bufs[(Bp, M)]
            gpu.copy_(host_bufs[(Bp, M)], non_blocking=False)
            for _ in range(2):
              torch.compiler.cudagraph_mark_step_begin()
              _ = compiled(gpu, M)
        torch.cuda.synchronize()

      self.bot._evaluate = eval_compiled
      self._compiled_active = True
    except Exception as exc:
      print(f"warning: torch.compile disabled ({exc}); falling back to eager CUDA", file=sys.stderr, flush=True)
      self._compiled_active = False

  def _ensure_loaded_worker(self) -> None:
    if self.bot is not None:
      return
    orig_load = torch.load
    torch.load = functools.partial(orig_load, map_location="cpu")
    try:
      # Always apply verified PLAY search params (older sweep run configs like final-scale /
      # final-extend leaked self-play training search params fpu=1.35 / gumbel_m=25 / c_scale=4.18,
      # which loses ~278 Elo vs standard play search in 94_post_audit Phase 0).
      overrides = {
        "n_lanes": 1,
        "n_sims": self.default_sims,
        "node_cap": self.max_sims + 1,
        "batch_size": max(256, self.max_pending),
        "device": self.device,
        "autocast": self.autocast,
        "fused": self.fused,
        "gumbel_m": 16,
        "fpu": 0.4,
        "c_visit": 50.0,
        "c_scale": 1.0,
        "c_puct": 1.5,
        "proven_override": True,
        "forcing": True,
        "forcing_cap": 32,
        "forcing_append": True,
        "root_value_policy": True,
        "max_pending": self.max_pending,
        "vl_mode": self.vl_mode,
        "virtual_loss": self.virtual_loss,
        "sync_phases": self.sync_phases,
        "cache_log2": self.cache_log2,
      }
      self.bot = load_bot(
        self.run_dir.name,
        self.step,
        configs_dir=self.run_dir.parent,
        runs_dir=self.run_dir.parent,
        overrides=overrides,
      )
    finally:
      torch.load = orig_load

    self._setup_cuda_compile()
    self.batch = GameBatch(1, sim_cap=self.max_sims)
    self.played_moves = []
    self._position_valid = True
    self._last_root_val = None

    # Warm up kernels / allocator and calibrate initial sims_per_sec
    warm_sims = min(8192 if self.device == "cuda" else 2048, self.max_sims)
    self.batch.reset_trees()
    self.bot.run_search(
      self.batch, warm_sims, self.bot.config.gumbel_m, 0.0, mask=np.ones(1, bool)
    )
    self.bot.refresh()
    self.batch.reset_trees()
    t0 = time.perf_counter()
    self.bot.run_search(
      self.batch, warm_sims, self.bot.config.gumbel_m, 0.0, mask=np.ones(1, bool)
    )
    dt = max(time.perf_counter() - t0, 1e-3)
    self.warmup_sims_per_sec = warm_sims / dt
    self.sims_per_sec = self.warmup_sims_per_sec
    self.bot.refresh()
    self.batch.reset_trees()
    self._loaded = True
    mode_str = "cuda-compiled" if self._compiled_active else self.device
    print(
      f"loaded {self.name} on {mode_str} "
      f"(play search fpu=0.4 m=16 c_scale=1.0 mp={self.max_pending} vl={self.vl_mode}:{self.virtual_loss} "
      f"max_sims={self.max_sims} cache=2^{self.cache_log2} ponder={self.ponder_enabled} early_stop={self.early_stop}, "
      f"warmup {self.warmup_sims_per_sec:.0f} sims/s)",
      file=sys.stderr,
      flush=True,
    )

  def _stop_and_wait(self) -> None:
    """Stop any in-flight search/ponder and wait until the worker thread is idle."""
    with self._cond:
      if not self._searching:
        return
      self._stop_requested = True
      self._cond.notify_all()
      while self._searching:
        self._cond.wait()

  def _reset_game_worker(self) -> None:
    self._ensure_loaded_worker()
    assert self.batch is not None and self.bot is not None
    self.batch[0].reset()
    self.batch.reset_trees()
    self.bot.refresh()
    self.played_moves = []
    self._position_valid = True
    self._last_root_val = None
    # Reset throughput estimate to conservative opening baseline so endgame cache speedup
    # does not overshoot time on move 1 of the next game.
    self.sims_per_sec = min(self.sims_per_sec, self.warmup_sims_per_sec)

  def _root_legal_uci(self) -> list[str]:
    assert self.batch is not None
    *_, enc_moves, counts = self.batch.encode()
    n_legal = int(counts[0])
    black = bool(self.batch.to_moves()[0] == 1)
    # Copy out immediately because GameBatch.encode() reuses shared buffers during search
    rows = enc_moves[0, :n_legal].copy()
    return [move_to_uci(rows, k, black) for k in range(n_legal)]

  def _extract_pv_uci(self, search, legal_root: list[str], act: int, max_len: int = 10) -> list[str]:
    assert self.batch is not None
    pv: list[str] = [legal_root[act]]
    try:
      states, actions = search.pv(0, max_len=max_len)
      if len(states) <= 1 or int(actions[0]) != act:
        return pv
      root_black = bool(self.batch.to_moves()[0] == 1)
      # Encode states[1:] in one batched call to decode PV moves without mutating root board
      st_arr = states[1:].astype(np.int32)
      ln_arr = np.zeros(len(st_arr), np.int32)
      *_, enc_moves, counts = self.batch.encode(ln_arr, st_arr)
      rows = enc_moves[: len(st_arr)].copy()
      cnts = counts[: len(st_arr)].copy()
      for k in range(len(st_arr)):
        a_k = int(actions[k + 1])
        if 0 <= a_k < int(cnts[k]):
          black_k = root_black ^ ((k + 1) & 1 == 1)
          pv.append(move_to_uci(rows[k], a_k, black_k))
        else:
          break
    except Exception:
      pass
    return pv

  def _replay_from_start(self, moves: list[str]) -> bool:
    assert self.batch is not None
    self.batch[0].reset()
    self.played_moves = []
    self._last_root_val = None
    for mv in moves:
      legal = self._root_legal_uci()
      try:
        found = legal.index(mv)
      except ValueError:
        print(
          f"error: illegal move {mv!r} after {len(self.played_moves)} plies",
          file=sys.stderr,
          flush=True,
        )
        self.batch[0].reset()
        self.played_moves = []
        return False
      self.batch.play_batch(np.array([found], np.int32), mask=np.ones(1, bool))
      self.played_moves.append(mv)
    return True

  def _set_position_worker(self, tokens: list[str]) -> None:
    self._ensure_loaded_worker()
    assert self.batch is not None

    if not tokens:
      self._position_valid = False
      return
    idx = 0
    if tokens[0] == "startpos":
      idx = 1
    elif tokens[0] == "fen":
      if "moves" in tokens:
        idx = tokens.index("moves")
        fen = " ".join(tokens[1:idx])
      else:
        fen = " ".join(tokens[1:])
        idx = len(tokens)
      if not fen.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"):
        print(f"error: custom FEN not supported ({fen})", file=sys.stderr, flush=True)
        self._position_valid = False
        self.played_moves = []
        return
    else:
      print(f"error: unrecognized position command ({tokens[0]!r})", file=sys.stderr, flush=True)
      self._position_valid = False
      self.played_moves = []
      return

    moves: list[str] = []
    if idx < len(tokens) and tokens[idx] == "moves":
      moves = [m.lower() for m in tokens[idx + 1 :]]

    # Incremental replay if moves extends our current valid played_moves prefix
    if (
      self._position_valid
      and len(moves) >= len(self.played_moves)
      and moves[: len(self.played_moves)] == self.played_moves
    ):
      to_play = moves[len(self.played_moves) :]
      for mv in to_play:
        legal = self._root_legal_uci()
        try:
          found = legal.index(mv)
        except ValueError:
          # Retry full replay from startpos in case incremental state ever drifted
          self._position_valid = self._replay_from_start(moves)
          return
        self.batch.play_batch(np.array([found], np.int32), mask=np.ones(1, bool))
        self.played_moves.append(mv)
      self._position_valid = True
    else:
      self._position_valid = self._replay_from_start(moves)

  def _choose_budget(
    self, go_args: dict[str, int], is_ponder: bool = False
  ) -> tuple[int, float | None, float | None, bool]:
    """Return (target_sims, hard_limit_s, ext_limit_s, allow_dynamic_mgmt)."""
    assert self.batch is not None
    if "nodes" in go_args:
      return max(1, min(self.max_sims, go_args["nodes"])), None, None, False

    if "movetime" in go_args:
      target_ms = max(40.0, go_args["movetime"] - self.move_overhead_ms)
      sims = int((target_ms / 1000.0) * self.sims_per_sec)
      if sims >= 512:
        sims = (sims // 256) * 256
      lim_s = target_ms / 1000.0
      return max(self.min_sims, min(self.max_sims, sims)), lim_s, lim_s, False

    is_black = bool(self.batch.to_moves()[0] == 1)
    rem_ms = go_args.get("btime" if is_black else "wtime")
    inc_ms = go_args.get("binc" if is_black else "winc", 0)
    if rem_ms is None:
      return self.default_sims, None, None, False

    # Emergency fast mode when very low on clock so we never flag on time
    if rem_ms <= max(1500, self.move_overhead_ms * 2):
      return self.min_sims, 0.25, 0.25, False

    usable_ms = max(50.0, rem_ms - self.move_overhead_ms)
    movestogo = go_args.get("movestogo")
    if movestogo and movestogo > 0:
      divisor = float(movestogo) + 2.0
    else:
      ply = len(self.played_moves)
      # Deeper middlegame share (and slightly deeper still on Rapid clocks >= 4 min)
      if rem_ms >= 240000:
        divisor = 26.0 if ply < 12 else (18.0 if ply < 60 else 16.0)
      else:
        divisor = 28.0 if ply < 12 else (20.0 if ply < 60 else 18.0)

    target_ms = usable_ms / divisor + 0.80 * inc_ms
    # Under 25s remaining (especially in 0-increment blitz), be extra conservative against sudden nps drops
    if rem_ms < 25000:
      target_ms = min(target_ms, usable_ms / 15.0 + 0.5 * inc_ms)
      eff_nps = 0.75 * self.sims_per_sec
    else:
      eff_nps = self.sims_per_sec

    target_ms = min(target_ms, usable_ms * 0.25, float(self.max_movetime_ms))
    target_ms = max(40.0, target_ms)

    # Hard wall-clock cap prevents any cold-cache or collision overshoot from burning the clock;
    # ext_limit_ms allows a modest 1.35x grace window if the best move flips mid-search on healthy clock.
    hard_limit_ms = min(
      max(target_ms * 1.45, target_ms + 250.0),
      usable_ms * 0.35,
      float(self.max_movetime_ms),
    )
    hard_limit_ms = max(40.0, hard_limit_ms)
    if rem_ms >= 35000:
      ext_limit_ms = min(hard_limit_ms * 1.35, usable_ms * 0.40, float(self.max_movetime_ms))
    else:
      ext_limit_ms = hard_limit_ms

    sims = int((target_ms / 1000.0) * eff_nps)
    # While pondering with healthy clock, allow digging ~1.35x deeper (still capped at max_sims)
    if is_ponder and rem_ms >= 45000:
      sims = int(sims * 1.35)
    # Round sims so C++ Search::schedules stays compact and fast to reuse
    if sims >= 262144:
      sims = (sims // 16384) * 16384
    elif sims >= 32768:
      sims = (sims // 2048) * 2048
    elif sims >= 512:
      sims = (sims // 256) * 256
    return max(self.min_sims, min(self.max_sims, sims)), hard_limit_ms / 1000.0, ext_limit_ms / 1000.0, True

  def _wait_ponder_release(self) -> bool:
    """Block until ponderhit or stop arrives. Returns True if ponderhit, False if stopped."""
    with self._cond:
      while not self._ponderhit_received and not self._stop_requested:
        self._cond.wait()
      return self._ponderhit_received and not self._stop_requested

  def _search_worker(self, go_args: dict[str, int], is_ponder: bool) -> None:
    try:
      self._ensure_loaded_worker()
      assert self.batch is not None and self.bot is not None
      if not self._position_valid or int(self.batch.results()[0]) != int(GameResult.ONGOING):
        if is_ponder:
          self._wait_ponder_release()
        self._emit("bestmove 0000")
        return

      legal = self._root_legal_uci()
      n_legal = len(legal)
      if n_legal == 0:
        if is_ponder:
          self._wait_ponder_release()
        self._emit("bestmove 0000")
        return

      if n_legal == 1:
        mv = legal[0]
        if is_ponder:
          hit = self._wait_ponder_release()
          if hit:
            self._emit(f"info depth 1 nodes 1 time 1 pv {mv}")
          self._emit(f"bestmove {mv}")
        else:
          self._emit(f"info depth 1 nodes 1 time 1 pv {mv}")
          self._emit(f"bestmove {mv}")
        return

      n_sims, hard_limit_s, ext_limit_s, allow_dynamic = self._choose_budget(go_args, is_ponder=is_ponder)
      m = min(self.bot.config.gumbel_m, n_legal)
      prev_val = self._last_root_val

      t0 = time.perf_counter()
      deadline = None if (is_ponder or hard_limit_s is None) else (t0 + hard_limit_s)
      deadline_base = t0
      extended = False
      last_best_a = -1
      best_flips = 0
      check_step = max(2048, n_sims // 8)
      next_check_sim = check_step

      self.batch.reset_trees()
      search = self.bot.search_for(self.batch)
      lanes = np.array([0], np.int32)
      gumbel = np.zeros((1, n_legal), np.float32)
      search.begin(lanes, n_sims, m, gumbel)

      stopped = False
      timed_out = False
      early_stopped = False
      iters = 0
      while True:
        if self._stop_requested:
          stopped = True
          break
        if deadline is None and hard_limit_s is not None and self._ponderhit_time is not None:
          deadline_base = self._ponderhit_time
          deadline = deadline_base + hard_limit_s
        now = time.perf_counter()
        if deadline is not None and now >= deadline:
          timed_out = True
          break

        req_lanes, req_states = search.run(len(search._req_lanes))
        if not len(req_lanes):
          break
        priors, values = self.bot._evaluate(self.batch, req_lanes, req_states)
        search.cache_evals(req_lanes, req_states, priors, values)

        # Periodic cheap root inspection for mate-in-1 / trivial recapture early stop / instability extension
        iters += 1
        if allow_dynamic and self.early_stop and (not is_ponder or self._ponderhit_received) and (iters & 15) == 0:
          info = search.root_top2(0)
          if info is not None:
            a1, a2, n1, n2, q1, q2, p1, has_mate, sim = info
            if has_mate:
              early_stopped = True
              break
            if sim >= next_check_sim:
              next_check_sim = sim + check_step
              if last_best_a >= 0 and a1 != last_best_a:
                best_flips += 1
                # Best move flipped past 40% of search: extend hard deadline to protect tactical resolution
                if (
                  not extended
                  and sim >= int(n_sims * 0.40)
                  and deadline is not None
                  and ext_limit_s is not None
                  and ext_limit_s > hard_limit_s
                ):
                  deadline = deadline_base + ext_limit_s
                  extended = True
              last_best_a = a1

              # Early stop on obvious forced recaptures or crushing only-moves (banks clock for hard moves)
              dt_now = time.perf_counter() - t0
              # Skip early-stop on sharp positive eval spikes (e.g. poisoned captures / sacs) and require
              # runner-up n2 >= n1 // 2 so runner-up Q is not noisy from an early halving cut.
              eval_spiked = (prev_val is not None) and ((q1 - prev_val) >= 0.25)
              if (
                not eval_spiked
                and best_flips == 0
                and a1 >= 0
                and a2 >= 0
                and n1 >= 512
                and n2 >= max(128, n1 // 2)
                and dt_now >= 0.35
              ):
                gap = q1 - q2
                if sim >= max(2048, n_sims // 4) and p1 >= 0.88 and gap >= 0.35:
                  early_stopped = True
                  break
                if sim >= max(4096, n_sims // 2) and gap >= 0.50:
                  early_stopped = True
                  break

      dt = max(time.perf_counter() - t0, 1e-4)

      # Fast exit on ponder miss (stop arrived before ponderhit): GUI ignores bestmove
      if stopped and is_ponder and not self._ponderhit_received:
        self._emit(f"bestmove {legal[0]}")
        return

      early_exit = stopped or timed_out or early_stopped
      if early_exit:
        ok = search.finalize(0)
        done = search.take_finished()
        if not ok:
          if is_ponder and not stopped:
            self._wait_ponder_release()
          self._emit(f"bestmove {legal[0]}")
          return
      else:
        done = search.take_finished()
        if len(done) != 1:
          if is_ponder:
            self._wait_ponder_release()
          self._emit(f"bestmove {legal[0]}")
          return

      chosen, _policy, root_value, nodes_arr = search.results(lanes)
      search.stats()  # reset per-move counters

      nodes = int(nodes_arr[0])
      # Update throughput conservatively (capped at 1.25x cold warmup speed)
      # so cache-heavy quiet moves do not over-inflate n_sims for sharp middlegame positions.
      if not early_exit and n_sims >= 256 and dt >= 0.02:
        measured = min(n_sims / dt, self.warmup_sims_per_sec * 1.25)
        self.sims_per_sec = 0.7 * self.sims_per_sec + 0.3 * measured
      elif timed_out and nodes >= 256 and dt >= 0.05:
        measured = min(nodes / dt, self.warmup_sims_per_sec * 1.25)
        self.sims_per_sec = 0.5 * self.sims_per_sec + 0.5 * measured

      act = int(chosen[0])
      if not (0 <= act < n_legal):
        print(
          f"error: out-of-range action {act} (n_legal={n_legal}), falling back to 0",
          file=sys.stderr,
          flush=True,
        )
        act = 0

      pv = self._extract_pv_uci(search, legal, act, max_len=10)
      mv = pv[0]
      ponder_mv = pv[1] if (self.ponder_enabled and len(pv) >= 2) else None
      val = float(root_value[0])
      cp = value_to_cp(val)
      nps = int(round(nodes / dt))
      time_ms = int(round(dt * 1000))
      depth = max(1, int(math.log2(max(nodes, 2))))
      pv_str = " ".join(pv)

      if is_ponder and not stopped:
        # UCI rule: never emit bestmove during ponder until ponderhit or stop arrives
        hit = self._wait_ponder_release()
        if not hit:
          self._emit(f"bestmove {mv}")
          return

      self._last_root_val = val
      self._emit(
        f"info depth {depth} nodes {nodes} nps {nps} time {time_ms} score cp {cp} pv {pv_str}"
      )
      if ponder_mv:
        self._emit(f"bestmove {mv} ponder {ponder_mv}")
      else:
        self._emit(f"bestmove {mv}")
    except Exception:
      traceback.print_exc(file=sys.stderr)
      sys.stderr.flush()
      try:
        legal = self._root_legal_uci() if (self.batch is not None and self._position_valid) else []
        mv = legal[0] if legal else "0000"
      except Exception:
        mv = "0000"
      if is_ponder:
        self._wait_ponder_release()
      self._emit(f"bestmove {mv}")
    finally:
      with self._cond:
        self._searching = False
        self._is_pondering = False
        self._cond.notify_all()

  def go(self, tokens: list[str]) -> None:
    self._stop_and_wait()

    is_ponder = False
    go_args: dict[str, int] = {}
    i = 0
    int_keys = {"wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes", "depth"}
    while i < len(tokens):
      k = tokens[i]
      if k == "ponder":
        is_ponder = True
        i += 1
      elif k in int_keys and i + 1 < len(tokens):
        try:
          go_args[k] = int(tokens[i + 1])
        except ValueError:
          pass
        i += 2
      else:
        i += 1

    with self._cond:
      self._searching = True
      self._is_pondering = is_ponder
      self._stop_requested = False
      self._ponderhit_received = not is_ponder
      self._ponderhit_time = None

    self._q.put(("go", go_args, is_ponder))

  def handle_ponderhit(self) -> None:
    with self._cond:
      if self._searching and self._is_pondering:
        self._ponderhit_received = True
        self._ponderhit_time = time.perf_counter()
        self._is_pondering = False
        self._cond.notify_all()

  def handle_setoption(self, tokens: list[str]) -> None:
    if "name" not in tokens:
      return
    name_idx = tokens.index("name") + 1
    if "value" in tokens:
      val_idx = tokens.index("value")
      opt_name = " ".join(tokens[name_idx:val_idx]).strip().lower()
      opt_val = " ".join(tokens[val_idx + 1 :]).strip()
    else:
      opt_name = " ".join(tokens[name_idx:]).strip().lower()
      opt_val = ""
    try:
      if opt_name == "simulations":
        self.default_sims = max(1, min(self.max_sims, int(opt_val)))
      elif opt_name == "moveoverhead":
        self.move_overhead_ms = max(0, int(opt_val))
      elif opt_name == "maxmovetime":
        self.max_movetime_ms = max(100, int(opt_val))
      elif opt_name == "ponder":
        self.ponder_enabled = opt_val.lower() in ("true", "1", "yes", "on")
    except ValueError:
      pass

  def loop(self) -> None:
    for raw in sys.stdin:
      line = raw.strip()
      if not line:
        continue
      tokens = line.split()
      cmd = tokens[0]
      try:
        if cmd == "uci":
          self._emit(f"id name {self.name}")
          self._emit("id author Sriman Selvakumaran")
          self._emit(
            f"option name Ponder type check default {'true' if self.ponder_enabled else 'false'}"
          )
          self._emit(
            f"option name Simulations type spin default {self.default_sims} min 1 max {self.max_sims}"
          )
          self._emit(
            f"option name MoveOverhead type spin default {self.move_overhead_ms} min 0 max 5000"
          )
          self._emit(
            f"option name MaxMoveTime type spin default {self.max_movetime_ms} min 100 max 120000"
          )
          self._emit("uciok")
        elif cmd == "isready":
          if not self._loaded:
            self._run_on_worker_sync(self._ensure_loaded_worker)
          self._emit("readyok")
        elif cmd == "setoption":
          self.handle_setoption(tokens[1:])
        elif cmd == "ucinewgame":
          self._stop_and_wait()
          self._run_on_worker_sync(self._reset_game_worker)
        elif cmd == "position":
          self._stop_and_wait()
          self._run_on_worker_sync(self._set_position_worker, tokens[1:])
        elif cmd == "go":
          self.go(tokens[1:])
        elif cmd == "ponderhit":
          self.handle_ponderhit()
        elif cmd == "stop":
          self._stop_and_wait()
        elif cmd == "quit":
          self._stop_and_wait()
          self._q.put(("quit",))
          break
      except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
    self._stop_and_wait()
    self._q.put(("quit",))


def main() -> None:
  p = argparse.ArgumentParser(prog="python -m uci")
  p.add_argument("--run", required=True, help="Run directory containing config.json and checkpoints/")
  p.add_argument("--step", required=True, help="Checkpoint step name (e.g. 62000 or 80000)")
  p.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
  p.add_argument("--max-sims", type=int, default=4194304)
  p.add_argument("--min-sims", type=int, default=32)
  p.add_argument("--sims", type=int, default=2048, help="Default sims when no clock is sent")
  p.add_argument("--max-pending", type=int, default=128)
  p.add_argument("--vl-mode", type=int, default=2)
  p.add_argument("--virtual-loss", type=float, default=0.60)
  p.add_argument("--no-sync-phases", action="store_true")
  p.add_argument("--cache-log2", type=int, default=22)
  p.add_argument("--move-overhead", type=int, default=500, help="Local engine clock safety margin in ms")
  p.add_argument("--max-movetime", type=int, default=45000, help="Max ms per move")
  p.add_argument("--no-autocast", action="store_true")
  p.add_argument("--no-fused", action="store_true")
  p.add_argument("--no-compile", action="store_true")
  p.add_argument("--no-ponder", action="store_true")
  p.add_argument("--no-early-stop", action="store_true")
  p.add_argument("--name", default=None)
  args = p.parse_args()

  engine = UCIEngine(
    run_dir=Path(args.run),
    step=args.step,
    device=args.device,
    max_sims=args.max_sims,
    min_sims=args.min_sims,
    default_sims=args.sims,
    max_pending=args.max_pending,
    vl_mode=args.vl_mode,
    virtual_loss=args.virtual_loss,
    sync_phases=not args.no_sync_phases,
    cache_log2=args.cache_log2,
    move_overhead_ms=args.move_overhead,
    max_movetime_ms=args.max_movetime,
    autocast=not args.no_autocast,
    fused=not args.no_fused,
    compile_cuda=not args.no_compile,
    ponder=not args.no_ponder,
    early_stop=not args.no_early_stop,
    name=args.name,
  )
  engine.loop()


if __name__ == "__main__":
  main()
