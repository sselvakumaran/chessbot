"""Unit tests for v11_gumbel_cpp PV/finalize/vl_mode/root_top2 and UCIEngine protocol/hardening."""
from __future__ import annotations

import threading
import time
import types
from pathlib import Path

import numpy as np

from engine.game import GameBatch, MAX_MOVES_CAPACITY
from search.v11_gumbel_cpp import GumbelSearch
from tune.score import uci as move_to_uci
from uci import UCIEngine


class _MockBot:
  """Minimal deterministic bot for fast CPU unit tests of UCIEngine."""

  def __init__(self, preferred_action: int = 5, eval_delay_s: float = 0.0, max_pending: int = 4, vl_mode: int = 2):
    self.preferred_action = preferred_action
    self.eval_delay_s = eval_delay_s
    self.config = types.SimpleNamespace(gumbel_m=8)
    self._searches: dict[int, GumbelSearch] = {}
    self.max_pending = max_pending
    self.vl_mode = vl_mode

  def search_for(self, batch: GameBatch) -> GumbelSearch:
    key = id(batch)
    if key not in self._searches:
      self._searches[key] = GumbelSearch(
        batch,
        cache_log2=10,
        c_puct=1.5,
        fpu=0.4,
        c_visit=50.0,
        c_scale=1.0,
        proven_override=True,
        forcing=True,
        forcing_cap=32,
        forcing_append=True,
        root_value_policy=True,
        max_pending=self.max_pending,
        vl_mode=self.vl_mode,
        virtual_loss=0.15 if self.vl_mode == 3 else 0.2,
        sync_phases=True,
      )
    return self._searches[key]

  def _evaluate(self, batch: GameBatch, lanes: np.ndarray, states: np.ndarray):
    if self.eval_delay_s > 0:
      time.sleep(self.eval_delay_s)
    *_, counts = batch.encode(lanes, states)
    n = len(lanes)
    priors = np.zeros((n, MAX_MOVES_CAPACITY), np.float32)
    values = np.zeros(n, np.float32)
    for k in range(n):
      m = int(counts[k])
      if m <= 0:
        continue
      priors[k, :m] = 0.01 / max(m, 1)
      # Strongly favor preferred_action at root (state 0) and high-index move below root
      fav = self.preferred_action if int(states[k]) == 0 else min(1, m - 1)
      fav = min(fav, m - 1)
      priors[k, fav] = 0.99
      priors[k, :m] /= priors[k, :m].sum()
      # Also give the preferred child a higher value (negated for mover at depth 1)
      values[k] = 0.0 if int(states[k]) == 0 else -0.4
    return priors, values

  def refresh(self) -> None:
    for s in self._searches.values():
      s.clear_cache()


def _make_mock_engine(
  preferred_action: int = 5,
  eval_delay_s: float = 0.0,
  max_sims: int = 2048,
  move_overhead_ms: int = 50,
  ponder: bool = True,
  vl_mode: int = 2,
  early_stop: bool = True,
) -> tuple[UCIEngine, list[str]]:
  eng = UCIEngine(
    run_dir=Path("."),
    step="0",
    device="cpu",
    max_sims=max_sims,
    min_sims=8,
    default_sims=64,
    max_pending=4,
    cache_log2=10,
    move_overhead_ms=move_overhead_ms,
    max_movetime_ms=2000,
    compile_cuda=False,
    ponder=ponder,
    vl_mode=vl_mode,
    early_stop=early_stop,
    name="MockChessbot",
  )
  eng.bot = _MockBot(preferred_action=preferred_action, eval_delay_s=eval_delay_s, vl_mode=vl_mode)
  eng.batch = GameBatch(1, sim_cap=max_sims)
  eng.warmup_sims_per_sec = 5000.0
  eng.sims_per_sec = 5000.0
  eng._loaded = True
  out: list[str] = []
  orig_emit = eng._emit

  def capture(line: str) -> None:
    with eng._out_lock:
      out.append(line)

  eng._emit = capture
  _ = orig_emit
  return eng, out


def _wait_for_bestmove(out: list[str], start_idx: int = 0, timeout_s: float = 5.0) -> str:
  deadline = time.perf_counter() + timeout_s
  while time.perf_counter() < deadline:
    for line in out[start_idx:]:
      if line.startswith("bestmove "):
        return line
    time.sleep(0.01)
  raise AssertionError(f"Timed out waiting for bestmove; got {out[start_idx:]}")


def test_cpp_pv_and_early_finalize():
  batch = GameBatch(1, sim_cap=256)
  search = GumbelSearch(
    batch,
    cache_log2=10,
    max_pending=4,
    vl_mode=2,
    virtual_loss=0.2,
    sync_phases=True,
    proven_override=True,
    forcing=True,
    forcing_append=True,
    root_value_policy=True,
  )
  bot = _MockBot(preferred_action=7)
  *_, enc_moves, counts = batch.encode()
  n_legal = int(counts[0])
  legal = [move_to_uci(enc_moves[0, :n_legal].copy(), k, False) for k in range(n_legal)]

  lanes = np.array([0], np.int32)
  search.begin(lanes, 256, 8, np.zeros((1, n_legal), np.float32))

  # Run only a few batches (leave search unfinished with pending leaves in flight)
  for _ in range(5):
    rl, rs = search.run(4)
    assert len(rl) > 0
    priors, values = bot._evaluate(batch, rl, rs)
    search.cache_evals(rl, rs, priors, values)

  # Issue one more batch without calling cache_evals so pending virtual visits are active
  rl_pending, _ = search.run(4)
  assert len(rl_pending) > 0

  assert search.finalize(0) is True
  done = search.take_finished()
  assert list(done) == [0]

  chosen, _policy, _val, nodes = search.results(lanes)
  assert int(chosen[0]) == 7
  assert int(nodes[0]) > 1

  states, actions = search.pv(0, max_len=6)
  assert len(states) >= 2
  assert int(actions[0]) == 7
  assert legal[int(actions[0])] == legal[7]


def test_vl_mode_3_and_root_top2():
  batch = GameBatch(1, sim_cap=512)
  search = GumbelSearch(
    batch,
    cache_log2=10,
    max_pending=16,
    vl_mode=3,
    virtual_loss=0.15,
    sync_phases=True,
    proven_override=True,
    forcing=True,
    forcing_append=True,
    root_value_policy=True,
  )
  bot = _MockBot(preferred_action=5)
  *_, counts = batch.encode()
  n_legal = int(counts[0])
  lanes = np.array([0], np.int32)

  # 1) Normal completion under vl_mode=3
  search.begin(lanes, 256, 8, np.zeros((1, n_legal), np.float32))
  seen_top2 = None
  while True:
    rl, rs = search.run(16)
    if not len(rl):
      break
    priors, values = bot._evaluate(batch, rl, rs)
    search.cache_evals(rl, rs, priors, values)
    top2 = search.root_top2(0)
    if top2 is not None and top2[8] >= 64:
      seen_top2 = top2
  assert list(search.take_finished()) == [0]
  assert seen_top2 is not None
  a1, a2, n1, n2, q1, q2, p1, has_mate, sim = seen_top2
  assert a1 == 5 and a2 >= 0 and a2 != a1
  assert n1 > 0 and n2 > 0 and sim >= 64
  assert p1 > 0.9 and has_mate is False
  chosen, _, _, _ = search.results(lanes)
  assert int(chosen[0]) == 5

  # 2) Early finalize while leaves are in-flight under vl_mode=3
  batch.reset_trees()
  search.begin(lanes, 256, 8, np.zeros((1, n_legal), np.float32))
  for _ in range(4):
    rl, rs = search.run(16)
    priors, values = bot._evaluate(batch, rl, rs)
    search.cache_evals(rl, rs, priors, values)
  rl_pend, _ = search.run(16)
  assert len(rl_pend) > 0
  assert search.finalize(0) is True
  assert list(search.take_finished()) == [0]
  chosen2, _, _, _ = search.results(lanes)
  assert int(chosen2[0]) == 5


def test_uci_early_stop_on_mate_in_1():
  # Fool's mate setup: 1. f3 e5 2. g4 -> Black has 2...Qh4# (mate in 1)
  eng, out = _make_mock_engine(preferred_action=0, max_sims=65536, vl_mode=3, early_stop=True)
  try:
    eng.sims_per_sec = 100000.0
    eng.warmup_sims_per_sec = 100000.0
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos", "moves", "f2f3", "e7e5", "g2g4"])

    # Give clock budget so allow_dynamic=True and n_sims is large (~10000+)
    eng.go(["wtime", "180000", "btime", "180000", "winc", "0", "binc", "0"])
    bm = _wait_for_bestmove(out, timeout_s=3.0)
    assert bm.split()[1] == "d8h4", f"expected mate-in-1 d8h4, got {bm}"
    info_lines = [l for l in out if l.startswith("info ")]
    assert info_lines, f"expected info line, got {out}"
    tokens = info_lines[-1].split()
    nodes = int(tokens[tokens.index("nodes") + 1])
    assert nodes < 4096, f"mate-in-1 should early-stop well before full budget, searched {nodes} nodes"
  finally:
    eng._stop_and_wait()
    eng._q.put(("quit",))


def test_uci_hard_movetime_deadline_returns_best_move():
  # Deliberately slow evaluator + inflated sims_per_sec so n_sims would take >5s without deadline
  eng, out = _make_mock_engine(preferred_action=6, eval_delay_s=0.015, max_sims=2048, move_overhead_ms=50)
  try:
    eng.sims_per_sec = 20000.0
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos"])
    legal = eng._root_legal_uci()

    t0 = time.perf_counter()
    eng.go(["movetime", "300"])
    bm = _wait_for_bestmove(out, timeout_s=3.0)
    dt = time.perf_counter() - t0

    assert dt < 0.75, f"hard deadline did not trigger in time ({dt:.3f}s)"
    mv = bm.split()[1]
    assert mv == legal[6], f"expected preferred move {legal[6]}, got {mv} (legal[0]={legal[0]})"
  finally:
    eng._stop_and_wait()
    eng._q.put(("quit",))


def test_uci_stop_during_normal_search_returns_best_so_far():
  eng, out = _make_mock_engine(preferred_action=8, eval_delay_s=0.01, max_sims=2048)
  try:
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos"])
    legal = eng._root_legal_uci()

    eng.go(["nodes", "1024"])
    time.sleep(0.12)  # let several batches complete
    eng._stop_and_wait()

    bm = _wait_for_bestmove(out, timeout_s=2.0)
    mv = bm.split()[1]
    assert mv == legal[8], f"stop returned {mv} instead of best-so-far {legal[8]} (legal[0]={legal[0]})"
  finally:
    eng._stop_and_wait()
    eng._q.put(("quit",))


def test_uci_ponder_hit_and_miss():
  eng, out = _make_mock_engine(preferred_action=4, eval_delay_s=0.002, max_sims=512)
  try:
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos", "moves", "e2e4"])
    legal = eng._root_legal_uci()

    # 1) Ponder hit: must NOT emit bestmove until ponderhit arrives
    eng.go(["ponder", "wtime", "60000", "btime", "60000", "winc", "0", "binc", "0"])
    time.sleep(0.15)
    assert not any(l.startswith("bestmove ") for l in out), f"emitted bestmove early during ponder: {out}"

    eng.handle_ponderhit()
    bm = _wait_for_bestmove(out, timeout_s=2.0)
    parts = bm.split()
    assert parts[1] == legal[4]
    assert len(parts) == 4 and parts[2] == "ponder", f"expected ponder move in {bm!r}"

    # 2) Ponder miss: stop interrupts and emits cleanly
    idx = len(out)
    eng.go(["ponder", "wtime", "60000", "btime", "60000"])
    time.sleep(0.05)
    eng._stop_and_wait()
    bm2 = _wait_for_bestmove(out, start_idx=idx, timeout_s=2.0)
    assert bm2.startswith("bestmove ")
  finally:
    eng._stop_and_wait()
    eng._q.put(("quit",))


def test_uci_invalid_position_and_illegal_move_do_not_search_stale_board():
  eng, out = _make_mock_engine(preferred_action=4, max_sims=256)
  try:
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos", "moves", "e2e4"])
    assert eng._position_valid is True

    # Unsupported FEN must mark position invalid and emit bestmove 0000
    eng._run_on_worker_sync(
      eng._set_position_worker,
      ["fen", "8/8/8/8/8/8/4K3/4k2R", "w", "-", "-", "0", "1"],
    )
    assert eng._position_valid is False
    idx = len(out)
    eng.go(["nodes", "32"])
    assert _wait_for_bestmove(out, start_idx=idx) == "bestmove 0000"

    # Illegal move must mark position invalid and emit bestmove 0000
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos", "moves", "e2e4", "e2e5"])
    assert eng._position_valid is False
    idx = len(out)
    eng.go(["nodes", "32"])
    assert _wait_for_bestmove(out, start_idx=idx) == "bestmove 0000"

    # Subsequent valid position recovers cleanly
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos", "moves", "e2e4"])
    assert eng._position_valid is True
    idx = len(out)
    eng.go(["nodes", "32"])
    bm = _wait_for_bestmove(out, start_idx=idx)
    assert bm.split()[1] != "0000"
  finally:
    eng._stop_and_wait()
    eng._q.put(("quit",))


def test_large_sim_cap_lazy_allocation():
  t0 = time.perf_counter()
  batch = GameBatch(1, sim_cap=4194304)
  search = GumbelSearch(batch, cache_log2=10, max_pending=4, vl_mode=3, virtual_loss=0.15, sync_phases=True)
  dt = time.perf_counter() - t0
  assert dt < 1.0, f"4M sim_cap allocation took too long ({dt:.2f}s)"
  bot = _MockBot(preferred_action=3)
  *_, counts = batch.encode()
  n_legal = int(counts[0])
  lanes = np.array([0], np.int32)
  search.begin(lanes, 64, 8, np.zeros((1, n_legal), np.float32))
  while True:
    rl, rs = search.run(4)
    if not len(rl):
      break
    priors, values = bot._evaluate(batch, rl, rs)
    search.cache_evals(rl, rs, priors, values)
  assert list(search.take_finished()) == [0]
  chosen, _, _, _ = search.results(lanes)
  assert int(chosen[0]) == 3


def test_uci_early_stop_tracks_and_resets_last_root_val():
  eng, out = _make_mock_engine(preferred_action=5, max_sims=1024, vl_mode=2, early_stop=True)
  try:
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos"])
    assert eng._last_root_val is None
    eng.go(["nodes", "64"])
    _wait_for_bestmove(out, timeout_s=3.0)
    assert eng._last_root_val is not None
    # ucinewgame resets last_root_val so previous game eval does not leak
    eng._run_on_worker_sync(eng._reset_game_worker)
    assert eng._last_root_val is None
  finally:
    eng._stop_and_wait()
    eng._q.put(("quit",))


def test_rapid_budget_allows_45s_cap():
  eng, _ = _make_mock_engine(max_sims=4194304)
  eng.max_movetime_ms = 45000
  eng.sims_per_sec = 150000.0
  try:
    eng._run_on_worker_sync(eng._set_position_worker, ["startpos", "moves", "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1", "b7b5"])
    n_sims, hard_s, ext_s, dyn = eng._choose_budget({"wtime": 580000, "btime": 580000, "winc": 3000, "binc": 3000})
    assert dyn is True
    assert hard_s is not None and hard_s > 30.0 and hard_s <= 45.0
    assert ext_s is not None and ext_s == 45.0
    assert n_sims > 4000000 or n_sims == eng.max_sims
  finally:
    eng._stop_and_wait()
    eng._q.put(("quit",))
