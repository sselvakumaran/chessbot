import gc
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bots.v11_muon_metal.train import Trainer as V11Trainer
from bots.v12_slim.bot import Config as V12Config, TrainingConfig as V12TrainConfig
from bots.v12_slim.train import Trainer as V12Trainer
from engine.game import GameBatch, GameResult, MAX_MOVES_CAPACITY
from search.v10_gumbel_cpp import GumbelSearch as V10Search
from search.v11_gumbel_cpp import GumbelSearch as V11Search
from trainer_base import TrainerBase
from tune.__main__ import (
  SweepConfig,
  final_observations,
  read_observations,
  read_sibling_pending,
  run_config,
  step_seconds,
)
from tune.protein import GP, Param, Protein

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


class ProteinAuditTests(unittest.TestCase):
  def test_gp_balanced_kernel_prefers_interior_optimum_in_24d(self) -> None:
    rng = np.random.default_rng(0)
    d = 24
    X = rng.uniform(-1, 1, size=(60, d))
    # True peak at the origin (interior), low at corners
    y = np.exp(-0.5 * np.sum(X ** 2, axis=1))
    y = (y - y.min()) / (np.ptp(y) + 1e-9)
    gp = GP(X, y)
    center = np.zeros((1, d))
    corners = rng.choice([-1.0, 1.0], size=(64, d))
    pred_center = float(gp.predict(center)[0])
    pred_corners = gp.predict(corners)
    self.assertGreater(pred_center, float(pred_corners.max()))

  def test_protein_run1_warmup_pending_and_failed_retention(self) -> None:
    space = {f"p{i}": Param(0.0, 1.0) for i in range(6)}
    defaults = {f"p{i}": 0.5 for i in range(6)}
    basis = lambda v: (1000.0, [1.0, v["p0"]])
    protein = Protein(space, defaults, basis, ["p0"], max_cost=1000.0, alpha=1.0, seed=7, per_pareto=64, num_random_samples=4)
    fix = lambda v: v

    # Run 0 -> defaults
    s0 = protein.suggest([], fix)
    self.assertIsNotNone(s0)
    self.assertEqual(s0[0], defaults)

    # Run 1 -> single ok observation must not explode and two workers with different pending get different configs
    obs1 = [{"values": defaults, "score": -5.0, "cost": 100.0, "failed": False}]
    a = protein.suggest(obs1, fix, pending=[])
    b = protein.suggest(obs1, fix, pending=[a[0]])
    self.assertIsNotNone(a)
    self.assertIsNotNone(b)
    self.assertNotEqual(a[0], b[0])

    # Past num_random_samples and past 100 ok obs: failed trials remain penalized, acquisition stays finite
    rng = np.random.default_rng(1)
    obs = []
    for _ in range(105):
      v = {f"p{j}": float(rng.uniform(0.0, 1.0)) for j in range(6)}
      score = -float(sum((v[f"p{j}"] - 0.5) ** 2 for j in range(6)))
      obs.append({"values": v, "score": score, "cost": 50.0 + 400.0 * v["p0"], "failed": False})
    obs.append({"values": {f"p{j}": 1.0 for j in range(6)}, "score": 0.0, "cost": 0.0, "failed": True})
    s = protein.suggest(obs, fix, pending=[defaults])
    self.assertIsNotNone(s)
    self.assertLess(s[1], 1000.0)
    self.assertTrue(np.isfinite(s[2]))

  def test_param_to_u_clamped(self) -> None:
    p = Param(1.0, 10.0, kind="log")
    self.assertEqual(p.to_u(1e9), 1.5)
    self.assertEqual(p.to_u(1e-9), -1.5)

  def test_read_and_final_observations_and_step_seconds(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      d = Path(td)
      # Truncated trailing line must be ignored cleanly
      (d / "observations-host1.jsonl").write_text(
        json.dumps({"run": "r1", "steps": 1000, "play_loss": 8.0, "cost": 100.0, "values": {"x": 1}}) + "\n"
        + json.dumps({"run": "r1", "steps": 5000, "play_loss": 5.0, "cost": 500.0, "values": {"x": 1}}) + "\n"
        + json.dumps({"run": "r2", "failed": True, "values": {"x": 2}}) + "\n"
        + '{"run": "r3", "steps": 1000, "play_lo',
        encoding="utf-8",
      )
      rows = read_observations(d)
      self.assertEqual(len(rows), 3)
      final = final_observations(rows)
      self.assertEqual(len(final), 2)
      ok = [r for r in final if not r.get("failed")]
      self.assertEqual(len(ok), 1)
      self.assertEqual(ok[0]["steps"], 5000)

      # Sibling pending reads other hosts whose runs are not yet done
      own = d / "pending-host1.json"
      own.write_text(json.dumps({"run": "host1-001", "values": {"x": 1}}))
      (d / "pending-host2.json").write_text(json.dumps({"run": "host2-001", "values": {"x": 9}}))
      (d / "pending-host3.json").write_text(json.dumps({"run": "r1", "values": {"x": 3}}))
      self.assertEqual(read_sibling_pending(d, own, {"r1"}), [{"x": 9}])

    # step_seconds stays finite & positive even for n_sims <= 8 and nn_evals == 0
    timing = json.loads((CONFIGS / "sweeps" / "step_time_m5pro.json").read_text())
    s_small = step_seconds(timing, {"n_sims": 4, "eval_batch": 128, "batch_size": 1024}, {"nn_evals": 256, "nodes": 5000, "policy_loss": 1.0})
    s_zero = step_seconds(timing, {"n_sims": 4, "eval_batch": 128, "batch_size": 1024}, {"nn_evals": 0, "nodes": 0})
    self.assertTrue(np.isfinite(s_small) and s_small > 0.0)
    self.assertTrue(np.isfinite(s_zero) and s_zero > 0.0)


class ConfigAndTrainingAuditTests(unittest.TestCase):
  def test_v12_config_has_no_unormuon_and_sweep_targets_train_search(self) -> None:
    base = json.loads((CONFIGS / "v12.0_slim.json").read_text())
    self.assertFalse(base["train"]["u_normuon"])
    for key in ("gumbel_m", "fpu", "c_visit", "c_scale"):
      self.assertIn(key, base["train"])

    sweep = SweepConfig(**json.loads((CONFIGS / "sweeps" / "protein-2.json").read_text()))
    for name in ("cand_share", "c_visit", "c_scale", "fpu"):
      self.assertTrue(sweep.space[name]["path"].startswith("train."), (name, sweep.space[name]["path"]))

    # Generating a run config from sweep must NOT overwrite play-time search defaults
    values = {k: p["default"] for k, p in sweep.space.items()}
    values["fpu"] = 1.9
    values["c_visit"] = 180.0
    values["c_scale"] = 0.25
    values["cand_share"] = 0.5
    cfg = run_config(sweep, base, values, seed=1)
    self.assertEqual(cfg["fpu"], base["fpu"])
    self.assertEqual(cfg["c_visit"], base["c_visit"])
    self.assertEqual(cfg["c_scale"], base["c_scale"])
    self.assertEqual(cfg["gumbel_m"], base["gumbel_m"])
    self.assertEqual(cfg["train"]["fpu"], 1.9)
    self.assertEqual(cfg["train"]["c_visit"], 180.0)
    self.assertEqual(cfg["train"]["c_scale"], 0.25)

  def test_v12_resume_warmup_schedule(self) -> None:
    trainer = object.__new__(V12Trainer)
    trainer.config = V12Config(train=V12TrainConfig(
      lr=1e-3, warmup_steps=1000, warmup_start=10000, max_steps=20000, decay_length=0
    ))
    p1 = torch.nn.Parameter(torch.zeros(2, 2))
    p2 = torch.nn.Parameter(torch.zeros(2))
    trainer.optimizer = torch.optim.SGD([
      {"params": [p1], "lr": 0.0},
      {"params": [p2], "lr": 0.0},
    ])
    trainer.base_lrs = [1e-2, 1e-3]
    trainer.step = 10000
    trainer._set_lr()
    lr_start = trainer.optimizer.param_groups[1]["lr"]
    trainer.step = 10500
    trainer._set_lr()
    lr_mid = trainer.optimizer.param_groups[1]["lr"]
    trainer.step = 11000
    trainer._set_lr()
    lr_end = trainer.optimizer.param_groups[1]["lr"]
    self.assertLess(lr_start, lr_mid)
    self.assertLess(lr_mid, lr_end)
    self.assertAlmostEqual(lr_end, 1e-3, places=5)

  def test_v11_and_v12_load_state_dict_preserves_optimizer_hypers(self) -> None:
    for TrainerCls in (V11Trainer, V12Trainer):
      model = torch.nn.Linear(4, 2)
      opt_old = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1, betas=(0.9, 0.99))
      model(torch.ones(1, 4)).sum().backward()
      opt_old.step()
      rng = np.random.default_rng(0)
      state = {"model": model.state_dict(), "optimizer": opt_old.state_dict(), "rng_state": rng.bit_generator.state}

      trainer = object.__new__(TrainerCls)
      trainer.model = torch.nn.Linear(4, 2)
      trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=5e-3, weight_decay=0.02, betas=(0.85, 0.95))
      trainer.rng = np.random.default_rng(1)
      trainer.bot = SimpleNamespace(refresh=lambda: None)
      trainer.load_state_dict(state)

      g = trainer.optimizer.param_groups[0]
      self.assertEqual(g["lr"], 5e-3)
      self.assertEqual(g["weight_decay"], 0.02)
      self.assertEqual(g["betas"], (0.85, 0.95))

  def test_trainer_base_checkpoints_on_interrupt_but_not_runtime_error(self) -> None:
    from run import RunStatus
    saved = []

    class DummyTrainer(TrainerBase):
      def __init__(self, exc):
        super().__init__(None)
        self.exc = exc

      def state_dict(self):
        return {}

      def load_state_dict(self, state):
        pass

      def _train(self, run):
        raise self.exc

      def save_checkpoint(self, run):
        saved.append(run)

    fake_run = SimpleNamespace(status=RunStatus.NOT_STARTED)
    with self.assertRaises(RuntimeError):
      DummyTrainer(RuntimeError("simulated OOM")).train(fake_run)
    self.assertEqual(saved, [])

    with self.assertRaises(KeyboardInterrupt):
      DummyTrainer(KeyboardInterrupt()).train(fake_run)
    self.assertEqual(len(saved), 1)


class EngineAndSearchAuditTests(unittest.TestCase):
  def test_insufficient_material_triggered_on_random_games(self) -> None:
    # Play 32 fast random games; insufficient-material draws must trigger instead of dragging to 50-move rule
    rng = np.random.default_rng(42)
    b = GameBatch(32, sim_cap=8)
    for _ in range(400):
      res = b.results()
      active = res == int(GameResult.ONGOING)
      if not active.any():
        break
      n_moves = b.num_moves_all()
      chosen = np.zeros(len(b), dtype=np.int32)
      for i in np.flatnonzero(active):
        chosen[i] = int(rng.integers(int(n_moves[i])))
      b.play_batch(chosen, active)
    results = set(int(r) for r in b.results())
    self.assertIn(int(GameResult.DRAW_INSUFFICIENT), results)

  def test_search_bounds_validation_and_nan_safety(self) -> None:
    for SearchCls in (V10Search, V11Search):
      batch = GameBatch(2, sim_cap=16)
      search = SearchCls(batch, cache_log2=8)
      g = np.zeros((2, 20), dtype=np.float32)

      # n_sims <= 0 or > sim_cap raises ValueError
      with self.assertRaises(ValueError):
        search.begin([0, 1], 0, 8, g)
      with self.assertRaises(ValueError):
        search.begin([0, 1], 17, 8, g)
      with self.assertRaises(ValueError):
        search.begin([0, 2], 4, 8, g)

      # NaN priors & values + zero-prior visited actions must not produce NaN policies
      def bad_eval(lanes, states):
        n = len(lanes)
        priors = np.zeros((n, MAX_MOVES_CAPACITY), dtype=np.float32)
        priors[:, 0] = np.nan
        values = np.full(n, np.nan, dtype=np.float32)
        return priors, values

      chosen, policy, root_v, nodes = search.search(bad_eval, np.random.default_rng(0), n_sims=4, m=4)
      self.assertTrue(np.all(chosen >= 0))
      self.assertTrue(np.all(np.isfinite(policy)))
      self.assertTrue(np.all(np.isfinite(root_v)))
      np.testing.assert_allclose(policy.sum(axis=1), np.ones(2), atol=1e-5)

      # Repeated begin() on already-finished terminal lane must not duplicate finished entries
      b_mate = GameBatch(1, sim_cap=8)
      for mv in ("f2-f3", "e7-e5", "g2-g4", "d8-h4"):
        b_mate[0].play_str(mv)
      self.assertEqual(int(b_mate.results()[0]), int(GameResult.CHECKMATE))
      s_mate = SearchCls(b_mate, cache_log2=8)
      g1 = np.zeros((1, 4), dtype=np.float32)
      s_mate.begin([0], 4, 4, g1)
      s_mate.begin([0], 4, 4, g1)
      done = s_mate.take_finished()
      self.assertEqual(done.tolist(), [0])

  def test_v11_weakref_gc_raises_instead_of_uaf(self) -> None:
    batch = GameBatch(1, sim_cap=8)
    search = V11Search(batch, cache_log2=8)
    del batch
    gc.collect()
    with self.assertRaises(RuntimeError):
      search.run(1)
    with self.assertRaises(RuntimeError):
      search.take_finished()


if __name__ == "__main__":
  unittest.main()
