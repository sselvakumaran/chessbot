"Protein (puffer.ai/blog/protein): cost-aware hyperparameter search around the Pareto front of score vs cost"
from dataclasses import dataclass
from typing import Any, Callable
import math

import numpy as np
import torch

Values = dict[str, Any]
SQRT2, SQRT3 = math.sqrt(2), math.sqrt(3)
softplus = torch.nn.functional.softplus
inv_softplus = lambda v: math.log(math.expm1(v))

@dataclass
class Param:
  "one searched setting, mapped to u in [-1, 1]"
  lo: float
  hi: float
  kind: str = "linear" # linear | log | logit (values near 1)
  integer: bool = False
  scale: float = 0.5 # half-width of the candidate box in u

  def _t(self, v: float) -> float:
    if self.kind == "log": return math.log(v)
    if self.kind == "logit": return -math.log(1 - v)
    return v

  def to_u(self, v: float) -> float:
    lo, hi = self._t(self.lo), self._t(self.hi)
    u = 2 * (self._t(v) - lo) / (hi - lo) - 1
    return float(max(-1.5, min(1.5, u))) # guard against out-of-bounds ledger rows exploding the linear kernel

  def from_u(self, u: float) -> float | int:
    lo, hi = self._t(self.lo), self._t(self.hi)
    t = lo + (u + 1) / 2 * (hi - lo)
    v = math.exp(t) if self.kind == "log" else 1 - math.exp(-t) if self.kind == "logit" else t
    return int(round(v)) if self.integer else float(v)

class GP:
  """PufferLib's GP model: constant mean + lin_var * (A @ B.T) + matern_scale * Matern 3/2 (ARD lengthscale per input),
  fitted on construction by MAP (L-BFGS) with BoTorch's default priors: lengthscale LogNormal(sqrt2 + log(d)/2 + log 2,
  sqrt3) (Hvarfner et al. 2024; + log 2 because inputs span [-1, 1]), noise LogNormal(-4, 1).
  With a basis H the mean is h(x)' beta instead (Rasmussen & Williams 2006, sec. 2.7): beta by generalised least
  squares under the GP covariance, integrated out of the marginal likelihood (eq. 2.45). beta has the weak prior
  N(0, 1e6 I) (eq. 2.42), so a basis the data cannot pin down yet (a new sweep's first runs) still fits"""

  def __init__(
    self,
    X: np.ndarray,
    y: np.ndarray,
    H: np.ndarray | None = None
  ):
    n, d = X.shape
    X, y = torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)[:, None]
    H = None if H is None else torch.as_tensor(H, dtype=torch.float64)
    eye = torch.eye(n, dtype=torch.float64)
    prior = None if H is None else 1e-6 * torch.eye(H.shape[1], dtype=torch.float64) # inverse covariance of beta
    mu_ell = SQRT2 + 0.5 * math.log(d) + math.log(2)
    raw = lambda shape, v: torch.full(shape, v, dtype=torch.float64, requires_grad=True)
    # start with linear variance scaled by 1/d so linear (diag ~ d) and Matern (diag = 1) start balanced
    self.mean = raw((), 0.0)
    self.raw_scale = raw((), inv_softplus(1.0))
    self.raw_lin_var = raw((), inv_softplus(1.0 / max(d, 1)))
    self.raw_ell = raw((d,), inv_softplus(math.exp(mu_ell - 3)))
    self.raw_noise = raw((), inv_softplus(math.exp(-5)))
    log_lognormal = lambda x, mu, sd: (-(torch.log(x) - mu) ** 2 / (2 * sd * sd) - torch.log(x)).sum()
    params = [self.mean, self.raw_scale, self.raw_lin_var, self.raw_ell, self.raw_noise]
    opt = torch.optim.LBFGS(params, lr=1, max_iter=200, line_search_fn="strong_wolfe")
    best = [math.inf, None] # lowest loss evaluated, its parameters

    def closure() -> torch.Tensor:
      opt.zero_grad()
      L = torch.linalg.cholesky(self._k(X, X) + self._noise() * eye)
      r = y - self.mean if H is None else y
      log_ml = -0.5 * (r * torch.cholesky_solve(r, L)).sum() - torch.log(torch.diagonal(L)).sum()
      if H is not None: # beta integrated out (eq. 2.45)
        LA = torch.linalg.cholesky(H.T @ torch.cholesky_solve(H, L) + prior)
        g = H.T @ torch.cholesky_solve(y, L)
        log_ml = log_ml + 0.5 * (g * torch.cholesky_solve(g, LA)).sum() - torch.log(torch.diagonal(LA)).sum()
      log_prior = (
        log_lognormal(self._ell(), mu_ell, SQRT3)
        + log_lognormal(self._noise(), -4, 1)
        + log_lognormal(self._lin_var(), -math.log(max(d, 1)), 1.5)
      )
      loss = -(log_ml + log_prior) / n
      if math.isfinite(loss.item()) and loss.item() < best[0]:
        best[:] = loss.item(), [p.detach().clone() for p in params]
      loss.backward()
      return loss

    try:
      opt.step(closure)
    except torch.linalg.LinAlgError: # a line-search step reached a covariance that is not positive definite
      pass
    with torch.no_grad():
      if best[1] is not None:
        for p, value in zip(params, best[1]): p.copy_(value)
      self.raw_ell.clamp_(min=inv_softplus(0.025))
      L = torch.linalg.cholesky(self._k(X, X) + self._noise() * eye)
      self.beta = None if H is None else torch.linalg.solve(
        H.T @ torch.cholesky_solve(H, L) + prior, H.T @ torch.cholesky_solve(y, L)
      )
      self.X, self.alpha = X, torch.cholesky_solve(y - (self.mean if H is None else H @ self.beta), L)

  def _ell(self) -> torch.Tensor:
    return softplus(self.raw_ell).clamp_min(0.025)

  def _noise(self) -> torch.Tensor:
    return softplus(self.raw_noise) + 1e-4

  def _lin_var(self) -> torch.Tensor:
    return softplus(self.raw_lin_var) + 1e-6

  def _scale(self) -> torch.Tensor:
    return softplus(self.raw_scale) + 1e-6

  def _k(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    ell = self._ell()
    d = torch.cdist(A / ell, B / ell, compute_mode="donot_use_mm_for_euclid_dist").clamp_min(1e-12) * SQRT3
    return self._lin_var() * (A @ B.T) + self._scale() * (1 + d) * torch.exp(-d)

  def predict(self, Z: np.ndarray, Hz: np.ndarray | None = None) -> np.ndarray:
    with torch.no_grad():
      Z = torch.as_tensor(Z, dtype=torch.float64)
      mean = self.mean if self.beta is None else torch.as_tensor(Hz, dtype=torch.float64) @ self.beta
      return (self._k(Z, self.X) @ self.alpha + mean)[:, 0].numpy()

class Protein:
  """Observations in, next settings out (stateless). An observation is {"values", "score" (higher = better), "cost"
  (seconds), "failed"}. Two GPs (score scaled 0..1, cost), candidates = `per_pareto` uniform samples in the box around
  each Pareto point plus `global_frac` uniform global samples, pick = argmax score_pos x clamp(1 - |target - cost_norm|).
  Initial `num_random_samples` runs explore uniformly before GP exploitation. Failed runs stay in the score GP at score 0.
  Cost (deviation): basis(values) -> (steps, h); cost = steps x (h' beta + a GP on `cost_dims`)"""

  def __init__(
    self,
    space: dict[str, Param],
    defaults: Values,
    basis: Callable[[Values], tuple[float, list[float]]],
    cost_dims: list[str],
    max_cost: float,
    alpha: float,
    seed: int,
    per_pareto: int = 256,
    num_random_samples: int = 8,
    global_frac: float = 0.1
  ):
    self.space, self.defaults, self.basis, self.max_cost = space, defaults, basis, max_cost
    self.alpha, self.seed, self.per_pareto = alpha, seed, per_pareto
    self.num_random_samples, self.global_frac = num_random_samples, global_frac
    self.cost_idx = [list(space).index(k) for k in cost_dims]
    self.box = np.array([p.scale for p in space.values()])

  def suggest(
    self,
    observations: list[dict],
    fix: Callable[[Values], Values],
    pending: list[Values] | None = None
  ) -> tuple[Values, float | None, float | None] | None:
    """(settings, predicted seconds, predicted score); None if the first run failed (nothing to model) or every
    candidate costs max_cost or more"""
    if not observations: return fix(dict(self.defaults)), None, None
    ok = [o for o in observations if not o.get("failed")]
    if not ok: return None
    bad = [o for o in observations if o.get("failed")]
    rng = np.random.default_rng([self.seed, len(observations), len(pending or ())])
    d = len(self.space)
    to_u = lambda values: np.array([p.to_u(values[k]) for k, p in self.space.items()])
    basis = lambda values: [np.array(column, float) for column in zip(*map(self.basis, values))] # steps, H

    X, y = np.array([to_u(o["values"]) for o in ok]), np.array([o["score"] for o in ok])
    Xf = np.array([to_u(o["values"]) for o in bad]).reshape(len(bad), d)
    cost = np.array([o["cost"] for o in ok])
    log_c = np.log(np.maximum(cost, 1e-3))
    steps, H = basis([o["values"] for o in ok])
    unit = float(np.maximum(cost / steps, 1e-6).max())
    gp_cost = GP(X[:, self.cost_idx], cost / steps / unit, H)

    # initial random exploration (as PufferLib's num_random_samples) before exploiting a 24D GP
    if len(ok) < self.num_random_samples:
      raw = rng.uniform(-1, 1, (self.per_pareto, d))
      cands = [fix({k: p.from_u(u) for (k, p), u in zip(self.space.items(), row)}) for row in raw]
      U = np.array([to_u(v) for v in cands])
      c_steps, c_H = basis(cands)
      seconds = c_steps * np.maximum(gp_cost.predict(U[:, self.cost_idx], c_H) * unit, 1e-3)
      feasible = np.flatnonzero(seconds < self.max_cost)
      if not len(feasible): return None
      i = int(feasible[rng.integers(len(feasible))])
      return cands[i], float(seconds[i]), None

    y_span = float(np.ptp(y))
    y_norm = np.zeros_like(y) if y_span < 1e-9 else (y - y.min()) / y_span
    gp_score = GP(np.vstack([Xf, X]), np.concatenate([np.zeros(len(bad)), y_norm]))

    front, best = [], -np.inf
    for i in np.argsort(log_c): # Pareto front: cheapest first, a point is kept only if it beats every cheaper point
      if y[i] <= best + 1e-6: continue
      front.append(i)
      best = y[i]
    centers = X[sorted(front)]
    n_local = len(centers) * self.per_pareto
    n_global = max(64, int(n_local * self.global_frac)) if self.global_frac > 0 else 0
    picked = centers[rng.integers(len(centers), size=n_local)] # draw order matters: same seed, same candidates
    local_raw = np.clip(picked + rng.uniform(-1, 1, (n_local, d)) * self.box, -1, 1)
    raw = np.vstack([local_raw, rng.uniform(-1, 1, (n_global, d))]) if n_global else local_raw
    # snapped: the GPs see what would run
    cands = [fix({k: p.from_u(u) for (k, p), u in zip(self.space.items(), row)}) for row in raw]
    U = np.array([to_u(v) for v in cands])

    c_steps, c_H = basis(cands)
    seconds = c_steps * np.maximum(gp_cost.predict(U[:, self.cost_idx], c_H) * unit, 1e-3) # a GP can extrapolate below 0
    score_norm = gp_score.predict(U)
    score_pos = np.maximum(score_norm, 0.0)
    if float(score_pos.max()) <= 0.0:
      score_pos = score_norm - float(score_norm.min()) + 1e-6

    log_span = float(np.ptp(log_c))
    if log_span < 1e-6:
      cost_factor = np.ones(len(cands), dtype=float)
    else:
      cost_norm = (np.log(seconds) - log_c.min()) / log_span
      max_target = min(self.alpha, max((math.log(self.max_cost) - log_c.min()) / log_span, 0.05))
      target = rng.uniform(0.0, max_target)
      cost_factor = np.clip(1.0 - np.abs(target - cost_norm), 1e-3, 1.0)

    weight = score_pos * cost_factor
    if pending:
      U_pend = np.array([to_u(pv) for pv in pending])
      # local penalization: repel parallel workers from duplicating in-flight configs
      sq_dist = np.mean((U[:, None, :] - U_pend[None, :, :]) ** 2, axis=-1)
      weight = weight * np.min(1.0 - np.exp(-sq_dist / (2.0 * 0.25 * 0.25)), axis=-1)
    weight[seconds >= self.max_cost] = -np.inf
    if np.isneginf(weight).all(): return None
    i = int(np.argmax(weight))
    return cands[i], float(seconds[i]), float(y.min() + score_norm[i] * y_span)
