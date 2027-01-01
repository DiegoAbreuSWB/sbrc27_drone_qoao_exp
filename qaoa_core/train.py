"""Non-circular, shot-based QAOA training.

The optimizer sees only (i) counts returned by ``backend.sample`` and (ii) the classical
cost oracle ``cost_fn(indices)`` applied to the *sampled* basis states. It never receives
the exhaustive table of the cost function: the backend is locked for the whole training
call (any attempt to read the table raises), and this module never references it.

Objectives: sample mean of the cost, or CVaR_alpha (mean of the lowest alpha fraction of the
sampled costs; Barkoutsos et al., Quantum 4, 256, 2020).
Optimizers: COBYLA (scipy; restarted from the incumbent with a halved trust radius until
the evaluation budget is used) and SPSA (Spall; calibrated first step).
Multistart with a fixed total evaluation budget: B = sum of per-start budgets + one fresh
re-evaluation of each start's incumbent (selection is done on these fresh estimates, which
avoids selecting on the winner's-curse estimate).
Initializations: random, ramp (linear ramp), given (fixed / transferred angles), previous
(previous-window angles resized to the requested depth), interp (Zhou et al. INTERP from
depth p-1).
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------- angle schedules

def linear_ramp(depth: int, delta_gamma: float, delta_beta: float):
    """LR-QAOA schedule (Montanez-Barrera & Michielsen 2024):
    gamma_i = (i+1)/p * delta_gamma, beta_i = (1 - i/p) * delta_beta, i = 0..p-1."""
    i = np.arange(depth)
    return (i + 1) / depth * float(delta_gamma), (1 - i / depth) * float(delta_beta)


def interp_angles(gammas, betas):
    """INTERP (Zhou et al., PRX 10, 021067, 2020): depth p -> p+1."""
    def up(a):
        a = np.asarray(a, dtype=float)
        p = len(a)
        ext = np.r_[0.0, a, 0.0]
        return np.array([(i / p) * ext[i] + ((p - i) / p) * ext[i + 1] for i in range(p + 1)])
    return up(gammas), up(betas)


def resize_angles(gammas, betas, depth: int):
    """Resize a schedule to ``depth`` (INTERP upwards, linear resampling downwards)."""
    g = np.asarray(gammas, dtype=float)
    b = np.asarray(betas, dtype=float)
    if len(g) == depth:
        return g.copy(), b.copy()
    if len(g) == 0:
        raise ValueError('cannot resize an empty schedule')
    while len(g) < depth:
        g, b = interp_angles(g, b)
    if len(g) > depth:
        src = (np.arange(len(g)) + 0.5) / len(g)
        dst = (np.arange(depth) + 0.5) / depth
        g = np.interp(dst, src, g)
        b = np.interp(dst, src, b)
    return g, b


def random_angles(depth: int, rng, gamma_max: float = 2 * np.pi):
    """gamma ~ U(0, gamma_max), beta ~ U(-pi/2, pi/2). Restricting gamma >= 0 loses nothing
    because (gamma, beta) -> (-gamma, -beta) conjugates the state (same distribution)."""
    return rng.uniform(0, gamma_max, depth), rng.uniform(-np.pi / 2, np.pi / 2, depth)


DEFAULT_RAMP = (0.5, -0.5)   # fixed, untuned ramp used only as an optimizer start


def make_starts(spec: Sequence[str], depth: int, rng, given=None, previous=None, lower=None,
                ramp=DEFAULT_RAMP) -> List[np.ndarray]:
    """Build starting points (flat vectors [gammas, betas]).

    spec items: 'random', 'ramp', 'given' (fixed/transferred angles, resized),
    'previous' (previous-window angles, resized), 'interp' (from depth-1 angles ``lower``).
    Items whose input is missing fall back to 'ramp' (recorded by the caller)."""
    out = []
    for s in spec:
        if s == 'random':
            g, b = random_angles(depth, rng)
        elif s == 'given' and given is not None:
            g, b = resize_angles(*given, depth)
        elif s == 'previous' and previous is not None:
            g, b = resize_angles(*previous, depth)
        elif s == 'interp' and lower is not None and len(lower[0]) == depth - 1 and depth > 1:
            g, b = interp_angles(*lower)
        else:
            g, b = linear_ramp(depth, *ramp)
        out.append(np.r_[g, b])
    return out


# ---------------------------------------------------------------------- objectives

def _counts_arrays(counts):
    idx = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    cnt = np.fromiter(counts.values(), dtype=float, count=len(counts))
    return idx, cnt


def cvar_of_values(values, weights, alpha: float) -> float:
    """Mean of the lowest alpha fraction of a weighted sample (fractional boundary weight)."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values, kind='stable')
    v = values[order]
    w = weights[order]
    k = alpha * w.sum()
    before = np.cumsum(w) - w
    take = np.clip(k - before, 0.0, w)
    return float((take * v).sum() / k)


def sample_objective(counts, cost_fn, kind='mean', alpha=1.0):
    """Returns (objective, min sampled cost, its basis index)."""
    idx, cnt = _counts_arrays(counts)
    vals = np.asarray(cost_fn(idx), dtype=float)
    if kind == 'mean':
        obj = float((vals * cnt).sum() / cnt.sum())
    elif kind == 'cvar':
        obj = cvar_of_values(vals, cnt, alpha)
    else:
        raise ValueError(kind)
    j = int(np.argmin(vals))
    return obj, float(vals[j]), int(idx[j])


# ---------------------------------------------------------------------- configuration

@dataclass
class TrainConfig:
    depth: int
    objective: str = 'mean'          # 'mean' | 'cvar'
    alpha: float = 1.0               # CVaR level (ignored for 'mean')
    optimizer: str = 'cobyla'        # 'cobyla' | 'spsa'
    shots: int = 256                 # shots per circuit evaluation
    max_evaluations: int = 120       # total circuit evaluations, selection included
    rhobeg: float = 0.4
    rho_min: float = 0.02
    cobyla_tol: float = 1e-3
    spsa_c: float = 0.15
    spsa_target_step: float = 0.2
    spsa_calibration: int = 4
    spsa_alpha: float = 0.602
    spsa_gamma: float = 0.101
    reevaluate_selection: bool = True


@dataclass
class TrainResult:
    gammas: list
    betas: list
    estimate: float                  # fresh shot estimate of the selected angles
    evaluations: int
    shots: int
    wall_s: float
    best_sample_cost: float          # lowest cost among ALL sampled bitstrings
    best_sample_index: int
    starts: list = field(default_factory=list)
    config: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


class _StartBudget(Exception):
    pass


class _Evaluator:
    """Objective wrapper: one call = one circuit evaluation with fresh shots."""

    def __init__(self, backend, cost_fn, config: TrainConfig, rng):
        self.backend = backend
        self.cost_fn = cost_fn
        self.cfg = config
        self.rng = rng
        self.evaluations = 0
        self.shots = 0
        self.best_cost = np.inf
        self.best_index = -1
        self.limit = None
        self.points = []      # (x, estimate) evaluated within the current start

    def __call__(self, x):
        if self.limit is not None and len(self.points) >= self.limit:
            raise _StartBudget()
        x = np.asarray(x, dtype=float)
        p = self.cfg.depth
        counts = self.backend.sample(x[:p], x[p:], self.cfg.shots, seed=int(self.rng.integers(0, 2 ** 63 - 1)))
        self.evaluations += 1
        self.shots += self.cfg.shots
        obj, c, i = sample_objective(counts, self.cost_fn, self.cfg.objective, self.cfg.alpha)
        if c < self.best_cost:
            self.best_cost, self.best_index = c, i
        self.points.append((x.copy(), obj))
        return obj

    def incumbent(self):
        j = int(np.argmin([v for _, v in self.points]))
        return self.points[j]


def _run_cobyla(ev: _Evaluator, x0, budget, cfg: TrainConfig):
    dim = len(x0)
    ev.points = []
    ev.limit = budget
    x = np.asarray(x0, dtype=float)
    rho = cfg.rhobeg
    restarts = 0
    while budget - len(ev.points) >= dim + 2:
        remaining = budget - len(ev.points)
        try:
            minimize(ev, x, method='COBYLA', options={'maxiter': remaining, 'rhobeg': rho, 'tol': cfg.cobyla_tol})
        except _StartBudget:
            break
        x = ev.incumbent()[0]
        rho = max(rho * 0.5, cfg.rho_min)
        restarts += 1
    return restarts


def _run_spsa(ev: _Evaluator, x0, budget, cfg: TrainConfig, rng):
    dim = len(x0)
    ev.points = []
    ev.limit = budget
    x = np.asarray(x0, dtype=float).copy()
    c = cfg.spsa_c
    m = cfg.spsa_calibration
    try:
        mags = []
        for _ in range(m):
            d = rng.choice([-1.0, 1.0], dim)
            mags.append(abs(ev(x + c * d) - ev(x - c * d)) / (2 * c))
        g_mag = max(float(np.mean(mags)), 1e-12)
        iters = max(0, (budget - 2 * m - 1) // 2)
        A = 0.1 * iters
        a = cfg.spsa_target_step * (A + 1) ** cfg.spsa_alpha / g_mag
        for k in range(iters):
            ck = c / (k + 1) ** cfg.spsa_gamma
            ak = a / (k + 1 + A) ** cfg.spsa_alpha
            d = rng.choice([-1.0, 1.0], dim)
            g = (ev(x + ck * d) - ev(x - ck * d)) / (2 * ck) * d
            x = x - ak * g
        ev(x)
    except _StartBudget:
        pass
    return 0


def train(backend, cost_fn: Callable, config: TrainConfig, starts: Sequence[np.ndarray], seed,
          start_labels: Optional[Sequence[str]] = None) -> TrainResult:
    """Shot-based training with a fixed total evaluation budget (see module docstring)."""
    rng = np.random.default_rng(seed)
    starts = [np.asarray(s, dtype=float) for s in starts]
    if not starts:
        raise ValueError('need at least one starting point')
    for s in starts:
        if len(s) != 2 * config.depth:
            raise ValueError('starting point has the wrong dimension')
    k = len(starts)
    reserve = k if (config.reevaluate_selection and k > 1) else 0
    usable = config.max_evaluations - reserve
    if usable < k * (2 * config.depth + 2):
        raise ValueError('evaluation budget too small for the number of starts')
    per = [usable // k] * k
    per[0] += usable - sum(per)
    ev = _Evaluator(backend, cost_fn, config, rng)
    guard = backend.locked() if hasattr(backend, 'locked') else contextlib.nullcontext()
    t0 = time.perf_counter()
    info = []
    with guard:
        incumbents = []
        for s, (x0, b) in enumerate(zip(starts, per)):
            used0 = ev.evaluations
            if config.optimizer == 'cobyla':
                restarts = _run_cobyla(ev, x0, b, config)
            elif config.optimizer == 'spsa':
                restarts = _run_spsa(ev, x0, b, config, rng)
            else:
                raise ValueError(config.optimizer)
            x, est = ev.incumbent()
            incumbents.append((x, est))
            info.append({'start': (start_labels[s] if start_labels else str(s)), 'x0': x0.tolist(),
                         'evaluations': ev.evaluations - used0, 'incumbent': x.tolist(),
                         'incumbent_estimate': est, 'cobyla_restarts': restarts})
        if reserve:
            ev.limit = None
            fresh = []
            for j, (x, _) in enumerate(incumbents):
                ev.points = []
                fresh.append(ev(x))
                info[j]['reevaluated_estimate'] = fresh[-1]
            best = int(np.argmin(fresh))
            x_best, estimate = incumbents[best][0], fresh[best]
        else:
            best = 0
            x_best, estimate = incumbents[0]
    wall = time.perf_counter() - t0
    p = config.depth
    return TrainResult(gammas=x_best[:p].tolist(), betas=x_best[p:].tolist(), estimate=float(estimate),
                       evaluations=ev.evaluations, shots=ev.shots, wall_s=wall,
                       best_sample_cost=float(ev.best_cost), best_sample_index=int(ev.best_index),
                       starts=info, config=asdict(config) | {'selected_start': best})


def estimate_angles(backend, cost_fn, gammas, betas, shots, seed, kind='mean', alpha=1.0):
    """One shot-based estimate of the objective at fixed angles (used for LR grid search)."""
    guard = backend.locked() if hasattr(backend, 'locked') else contextlib.nullcontext()
    with guard:
        counts = backend.sample(gammas, betas, shots, seed=seed)
        return sample_objective(counts, cost_fn, kind, alpha)
