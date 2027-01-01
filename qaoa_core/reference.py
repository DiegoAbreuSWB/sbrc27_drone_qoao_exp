"""CIRCULAR reference trainers (old protocol). Label every result produced here as
"exhaustive-trained reference": the optimizer reads the exact expectation computed from the
full 2^n energy table, which already contains the optimum (gap G04 of the audit).

Kept only to quantify what non-circular (shot-based) training loses. Same starting points,
same evaluation budget and same COBYLA restart policy as ``train.train`` so that the
only difference is the oracle (exact expectation vs shot estimate).
"""
from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np
from scipy.optimize import minimize

from .problem import Problem, bits_of_indices
from .sim import simulator_for
from .train import TrainConfig, TrainResult


def train_exact_expectation(problem: Problem, config: TrainConfig, starts, mixer='x', epsilon=0.1,
                            start_labels=None) -> TrainResult:
    sim = simulator_for(problem, mixer=mixer, epsilon=epsilon)
    energies = problem.energies()
    p = config.depth
    k = len(starts)
    reserve = k if (config.reevaluate_selection and k > 1) else 0
    usable = config.max_evaluations - reserve
    per = [usable // k] * k
    per[0] += usable - sum(per)
    state = {'evals': 0, 'points': [], 'limit': None}

    class _Stop(Exception):
        pass

    def f(x):
        if state['limit'] is not None and len(state['points']) >= state['limit']:
            raise _Stop()
        x = np.asarray(x, dtype=float)
        val = float(sim.probabilities(x[:p], x[p:]) @ energies)   # CIRCULAR: exact expectation
        state['evals'] += 1
        state['points'].append((x.copy(), val))
        return val

    t0 = time.perf_counter()
    incumbents = []
    info = []
    for s, (x0, b) in enumerate(zip(starts, per)):
        state['points'] = []
        state['limit'] = b
        x = np.asarray(x0, dtype=float)
        rho = config.rhobeg
        restarts = 0
        while b - len(state['points']) >= 2 * p + 2:
            try:
                minimize(f, x, method='COBYLA', options={'maxiter': b - len(state['points']), 'rhobeg': rho,
                                                         'tol': config.cobyla_tol})
            except _Stop:
                break
            x = min(state['points'], key=lambda t: t[1])[0]
            rho = max(rho * 0.5, config.rho_min)
            restarts += 1
        xb, vb = min(state['points'], key=lambda t: t[1])
        incumbents.append((xb, vb))
        info.append({'start': start_labels[s] if start_labels else str(s), 'x0': list(map(float, x0)),
                     'evaluations': len(state['points']), 'incumbent': xb.tolist(), 'incumbent_estimate': vb,
                     'cobyla_restarts': restarts})
    if reserve:
        state['limit'] = None
        fresh = []
        for x, _ in incumbents:
            state['points'] = []
            fresh.append(f(x))   # deterministic: equals the stored value; spent to keep budgets equal
        best = int(np.argmin(fresh))
    else:
        best = 0
    xb, vb = incumbents[best]
    return TrainResult(gammas=xb[:p].tolist(), betas=xb[p:].tolist(), estimate=float(vb), evaluations=state['evals'],
                       shots=0, wall_s=time.perf_counter() - t0, best_sample_cost=float('nan'), best_sample_index=-1,
                       starts=info, config=asdict(config) | {'selected_start': best, 'oracle': 'exact expectation (CIRCULAR)'})


def exact_correlations(problem: Problem, gammas, betas):
    """Exact <Z_i>, <Z_i Z_j> from the statevector (Bravyi et al. use exact p=1 values)."""
    sim = simulator_for(problem)
    prob = sim.probabilities(gammas, betas)
    n = problem.n
    z = 1 - 2 * bits_of_indices(np.arange(1 << n), n).astype(float)
    single = prob @ z
    pair = (z * prob[:, None]).T @ z
    return single, pair


def make_exact_rqaoa_trainer(max_evaluations=20):
    """train_fn for ``variants.rqaoa`` that optimizes the exact p=1 expectation (CIRCULAR)."""
    from .train import make_starts

    def train_fn(sub, seed, previous_angles):
        starts = make_starts(['previous', 'random'], 1, np.random.default_rng(seed), previous=previous_angles)
        cfg = TrainConfig(depth=1, max_evaluations=max_evaluations)
        res = train_exact_expectation(sub, cfg, starts)
        return res.gammas, res.betas, res.evaluations

    return train_fn
