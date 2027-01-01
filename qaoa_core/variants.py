"""QAOA variants built on the shot-based trainer (all non-circular).

* standard QAOA (X mixer from |+>), warm-start QAOA (Egger et al. 2021), CVaR-QAOA
  (Barkoutsos et al. 2020): ``run_variant``;
* LR-QAOA (Montanez-Barrera & Michielsen 2024): training-free linear ramp; the slopes
  (Delta_gamma, Delta_beta) are chosen on separate training instances only
  (``select_lr_delta``), with shot estimates;
* parameter transfer: coordinate-wise median of canonicalized angles trained on training
  instances of the same family and depth (``transfer_median``);
* RQAOA (Bravyi et al., PRL 125, 260505, 2020) for Ising models with fields: p=1 QAOA
  trained by shots, correlations <Z_i>, <Z_i Z_j> estimated from samples, elimination of the
  variable with the largest |correlation| until n_c variables remain, then brute force.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .backend import SamplingBackend, CostOracle
from .problem import Problem, bits_of_indices
from .train import (TrainConfig, train, make_starts, linear_ramp, estimate_angles, DEFAULT_RAMP)

# ---------------------------------------------------------------------- simple variants
VARIANTS = {
    'standard': dict(mixer='x', objective='mean', alpha=1.0),
    'warm': dict(mixer='warm', objective='mean', alpha=1.0),
    'cvar10': dict(mixer='x', objective='cvar', alpha=0.10),
    'cvar25': dict(mixer='x', objective='cvar', alpha=0.25),
}


def run_variant(problem: Problem, variant: str, depth: int, starts, seed, shots=256, max_evaluations=120,
                optimizer='cobyla', start_labels=None, epsilon=0.1):
    v = VARIANTS[variant]
    backend = SamplingBackend(problem, mixer=v['mixer'], epsilon=epsilon)
    oracle = CostOracle(problem)
    cfg = TrainConfig(depth=depth, objective=v['objective'], alpha=v['alpha'], optimizer=optimizer,
                      shots=shots, max_evaluations=max_evaluations)
    res = train(backend, oracle, cfg, starts, seed, start_labels=start_labels)
    usage = backend.usage()
    assert usage['circuit_evaluations'] == res.evaluations and usage['shots'] == res.shots
    return res


# ---------------------------------------------------------------------- angle canonicalization / transfer
def canonicalize(gammas, betas, mixer='x'):
    """Map angles to a canonical representative of their symmetry class.

    For real diagonal costs with the X or warm mixer: (gamma, beta) -> (-gamma, -beta) gives
    the complex-conjugate state (same distribution), and beta -> beta + pi is a global phase.
    Canonical form: sum(gamma) >= 0 and beta in (-pi/2, pi/2]. (Not valid for the XY mixer.)"""
    g = np.asarray(gammas, dtype=float).copy()
    b = np.asarray(betas, dtype=float).copy()
    if mixer == 'xy':
        return g, b
    if g.sum() < 0:
        g, b = -g, -b
    b = (b + np.pi / 2) % np.pi - np.pi / 2
    b = np.where(b <= -np.pi / 2 + 1e-15, b + np.pi, b)
    return g, b


def transfer_median(angle_sets: Sequence, mixer='x'):
    """Coordinate-wise median of canonicalized angle vectors (same depth)."""
    G = []
    B = []
    for g, b in angle_sets:
        cg, cb = canonicalize(g, b, mixer)
        G.append(cg)
        B.append(cb)
    return np.median(np.array(G), axis=0), np.median(np.array(B), axis=0)


# ---------------------------------------------------------------------- LR-QAOA
DEFAULT_LR_GRID_GAMMA = tuple(np.round(np.geomspace(0.05, 16.0, 18), 6))
DEFAULT_LR_GRID_BETA = tuple(np.round(np.r_[-np.geomspace(1.5, 0.05, 8), np.geomspace(0.05, 1.5, 8)], 6))


def select_lr_delta(training_problems: Sequence[Problem], depth: int, seed, shots=256,
                    grid_gamma=DEFAULT_LR_GRID_GAMMA, grid_beta=DEFAULT_LR_GRID_BETA, mixer='x'):
    """Grid search of (Delta_gamma, Delta_beta) on TRAINING instances only.

    Score of a grid point = mean over training instances of (E_hat - E_uniform)/scale, where
    E_hat is a shot estimate of the mean cost and E_uniform the exact uniform mean computed
    from the coefficients. Lower is better. Returns the argmin and accounting."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    scores = np.zeros((len(grid_gamma), len(grid_beta)))
    evaluations = 0
    for prob in training_problems:
        backend = SamplingBackend(prob, mixer=mixer)
        oracle = CostOracle(prob)
        base = prob.uniform_mean_energy() if mixer == 'x' else None
        for a, dg in enumerate(grid_gamma):
            for b, db in enumerate(grid_beta):
                g, bb = linear_ramp(depth, dg, db)
                est, _, _ = estimate_angles(backend, oracle, g, bb, shots, int(rng.integers(0, 2 ** 63 - 1)))
                ref = base if base is not None else 0.0
                scores[a, b] += (est - ref) / prob.scale / len(training_problems)
        evaluations += backend.circuit_evaluations
    a, b = np.unravel_index(int(np.argmin(scores)), scores.shape)
    return {'delta_gamma': float(grid_gamma[a]), 'delta_beta': float(grid_beta[b]), 'score': float(scores[a, b]),
            'evaluations': int(evaluations), 'shots': int(evaluations * shots), 'wall_s': time.perf_counter() - t0,
            'grid_gamma': list(map(float, grid_gamma)), 'grid_beta': list(map(float, grid_beta)),
            'scores': scores.tolist(), 'training_instances': [p.name for p in training_problems]}


# ---------------------------------------------------------------------- RQAOA
@dataclass
class RQAOAResult:
    bits: list
    cost: float
    steps: list = field(default_factory=list)
    evaluations: int = 0
    shots: int = 0
    classical_evaluations: int = 0
    wall_s: float = 0.0


def _ising_energy_table(h, J, const, n):
    idx = np.arange(1 << n, dtype=np.int64)
    z = 1 - 2 * bits_of_indices(idx, n).astype(float)
    e = const + z @ h
    for (i, j), v in J.items():
        e = e + v * z[:, i] * z[:, j]
    return e


def correlations_from_counts(counts, n):
    idx = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    w = np.fromiter(counts.values(), dtype=float, count=len(counts))
    w = w / w.sum()
    z = 1 - 2 * bits_of_indices(idx, n).astype(float)
    single = w @ z
    pair = (z * w[:, None]).T @ z
    return single, pair


def _choose(single, pair, h, J, n):
    """Largest |<Z_i>| over variables with a field and |<Z_i Z_j>| over coupled pairs.
    Deterministic tie-break: pairs before singles, then lexicographic order."""
    cands = []
    for (i, j), v in J.items():
        if v != 0:
            cands.append((abs(pair[i, j]), 0, i, j, pair[i, j]))
    for i in range(n):
        if h[i] != 0:
            cands.append((abs(single[i]), 1, i, -1, single[i]))
    if not cands:
        cands = [(abs(single[0]), 1, 0, -1, single[0])]
    cands.sort(key=lambda c: (-c[0], c[1], c[2], c[3]))
    return cands[0]


def _eliminate(h, J, const, choice):
    """Return reduced (h, J, const, kept_indices, rule) after imposing the choice."""
    _, kind, i, j, val = choice
    s = 1.0 if val >= 0 else -1.0
    n = len(h)
    h = h.copy()
    J = dict(J)
    if kind == 0:   # z_j = s z_i
        h[i] += s * h[j]
        for (a, b), v in list(J.items()):
            if (a, b) == (min(i, j), max(i, j)):
                const += s * v
                del J[(a, b)]
            elif j in (a, b):
                k = b if a == j else a
                del J[(a, b)]
                key = (min(i, k), max(i, k))
                J[key] = J.get(key, 0.0) + s * v
        removed, rule = j, ('pair', i, j, s)
    else:          # z_i = s
        const += s * h[i]
        for (a, b), v in list(J.items()):
            if i in (a, b):
                k = b if a == i else a
                h[k] += s * v
                del J[(a, b)]
        removed, rule = i, ('single', i, -1, s)
    kept = [q for q in range(n) if q != removed]
    pos = {q: t for t, q in enumerate(kept)}
    h2 = h[kept]
    J2 = {}
    for (a, b), v in J.items():
        aa, bb = pos[a], pos[b]
        key = (min(aa, bb), max(aa, bb))
        J2[key] = J2.get(key, 0.0) + v
    return h2, J2, float(const), kept, rule


def rqaoa(problem: Problem, n_c: int, seed, shots=256, max_evaluations=20, corr_shots=1024,
          correlation_fn=None, train_fn=None):
    """Recursive QAOA with shot-based p=1 training and sampled correlations.

    ``correlation_fn`` / ``train_fn`` may be replaced (e.g. by the circular exact reference in
    ``reference.py``); by default everything is shot based. Returns ``RQAOAResult`` with the
    full-length bit assignment (x convention) and the cost from the classical oracle."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    h, J, const = problem.to_ising()
    active = list(range(problem.n))       # original variable of each current position
    rules = []                            # elimination rules in original indices
    steps = []
    evals = shots_used = classical = 0
    previous_angles = None
    while len(h) > n_c:
        sub = Problem.from_ising(h, J, const, name=f'{problem.name}_rq{len(h)}')
        step_seed = int(rng.integers(0, 2 ** 63 - 1))
        if train_fn is None:
            starts = make_starts(['previous', 'random'], 1, np.random.default_rng(step_seed),
                                 previous=previous_angles)
            labels = ['previous' if previous_angles is not None else 'ramp', 'random']
            res = run_variant(sub, 'standard', 1, starts, step_seed, shots=shots,
                              max_evaluations=max_evaluations, start_labels=labels)
            g, b = res.gammas, res.betas
            evals += res.evaluations
            shots_used += res.shots
        else:
            g, b, e_used = train_fn(sub, step_seed, previous_angles)
            evals += e_used
        previous_angles = (list(g), list(b))
        if correlation_fn is None:
            backend = SamplingBackend(sub)
            with backend.locked():
                counts = backend.sample(g, b, corr_shots, seed=int(rng.integers(0, 2 ** 63 - 1)))
            single, pair = correlations_from_counts(counts, len(h))
            evals += 1
            shots_used += corr_shots
        else:
            single, pair = correlation_fn(sub, g, b)
        choice = _choose(single, pair, h, J, len(h))
        h, J, const, kept, rule = _eliminate(h, J, const, choice)
        kind, i, j, s = rule
        rules.append((kind, active[i], active[j] if j >= 0 else -1, s))
        steps.append({'n_active': len(active), 'gammas': list(map(float, g)), 'betas': list(map(float, b)),
                      'rule': kind, 'i': active[i], 'j': active[j] if j >= 0 else -1, 'sign': s,
                      'abs_correlation': float(choice[0])})
        active = [active[q] for q in kept]
    # brute force on the remaining n_c (or fewer) variables
    m = len(h)
    table = _ising_energy_table(h, J, const, m)
    classical += len(table)
    k = int(np.argmin(table))
    z = {}
    for t, q in enumerate(active):
        z[q] = 1 - 2 * ((k >> t) & 1)
    for kind, i, j, s in reversed(rules):
        if kind == 'pair':
            z[j] = int(s) * z[i]
        else:
            z[i] = int(s)
    bits = [int((1 - z[q]) // 2) for q in range(problem.n)]
    cost = problem.cost_of_bits(bits)
    classical += 1
    return RQAOAResult(bits=bits, cost=float(cost), steps=steps, evaluations=int(evals), shots=int(shots_used),
                       classical_evaluations=int(classical), wall_s=time.perf_counter() - t0)


def lr_angles(depth, delta):
    return linear_ramp(depth, delta['delta_gamma'], delta['delta_beta'])


__all__ = ['VARIANTS', 'run_variant', 'canonicalize', 'transfer_median', 'select_lr_delta', 'rqaoa',
           'RQAOAResult', 'correlations_from_counts', 'lr_angles', 'linear_ramp', 'make_starts', 'DEFAULT_RAMP']
