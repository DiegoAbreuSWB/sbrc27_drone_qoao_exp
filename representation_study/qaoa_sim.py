"""Local dense statevector QAOA (numpy) for diagonal cost Hamiltonians up to ~20-22 qubits.

Conventions (verified against Qiskit in tests/test_representation.py):
  * basis index bit q = qubit q (little endian, as Qiskit);
  * phase layer  exp(-i * gamma * (E - E_ref) / scale)  (the energy table is used ONLY here,
    i.e. by the simulator to apply phases; optimizers never read it);
  * mixer layer  exp(-i * beta * X) on every qubit (= RX(2*beta));
  * minimisation with this mixer needs gamma > 0 and beta < 0 (Trotterised anneal from the
    ground state |+> of -sum X); the linear-ramp (LR-QAOA) schedule below uses that sign.
Training (`train_cvar`) is non-circular: COBYLA sees only CVaR estimates computed from
sampled bit strings, whose costs are evaluated classically by `cost_fn` (the PUBO evaluated on
the samples).  Evaluations and shots are counted.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def apply_mixer(psi: np.ndarray, nq: int, beta: float) -> np.ndarray:
    c, s = np.cos(beta), -1j * np.sin(beta)
    for q in range(nq):
        view = psi.reshape(-1, 2, 1 << q)
        a = view[:, 0, :].copy()
        b = view[:, 1, :]
        view[:, 0, :] = c * a + s * b
        view[:, 1, :] = s * a + c * b
    return psi


def evolve(Ehat: np.ndarray, nq: int, gammas, betas) -> np.ndarray:
    psi = np.full(1 << nq, 2 ** (-nq / 2), dtype=np.complex128)
    for g, b in zip(gammas, betas):
        psi *= np.exp(-1j * g * Ehat)
        apply_mixer(psi, nq, b)
    return psi


def probabilities(Ehat, nq, gammas, betas) -> np.ndarray:
    psi = evolve(Ehat, nq, gammas, betas)
    p = (psi.real ** 2 + psi.imag ** 2)
    return p / p.sum()


def lr_angles(p: int, delta: float):
    """Linear ramp (midpoint): gamma_l = (l-1/2)/p*delta, beta_l = -(1-(l-1/2)/p)*delta."""
    t = (np.arange(1, p + 1) - 0.5) / p
    return (t * delta).tolist(), (-(1 - t) * delta).tolist()


def sample(probs: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    # inverse-CDF sampling (deterministic given rng, O(N + shots log N))
    cdf = np.cumsum(probs)
    cdf /= cdf[-1]
    return np.searchsorted(cdf, rng.random(shots), side='right').clip(0, len(probs) - 1)


def cvar(values: np.ndarray, alpha: float) -> float:
    v = np.sort(values)
    m = max(1, int(np.ceil(alpha * len(v))))
    return float(v[:m].mean())


def train_cvar(Ehat, nq, cost_fn, p, delta0, rng, shots=256, alpha=0.25, maxiter=40, rhobeg=0.25):
    """Shot-based CVaR training from the LR initial point. Returns dict with angles and counters."""
    g0, b0 = lr_angles(p, delta0)
    x0 = np.r_[g0, b0]
    counters = {'evaluations': 0, 'shots': 0}
    best = {'x': x0.copy(), 'f': np.inf}

    def objective(x):
        probs = probabilities(Ehat, nq, x[:p], x[p:])
        smp = sample(probs, shots, rng)
        f = cvar(cost_fn(smp), alpha)
        counters['evaluations'] += 1
        counters['shots'] += shots
        if f < best['f']:
            best['x'], best['f'] = x.copy(), f
        return f

    minimize(objective, x0, method='COBYLA', options={'maxiter': maxiter, 'rhobeg': rhobeg})
    x = best['x']
    return {'gammas': x[:p].tolist(), 'betas': x[p:].tolist(), 'best_estimate': float(best['f']),
            'evaluations': counters['evaluations'], 'training_shots': counters['shots']}
