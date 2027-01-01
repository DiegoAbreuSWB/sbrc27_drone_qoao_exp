"""QPU-like sampling backend wrapping the exact simulator.

``sample(gammas, betas, shots, seed)`` returns *counts only* (dict: basis index -> count,
little-endian index, i.e. ``int(qiskit_bitstring, 2)``). The backend counts circuit
evaluations and shots and can enforce a hard budget. The exhaustive energy table is
private to the simulator (phase application); while the backend is ``locked()`` (the
trainer always locks it) the public ``energies`` accessor raises ``EnergyAccessError``.

Optional noise: readout error only (independent per-qubit asymmetric bit flips applied
shot by shot). Full noisy simulation belongs to other tracks.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .sim import QAOASimulator


class EnergyAccessError(RuntimeError):
    """Raised when code tries to read the exhaustive energy table during training."""


class BudgetExceeded(RuntimeError):
    """Raised when a sample request would exceed the backend's evaluation/shot budget."""


@dataclass
class ReadoutError:
    p01: np.ndarray   # P(read 1 | prepared 0), per logical qubit
    p10: np.ndarray   # P(read 0 | prepared 1)

    @classmethod
    def uniform(cls, n, p01, p10=None):
        return cls(np.full(n, float(p01)), np.full(n, float(p01 if p10 is None else p10)))


INOPERABLE_QUBITS_S5 = (72, 148)


def readout_from_calibration(calibration, physical_qubits: Sequence[int],
                             inoperable: Sequence[int] = INOPERABLE_QUBITS_S5, sx_threshold=0.5):
    """Readout error for logical qubit i placed on physical_qubits[i], taken from a
    ``nisq_analysis.common.Calibration`` (e.g. load_snapshot('S5')). Refuses inoperable
    qubits (S5 marks 72 and 148 with sx error 1.0)."""
    phys = [int(q) for q in physical_qubits]
    for q in phys:
        if q in inoperable or (np.isfinite(calibration.sx[q]) and calibration.sx[q] >= sx_threshold):
            raise ValueError(f'physical qubit {q} is inoperable in this calibration')
    return ReadoutError(np.array([calibration.p01[q] for q in phys]), np.array([calibration.p10[q] for q in phys]))


class SamplingBackend:
    def __init__(self, problem=None, *, energies=None, scale=None, offset=None, mixer='x', start=None,
                 epsilon=0.1, groups=None, xy_topology='ring', readout: Optional[ReadoutError] = None,
                 max_evaluations: Optional[int] = None, max_shots: Optional[int] = None, label=''):
        if problem is not None:
            energies = problem.energies()
            scale = problem.scale if scale is None else scale
            offset = problem.constant if offset is None else offset
            if mixer == 'warm' and start is None:
                start = problem.previous
        if energies is None:
            raise ValueError('need a problem or an energy vector')
        self._sim = QAOASimulator(energies, scale=1.0 if scale is None else scale,
                                  offset=0.0 if offset is None else offset, mixer=mixer, start=start,
                                  epsilon=epsilon, groups=groups, xy_topology=xy_topology)
        self._energies_private = np.asarray(energies, dtype=float)
        self.n_qubits = self._sim.n
        self.mixer = mixer
        self.readout = readout
        self.max_evaluations = max_evaluations
        self.max_shots = max_shots
        self.label = label
        self.circuit_evaluations = 0
        self.shots_used = 0
        self._locked = 0

    # ------------------------------------------------------------------ guarded table
    @property
    def energies(self):
        if self._locked:
            raise EnergyAccessError('exhaustive energy table is not available during training')
        return self._energies_private

    @contextlib.contextmanager
    def locked(self):
        self._locked += 1
        try:
            yield self
        finally:
            self._locked -= 1

    @property
    def is_locked(self):
        return bool(self._locked)

    # ------------------------------------------------------------------ sampling
    def sample(self, gammas, betas, shots: int, seed=None) -> dict:
        shots = int(shots)
        if shots <= 0:
            raise ValueError('shots must be positive')
        if self.max_evaluations is not None and self.circuit_evaluations + 1 > self.max_evaluations:
            raise BudgetExceeded(f'evaluation budget {self.max_evaluations} exhausted')
        if self.max_shots is not None and self.shots_used + shots > self.max_shots:
            raise BudgetExceeded(f'shot budget {self.max_shots} exhausted')
        rng = np.random.default_rng(seed)
        p = np.abs(self._sim.state(gammas, betas)) ** 2
        p = np.maximum(p, 0.0)
        p /= p.sum()
        counts = rng.multinomial(shots, p)
        nz = np.flatnonzero(counts)
        if self.readout is not None:
            idx = np.repeat(nz, counts[nz]).astype(np.int64)
            for q in range(self.n_qubits):
                bit = (idx >> q) & 1
                flip_p = np.where(bit == 1, self.readout.p10[q], self.readout.p01[q])
                flip = rng.random(len(idx)) < flip_p
                idx = idx ^ (flip.astype(np.int64) << q)
            nz, c = np.unique(idx, return_counts=True)
            out = {int(k): int(v) for k, v in zip(nz, c)}
        else:
            out = {int(k): int(counts[k]) for k in nz}
        self.circuit_evaluations += 1
        self.shots_used += shots
        return out

    def sample_bitstrings(self, gammas, betas, shots, seed=None) -> dict:
        """Qiskit-style keys (qubit 0 rightmost)."""
        n = self.n_qubits
        return {format(k, f'0{n}b'): v for k, v in self.sample(gammas, betas, shots, seed).items()}

    def usage(self) -> dict:
        return {'circuit_evaluations': self.circuit_evaluations, 'shots': self.shots_used}

    def reset_counters(self):
        self.circuit_evaluations = 0
        self.shots_used = 0


class CostOracle:
    """Classical cost function applied to sampled basis indices only (counts its calls)."""

    def __init__(self, problem):
        self._problem = problem
        self.calls = 0
        self.bitstrings_evaluated = 0

    def __call__(self, indices):
        idx = np.asarray(indices, dtype=np.int64)
        self.calls += 1
        self.bitstrings_evaluated += len(idx)
        return self._problem.cost_of_indices(idx)
