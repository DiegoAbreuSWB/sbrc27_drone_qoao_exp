"""Diagonal (QUBO / Ising) cost functions in the little-endian convention of the repository.

Basis index k encodes bit q as ``(k >> q) & 1`` (identical to ``model.bits_table`` and to
Qiskit's ``int(bitstring, 2)``).

Two kinds of access are deliberately separated:

* ``cost_of_indices`` / ``cost_of_bits``: the classical cost oracle applied to *sampled*
  bitstrings, computed from the coefficients. This is what a QPU user can do and it is
  the only energy access the shot-based trainer receives.
* ``energies()``: the exhaustive 2^n table. It may be used by the simulator to apply the
  phase separator and by the evaluator to score distributions, never by the optimizer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MAX_QUBITS = 20


def bits_of_indices(indices, n):
    idx = np.asarray(indices, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(np.uint8)


def bits_table(n):
    if n > MAX_QUBITS:
        raise ValueError(f'exhaustive tables limited to {MAX_QUBITS} qubits')
    return bits_of_indices(np.arange(1 << n, dtype=np.int64), n)


def index_of_bits(bits):
    b = np.asarray(bits, dtype=np.int64)
    return int((b << np.arange(len(b), dtype=np.int64)).sum())


@dataclass
class Problem:
    """E(x) = constant + sum_i linear_i x_i + sum_{i<j} quadratic_ij x_i x_j."""
    linear: np.ndarray
    quadratic: dict
    constant: float
    name: str = ''
    previous: Optional[np.ndarray] = None       # incumbent / previous-window solution (warm start)
    valid: Optional[np.ndarray] = None          # feasibility mask over 2^n (evaluator only)
    meta: dict = field(default_factory=dict)
    _energies: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        self.linear = np.asarray(self.linear, dtype=float)
        self.quadratic = {(int(min(i, j)), int(max(i, j))): float(v) for (i, j), v in self.quadratic.items()}
        self.constant = float(self.constant)
        if self.previous is not None:
            self.previous = np.asarray(self.previous, dtype=int)
        n = len(self.linear)
        if n > MAX_QUBITS:
            raise ValueError(f'n={n} exceeds {MAX_QUBITS}')
        q = list(self.quadratic.items())
        self._qi = np.array([k[0] for k, _ in q], dtype=np.int64)
        self._qj = np.array([k[1] for k, _ in q], dtype=np.int64)
        self._qv = np.array([v for _, v in q], dtype=float)

    # ------------------------------------------------------------------ basic properties
    @property
    def n(self) -> int:
        return len(self.linear)

    qubits = n

    @property
    def scale(self) -> float:
        """Same normalization as ``ChannelModel.scale`` / ``Qubo.scale`` (max |coefficient|)."""
        return max(1e-12, float(np.max(np.abs(self.linear))) if self.n else 0.0,
                   max((abs(v) for v in self.quadratic.values()), default=0.0))

    def uniform_mean_energy(self) -> float:
        """Exact mean energy of the uniform distribution, from the coefficients only."""
        return float(self.constant + self.linear.sum() / 2 + self._qv.sum() / 4)

    # ------------------------------------------------------------------ cost oracle (samples)
    def cost_of_indices(self, indices) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        b = bits_of_indices(idx, self.n).astype(float)
        e = self.constant + b @ self.linear
        if len(self._qv):
            e = e + (b[:, self._qi] * b[:, self._qj]) @ self._qv
        return e

    def cost_of_bits(self, bits) -> float:
        return float(self.cost_of_indices([index_of_bits(bits)])[0])

    # ------------------------------------------------------------------ exhaustive table
    def energies(self) -> np.ndarray:
        """Exhaustive energy table (simulator phases / evaluator only). Same arithmetic
        order as ``model.all_energies`` so the values are bit-identical."""
        if self._energies is None:
            bits = bits_table(self.n)
            values = np.full(len(bits), self.constant)
            values += bits @ self.linear
            for (i, j), v in self.quadratic.items():
                values += v * bits[:, i] * bits[:, j]
            self._energies = values
        return self._energies

    # ------------------------------------------------------------------ Ising form
    def to_ising(self):
        """z = 1 - 2x (x=0 -> z=+1). Returns (h, J dict, const) with E = const + h.z + sum J z_i z_j."""
        h = -self.linear / 2.0
        J = {}
        const = self.constant + self.linear.sum() / 2.0
        for (i, j), v in self.quadratic.items():
            const += v / 4.0
            h[i] -= v / 4.0
            h[j] -= v / 4.0
            J[(i, j)] = v / 4.0
        return h, J, float(const)

    @classmethod
    def from_ising(cls, h, J, const, name='', **kw):
        h = np.asarray(h, dtype=float)
        linear = -2.0 * h.copy()
        quadratic = {}
        c = float(const) + float(h.sum())
        for (i, j), v in J.items():
            i, j = (i, j) if i < j else (j, i)
            linear[i] -= 2.0 * v
            linear[j] -= 2.0 * v
            quadratic[(i, j)] = quadratic.get((i, j), 0.0) + 4.0 * v
            c += v
        return cls(linear, quadratic, c, name=name, **kw)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_model(cls, m, name='', valid=None, meta=None):
        """From ``model.ChannelModel`` or ``campaign.Qubo`` (anything exposing linear,
        quadratic, constant, previous)."""
        return cls(np.array(m.linear, dtype=float), dict(m.quadratic), float(m.constant), name=name,
                   previous=None if getattr(m, 'previous', None) is None else np.array(m.previous, dtype=int),
                   valid=valid, meta=dict(meta or {}))

    def feasible_mask(self) -> np.ndarray:
        return np.ones(1 << self.n, dtype=bool) if self.valid is None else np.asarray(self.valid, dtype=bool)
