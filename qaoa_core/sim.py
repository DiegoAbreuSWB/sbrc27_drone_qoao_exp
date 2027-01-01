"""Fast numpy statevector QAOA for diagonal cost functions (n <= 20).

Conventions (identical to ``uav_channel_reconfiguration/algorithms.py``):

* phase separator  U_C(gamma) = exp(-i gamma (E - offset) / scale), E the diagonal energies;
* standard mixer   U_M(beta)  = prod_q exp(-i beta X_q) from |+>^n  (Qiskit ``rx(2 beta)``);
* warm start (Egger et al. 2021): product state prod_q RY(theta_q)|0>, with
  theta_q = 2 arcsin(sqrt(1-eps)) if start_q = 1 else 2 arcsin(sqrt(eps)), and the matching
  rotated mixer exp(-i beta (cos theta_q Z + sin theta_q X)) = RY(theta) RZ(2 beta) RY(-theta);
* XY mixer for one-hot groups: exp(-i beta (X_i X_j + Y_i Y_j)/2) applied pair by pair in a
  fixed order (ring or complete), Qiskit ``XXPlusYYGate(2 beta, 0)``. It preserves the
  Hamming weight of every group (constraint preserving). Its initial state is a product of
  W states (or any given feasible basis state) on the groups and |+> elsewhere.

Bit q of basis index k is ``(k >> q) & 1`` (Qiskit little-endian).
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .problem import MAX_QUBITS, bits_table


def warm_thetas(start, epsilon=0.1):
    start = np.asarray(start)
    return 2 * np.arcsin(np.sqrt(np.where(start == 1, 1 - epsilon, epsilon)))


def uniform_state(n):
    return np.full(1 << n, 2 ** (-n / 2), dtype=complex)


def product_state(thetas):
    """prod_q RY(theta_q)|0>, built by successive outer products (qubit q -> bit q)."""
    psi = np.ones(1, dtype=complex)
    for t in thetas:
        psi = np.outer(np.array([np.cos(t / 2), np.sin(t / 2)], dtype=complex), psi).ravel()
    return psi


def basis_state(n, index):
    psi = np.zeros(1 << n, dtype=complex)
    psi[int(index)] = 1.0
    return psi


def onehot_state(n, groups, plus_elsewhere=True):
    """Product of W states (uniform over the one-hot words) on each group; |+> (or |0>) on
    qubits outside every group."""
    bits = bits_table(n)
    amp = np.ones(1 << n, dtype=float)
    grouped = set()
    for g in groups:
        g = list(g)
        grouped.update(g)
        weight = bits[:, g].sum(axis=1)
        amp *= np.where(weight == 1, 1 / np.sqrt(len(g)), 0.0)
    rest = [q for q in range(n) if q not in grouped]
    if rest:
        if plus_elsewhere:
            amp *= 2 ** (-len(rest) / 2)
        else:
            amp *= np.all(bits[:, rest] == 0, axis=1)
    return amp.astype(complex)


def xy_pairs(groups, topology='ring'):
    pairs = []
    for g in groups:
        g = list(g)
        k = len(g)
        if k < 2:
            continue
        if topology == 'ring':
            pairs += [(g[i], g[(i + 1) % k]) for i in range(k if k > 2 else 1)]
        elif topology == 'complete':
            pairs += [(g[i], g[j]) for i in range(k) for j in range(i + 1, k)]
        else:
            raise ValueError(topology)
    return pairs


class QAOASimulator:
    """Exact statevector QAOA for a diagonal cost function given as an energy vector."""

    def __init__(self, energies, scale: float = 1.0, offset: float = 0.0, mixer: str = 'x',
                 start: Optional[Sequence[int]] = None, epsilon: float = 0.1,
                 groups: Optional[Sequence[Sequence[int]]] = None, xy_topology: str = 'ring',
                 initial: Optional[np.ndarray] = None):
        energies = np.asarray(energies, dtype=float)
        n = int(round(np.log2(len(energies))))
        if 1 << n != len(energies):
            raise ValueError('energy vector length must be a power of two')
        if n > MAX_QUBITS:
            raise ValueError(f'n={n} exceeds {MAX_QUBITS}')
        self.n = n
        self._diag = (energies - offset) / scale   # private: used only to apply phases
        self.mixer = mixer
        self.thetas = None
        self.groups = [list(g) for g in groups] if groups else []
        if mixer == 'x':
            self._psi0 = uniform_state(n) if initial is None else np.asarray(initial, dtype=complex)
        elif mixer == 'warm':
            if start is None:
                raise ValueError('warm mixer needs a start bitstring')
            self.thetas = warm_thetas(start, epsilon)
            self._psi0 = product_state(self.thetas) if initial is None else np.asarray(initial, dtype=complex)
        elif mixer == 'xy':
            if not self.groups:
                raise ValueError('xy mixer needs one-hot groups')
            self._pairs = xy_pairs(self.groups, xy_topology)
            self._free = [q for q in range(n) if not any(q in g for g in self.groups)]
            self._pair_index = []
            idx = np.arange(1 << n, dtype=np.int64)
            for i, j in self._pairs:
                a = idx[(((idx >> i) & 1) == 1) & (((idx >> j) & 1) == 0)]
                self._pair_index.append((a, a ^ (1 << i) ^ (1 << j)))
            if initial is not None:
                self._psi0 = np.asarray(initial, dtype=complex)
            elif start is not None:
                # Given feasible one-hot word on the groups; free qubits start in |+>.
                b = np.asarray(start, dtype=int)
                bits = bits_table(n)
                grouped = [q for g in self.groups for q in g]
                match = np.all(bits[:, grouped] == b[grouped], axis=1)
                psi = np.zeros(1 << n, dtype=complex)
                psi[match] = 2 ** (-len(self._free) / 2)
                self._psi0 = psi
            else:
                self._psi0 = onehot_state(n, self.groups, True)
        else:
            raise ValueError(mixer)
        norm = np.linalg.norm(self._psi0)
        if abs(norm - 1) > 1e-9:
            raise ValueError('initial state not normalized')

    # ------------------------------------------------------------------ mixers
    KRON_MAX_QUBITS = 14   # below this, apply the product of 2x2 unitaries as two small GEMMs

    _POPXOR = {}

    @staticmethod
    def _kron(a, b):
        return (a[:, None, :, None] * b[None, :, None, :]).reshape(a.shape[0] * b.shape[0], a.shape[1] * b.shape[1])

    @staticmethod
    def _apply_halves(psi, n, u_hi, u_lo):
        lo = n // 2
        m = psi.reshape(1 << (n - lo), 1 << lo)
        psi[:] = (u_hi @ m @ u_lo.T).ravel()

    @staticmethod
    def _apply_local(psi, mats):
        """Apply prod_q mats[q] (a 2x2 unitary on qubit q) in place."""
        n = len(mats)
        if 2 <= n <= QAOASimulator.KRON_MAX_QUBITS:
            lo = n // 2
            u_lo = np.ones((1, 1), dtype=complex)
            for q in range(lo):          # kron(higher, lower): qubit q is bit q of the low index
                u_lo = QAOASimulator._kron(mats[q], u_lo)
            u_hi = np.ones((1, 1), dtype=complex)
            for q in range(lo, n):
                u_hi = QAOASimulator._kron(mats[q], u_hi)
            QAOASimulator._apply_halves(psi, n, u_hi, u_lo)
            return
        for q, u in enumerate(mats):
            view = psi.reshape(-1, 2, 1 << q)
            a = view[:, 0, :].copy()
            b = view[:, 1, :].copy()
            view[:, 0, :] = u[0, 0] * a + u[0, 1] * b
            view[:, 1, :] = u[1, 0] * a + u[1, 1] * b

    @classmethod
    def _uniform_power(cls, k, c, s):
        """(u)^{(x)k} for u = [[c, s], [s, c]]: entry (a, b) = c^(k - |a^b|) s^|a^b|."""
        if k not in cls._POPXOR:
            a = np.arange(1 << k)
            x = a[:, None] ^ a[None, :]
            pc = np.zeros_like(x)
            for t in range(k):
                pc += (x >> t) & 1
            cls._POPXOR[k] = pc
        pc = cls._POPXOR[k]
        cp = np.array([c ** t for t in range(k + 1)], dtype=complex)
        sp = np.array([s ** t for t in range(k + 1)], dtype=complex)
        return cp[k - pc] * sp[pc]

    @staticmethod
    def _apply_x(psi, n, beta):
        c = np.cos(beta)
        s = -1j * np.sin(beta)
        if 2 <= n <= QAOASimulator.KRON_MAX_QUBITS:
            lo = n // 2
            QAOASimulator._apply_halves(psi, n, QAOASimulator._uniform_power(n - lo, c, s),
                                        QAOASimulator._uniform_power(lo, c, s))
            return
        u = np.array([[c, s], [s, c]], dtype=complex)
        QAOASimulator._apply_local(psi, [u] * n)

    def _apply_warm(self, psi, beta):
        c = np.cos(beta)
        s = -1j * np.sin(beta)
        mats = []
        for q in range(self.n):
            z = np.cos(self.thetas[q])
            x = np.sin(self.thetas[q])
            mats.append(np.array([[c + s * z, s * x], [s * x, c - s * z]], dtype=complex))
        self._apply_local(psi, mats)

    def _apply_xy(self, psi, beta):
        c = np.cos(beta)
        s = -1j * np.sin(beta)
        for a_idx, b_idx in self._pair_index:
            a = psi[a_idx]
            b = psi[b_idx]
            psi[a_idx] = c * a + s * b
            psi[b_idx] = s * a + c * b
        if self._free:
            cc = np.cos(beta)
            ss = -1j * np.sin(beta)
            for q in self._free:
                view = psi.reshape(-1, 2, 1 << q)
                a = view[:, 0, :].copy()
                b = view[:, 1, :]
                view[:, 0, :] = cc * a + ss * b
                view[:, 1, :] = ss * a + cc * b

    # ------------------------------------------------------------------ evolution
    def initial_state(self):
        return self._psi0.copy()

    def state(self, gammas, betas):
        gammas = np.atleast_1d(np.asarray(gammas, dtype=float))
        betas = np.atleast_1d(np.asarray(betas, dtype=float))
        if len(gammas) != len(betas):
            raise ValueError('gammas and betas must have equal length')
        psi = self._psi0.copy()
        phase = np.empty(len(psi), dtype=complex)
        for gamma, beta in zip(gammas, betas):
            x = -gamma * self._diag            # exp(-i gamma diag) via cos/sin (2x faster than complex exp)
            phase.real = np.cos(x)
            phase.imag = np.sin(x)
            psi *= phase
            if self.mixer == 'x':
                self._apply_x(psi, self.n, beta)
            elif self.mixer == 'warm':
                self._apply_warm(psi, beta)
            else:
                self._apply_xy(psi, beta)
        return psi

    def probabilities(self, gammas, betas):
        p = np.abs(self.state(gammas, betas)) ** 2
        return p / p.sum()


def simulator_for(problem, mixer='x', start=None, epsilon=0.1, groups=None, xy_topology='ring'):
    """Simulator with the repository normalization (offset = constant, scale = max |coef|)."""
    if mixer == 'warm' and start is None:
        start = problem.previous
    return QAOASimulator(problem.energies(), scale=problem.scale, offset=problem.constant, mixer=mixer,
                         start=start, epsilon=epsilon, groups=groups, xy_topology=xy_topology)


# ---------------------------------------------------------------------- Qiskit circuits
def qiskit_circuit(problem, gammas, betas, mixer='x', start=None, epsilon=0.1, groups=None,
                   xy_topology='ring', include_initial=True, measure=False):
    """Qiskit circuit equivalent to ``simulator_for(problem, ...)``. Same gate decomposition
    as ``algorithms.circuit`` for the phase separator. For the XY mixer, the initial state
    (W states) is prepared with ``StatePreparation`` when ``include_initial``."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate, StatePreparation
    n = problem.n
    scale = problem.scale
    qc = QuantumCircuit(n)
    thetas = None
    if mixer == 'warm':
        start = problem.previous if start is None else start
        thetas = warm_thetas(start, epsilon)
    if include_initial:
        if mixer == 'x':
            qc.h(range(n))
        elif mixer == 'warm':
            for i, a in enumerate(thetas):
                qc.ry(float(a), i)
        else:
            sim = simulator_for(problem, 'xy', start=start, groups=groups, xy_topology=xy_topology)
            qc.append(StatePreparation(sim.initial_state()), range(n))
    pairs = xy_pairs(groups, xy_topology) if mixer == 'xy' else []
    free = [q for q in range(n) if not any(q in g for g in (groups or []))]
    for gamma, beta in zip(gammas, betas):
        for i, v in enumerate(problem.linear):
            qc.rz(-float(gamma) * float(v) / scale, i)
        for (i, j), v in problem.quadratic.items():
            qc.rz(-float(gamma) * v / (2 * scale), i)
            qc.rz(-float(gamma) * v / (2 * scale), j)
            qc.rzz(float(gamma) * v / (2 * scale), i, j)
        if mixer == 'x':
            qc.rx(2 * float(beta), range(n))
        elif mixer == 'warm':
            for i, a in enumerate(thetas):
                qc.ry(-float(a), i)
                qc.rz(2 * float(beta), i)
                qc.ry(float(a), i)
        else:
            for i, j in pairs:
                qc.append(XXPlusYYGate(2 * float(beta), 0.0), [i, j])
            for q in free:
                qc.rx(2 * float(beta), q)
    if measure:
        qc.measure_all()
    return qc
