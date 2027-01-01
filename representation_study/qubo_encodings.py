"""Block subproblems and their binary encodings (one-hot, binary/log, domain-wall).

A *block problem* fixes every task outside `block` at the incumbent `current` and lets each
block task i choose one of its candidate options cand[i] (the incumbent option is always a
candidate, so the incumbent is a feasible point of every block).  With capacity one and unit
demand, the exact energy of a choice vector is

    E = C_fixed + sum_i c_{i,a_i} + P * sum_i f_{i,a_i} + P * sum_{i<j} s(i a_i, j a_j)

where f = cells shared with fixed tasks and s = cells shared by two block tasks (each shared
cell with load L contributes C(L,2) >= 1 exactly when it overflows).  P = C_inc - L + 1, with
C_inc the incumbent energy and L = C_fixed + sum_i min_a c_ia, so every infeasible choice
vector has E > C_inc >= optimum (proof in REPORT.md, section 2).

Encodings map choices to qubits through indicator polynomials delta_{i,a}(x):
  onehot     k qubits/task, delta = x_a, validity penalty A*(1 - sum_a x_a)^2
  binary     ceil(log2 k) qubits/task, delta = product of (x_j | 1-x_j); for k not a power of
             two the unused codes get penalty A.  Conflict products are of degree up to
             2*ceil(log2 k) (a PUBO, not a QUBO, for k > 2).
  domainwall k-1 qubits/task, z_0 = 1, z_k = 0, delta_a = z_a - z_{a+1} (linear),
             validity penalty A * sum_a z_{a+1} (1 - z_a).
Penalty weights are a-priori sufficient bounds computed from the block data only (never from
the energy spectrum): see `penalties`.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

ENCODINGS = ('onehot', 'binary', 'domainwall')
MAX_TABLE_QUBITS = 22


def bits_per_task(enc: str, k: int) -> int:
    if k < 2:
        raise ValueError('k >= 2 required')
    if enc == 'onehot':
        return k
    if enc == 'binary':
        return int(math.ceil(math.log2(k)))
    if enc == 'domainwall':
        return k - 1
    raise ValueError(enc)


# ----------------------------------------------------------------------------- polynomials
def p_add(p: dict, q: dict, scale: float = 1.0) -> dict:
    out = dict(p)
    for key, v in q.items():
        out[key] = out.get(key, 0.0) + scale * v
    return out


def p_acc(out: dict, q: dict, scale: float = 1.0) -> dict:
    """In-place accumulation out += scale * q."""
    for key, v in q.items():
        out[key] = out.get(key, 0.0) + scale * v
    return out


def p_mul(p: dict, q: dict) -> dict:
    out = {}
    for a, va in p.items():
        for b, vb in q.items():
            key = a | b  # x^2 = x for binary variables
            out[key] = out.get(key, 0.0) + va * vb
    return out


def p_clean(p: dict, tol: float = 1e-12) -> dict:
    return {key: float(v) for key, v in p.items() if abs(v) > tol}


ONE = frozenset()


# ----------------------------------------------------------------------------- block problem
class BlockProblem:
    """Exact choice-space description of one block (encoding independent)."""

    def __init__(self, inst, block, cand, current, penalty_override=None):
        self.inst = inst
        self.block = list(block)
        blockset = set(self.block)
        self.current = dict(current)
        self.choices = []
        for i in self.block:
            opts = [tuple(o) for o in cand[i]]
            if len(set(opts)) != len(opts):
                raise ValueError('duplicate candidate options')
            if self.current[i] not in opts:
                raise ValueError('incumbent option must be a candidate')
            self.choices.append(opts)
        self.k = [len(c) for c in self.choices]
        fixed_load = {}
        self.fixed_cost = 0.0
        for j in range(inst.n):
            if j in blockset:
                continue
            self.fixed_cost += inst.cost[(j, current[j])]
            for c in inst.cells[(j, current[j])]:
                fixed_load[c] = fixed_load.get(c, 0) + 1
        self.fixed_load = fixed_load
        self.c = [[inst.cost[(i, o)] for o in opts] for i, opts in zip(self.block, self.choices)]
        self.f = [[sum(fixed_load.get(cell, 0) for cell in inst.cells[(i, o)]) for o in opts]
                  for i, opts in zip(self.block, self.choices)]
        self.s = {}
        T = len(self.block)
        for u in range(T):
            for v in range(u + 1, T):
                for a, oa in enumerate(self.choices[u]):
                    ca = inst.cells[(self.block[u], oa)]
                    if not ca:
                        continue
                    for b, ob in enumerate(self.choices[v]):
                        shared = len(ca & inst.cells[(self.block[v], ob)])
                        if shared:
                            self.s[(u, a, v, b)] = shared
        self.current_choice = tuple(opts.index(self.current[i]) for i, opts in zip(self.block, self.choices))
        self.C_inc = float(inst.schedule_cost(self.current))
        self.L = self.fixed_cost + sum(min(c) for c in self.c)
        self.P = float(penalty_override) if penalty_override is not None else self.C_inc - self.L + 1.0
        assert self.true_energy(self.current_choice) == self.C_inc or abs(self.true_energy(self.current_choice) - self.C_inc) < 1e-7

    @property
    def T(self):
        return len(self.block)

    def true_energy(self, choice) -> float:
        e = self.fixed_cost
        for u, a in enumerate(choice):
            e += self.c[u][a] + self.P * self.f[u][a]
        for (u, a, v, b), sh in self.s.items():
            if choice[u] == a and choice[v] == b:
                e += self.P * sh
        return float(e)

    def assignment(self, choice) -> dict:
        new = dict(self.current)
        for u, a in enumerate(choice):
            new[self.block[u]] = self.choices[u][a]
        return new

    def block_feasible(self, choice) -> bool:
        if any(self.f[u][a] for u, a in enumerate(choice)):
            return False
        for (u, a, v, b) in self.s:
            if choice[u] == a and choice[v] == b:
                return False
        return True

    def all_choices(self):
        return itertools.product(*[range(k) for k in self.k])

    def enumerate_optimum(self):
        best, arg = math.inf, None
        for ch in self.all_choices():
            if self.block_feasible(ch):
                e = self.true_energy(ch)
                if e < best - 1e-12:
                    best, arg = e, ch
        return best, arg


# ----------------------------------------------------------------------------- encodings
@dataclass
class EncodedBlock:
    bp: BlockProblem
    enc: str
    qubits: list = field(default_factory=list)   # qubits[u] = list of qubit indices of task u
    terms: dict = field(default_factory=dict)    # PUBO: frozenset(qubits) -> coefficient
    A: float = 0.0
    nq: int = 0

    # ---- indicator polynomial of task u choosing a
    def indicator(self, u: int, a: int) -> dict:
        q = self.qubits[u]
        k = self.bp.k[u]
        if self.enc == 'onehot':
            return {frozenset([q[a]]): 1.0}
        if self.enc == 'binary':
            poly = {ONE: 1.0}
            for j, qj in enumerate(q):
                factor = {frozenset([qj]): 1.0} if (a >> j) & 1 else {ONE: 1.0, frozenset([qj]): -1.0}
                poly = p_mul(poly, factor)
            return p_clean(poly)
        if self.enc == 'domainwall':
            # z_0 = 1, z_k = 0, z_m = qubit q[m-1] for 1 <= m <= k-1
            def z(m):
                if m == 0:
                    return {ONE: 1.0}
                if m == k:
                    return {}
                return {frozenset([q[m - 1]]): 1.0}
            return p_clean(p_add(z(a), z(a + 1), -1.0))
        raise ValueError(self.enc)

    def validity_penalty_poly(self, u: int) -> dict:
        q = self.qubits[u]
        k = self.bp.k[u]
        if self.enc == 'onehot':
            poly = {ONE: 1.0}
            for qa in q:
                poly[frozenset([qa])] = poly.get(frozenset([qa]), 0.0) - 1.0
            for qa, qb in itertools.combinations(q, 2):
                poly[frozenset([qa, qb])] = poly.get(frozenset([qa, qb]), 0.0) + 2.0
            return poly
        if self.enc == 'binary':
            poly = {}
            for code in range(k, 1 << len(q)):
                ind = {ONE: 1.0}
                for j, qj in enumerate(q):
                    factor = {frozenset([qj]): 1.0} if (code >> j) & 1 else {ONE: 1.0, frozenset([qj]): -1.0}
                    ind = p_mul(ind, factor)
                poly = p_add(poly, ind)
            return p_clean(poly)
        if self.enc == 'domainwall':
            poly = {}
            for m in range(1, k - 1):  # up-step z_m = 0, z_{m+1} = 1
                a, b = q[m - 1], q[m]
                poly = p_add(poly, {frozenset([b]): 1.0, frozenset([a, b]): -1.0})
            return poly
        raise ValueError(self.enc)

    @classmethod
    def build(cls, bp: BlockProblem, enc: str) -> 'EncodedBlock':
        eb = cls(bp, enc)
        nq = 0
        for k in bp.k:
            m = bits_per_task(enc, k)
            eb.qubits.append(list(range(nq, nq + m)))
            nq += m
        eb.nq = nq
        ind = [[eb.indicator(u, a) for a in range(bp.k[u])] for u in range(bp.T)]
        poly = {ONE: bp.fixed_cost}
        for u in range(bp.T):
            for a in range(bp.k[u]):
                p_acc(poly, ind[u][a], bp.c[u][a] + bp.P * bp.f[u][a])
        for (u, a, v, b), sh in bp.s.items():
            p_acc(poly, p_mul(ind[u][a], ind[v][b]), bp.P * sh)
        eb.A = eb.penalties()
        if eb.A > 0:
            for u in range(bp.T):
                p_acc(poly, eb.validity_penalty_poly(u), eb.A)
        eb.terms = p_clean(poly)
        return eb

    def penalties(self) -> float:
        """A-priori sufficient validity penalty (0 when every bit string is a valid code)."""
        bp = self.bp
        gap = bp.C_inc - bp.L
        if self.enc in ('onehot', 'binary'):
            needs = self.enc == 'onehot' or any(k & (k - 1) for k in bp.k)
            if not needs:
                return 0.0
            return gap + max(min(c) for c in bp.c) + 1.0
        if self.enc == 'domainwall':
            if all(k == 2 for k in bp.k):
                return 0.0
            D = [[0] * k for k in bp.k]
            for (u, a, v, b), sh in bp.s.items():
                D[u][a] += sh
                D[v][b] += sh
            R = [(max(bp.c[u]) - min(bp.c[u])) + bp.P * (max(bp.f[u]) + max(D[u])) for u in range(bp.T)]
            return gap + 1.0 + max(R)
        raise ValueError(self.enc)

    # ---- evaluation
    def energy_table(self) -> np.ndarray:
        if self.nq > MAX_TABLE_QUBITS:
            raise ValueError('energy table limited to %d qubits' % MAX_TABLE_QUBITS)
        N = 1 << self.nq
        idx = np.arange(N, dtype=np.int64)
        bits = [((idx >> q) & 1).astype(bool) for q in range(self.nq)]
        E = np.full(N, self.terms.get(ONE, 0.0), dtype=float)
        for key, v in self.terms.items():
            if not key:
                continue
            it = iter(sorted(key))
            prod = bits[next(it)]
            for q in it:
                prod = prod & bits[q]
            E += v * prod
        return E

    def energy_of_indices(self, idx) -> np.ndarray:
        """Evaluate the PUBO on given basis states only (classical cost of measured strings)."""
        idx = np.asarray(idx, dtype=np.int64)
        bits = [((idx >> q) & 1).astype(bool) for q in range(self.nq)]
        E = np.full(len(idx), self.terms.get(ONE, 0.0), dtype=float)
        for key, v in self.terms.items():
            if not key:
                continue
            prod = np.ones(len(idx), bool)
            for q in key:
                prod &= bits[q]
            E += v * prod
        return E

    def decode(self, idx) -> np.ndarray:
        """Choices (len(idx), T); -1 marks an invalid code for that task."""
        idx = np.asarray(idx, dtype=np.int64)
        out = np.full((len(idx), self.bp.T), -1, dtype=np.int64)
        for u, q in enumerate(self.qubits):
            k = self.bp.k[u]
            b = np.stack([(idx >> qq) & 1 for qq in q], axis=1)
            if self.enc == 'onehot':
                ok = b.sum(axis=1) == 1
                out[ok, u] = np.argmax(b[ok], axis=1)
            elif self.enc == 'binary':
                code = (b * (1 << np.arange(len(q)))).sum(axis=1)
                ok = code < k
                out[ok, u] = code[ok]
            else:
                ok = np.all(b[:, :-1] >= b[:, 1:], axis=1) if len(q) > 1 else np.ones(len(idx), bool)
                out[ok, u] = b[ok].sum(axis=1)
        return out

    def encode(self, choice) -> int:
        idx = 0
        for u, a in enumerate(choice):
            q = self.qubits[u]
            if self.enc == 'onehot':
                idx |= 1 << q[a]
            elif self.enc == 'binary':
                for j, qq in enumerate(q):
                    if (a >> j) & 1:
                        idx |= 1 << qq
            else:
                for m in range(a):
                    idx |= 1 << q[m]
        return idx

    # ---- Ising form and resource statistics
    def ising(self) -> dict:
        if getattr(self, '_ising', None) is not None:
            return self._ising
        h = {}
        for key, v in self.terms.items():
            w = len(key)
            scale = v / (1 << w)
            qs = sorted(key)
            for r in range(w + 1):
                for sub in itertools.combinations(qs, r):
                    kk = frozenset(sub)
                    h[kk] = h.get(kk, 0.0) + scale * (-1) ** r
        self._ising = p_clean(h, 1e-10)
        return self._ising

    def stats(self) -> dict:
        h = self.ising()
        weights = [len(k) for k in h if k]
        n2 = sum(1 for w in weights if w == 2)
        nh = sum(1 for w in weights if w >= 3)
        pubo_orders = [len(k) for k in self.terms if k]
        bp = self.bp
        spread = float(sum(max(c) - min(c) for c in bp.c))
        nonconst = [abs(v) for k, v in h.items() if k]
        return dict(qubits=self.nq, tasks=bp.T, pubo_terms=len(pubo_orders),
                    pubo_max_order=max(pubo_orders) if pubo_orders else 0,
                    ising_1body=sum(1 for w in weights if w == 1), ising_2body=n2, ising_higher=nh,
                    ising_max_weight=max(weights) if weights else 0,
                    density_2body=n2 / max(1, self.nq * (self.nq - 1) // 2),
                    logical_cx=int(sum(2 * (w - 1) for w in weights if w >= 2)),
                    penalty_P=bp.P, penalty_A=self.A, cost_spread=spread,
                    max_abs_ising=max(nonconst) if nonconst else 0.0,
                    penalty_to_spread=(max(bp.P, self.A) / spread) if spread > 0 else float('nan'))

    def scale(self) -> float:
        h = self.ising()
        vals = [abs(v) for k, v in h.items() if k]
        return max(vals) if vals else 1.0
