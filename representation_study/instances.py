"""SBRC offloading instances (integration family) and exact/LP references.

The instances are regenerated with the SBRC generator used by the offloading integration
(`complexity_study/models.py::coupled_instance`, model version 2, seeds
9100000 + 100*n + offset, n in {16, 32}, offset 0..9).  The cost model itself
(`assignment_cost`, `greedy_arrival`, `priority_aware`, `evaluate_assignment`) is the shared
code imported by complexity_study/models.py; no IJNM instance or battery is used here.

Capacity one and unit demand are asserted: the exact pairwise conflict penalty used by every
encoding is only valid in that regime.
"""
from __future__ import annotations

import os
import sys
import time
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / 'complexity_study') not in sys.path:
    sys.path.insert(0, str(REPO / 'complexity_study'))
import models as off  # noqa: E402  (complexity_study/models.py, read-only import)

base = off.base

# Evaluation cohort: the 20 SBRC offloading-integration cases (same generator and seeds).
EVAL_CASES = [(n, 9100000 + 100 * n + o) for n in (16, 32) for o in range(10)]
# Development/calibration cohort: same generator, unused seed range (never evaluated).
DEV_CASES = [(n, 9700000 + 100 * n + o) for n in (16, 32) for o in range(3)]
# Seed range reserved for unit tests (small n).
TEST_SEED0 = 9790000


class Instance:
    """One offloading case with cached option costs and occupied capacity cells."""

    def __init__(self, n: int, seed: int):
        payload, ctx = off.coupled_instance(n, seed)
        self.n, self.seed = n, seed
        self.name = f'off_{n}_{seed}'
        self.payload = payload
        self.tasks, self.feasible, self.costs, self.cfg = ctx
        if float(self.cfg['edge_capacity']) != 1 or float(self.cfg.get('local_capacity', 1)) != 1:
            raise ValueError('Exact pairwise penalties require capacity one.')
        if any(float(v.get('compute_demand', 1)) != 1 for v in self.costs.values()):
            raise ValueError('Exact pairwise penalties require unit demand.')
        self.options = {t.id: [tuple(o) for o in self.feasible[t.id]] for t in self.tasks}
        self.cost = {}
        self.cells = {}
        for t in self.tasks:
            for o in self.options[t.id]:
                entry = self.costs[(t.id, *o)]
                self.cost[(t.id, o)] = float(entry['objective'])
                self.cells[(t.id, o)] = frozenset(off.cells(t, o, entry))
        self.v2_options = {i: [tuple(o) for o in opts] for i, opts in enumerate(payload['options'])}

    # ----------------------------------------------------------------- schedules
    def schedule_cost(self, assign: dict) -> float:
        return float(sum(self.cost[(i, assign[i])] for i in range(self.n)))

    def conflicts(self, assign: dict) -> int:
        load = {}
        for i in range(self.n):
            for c in self.cells[(i, assign[i])]:
                load[c] = load.get(c, 0) + 1
        return int(sum(v - 1 for v in load.values() if v > 1))

    def is_feasible(self, assign: dict) -> bool:
        return self.conflicts(assign) == 0

    def check_with_model(self, assign: dict) -> dict:
        """Authoritative check with the model's own evaluator (capacity overflow)."""
        res = base.evaluate_assignment('check', {i: assign[i] for i in range(self.n)},
                                       self.tasks, self.costs, self.cfg)
        return res

    @cached_property
    def greedy_arrival(self) -> dict:
        a, _ = base.greedy_arrival(self.tasks, self.feasible, self.costs, self.cfg)
        a = {i: tuple(a[i]) for i in range(self.n)}
        assert self.is_feasible(a)
        assert a == {i: self.v2_options[i][0] for i in range(self.n)}, 'v2 anchor must be greedy arrival'
        return a

    @cached_property
    def priority_aware(self) -> dict:
        a, _ = base.priority_aware(self.tasks, self.feasible, self.costs, self.cfg)
        a = {i: tuple(a[i]) for i in range(self.n)}
        assert self.is_feasible(a)
        return a

    # ----------------------------------------------------------------- references
    @cached_property
    def full_optimum(self) -> dict:
        r = off.solve_exact(self.tasks, self.feasible, self.costs, self.cfg, 'milp', 30.)
        if r['status'] != 'OPTIMAL':
            raise RuntimeError(f'full MILP not optimal for {self.name}: {r["status"]}')
        r['assignment'] = {i: tuple(r['assignment'][i]) for i in range(self.n)}
        return r

    def restricted_optimum(self, cand: dict) -> dict:
        """Joint exact optimum of the restricted space {cand[i]} (HiGHS MILP via models.solve_exact)."""
        feas = {i: [tuple(o) for o in cand[i]] for i in range(self.n)}
        r = off.solve_exact(self.tasks, feas, self.costs, self.cfg, 'milp', 30.)
        if r['status'] != 'OPTIMAL':
            raise RuntimeError(f'restricted MILP not optimal for {self.name}: {r["status"]}')
        r['assignment'] = {i: tuple(r['assignment'][i]) for i in range(self.n)}
        return r

    @cached_property
    def lp_relaxation(self) -> dict:
        """HiGHS LP relaxation of the full model; returns fractional mass per (task, option)."""
        m = off.matrix_model(self.tasks, self.feasible, self.costs, self.cfg)
        t0 = time.perf_counter()
        res = linprog(m.objective, A_ub=m.resource, b_ub=m.capacities, A_eq=m.equality,
                      b_eq=np.ones(len(self.tasks)), bounds=(0, 1), method='highs')
        if res.status != 0:
            raise RuntimeError(f'LP failed for {self.name}: {res.message}')
        mass = {(tid, (d, s)): float(v) for v, (tid, d, s) in zip(res.x, m.options)}
        frac = float(np.max(np.minimum(res.x, 1 - res.x)))
        return {'mass': mass, 'objective': float(res.fun), 'max_fractionality': frac,
                'integral': frac < 1e-7, 'runtime_s': time.perf_counter() - t0,
                'fractional_tasks': int(sum(1 for t in self.tasks
                                            if max(mass[(t.id, o)] for o in self.options[t.id]) < 1 - 1e-7))}


def block_exact(inst: Instance, block: list, cand: dict, current: dict) -> tuple[dict, float]:
    """Exact optimum of one block (other tasks fixed at `current`) by a compact HiGHS MILP.

    Options of block tasks that hit a cell occupied by a fixed task are removed (they can
    never be feasible). Returns (new assignment of block tasks, full schedule cost).
    """
    blockset = set(block)
    fixed_cells = set()
    for j in range(inst.n):
        if j not in blockset:
            fixed_cells |= inst.cells[(j, current[j])]
    var = []
    for i in block:
        for o in cand[i]:
            if not (inst.cells[(i, o)] & fixed_cells):
                var.append((i, o))
    tasks_idx = {i: r for r, i in enumerate(block)}
    if any(not any(v[0] == i for v in var) for i in block):
        raise AssertionError('current option must keep every block task feasible')
    cell_idx = {}
    rr, cc = [], []
    for c_, (i, o) in enumerate(var):
        for cell in inst.cells[(i, o)]:
            rr.append(cell_idx.setdefault(cell, len(cell_idx)))
            cc.append(c_)
    nv = len(var)
    eq = coo_matrix((np.ones(nv), ([tasks_idx[i] for i, _ in var], range(nv))), shape=(len(block), nv))
    obj = np.array([inst.cost[v] for v in var])
    if cell_idx:
        res_m = coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(cell_idx), nv))
        A = vstack([eq, res_m], format='csc')
        lb = np.r_[np.ones(len(block)), np.full(len(cell_idx), -np.inf)]
        ub = np.r_[np.ones(len(block)), np.ones(len(cell_idx))]
    else:
        A, lb, ub = eq.tocsc(), np.ones(len(block)), np.ones(len(block))
    r = milp(obj, integrality=np.ones(nv), bounds=Bounds(0, 1), constraints=LinearConstraint(A, lb, ub),
             options={'mip_rel_gap': 0., 'time_limit': 30.})
    if r.status != 0:
        raise RuntimeError(f'block MILP failed: {r.message}')
    new = dict(current)
    for v, (i, o) in zip(r.x, var):
        if v > .5:
            new[i] = o
    assert inst.is_feasible(new)
    return new, inst.schedule_cost(new)


def gap_pct(value: float, reference: float) -> float:
    return 100.0 * (value - reference) / abs(reference)


def env_threads_single():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(k, '1')
