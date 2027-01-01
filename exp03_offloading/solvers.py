"""Classical references and heuristics for the generic option/cell model (gen.ExtInstance).

Exact / bounds
  lp_relaxation   HiGHS LP (scipy.linprog), fractional mass per option + capacity duals
  milp            HiGHS MILP (scipy.optimize.milp, as complexity_study.models.solve_exact),
                  time limit, status, incumbent, certified dual bound, gap
  cpsat           OR-Tools CP-SAT (1 worker, x100 integer costs: exact because costs are
                  rounded to 0.01), status, incumbent, bound
Heuristics (same designs as classical_benchmark/offloading_benchmark.py and the project
greedies of ibm_quantum/article_model, generalised to integer demands/capacities):
  greedy_*        arrival (incumbent A0), priority_aware, EDF, cost
  sa              simulated annealing (single-task moves, penalised objective, geometric
                  cooling, budget in move evaluations)
  multistart      best-improvement descent from the PA anchor, then random starts
  grasp           randomised priority order + RCL(3) construction + descent
  uniform_global  uniform random assignments (best feasible), vectorised
The penalised objective is cost + W * total overflow with W = (max drop/option cost) + 1 per
unit of overflow, so every 1-move local minimum is feasible when a drop option exists.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog
from scipy.optimize import milp as _scipy_milp
from scipy.sparse import coo_matrix, csr_matrix, vstack

# ----------------------------------------------------------------------------- matrices


class MatrixModel:
    def __init__(self, inst, options=None):
        options = options if options is not None else inst.options
        self.vars = [(i, o) for i in range(inst.n) for o in options[i]]
        rows, cols, vals = [], [], []
        cell_row = {}
        for j, key in enumerate(self.vars):
            for c, d in inst.use[key]:
                rows.append(cell_row.setdefault(c, len(cell_row)))
                cols.append(j)
                vals.append(d)
        nv = len(self.vars)
        self.cells = list(cell_row)
        self.eq = coo_matrix((np.ones(nv), ([i for i, _ in self.vars], range(nv))), shape=(inst.n, nv)).tocsr()
        self.res = coo_matrix((vals, (rows, cols)), shape=(len(cell_row), nv)).tocsr()
        self.caps = np.array([inst.cap[c] for c in self.cells], dtype=float)
        self.obj = np.array([inst.cost[k] for k in self.vars], dtype=float)
        self.n = inst.n


def lp_relaxation(inst):
    t0 = time.perf_counter()
    m = MatrixModel(inst)
    res = linprog(m.obj, A_ub=m.res if m.res.shape[0] else None, b_ub=m.caps if m.res.shape[0] else None,
                  A_eq=m.eq, b_eq=np.ones(inst.n), bounds=(0, 1), method='highs')
    if res.status != 0:
        raise RuntimeError(f'LP failed for {inst.name}: {res.message}')
    mass = {k: float(v) for k, v in zip(m.vars, res.x)}
    duals = np.zeros(inst.ncells)
    if m.res.shape[0]:
        marg = np.asarray(res.ineqlin.marginals, float)
        for c, y in zip(m.cells, marg):
            duals[c] = max(0.0, -y)
    frac = float(np.max(np.minimum(res.x, 1 - res.x)))
    fractional_tasks = int(sum(1 for i in range(inst.n) if max(mass[(i, o)] for o in inst.options[i]) < 1 - 1e-7))
    return dict(mass=mass, duals=duals, objective=float(res.fun), max_fractionality=frac, integral=frac < 1e-7,
                fractional_tasks=fractional_tasks, runtime_s=time.perf_counter() - t0, variables=len(m.vars),
                rows=int(m.res.shape[0]))


def milp(inst, time_limit=60.0, options=None):
    """HiGHS MILP over `options` (default: full option sets)."""
    t0 = time.perf_counter()
    m = MatrixModel(inst, options)
    if m.res.shape[0]:
        A = vstack([m.eq, m.res], format='csc')
        lb = np.r_[np.ones(inst.n), np.full(len(m.caps), -np.inf)]
        ub = np.r_[np.ones(inst.n), m.caps]
    else:
        A, lb, ub = m.eq.tocsc(), np.ones(inst.n), np.ones(inst.n)
    build = time.perf_counter() - t0
    r = milp_solve(m.obj, A, lb, ub, time_limit)
    elapsed = time.perf_counter() - t0
    assign = None
    cost = None
    if r.x is not None and float(np.max(np.abs(r.x - np.rint(r.x)))) < 1e-6:
        assign = {}
        for v, (i, o) in zip(r.x, m.vars):
            if v > .5:
                assign[i] = o
        if len(assign) != inst.n or not inst.is_feasible(assign):
            raise AssertionError('MILP returned an invalid assignment')
        cost = inst.schedule_cost(assign)
    optimal = r.status == 0 and float(getattr(r, 'mip_gap', 0.0) or 0.0) <= 1e-9
    status = {0: 'OPTIMAL', 1: 'LIMIT', 2: 'INFEASIBLE', 3: 'UNBOUNDED', 4: 'ERROR'}.get(r.status, 'ERROR')
    if r.status == 0 and not optimal:
        status = 'TARGET_GAP'
    bound = cost if optimal else getattr(r, 'mip_dual_bound', None)
    return dict(status=status, optimal=bool(optimal), cost=cost, assignment=assign, bound=None if bound is None else float(bound),
                gap=None if (cost is None or bound is None) else float((cost - bound) / abs(cost)),
                runtime_s=elapsed, build_s=build, nodes=getattr(r, 'mip_node_count', None), variables=len(m.vars),
                rows=int(m.res.shape[0]), time_limit_s=float(time_limit))


def milp_solve(obj, A, lb, ub, time_limit):
    return _scipy_milp(obj, integrality=np.ones(len(obj)), bounds=Bounds(0, 1), constraints=LinearConstraint(A, lb, ub),
                       options={'time_limit': float(time_limit), 'mip_rel_gap': 0.0})


def cpsat(inst, time_limit=30.0, seed=0, workers=1):
    from ortools.sat.python import cp_model
    scale = 100
    cp = cp_model.CpModel()
    y = {}
    for i in range(inst.n):
        vs = []
        for o in inst.options[i]:
            y[(i, o)] = cp.new_bool_var(f'y{i}_{len(vs)}')
            vs.append(y[(i, o)])
        cp.add_exactly_one(vs)
    by_cell = {}
    for key, v in y.items():
        for c, d in inst.use[key]:
            by_cell.setdefault(c, []).append((int(d), v))
    for c, terms in by_cell.items():
        cp.add(sum(d * v for d, v in terms) <= int(inst.cap[c]))
    coef = {k: int(round(inst.cost[k] * scale)) for k in y}
    exact = all(abs(coef[k] - inst.cost[k] * scale) < 1e-6 for k in y)
    cp.minimize(sum(coef[k] * v for k, v in y.items()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed % (2 ** 31))
    t0 = time.perf_counter()
    st = solver.solve(cp)
    el = time.perf_counter() - t0
    assign = None
    cost = None
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        assign = {i: next(o for o in inst.options[i] if solver.value(y[(i, o)])) for i in range(inst.n)}
        assert inst.is_feasible(assign)
        cost = inst.schedule_cost(assign)
    return dict(status=solver.status_name(st), optimal=bool(st == cp_model.OPTIMAL), cost=cost, assignment=assign,
                bound=float(solver.best_objective_bound / scale), runtime_s=el, workers=int(workers),
                exact_integer_scaling=bool(exact), time_limit_s=float(time_limit))


# ----------------------------------------------------------------------------- greedy


def _fits(inst, load, key):
    return all(load[c] + d <= inst.cap[c] for c, d in inst.use[key])


def greedy(inst, rule: str) -> dict:
    T = inst.tasks
    big = 1e18
    if rule == 'arrival':
        order = sorted(range(inst.n), key=lambda i: (T[i]['release'], i))
        key = lambda i, o: (big if o[0] == 'drop' else 0, inst.cost[(i, o)])  # noqa: E731
    elif rule == 'priority_aware':
        order = sorted(range(inst.n), key=lambda i: (-T[i]['priority'], T[i]['deadline'], T[i]['release'], i))
        key = lambda i, o: (big if o[0] == 'drop' else 0, inst.cost[(i, o)] / max(T[i]['priority'], 1e-9))  # noqa: E731
    elif rule == 'edf':
        order = sorted(range(inst.n), key=lambda i: (T[i]['deadline'], T[i]['release'], i))
        key = lambda i, o: (big if o[0] == 'drop' else 0, o[1], inst.cost[(i, o)])  # noqa: E731
    elif rule == 'cost':
        mc = {i: min(inst.cost[(i, o)] for o in inst.options[i]) for i in range(inst.n)}
        order = sorted(range(inst.n), key=lambda i: (mc[i], T[i]['release'], i))
        key = lambda i, o: (big if o[0] == 'drop' else 0, inst.cost[(i, o)])  # noqa: E731
    else:
        raise ValueError(rule)
    load = np.zeros(inst.ncells, dtype=np.int64)
    a = {}
    for i in order:
        cands = sorted(inst.options[i], key=lambda o: key(i, o))
        pick = next((o for o in cands if _fits(inst, load, (i, o))), cands[0])
        a[i] = pick
        for c, d in inst.use[(i, pick)]:
            load[c] += d
    return a


# ----------------------------------------------------------------------------- penalised state


class Penalised:
    """Option-index view with incremental penalised deltas (linear overflow, weight W)."""

    def __init__(self, inst):
        self.inst = inst
        self.n = inst.n
        self.opts = [list(inst.options[i]) for i in range(inst.n)]
        self.idx = [{o: k for k, o in enumerate(op)} for op in self.opts]
        self.cost = [np.array([inst.cost[(i, o)] for o in op]) for i, op in enumerate(self.opts)]
        self.use = [[inst.use[(i, o)] for o in op] for i, op in enumerate(self.opts)]
        self.sizes = np.array([len(op) for op in self.opts])
        self.cap = inst.cap
        self.W = float(max(max(c) for c in self.cost)) + 1.0

    def to_idx(self, a):
        return np.array([self.idx[i][a[i]] for i in range(self.n)], dtype=np.int64)

    def to_assign(self, x):
        return {i: self.opts[i][int(x[i])] for i in range(self.n)}


class State:
    def __init__(self, P: Penalised, x):
        self.P = P
        self.x = np.array(x, dtype=np.int64)
        self.load = np.zeros(len(P.cap), dtype=np.int64)
        self.c = 0.0
        for i, k in enumerate(self.x):
            self.c += P.cost[i][k]
            for c, d in P.use[i][k]:
                self.load[c] += d
        self.ovf = int(np.maximum(0, self.load - P.cap).sum())
        self.evaluations = 0

    @property
    def total(self):
        return self.c + self.P.W * self.ovf

    @property
    def feasible(self):
        return self.ovf == 0

    def delta(self, i, k):
        self.evaluations += 1
        P = self.P
        old = self.x[i]
        if k == old:
            return 0.0, 0
        ch = {}
        for c, d in P.use[i][old]:
            ch[c] = ch.get(c, 0) - d
        for c, d in P.use[i][k]:
            ch[c] = ch.get(c, 0) + d
        dov = 0
        cap, load = P.cap, self.load
        for c, d in ch.items():
            if d:
                dov += max(0, load[c] + d - cap[c]) - max(0, load[c] - cap[c])
        return float(P.cost[i][k] - P.cost[i][old] + P.W * dov), int(dov)

    def apply(self, i, k, dov=None):
        P = self.P
        old = self.x[i]
        if k == old:
            return
        if dov is None:
            dov = self.delta(i, k)[1]
            self.evaluations -= 1
        for c, d in P.use[i][old]:
            self.load[c] -= d
        for c, d in P.use[i][k]:
            self.load[c] += d
        self.c += P.cost[i][k] - P.cost[i][old]
        self.ovf += dov
        self.x[i] = k


def descent(st: State, budget):
    improved = True
    while improved:
        improved = False
        for i in range(st.P.n):
            if st.evaluations >= budget:
                return
            best_k, best_d, best_o = st.x[i], -1e-9, 0
            for k in range(st.P.sizes[i]):
                if k == st.x[i]:
                    continue
                if st.evaluations >= budget:
                    break
                d, do = st.delta(i, k)
                if d < best_d:
                    best_k, best_d, best_o = k, d, do
            if best_k != st.x[i]:
                st.apply(i, best_k, best_o)
                improved = True


class Best:
    def __init__(self):
        self.x, self.v = None, math.inf

    def offer(self, st: State):
        if st.feasible and st.c < self.v - 1e-12:
            self.x, self.v = st.x.copy(), st.c


def sa(inst, start: dict, seed: int, budget: int):
    P = Penalised(inst)
    rng = np.random.default_rng(seed)
    st = State(P, P.to_idx(start))
    best = Best()
    best.offer(st)
    # temperature calibration on feasibility-preserving random moves (counted in the budget)
    ds = []
    for _ in range(200):
        i = int(rng.integers(P.n))
        if P.sizes[i] < 2:
            continue
        k = int(rng.integers(P.sizes[i] - 1))
        k += k >= st.x[i]
        d, do = st.delta(i, k)
        if do == 0 and d != 0:
            ds.append(abs(d))
    t0 = float(np.median(ds)) if ds else 10.0
    t1 = t0 * 1e-3
    steps = max(1, budget - st.evaluations)
    movable = np.flatnonzero(P.sizes > 1)
    for s in range(steps):
        temp = t0 * (t1 / t0) ** (s / max(1, steps - 1))
        i = int(movable[rng.integers(len(movable))])
        k = int(rng.integers(P.sizes[i] - 1))
        k += k >= st.x[i]
        d, do = st.delta(i, k)
        if d <= 0 or rng.random() < math.exp(-d / temp):
            st.apply(i, k, do)
            if do <= 0:
                best.offer(st)
    return (P.to_assign(best.x) if best.x is not None else None), st.evaluations


def multistart(inst, start: dict, seed: int, budget: int):
    P = Penalised(inst)
    rng = np.random.default_rng(seed)
    best = Best()
    used, starts = 0, 0
    while used < budget:
        x0 = P.to_idx(start) if starts == 0 else rng.integers(0, P.sizes)
        st = State(P, x0)
        descent(st, budget - used)
        used += max(1, st.evaluations)
        starts += 1
        best.offer(st)
    return (P.to_assign(best.x) if best.x is not None else None), used, starts


def grasp(inst, seed: int, budget: int, rcl=3):
    P = Penalised(inst)
    rng = np.random.default_rng(seed)
    T = inst.tasks
    base_order = sorted(range(inst.n), key=lambda i: (-T[i]['priority'], T[i]['deadline'], T[i]['release'], i))
    best = Best()
    used, starts = 0, 0
    while used < budget:
        order = list(base_order)
        for p in range(len(order) - 1):
            if rng.random() < 0.3:
                order[p], order[p + 1] = order[p + 1], order[p]
        load = np.zeros(len(P.cap), dtype=np.int64)
        x = np.zeros(P.n, dtype=np.int64)
        ev = 0
        for i in order:
            fits = np.array([all(load[c] + d <= P.cap[c] for c, d in P.use[i][k]) for k in range(P.sizes[i])])
            ev += int(P.sizes[i])
            pool = np.flatnonzero(fits) if fits.any() else np.arange(P.sizes[i])
            pool = pool[np.argsort(P.cost[i][pool], kind='mergesort')][:rcl]
            k = int(rng.choice(pool))
            x[i] = k
            for c, d in P.use[i][k]:
                load[c] += d
        st = State(P, x)
        st.evaluations = ev
        descent(st, budget - used)
        used += max(1, st.evaluations)
        starts += 1
        best.offer(st)
    return (P.to_assign(best.x) if best.x is not None else None), used, starts


def uniform_global(inst, seed: int, samples: int, chunk=2048):
    """Uniform random option vectors; best feasible (vectorised with a sparse incidence)."""
    P = Penalised(inst)
    rng = np.random.default_rng(seed)
    offs = np.r_[0, np.cumsum(P.sizes)]
    rows, cols, vals = [], [], []
    for i in range(P.n):
        for k in range(P.sizes[i]):
            for c, d in P.use[i][k]:
                rows.append(offs[i] + k)
                cols.append(c)
                vals.append(d)
    D = csr_matrix((vals, (rows, cols)), shape=(offs[-1], len(P.cap)))
    cvec = np.concatenate(P.cost)
    best_v, best_x, nfeas = math.inf, None, 0
    done = 0
    while done < samples:
        S = min(chunk, samples - done)
        X = rng.integers(0, P.sizes, size=(S, P.n))
        G = X + offs[:-1]
        cost = cvec[G].sum(axis=1)
        onehot = csr_matrix((np.ones(S * P.n), (np.repeat(np.arange(S), P.n), G.ravel())), shape=(S, offs[-1]))
        load = (onehot @ D).toarray()
        feas = np.all(load <= P.cap[None, :], axis=1)
        nfeas += int(feas.sum())
        if feas.any():
            j = int(np.argmin(np.where(feas, cost, np.inf)))
            if cost[j] < best_v:
                best_v, best_x = float(cost[j]), X[j].copy()
        done += S
    return (P.to_assign(best_x) if best_x is not None else None), nfeas


# ----------------------------------------------------------------------------- network metrics


def network_metrics(inst, a: dict) -> dict:
    """Operational metrics of a feasible schedule (generic over levels)."""
    n = inst.n
    served, late_or_drop, crit_viol = 0, 0, 0
    lat, energy = [], 0.0
    kinds = {'local': 0, 'edge': 0, 'cloud': 0, 'drop': 0}
    energy_known = True
    for i in range(n):
        inf = inst.info[(i, a[i])]
        kinds[inf['kind']] += 1
        if inf['served']:
            served += 1
            lat.append(inf['latency_slots'])
            viol = inf['late'] > 0
        else:
            viol = True
        if viol:
            late_or_drop += 1
            crit_viol += int(inst.tasks[i]['cls'] == 'critical')
        if inf['energy_J'] is None:
            energy_known = False
        else:
            energy += inf['energy_J']
    load = inst.load(a)
    util = {}
    for kind in ('edge', 'link', 'cell', 'local', 'bat'):
        idx = [c for c, k in enumerate(inst.cell_keys) if k[0] == kind]
        if idx:
            cap = float(inst.cap[idx].sum())
            util[f'{kind}_utilization'] = float(load[idx].sum() / cap) if cap > 0 else None
    slot_s = inst.meta.get('slot_s', None)
    lat = np.array(lat, float)
    out = dict(cost=inst.schedule_cost(a), served_tasks=served, dropped_tasks=kinds['drop'],
               deadline_violations=late_or_drop, critical_violations=crit_viol,
               latency_mean_slots=float(lat.mean()) if len(lat) else None,
               latency_p95_slots=float(np.percentile(lat, 95)) if len(lat) else None,
               latency_mean_s=(float(lat.mean()) * slot_s if (len(lat) and slot_s) else None),
               uav_energy_J=energy if energy_known else None,
               local_tasks=kinds['local'], edge_tasks=kinds['edge'], cloud_tasks=kinds['cloud'], **util)
    return out
