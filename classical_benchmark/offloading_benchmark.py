"""T05 offloading: strong classical comparison, incumbent-only control, SA-initialization dispute.

Instances (SBRC-owned only): the 20 integration cases of effectiveness_study/campaign.py
(``coupled_instance(n, 9100000 + 100 n + offset)``, n in {16, 32}, offset 0..9) and the 10
8-task hardware cases (seeds 9600800..9600809, effectiveness_study/results/hardware/cases.json)
for the incumbent-only control. No IJNM instance or battery is generated or read.

Levels
  GLOBAL (complete offloading model, all ~24 options per task):
    A0 incumbent (= greedy_arrival), greedy_cost, EDF, priority_aware, best greedy,
    SA grid (project ``simulated_annealing``: init x config x seed), multistart local search,
    GRASP (both with the SA evaluation budget), CP-SAT (OR-Tools, workers recorded),
    full MILP (HiGHS), restricted two-alternative oracle (MILP).
  BLOCK (integration pipeline of campaign.integrate: 4 steps x 8-bit blocks of the
    restricted QUBO, incumbent retention): A0 incumbent only, uniform / warm-p0 sampling
    (+ local; sample-matched as the original and evaluation-matched), SA (incumbent / random
    start), multistart, greedy-priority, GRASP, CP-SAT block, exact block, local block.
    Original arms reproduced with the original RNG seeds are checked against
    effectiveness_study/results/offloading_integration/results.csv.

Usage:  python offloading_benchmark.py --mode smoke|full [--workers 2]
Resumable: finished instances are appended to <out>/checkpoint_*.jsonl and skipped.
"""
import argparse
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cb_common as C  # sets thread env + sys.path before numpy users

import numpy as np

import campaign as camp            # effectiveness_study/campaign.py (restrict, feasibility_mask_for_bits)
import model as ch                 # uav_channel_reconfiguration/model.py
import models as off               # complexity_study/models.py
import network_metrics as NM       # analysis/network_metrics.py

base = off.base
ORIGINAL_METHODS = ['Uniform', 'Warm P0', 'QAOA standard', 'QAOA warm', 'Uniform + local', 'Warm P0 + local',
                    'QAOA standard + local', 'QAOA warm + local', 'Exact block', 'Local block']
SA_INITS = ['greedy_arrival', 'priority_aware', 'best_greedy', 'random']
SA_CONFIGS = {'2000x3': (2000, 3), '6000x1': (6000, 1), '2000x1': (2000, 1), '250x2': (250, 2)}
GLOBAL_BUDGET = 6000          # objective evaluations, = project SA default 2000 x 3
BLOCK_BUDGET = 256            # evaluations per 8-bit block, = original sample budget
CPSAT_TIME = 10.0
MILP_TIME = 10.0


def rep_seed(seed, k):
    return int(seed + 1000 * k)


# ======================================================================================
# Complete offloading model with incremental penalized evaluation
# ======================================================================================
class FullModel:
    """Option-index representation of the complete model.

    total(a) == base.evaluate_assignment(...)['total_cost'] (tested): objective + scale *
    (900 * sum_edge overflow^2 + 450 * sum_local overflow^2).
    """

    def __init__(self, tasks, feasible, costs, cfg):
        assert all(t.id == i for i, t in enumerate(tasks))
        self.tasks, self.feasible, self.costs, self.cfg = tasks, feasible, costs, cfg
        self.options = [list(feasible[t.id]) for t in tasks]
        self.index = [{o: k for k, o in enumerate(opts)} for opts in self.options]
        self.obj = [np.array([costs[(t.id, *o)]['objective'] for o in opts], float) for t, opts in zip(tasks, self.options)]
        cell_id = {}
        self.cells = []
        self.demand = []
        for t, opts in zip(tasks, self.options):
            cl, dm = [], []
            for o in opts:
                entry = costs[(t.id, *o)]
                cl.append([cell_id.setdefault(c, len(cell_id)) for c in off.cells(t, o, entry)])
                dm.append(float(entry.get('compute_demand', 1.0)))
            self.cells.append(cl)
            self.demand.append(dm)
        self.cell_keys = list(cell_id)
        scale = float(cfg.get('capacity_penalty_scale', 1.0))
        self.cap = np.array([off.capacity(c, cfg) for c in self.cell_keys])
        self.weight = np.array([scale * (base.EDGE_CAPACITY_PENALTY if c[0] == 'edge' else base.LOCAL_CAPACITY_PENALTY)
                                for c in self.cell_keys])
        self.n = len(tasks)
        self.sizes = np.array([len(o) for o in self.options])

    def from_assignment(self, assignment):
        return np.array([self.index[t.id][tuple(assignment[t.id])] for t in self.tasks], int)

    def to_assignment(self, a):
        return {t.id: tuple(self.options[t.id][int(a[t.id])]) for t in self.tasks}

    def total(self, a):
        load = np.zeros(len(self.cap))
        cost = 0.0
        for i, k in enumerate(a):
            cost += self.obj[i][k]
            for c in self.cells[i][k]:
                load[c] += self.demand[i][k]
        ovf = np.maximum(0.0, load - self.cap)
        return float(cost + self.weight @ (ovf ** 2)), float(cost), bool(np.all(ovf <= 1e-9))


class State:
    def __init__(self, model, a):
        self.m = model
        self.a = np.array(a, int)
        self.load = np.zeros(len(model.cap))
        self.cost = 0.0
        for i, k in enumerate(self.a):
            self.cost += model.obj[i][k]
            for c in model.cells[i][k]:
                self.load[c] += model.demand[i][k]
        ovf = np.maximum(0.0, self.load - model.cap)
        self.pen = float(model.weight @ (ovf ** 2))
        self.evaluations = 0

    @property
    def total(self):
        return self.cost + self.pen

    @property
    def feasible(self):
        return self.pen <= 1e-9 and bool(np.all(self.load <= self.m.cap + 1e-9))

    def delta(self, i, k):
        """Change in penalized total if task i moves to option k (one evaluation)."""
        self.evaluations += 1
        m = self.m
        old = self.a[i]
        if k == old:
            return 0.0
        change = {}
        for c in m.cells[i][old]:
            change[c] = change.get(c, 0.0) - m.demand[i][old]
        for c in m.cells[i][k]:
            change[c] = change.get(c, 0.0) + m.demand[i][k]
        dp = 0.0
        for c, d in change.items():
            if d == 0.0:
                continue
            before = max(0.0, self.load[c] - m.cap[c])
            after = max(0.0, self.load[c] + d - m.cap[c])
            dp += m.weight[c] * (after * after - before * before)
        return float(m.obj[i][k] - m.obj[i][old] + dp)

    def apply(self, i, k):
        m = self.m
        old = self.a[i]
        if k == old:
            return
        for c in m.cells[i][old]:
            self.load[c] -= m.demand[i][old]
        for c in m.cells[i][k]:
            self.load[c] += m.demand[i][k]
        self.cost += m.obj[i][k] - m.obj[i][old]
        self.a[i] = k
        touched = set(m.cells[i][old]) | set(m.cells[i][k])
        # recompute penalty exactly on touched cells is equivalent; recompute globally for robustness
        ovf = np.maximum(0.0, self.load - m.cap)
        self.pen = float(m.weight @ (ovf ** 2))
        del touched


def descent(state, budget):
    """Per-task best-improvement sweeps (same move set as base.local_search, no pass cap)."""
    improved = True
    while improved:
        improved = False
        for i in range(state.m.n):
            if state.evaluations >= budget:
                return
            best_k, best_d = state.a[i], -1e-9
            for k in range(state.m.sizes[i]):
                if k == state.a[i]:
                    continue
                if state.evaluations >= budget:
                    break
                d = state.delta(i, k)
                if d < best_d:
                    best_k, best_d = k, d
            if best_k != state.a[i]:
                state.apply(i, best_k)
                improved = True


class Tracker:
    def __init__(self):
        self.best_feasible = None
        self.best_feasible_total = math.inf
        self.best_any = None
        self.best_any_total = math.inf

    def offer(self, state):
        t = state.total
        if t < self.best_any_total - 1e-12:
            self.best_any, self.best_any_total = state.a.copy(), t
        if state.feasible and t < self.best_feasible_total - 1e-12:
            self.best_feasible, self.best_feasible_total = state.a.copy(), t


def multistart(model, incumbent, seed, budget=GLOBAL_BUDGET):
    """Start 0 = incumbent, then uniformly random option vectors; descent on the penalized objective."""
    rng = np.random.default_rng(seed)
    tr = Tracker()
    used = 0
    starts = 0
    while used < budget:
        a0 = incumbent if starts == 0 else rng.integers(0, model.sizes)
        st = State(model, a0)
        descent(st, budget - used)
        used += st.evaluations
        starts += 1
        tr.offer(st)
        if st.evaluations == 0:
            break
    return tr, used, starts


def grasp(model, seed, rcl_size=3, budget=GLOBAL_BUDGET):
    """GRASP: randomized priority-order construction + descent, repeated until the budget is used.

    Construction: tasks in priority_aware order (-priority, deadline, release, id) with adjacent
    swaps of probability 0.3; for each task the restricted candidate list holds the ``rcl_size``
    cheapest options that keep every cell within capacity (cardinality-based RCL, size 3 fixed a
    priori); one is drawn uniformly. Every option evaluated counts as one evaluation."""
    rng = np.random.default_rng(seed)
    tasks = model.tasks
    order_key = sorted(tasks, key=lambda t: (-t.priority, t.deadline_slot, t.release_slot, t.id))
    tr = Tracker()
    used = 0
    starts = 0
    while used < budget:
        order = [t.id for t in order_key]
        for p in range(len(order) - 1):
            if rng.random() < 0.3:
                order[p], order[p + 1] = order[p + 1], order[p]
        load = np.zeros(len(model.cap))
        a = np.zeros(model.n, int)
        evals = 0
        for i in order:
            obj = model.obj[i]
            fits = np.array([all(load[c] + model.demand[i][k] <= model.cap[c] + 1e-9 for c in model.cells[i][k])
                             for k in range(model.sizes[i])])
            evals += model.sizes[i]
            pool = np.flatnonzero(fits) if fits.any() else np.arange(model.sizes[i])
            pool = pool[np.argsort(obj[pool], kind='mergesort')][:rcl_size]
            k = int(rng.choice(pool))
            a[i] = k
            for c in model.cells[i][k]:
                load[c] += model.demand[i][k]
        st = State(model, a)
        st.evaluations = evals
        descent(st, budget - used)
        used += st.evaluations
        starts += 1
        tr.offer(st)
    return tr, used, starts


def cpsat_full(model, seed, time_limit=CPSAT_TIME, workers=1):
    from ortools.sat.python import cp_model
    scale = 2.0
    coefs = [np.rint(o * scale) for o in model.obj]
    exact_scaling = all(np.allclose(c, o * scale, atol=1e-9) for c, o in zip(coefs, model.obj))
    if not exact_scaling:
        scale = 1000.0
        coefs = [np.rint(o * scale) for o in model.obj]
    cp = cp_model.CpModel()
    y = [[cp.new_bool_var(f'y{i}_{k}') for k in range(model.sizes[i])] for i in range(model.n)]
    for i in range(model.n):
        cp.add_exactly_one(y[i])
    by_cell = {}
    for i in range(model.n):
        for k in range(model.sizes[i]):
            for c in model.cells[i][k]:
                by_cell.setdefault(c, []).append((int(round(model.demand[i][k])), y[i][k]))
    for c, terms in by_cell.items():
        cp.add(sum(d * v for d, v in terms) <= int(math.floor(model.cap[c] + 1e-9)))
    cp.minimize(sum(int(coefs[i][k]) * y[i][k] for i in range(model.n) for k in range(model.sizes[i])))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed % (2 ** 31))
    t = time.perf_counter()
    status = solver.solve(cp)
    elapsed = time.perf_counter() - t
    a = None
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        a = np.array([next(k for k in range(model.sizes[i]) if solver.value(y[i][k])) for i in range(model.n)])
    return dict(status=solver.status_name(status), assignment=a, bound=solver.best_objective_bound / scale,
                objective=solver.objective_value / scale if a is not None else None, runtime_s=elapsed,
                workers=int(workers), coefficient_scale=scale, exact_integer_scaling=bool(exact_scaling),
                time_limit_s=float(time_limit))


# ======================================================================================
# Block level (restricted two-alternative QUBO, integration pipeline)
# ======================================================================================
class BlockContext:
    """Energies and validity of the 256 states of an 8-bit block, cached by (current, active)."""

    def __init__(self, payload, ctx):
        self.payload, self.ctx = payload, ctx
        self.cache = {}

    def get(self, current, active):
        key = (tuple(int(v) for v in current), tuple(active))
        if key not in self.cache:
            m = camp.restrict(self.payload, current, active)
            bits = ch.bits_table(len(active))
            e = ch.all_energies(m)
            full = np.tile(current, (len(bits), 1))
            full[:, active] = bits
            valid = np.array([camp.feasibility_mask_for_bits(self.payload, x, self.ctx) for x in full])
            ref = ch.local_refinement_map(e, m.qubits)
            self.cache[key] = (m, e, valid, full, ref)
        return self.cache[key]


def _idx(bits):
    return int(sum(int(b) << i for i, b in enumerate(bits)))


def steepest(e, start, nbits):
    """Steepest 1-flip descent on the energy table; returns (end index, evaluations used)."""
    x = int(start)
    evals = 0
    while True:
        nb = [x ^ (1 << q) for q in range(nbits)]
        evals += nbits
        vals = e[nb]
        j = int(np.argmin(vals))
        if vals[j] < e[x] - 1e-10:
            x = nb[j]
        else:
            return x, evals


def block_candidate(arm, rng, m, e, valid, ref, nbits, current_bits, budget=BLOCK_BUDGET, warm_p=None):
    """Return (chosen index or None, evaluations) for one block and one arm."""
    start_idx = _idx(current_bits)
    if arm == 'A0 incumbent only':
        return None, 0
    if arm in ('Exact block', 'CP-SAT block'):
        return int(np.argmin(np.where(valid, e, np.inf))), len(e)
    if arm == 'Local block':
        x, ev = steepest(e, start_idx, nbits)
        return x, ev + 1
    if arm.startswith('Uniform + local [eval') or arm.startswith('Warm P0 + local [eval'):
        probs = warm_p if 'Warm' in arm else np.full(len(e), 1 / len(e))
        used = 0
        best = None
        while used < budget:
            s = int(rng.choice(len(e), p=probs))
            used += 1
            x, ev = steepest(e, s, nbits)
            used += ev
            if valid[x] and (best is None or e[x] < e[best]):
                best = x
            if valid[s] and (best is None or e[s] < e[best]):
                best = s
        return best, used
    if arm.startswith('SA block'):
        x = start_idx if 'incumbent' in arm else int(rng.integers(len(e)))
        used = 1
        deltas = np.abs(e[[x ^ (1 << q) for q in range(nbits)]] - e[x])
        used += nbits
        t0 = max(float(np.median(deltas)), 1e-6)
        best = x if valid[x] else None
        steps = budget - used
        for s in range(steps):
            temp = t0 * (1e-3 ** (s / max(1, steps - 1)))
            y = x ^ (1 << int(rng.integers(nbits)))
            d = e[y] - e[x]
            if d <= 0 or rng.random() < math.exp(-d / temp):
                x = y
                if valid[x] and (best is None or e[x] < e[best]):
                    best = x
        return best, budget
    if arm == 'Multistart block':
        used = 0
        best = None
        first = True
        while used < budget:
            s = start_idx if first else int(rng.integers(len(e)))
            first = False
            x, ev = steepest(e, s, nbits)
            used += ev + 1
            for c in (s, x):
                if valid[c] and (best is None or e[c] < e[best]):
                    best = c
        return best, used
    if arm in ('Greedy-priority block', 'GRASP block'):
        raise RuntimeError('handled in run_blocks (needs task priorities)')
    raise ValueError(arm)


def greedy_block(e, valid, start_idx, order, nbits, rng=None, alpha=0.0, budget=BLOCK_BUDGET):
    """Bit-wise greedy over the active tasks in priority order (GRASP if rng given) + steepest descent."""
    used = 0
    best = start_idx if valid[start_idx] else None
    while used < budget:
        x = start_idx
        seq = list(order)
        if rng is not None:
            for p in range(len(seq) - 1):
                if rng.random() < 0.3:
                    seq[p], seq[p + 1] = seq[p + 1], seq[p]
        for q in seq:
            y = x ^ (1 << q)
            used += 1
            d = e[y] - e[x]
            if rng is None:
                take = d < -1e-10
            else:
                scale = max(abs(e[x]), 1e-9)
                take = d < -1e-10 if abs(d) > alpha * scale else bool(rng.random() < 0.5)
            if take:
                x = y
        x2, ev = steepest(e, x, nbits)
        used += ev
        for c in (x, x2):
            if valid[c] and (best is None or e[c] < e[best]):
                best = c
        if rng is None:
            break
    return best, used


BLOCK_ARMS_DET = ['A0 incumbent only', 'Exact block', 'CP-SAT block', 'Local block', 'Greedy-priority block',
                  'Uniform', 'Warm P0', 'Uniform + local', 'Warm P0 + local']
BLOCK_ARMS_STOCH = ['Uniform + local [eval256]', 'Warm P0 + local [eval256]', 'SA block (incumbent start)',
                    'SA block (random start)', 'Multistart block', 'GRASP block']


def cpsat_block(m, seed):
    """CP-SAT on the 8-bit block QUBO (coefficients x2 are integers for this cost model)."""
    from ortools.sat.python import cp_model
    scale = 2.0
    lin = np.asarray(m.linear) * scale
    quad = {k: v * scale for k, v in m.quadratic.items()}
    if not (np.allclose(lin, np.rint(lin)) and all(abs(v - round(v)) < 1e-9 for v in quad.values())):
        raise ValueError('non-integral block coefficients')
    cp = cp_model.CpModel()
    x = [cp.new_bool_var(f'x{i}') for i in range(m.qubits)]
    terms = [int(round(lin[i])) * x[i] for i in range(m.qubits)]
    for (i, j), v in quad.items():
        z = cp.new_bool_var(f'z{i}_{j}')
        cp.add_multiplication_equality(z, [x[i], x[j]])
        terms.append(int(round(v)) * z)
    cp.minimize(sum(terms))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = int(seed % (2 ** 31))
    solver.parameters.max_time_in_seconds = 10.0
    t = time.perf_counter()
    status = solver.solve(cp)
    bits = [solver.value(v) for v in x]
    return _idx(bits), solver.status_name(status), time.perf_counter() - t


def run_blocks(n, seed, payload, ctx, replicates):
    tasks = ctx[0]
    rng0 = np.random.default_rng(seed)
    blocks = []
    while len(blocks) < 4:
        perm = rng0.permutation(n)
        blocks.extend([sorted(perm[i:i + 8].tolist()) for i in range(0, n, 8)])
    blocks = blocks[:4]
    bc = BlockContext(payload, ctx)
    steps_rows, final_rows = [], []
    arms = [(a, 0) for a in BLOCK_ARMS_DET] + [(a, r) for a in BLOCK_ARMS_STOCH for r in range(replicates)]
    for arm, rep in arms:
        state = np.zeros(n, int)
        evals_total = 0
        time_total = 0.0
        accepted = 0
        failed = 0
        for step, active in enumerate(blocks):
            t = time.perf_counter()
            m, e, valid, full, ref = bc.get(state, active)
            nb = len(active)
            before = off.binary_cost(payload, state)
            cur_bits = state[active]
            start_idx = _idx(cur_bits)
            block_opt = float(np.min(np.where(valid, e, np.inf)))
            chosen = None
            ev = 0
            extra = {}
            if arm in ORIGINAL_METHODS:
                # identical protocol and RNG seeds to campaign.integrate (reproduction check)
                if arm == 'Exact block':
                    chosen, ev = int(np.argmin(np.where(valid, e, np.inf))), len(e)
                elif arm == 'Local block':
                    chosen = int(ref[start_idx])
                    ev = steepest(e, start_idx, nb)[1] + 1
                else:
                    warm = 'Warm' in arm
                    p = np.abs(camp.qa.initial_state(m.qubits, m.previous if warm else None)) ** 2
                    sampled = np.random.default_rng(seed + step * 100 + ORIGINAL_METHODS.index(arm)).choice(len(e), 256, p=p / p.sum())
                    ev = 256
                    if arm.endswith('+ local'):
                        refinement_evals = sum(steepest(e, s, nb)[1] for s in np.unique(sampled))
                        extra['refinement_evaluations_unique_samples'] = int(refinement_evals)
                        sampled = ref[sampled]
                    legal = sampled[valid[sampled]]
                    if len(legal):
                        chosen = int(legal[np.argmin(e[legal])])
                    else:
                        failed += 1
            elif arm == 'A0 incumbent only':
                chosen, ev = None, 0
            elif arm == 'CP-SAT block':
                chosen, status, cps = cpsat_block(m, seed + step)
                ev = 0
                extra.update(cpsat_status=status, cpsat_s=cps, cpsat_workers=1)
                assert valid[chosen] and abs(e[chosen] - block_opt) < 1e-6, 'CP-SAT block disagrees with exact block'
            elif arm in ('Greedy-priority block', 'GRASP block'):
                order = sorted(range(nb), key=lambda q: (-tasks[active[q]].priority, tasks[active[q]].deadline_slot, active[q]))
                if arm == 'GRASP block':
                    rng = np.random.default_rng(rep_seed(seed, rep) + 17 * step + 5)
                    chosen, ev = greedy_block(e, valid, start_idx, order, nb, rng=rng, alpha=0.2)
                else:
                    chosen, ev = greedy_block(e, valid, start_idx, order, nb)
            else:
                rng = np.random.default_rng(rep_seed(seed, rep) + 17 * step + BLOCK_ARMS_STOCH.index(arm))
                warm_p = np.abs(camp.qa.initial_state(m.qubits, m.previous)) ** 2
                warm_p = warm_p / warm_p.sum()
                chosen, ev = block_candidate(arm, rng, m, e, valid, ref, nb, cur_bits, warm_p=warm_p)
            ok = chosen is not None and bool(valid[chosen]) and e[chosen] < before - 1e-7
            if ok:
                state = full[chosen].copy()
                accepted += 1
            elapsed = time.perf_counter() - t
            time_total += elapsed
            evals_total += ev
            cand_e = float(e[chosen]) if chosen is not None else None
            steps_rows.append(dict(tasks=n, seed=seed, arm=arm, replicate=rep, step=step, active=active,
                                   cost_before=before, cost_after=off.binary_cost(payload, state),
                                   accepted=bool(ok), candidate_energy=cand_e, candidate_valid=bool(valid[chosen]) if chosen is not None else None,
                                   block_optimum=block_opt,
                                   block_found_optimum=bool(cand_e is not None and valid[chosen] and abs(cand_e - block_opt) < 1e-7),
                                   incumbent_is_block_optimum=bool(abs(e[start_idx] - block_opt) < 1e-7),
                                   evaluations=ev, wall_s=elapsed, **extra))
        assignment = off.binary_assignment(payload, state)
        ev_full = base.evaluate_assignment(arm, assignment, ctx[0], ctx[2], ctx[3])
        assert ev_full['local_overflow'] == ev_full['edge_overflow'] == 0
        final_rows.append(dict(tasks=n, seed=seed, arm=arm, replicate=rep, final_cost=off.binary_cost(payload, state),
                               accepted_steps=accepted, failed_batches=failed, evaluations=evals_total,
                               wall_s=time_total, bits=state.tolist(),
                               **{f'net_{k}': v for k, v in NM.offloading_metrics(assignment, ctx[0], ctx[2], ctx[3]).items()}))
    return steps_rows, final_rows


# ======================================================================================
# Per-instance driver
# ======================================================================================
def instance_job(args):
    n, seed, mode = args
    out = {'n': n, 'seed': seed}
    t = time.perf_counter()
    payload, ctx = off.coupled_instance(n, seed)
    gen_s = time.perf_counter() - t
    tasks, feasible, costs, cfg = ctx
    t = time.perf_counter()
    fm = FullModel(tasks, feasible, costs, cfg)
    build_s = time.perf_counter() - t
    exact = off.solve_exact(tasks, feasible, costs, cfg, 'milp', MILP_TIME)
    restricted = off.solve_binary(payload, ctx, MILP_TIME)
    opt = exact['cost']
    ref = dict(tasks=n, seed=seed, generation_s=gen_s, model_build_s=build_s, options=int(fm.sizes.sum()),
               options_per_task=float(fm.sizes.mean()), cells=len(fm.cap),
               milp_status=exact['status'], milp_cost=opt, milp_runtime_s=exact['runtime_s'],
               milp_build_s=exact['build_s'], milp_solve_s=exact['solve_s'], milp_nodes=exact['nodes'],
               restricted_status=restricted['status'], restricted_cost=restricted['cost'],
               restricted_runtime_s=restricted['runtime_s'],
               restricted_oracle_gap_pct=100 * (restricted['cost'] - opt) / abs(opt))
    rows = []

    def record(method, assignment, runtime, evaluations=None, family='global', replicate=0, **extra):
        a = fm.from_assignment(assignment)
        total, objective, feas = fm.total(a)
        rows.append(dict(tasks=n, seed=seed, method=method, family=family, replicate=replicate,
                         total_cost=total, objective_cost=objective, feasible=feas,
                         gap_full_pct=100 * (total - opt) / abs(opt),
                         beats_restricted_oracle=bool(total < restricted['cost'] - 1e-9),
                         runtime_s=runtime, evaluations=evaluations, **extra,
                         **{f'net_{k}': v for k, v in NM.offloading_metrics(assignment, tasks, costs, cfg).items()}))

    record('Full MILP (HiGHS)', exact['assignment'], exact['runtime_s'], family='exact', status=exact['status'])
    record('Restricted oracle (MILP, 2 alternatives)', restricted['assignment'], restricted['runtime_s'], family='exact')
    greedy = {}
    for name, fn in [('greedy_arrival', base.greedy_arrival), ('priority_aware', base.priority_aware),
                     ('greedy_cost', base.greedy_cost), ('edf', base.edf)]:
        t = time.perf_counter()
        a, ev = fn(tasks, feasible, costs, cfg)
        greedy[name] = (a, ev['total_cost'], time.perf_counter() - t)
    best_name = min(greedy, key=lambda k: greedy[k][1])
    greedy['best_greedy'] = (greedy[best_name][0], greedy[best_name][1], sum(v[2] for v in greedy.values()))
    for name in ['greedy_arrival', 'priority_aware', 'greedy_cost', 'edf', 'best_greedy']:
        label = 'A0 incumbent only (= greedy_arrival)' if name == 'greedy_arrival' else f'Greedy {name}'
        record(label, greedy[name][0], greedy[name][2], evaluations=0, family='greedy',
               best_greedy_rule=best_name if name == 'best_greedy' else None)
    # CP-SAT
    cps = cpsat_full(fm, seed, CPSAT_TIME if mode == 'full' else 5.0, workers=1)
    if cps['assignment'] is not None:
        record('CP-SAT (OR-Tools, 1 worker)', fm.to_assignment(cps['assignment']), cps['runtime_s'], family='exact',
               status=cps['status'], cpsat_bound=cps['bound'], cpsat_workers=cps['workers'],
               cpsat_scale=cps['coefficient_scale'], cpsat_exact_scaling=cps['exact_integer_scaling'])
    # SA grid (project simulated_annealing)
    sa_rows = []
    seeds = 5 if mode == 'full' else 1
    configs = SA_CONFIGS if mode == 'full' else {'2000x3': (2000, 3), '6000x1': (6000, 1)}
    for init in SA_INITS:
        for cname, (its, rst) in configs.items():
            for k in range(seeds):
                s = rep_seed(seed, k)
                if init == 'random':
                    a0 = base.random_assignment(tasks, feasible, random.Random(s + 7))
                else:
                    a0 = greedy[init][0]
                t = time.perf_counter()
                a, ev = base.simulated_annealing(tasks, feasible, costs, cfg, a0, s, its, rst, 'SA')
                el = time.perf_counter() - t
                feas = ev['edge_overflow'] == 0 and ev['local_overflow'] == 0
                sa_rows.append(dict(tasks=n, seed=seed, init=init, config=cname, iterations=its, restarts=rst,
                                    sa_seed=s, total_cost=ev['total_cost'], feasible=feas,
                                    gap_full_pct=100 * (ev['total_cost'] - opt) / abs(opt),
                                    beats_restricted_oracle=bool(ev['total_cost'] < restricted['cost'] - 1e-9),
                                    evaluations=its * rst + rst, runtime_s=el,
                                    best_greedy_rule=best_name if init == 'best_greedy' else None))
                if cname in ('2000x3', '6000x1'):
                    record(f'SA {cname} from {init}', a, el, evaluations=its * rst + rst, family='SA', replicate=k, sa_seed=s)
    # Multistart and GRASP with the SA evaluation budget
    inc = fm.from_assignment(greedy['greedy_arrival'][0])
    for k in range(seeds):
        s = rep_seed(seed, k)
        t = time.perf_counter()
        tr, used, starts = multistart(fm, inc, s, GLOBAL_BUDGET)
        el = time.perf_counter() - t
        best = tr.best_feasible if tr.best_feasible is not None else tr.best_any
        record('Multistart LS (6000 evals)', fm.to_assignment(best), el, evaluations=used, family='heuristic',
               replicate=k, starts=starts, rng_seed=s)
        t = time.perf_counter()
        tr, used, starts = grasp(fm, s + 1, 3, GLOBAL_BUDGET)
        el = time.perf_counter() - t
        best = tr.best_feasible if tr.best_feasible is not None else tr.best_any
        record('GRASP (6000 evals, RCL 3)', fm.to_assignment(best), el, evaluations=used, family='heuristic',
               replicate=k, starts=starts, rng_seed=s + 1)
    # Block level
    replicates = 3 if mode == 'full' else 1
    steps_rows, final_rows = run_blocks(n, seed, payload, ctx, replicates)
    for r in final_rows:
        r['gap_full_pct'] = 100 * (r['final_cost'] - opt) / abs(opt)
        r['gap_restricted_pct'] = 100 * (r['final_cost'] - restricted['cost']) / abs(restricted['cost'])
        r['initial_cost'] = greedy['greedy_arrival'][1]
    out.update(reference=ref, global_rows=rows, sa_rows=sa_rows, block_steps=steps_rows, block_final=final_rows)
    return out


def hardware_incumbent_control():
    """A0 incumbent-only control for the 20 cases of the expanded IBM campaign (round 1)."""
    import pandas as pd
    cases = C.load_json(C.REPO / 'effectiveness_study/results/hardware/cases.json')
    per = pd.read_csv(C.REPO / 'effectiveness_study/results/ibm_analysis_2026_11_09/per_circuit_comparison.csv')
    rows = []
    for c in cases:
        seed = int(c['seed'])
        mdl = c['model'] if isinstance(c['model'], dict) else None
        row = dict(instance=c['instance'], problem=c['problem'], qubits=int(c['qubits']), seed=seed)
        if c['problem'] == 'offloading':
            payload, ctx = off.coupled_instance(8, seed)
            stored = c['payload'] if isinstance(c['payload'], dict) else None
            if stored is not None:
                assert np.allclose(stored['linear'], payload['linear']), 'regenerated payload differs from cases.json'
            tasks, feasible, costs, cfg = ctx
            e = ch.all_energies(camp.payload_model(payload))
            valid = np.array([camp.feasibility_mask_for_bits(payload, x, ctx) for x in ch.bits_table(8)])
            r_opt = float(np.min(np.where(valid, e, np.inf)))
            inc = float(e[0])
            exact = off.solve_exact(tasks, feasible, costs, cfg, 'milp', 10.)
            pa, pa_ev = base.priority_aware(tasks, feasible, costs, cfg)
            row.update(incumbent_cost=inc, restricted_optimum=r_opt, full_optimum=exact['cost'],
                       priority_aware_cost=pa_ev['total_cost'], restricted_vs_full_gap_pct=100 * (r_opt - exact['cost']) / exact['cost'],
                       incumbent_gap_restricted_pct=100 * (inc - r_opt) / abs(r_opt),
                       incumbent_within5_restricted=bool(inc <= r_opt + .05 * abs(r_opt) + 1e-7),
                       incumbent_is_restricted_optimum=bool(abs(inc - r_opt) < 1e-7),
                       priority_aware_within5_full=bool(pa_ev['total_cost'] <= exact['cost'] * 1.05 + 1e-7),
                       priority_aware_gap_full_pct=100 * (pa_ev['total_cost'] - exact['cost']) / exact['cost'])
        else:
            m = ch.ChannelModel.deserialize(mdl)
            e = ch.all_energies(m)
            opt = float(e.min())
            inc = m.cost(m.previous)
            row.update(incumbent_cost=inc, restricted_optimum=opt, full_optimum=opt,
                       incumbent_gap_restricted_pct=100 * (inc - opt) / abs(opt),
                       incumbent_within5_restricted=bool(inc <= opt + .05 * abs(opt) + 1e-7),
                       incumbent_is_restricted_optimum=bool(abs(inc - opt) < 1e-9))
        sub = per[(per.instance == c['instance']) & (per.source == 'IBM') & (per.refinement == 'raw')]
        for _, r in sub.iterrows():
            row[f'HW_{r.ansatz}_p{int(r.depth)}_p_quality5_raw'] = float(r.p_quality5)
        sub = per[(per.instance == c['instance']) & (per.source == 'IBM') & (per.refinement == 'local')]
        for _, r in sub.iterrows():
            row[f'HW_{r.ansatz}_p{int(r.depth)}_p_quality5_local'] = float(r.p_quality5)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (C.RESULTS / args.mode / 'offloading')
    out.mkdir(parents=True, exist_ok=True)
    started = C.now()
    if args.mode == 'full':
        units = [(n, 9100000 + n * 100 + o) for n in (16, 32) for o in range(10)]
    else:
        units = [(16, 9101600), (32, 9103202)]
    seeds = {'instances': [u[1] for u in units], 'replicate_seed_rule': 'seed + 1000*k',
             'sa_seed_rule': 'seed + 1000*k (k=0 -> instance seed)', 'grasp_seed_rule': 'seed + 1000*k + 1'}
    C.write_manifest(out, script='classical_benchmark/offloading_benchmark.py', args=vars(args) | {'out': str(out)},
                     seeds=seeds, started_utc=started, extra={'status': 'running'})
    ckpt = out / 'checkpoint_instances.jsonl'
    done = {(r['n'], r['seed']) for r in C.read_jsonl(ckpt)}
    todo = [(n, s, args.mode) for n, s in units if (n, s) not in done]
    print(f'offloading: {len(done)} done, {len(todo)} to run', flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(2, args.workers))) as ex:
            for res in ex.map(instance_job, todo):
                C.append_jsonl(ckpt, res)
                print('  done', res['n'], res['seed'], flush=True)
    results = [r for r in C.read_jsonl(ckpt) if (r['n'], r['seed']) in set(units)]
    results.sort(key=lambda r: (r['n'], r['seed']))
    C.write_csv(out / 'references.csv', [r['reference'] for r in results])
    C.write_csv(out / 'global_methods.csv', [x for r in results for x in r['global_rows']])
    C.write_csv(out / 'sa_grid.csv', [x for r in results for x in r['sa_rows']])
    C.write_csv(out / 'block_steps.csv', [x for r in results for x in r['block_steps']])
    C.write_csv(out / 'block_final.csv', [x for r in results for x in r['block_final']])
    C.write_csv(out / 'hardware_incumbent_control.csv', hardware_incumbent_control())
    C.write_manifest(out, script='classical_benchmark/offloading_benchmark.py', args=vars(args) | {'out': str(out)},
                     seeds=seeds, started_utc=started, ended_utc=C.now(),
                     extra={'status': 'complete', 'instances': len(results),
                            'budgets': {'global_evaluations': GLOBAL_BUDGET, 'block_evaluations': BLOCK_BUDGET,
                                        'cpsat_time_s': CPSAT_TIME, 'milp_time_s': MILP_TIME, 'cpsat_workers': 1}})
    print('offloading complete', flush=True)


if __name__ == '__main__':
    sys.exit(main())
