"""Block subproblems, representations, block solvers and LNS decompositions for EXP-03.

Block problem (generalisation of representation_study.qubo_encodings.BlockProblem to integer
demands/capacities): tasks outside `block` stay at the incumbent; block task u picks one of its
candidate options (the incumbent option is always a candidate).  Residual capacity of cell c
is R_c = cap_c - (load of the fixed tasks).  Exact block energy

    E_exact(a) = C_fixed + sum_u c_{u,a_u} + P * sum_c max(0, load_c(a) - R_c)

with P = C_inc - L + 1 (C1's a-priori bound; demands/capacities are integers, so any
infeasible choice has overflow >= 1 and E_exact > C_inc).

Representations (what the quantum block solver sees as its diagonal Hamiltonian)
  exact  E_exact itself.  As a pseudo-Boolean function of the qubits it is a high-order PUBO
         (logical gate counts from its Walsh-Hadamard expansion).
  2l     second-order inclusion-exclusion truncation of the overflow penalty:
             f_{u,a}      = sum_c max(0, d - R_c)                          (unary)
             s_{ua,vb}    = sum_c [g(d,d') - g(d) - g(d')],  g(x) = max(0, x - R_c)
         i.e. exactly the C1 pairwise representation when capacity is one and demand unit
         (then E_2l and E_exact have the same argmin), but it can miss violations that need
         three or more tasks on one cell (e.g. three 1-core jobs on a 2-core residual).
         Encoded with representation_study.qubo_encodings.EncodedBlock ('domainwall' gives a
         genuine 2-local QUBO).  On every feasible choice E_2l = E_exact = schedule cost.
Block solvers
  exact      argmin of E_exact over the choice table (or block MILP for large blocks)
  argmin2l   argmin of E_2l (an ideal optimiser of the 2-local QUBO); accepted only if truly
             feasible and improving -> measures the representation loss
  lr         LR-QAOA (representation_study.qaoa_sim, p = 4, DEV-calibrated delta), sampled
  standard   QAOA, X mixer, mean-energy objective, shot-based COBYLA (qaoa_core.train)
  warm       warm-start QAOA (qaoa_core warm mixer around the incumbent, eps = 0.1), same trainer
  uniform    uniform bit-string sampling (p = 0 control)
  *+ref      same samples + C1 classical refinement (representation_study.lns.repair_and_descend)
Decompositions (partition functions; 'base' is C1's representation_study.lns.partition)
  base   interaction-aware greedy clustering on the count of shared candidate cells, random seeds
  dual   same growth rule, coupling weighted by the LP capacity duals (only contended cells)
  lpsel  LP-guided block selection: seeds in decreasing LP disagreement 1 - x_LP(i, incumbent_i)
  ovl    overlapping windows (stride tpb/2) along a dual-coupling chain ordered by disagreement
"""
from __future__ import annotations

import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (REPO / 'representation_study', REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import qubo_encodings as QE  # noqa: E402  representation_study/qubo_encodings.py
import qaoa_sim as QS  # noqa: E402        representation_study/qaoa_sim.py
import lns as C1L  # noqa: E402            representation_study/lns.py (partition, repair_and_descend)
from qaoa_core.backend import SamplingBackend  # noqa: E402
from qaoa_core.train import TrainConfig, train  # noqa: E402

from exp03_offloading import solvers as S  # noqa: E402

MAX_CHOICE_TABLE = 100_000
ENC = 'domainwall'


def stable_code(label: str) -> int:
    return zlib.crc32(label.encode('utf-8')) & 0x7FFFFFFF


# ============================================================================= block problem
class GBlock:
    def __init__(self, inst, block, cand, current, tables=True):
        self.inst = inst
        self.block = list(block)
        bset = set(self.block)
        self.current = dict(current)
        self.choices = []
        for i in self.block:
            opts = list(cand[i])
            if len(set(opts)) != len(opts):
                raise ValueError('duplicate candidate options')
            if self.current[i] not in opts:
                raise ValueError('incumbent option must be a candidate')
            self.choices.append(opts)
        self.k = [len(c) for c in self.choices]
        load = np.zeros(inst.ncells, dtype=np.int64)
        fixed_cost = 0.0
        for j in range(inst.n):
            if j in bset:
                continue
            fixed_cost += inst.cost[(j, current[j])]
            for c, d in inst.use[(j, current[j])]:
                load[c] += d
        self.fixed_cost = fixed_cost
        self.c = [[inst.cost[(i, o)] for o in opts] for i, opts in zip(self.block, self.choices)]
        tc = sorted({c for i, opts in zip(self.block, self.choices) for o in opts for c, _ in inst.use[(i, o)]})
        self.tcells = tc
        pos = {c: j for j, c in enumerate(tc)}
        self.R = np.array([inst.cap[c] - load[c] for c in tc], dtype=np.int64)
        if np.any(self.R < 0):
            raise AssertionError('incumbent must be feasible')
        self.Dm = []
        for i, opts in zip(self.block, self.choices):
            M = np.zeros((len(opts), len(tc)), dtype=np.int64)
            for a, o in enumerate(opts):
                for c, d in inst.use[(i, o)]:
                    M[a, pos[c]] += d
            self.Dm.append(M)
        self.current_choice = tuple(opts.index(self.current[i]) for i, opts in zip(self.block, self.choices))
        self.C_inc = float(inst.schedule_cost(self.current))
        self.L = self.fixed_cost + sum(min(c) for c in self.c)
        self.P = self.C_inc - self.L + 1.0
        # ---- 2-local coefficients (inclusion-exclusion to order two)
        R = self.R
        self.f = [[float(np.maximum(0, self.Dm[u][a] - R).sum()) for a in range(self.k[u])] for u in range(self.T)]
        self.s = {}
        for u in range(self.T):
            for v in range(u + 1, self.T):
                for a in range(self.k[u]):
                    da = self.Dm[u][a]
                    if not da.any():
                        continue
                    for b in range(self.k[v]):
                        db = self.Dm[v][b]
                        both = (da > 0) & (db > 0)
                        if not both.any():
                            continue
                        Rb = R[both]
                        x, y = da[both], db[both]
                        ex = (np.maximum(0, x + y - Rb) - np.maximum(0, x - Rb) - np.maximum(0, y - Rb)).sum()
                        if ex > 0:
                            self.s[(u, a, v, b)] = float(ex)
        self.N = int(np.prod(self.k, dtype=np.int64))
        self.strides = [int(np.prod(self.k[u + 1:], dtype=np.int64)) for u in range(self.T)]
        self.has_tables = bool(tables and self.N <= MAX_CHOICE_TABLE)
        if self.has_tables:
            self._tables()
        self._eb = None

    @property
    def T(self):
        return len(self.block)

    # ---------------------------------------------------------------- choice-space tables
    def _digits(self, idx):
        return [(idx // self.strides[u]) % self.k[u] for u in range(self.T)]

    def _tables(self):
        idx = np.arange(self.N, dtype=np.int64)
        dig = self._digits(idx)
        cost = np.full(self.N, self.fixed_cost)
        for u in range(self.T):
            cost += np.asarray(self.c[u])[dig[u]]
        ovf = np.zeros(self.N, dtype=np.int64)
        maxload = sum(self.Dm[u].max(axis=0) for u in range(self.T))
        for j in np.flatnonzero(maxload > self.R):
            l = np.zeros(self.N, dtype=np.int64)
            for u in range(self.T):
                col = self.Dm[u][:, j]
                if col.any():
                    l += col[dig[u]]
            ovf += np.maximum(0, l - self.R[j])
        self.cost_tab = cost
        self.ovf_tab = ovf
        self.feas_tab = ovf == 0
        self.Eex = cost + self.P * ovf
        e2 = cost.copy()
        for u in range(self.T):
            e2 += self.P * np.asarray(self.f[u])[dig[u]]
        for (u, a, v, b), sh in self.s.items():
            e2 += self.P * sh * ((dig[u] == a) & (dig[v] == b))
        self.E2l = e2

    def index(self, choice) -> int:
        return int(sum(a * s for a, s in zip(choice, self.strides)))

    def choice_of(self, idx):
        return tuple(int((idx // self.strides[u]) % self.k[u]) for u in range(self.T))

    # interface used by representation_study.lns.repair_and_descend
    def true_energy(self, choice) -> float:
        return float(self.Eex[self.index(choice)])

    def block_feasible(self, choice) -> bool:
        return bool(self.feas_tab[self.index(choice)])

    def assignment(self, choice) -> dict:
        new = dict(self.current)
        for u, a in enumerate(choice):
            new[self.block[u]] = self.choices[u][a]
        return new

    # ---------------------------------------------------------------- encodings / bit tables
    def encoded(self):
        if self._eb is None:
            self._eb = QE.EncodedBlock.build(self, ENC)
        return self._eb

    def bit_tables(self):
        """Energy tables over all 2^nq bit strings: (E_2l from the PUBO, E_exact, decoded choice index, valid)."""
        if getattr(self, '_bt', None) is not None:
            return self._bt
        eb = self.encoded()
        E2 = eb.energy_table()
        dec = eb.decode(np.arange(1 << eb.nq, dtype=np.int64))
        valid = np.all(dec >= 0, axis=1)
        ch = np.zeros(len(E2), dtype=np.int64)
        for u in range(self.T):
            ch += np.where(valid, dec[:, u], 0) * self.strides[u]
        if not np.allclose(E2[valid], self.E2l[ch[valid]], rtol=0, atol=1e-6 * max(1.0, abs(self.C_inc))):
            raise AssertionError('PUBO energy differs from the 2-local choice energy on valid codes')
        Eex = E2 + np.where(valid, self.Eex[ch] - self.E2l[ch], 0.0)
        self._bt = (E2, Eex, ch, valid)
        return self._bt


def walsh_counts(E: np.ndarray, nq: int, rel_tol=1e-9) -> dict:
    """Ising (Z-string) expansion of a diagonal energy by the fast Walsh-Hadamard transform."""
    h = np.array(E, dtype=float)
    for q in range(nq):
        v = h.reshape(-1, 2, 1 << q)
        a = v[:, 0, :].copy()
        b = v[:, 1, :].copy()
        v[:, 0, :] = a + b
        v[:, 1, :] = a - b
    h /= len(E)
    idx = np.arange(len(E))
    w = np.zeros(len(E), dtype=np.int64)
    for q in range(nq):
        w += (idx >> q) & 1
    nz = (np.abs(h) > rel_tol * np.max(np.abs(h[1:])) if len(h) > 1 else np.zeros(len(h), bool)) & (w > 0)
    ww = w[nz]
    return dict(terms=int(nz.sum()), one_body=int((ww == 1).sum()), two_body=int((ww == 2).sum()),
                higher=int((ww >= 3).sum()), max_weight=int(ww.max()) if len(ww) else 0,
                logical_cx=int((2 * (ww[ww >= 2] - 1)).sum()), scale=float(np.max(np.abs(h[nz]))) if nz.any() else 1.0)


# ============================================================================= block solvers
class SolverCfg:
    def __init__(self, method, rep='2l', refine=False, shots=256, p=4, delta=0.5, train_p=2, train_evals=40,
                 epsilon=0.1, block_milp_time=30.0):
        self.method, self.rep, self.refine, self.shots = method, rep, refine, shots
        self.p, self.delta, self.train_p, self.train_evals, self.epsilon = p, delta, train_p, train_evals, epsilon
        self.block_milp_time = block_milp_time


def _block_milp(inst, block, cand, current, time_limit):
    bset = set(block)
    opts = {i: (list(cand[i]) if i in bset else [current[i]]) for i in range(inst.n)}
    r = S.milp(inst, time_limit, options=opts)
    if not r['optimal']:
        raise RuntimeError(f'block MILP not optimal: {r["status"]}')
    return r['assignment']


def solve_block(inst, block, cand, current, cfg: SolverCfg, rng):
    t0 = time.perf_counter()
    info = dict(tasks=len(block))
    m = cfg.method
    if m == 'exact':
        gb = GBlock(inst, block, cand, current, tables=True)
        if gb.has_tables:
            e = np.where(gb.feas_tab, gb.cost_tab, np.inf)
            new = gb.assignment(gb.choice_of(int(np.argmin(e))))
        else:
            new = _block_milp(inst, block, cand, current, cfg.block_milp_time)
        info.update(runtime_s=time.perf_counter() - t0, qubits=sum(QE.bits_per_task(ENC, k) for k in gb.k))
        return new, info
    gb = GBlock(inst, block, cand, current, tables=True)
    if not gb.has_tables:
        raise ValueError('block too large for the quantum block solvers')
    if m == 'argmin2l':
        j = int(np.argmin(gb.E2l))
        ch = gb.choice_of(j)
        feas = bool(gb.feas_tab[j])
        new = gb.assignment(ch) if (feas and gb.Eex[j] < gb.C_inc - 1e-9) else dict(current)
        ex = int(np.argmin(np.where(gb.feas_tab, gb.cost_tab, np.inf)))
        info.update(runtime_s=time.perf_counter() - t0, argmin_feasible=feas,
                    argmin_is_block_opt=bool(feas and abs(gb.Eex[j] - gb.cost_tab[ex]) < 1e-7),
                    qubits=sum(QE.bits_per_task(ENC, k) for k in gb.k))
        return new, info
    eb = gb.encoded()
    nq = eb.nq
    info['qubits'] = nq
    E2, Eex, chx, valid = gb.bit_tables()
    E = E2 if cfg.rep == '2l' else Eex
    scale = eb.scale() if cfg.rep == '2l' else walsh_counts(Eex, nq)['scale']
    train_evals = train_shots = 0
    if m == 'lr':
        g, b = QS.lr_angles(cfg.p, cfg.delta)
        probs = QS.probabilities((E - gb.C_inc) / scale, nq, g, b)
        smp = QS.sample(probs, cfg.shots, rng)
        opt_mask = valid & gb.feas_tab[chx] & (np.abs(gb.Eex[chx] - np.min(np.where(gb.feas_tab, gb.cost_tab, np.inf))) < 1e-7)
        imp_mask = valid & gb.feas_tab[chx] & (gb.Eex[chx] < gb.C_inc - 1e-9)
        info.update(p_block_opt=float(probs[opt_mask].sum()), p_uniform_block_opt=float(opt_mask.mean()),
                    p_improving=float(probs[imp_mask].sum()), p_uniform_improving=float(imp_mask.mean()))
        del probs
    elif m == 'uniform':
        smp = rng.integers(0, 1 << nq, size=cfg.shots, dtype=np.int64)
    elif m in ('standard', 'warm'):
        start_bits = None
        if m == 'warm':
            idx0 = eb.encode(gb.current_choice)
            start_bits = np.array([(idx0 >> q) & 1 for q in range(nq)], dtype=int)
        backend = SamplingBackend(energies=E, scale=scale, offset=gb.C_inc, mixer='x' if m == 'standard' else 'warm',
                                  start=start_bits, epsilon=cfg.epsilon)
        if cfg.rep == '2l':
            oracle = eb.energy_of_indices          # classical PUBO evaluation of sampled strings
        else:
            def oracle(idx, _E=Eex):               # classical constraint evaluation of sampled strings
                return _E[np.asarray(idx, dtype=np.int64)]
        g0, b0 = QS.lr_angles(cfg.train_p, cfg.delta)
        tc = TrainConfig(depth=cfg.train_p, objective='mean', alpha=1.0, optimizer='cobyla', shots=cfg.shots,
                         max_evaluations=cfg.train_evals)
        res = train(backend, oracle, tc, [np.r_[g0, b0]], int(rng.integers(0, 2 ** 63 - 1)))
        counts = backend.sample(res.gammas, res.betas, cfg.shots, seed=int(rng.integers(0, 2 ** 63 - 1)))
        keys = np.fromiter(counts.keys(), dtype=np.int64)
        smp = np.repeat(keys, np.fromiter(counts.values(), dtype=np.int64))
        train_evals, train_shots = res.evaluations, res.shots
    else:
        raise ValueError(m)
    choices = eb.decode(smp)
    vmask = np.all(choices >= 0, axis=1)
    uniq = {tuple(int(v) for v in row) for row in choices}
    best_val, best_ch = gb.C_inc, None
    ref_evals = 0
    for ch in uniq:
        if cfg.refine:
            ch2, ev = C1L.repair_and_descend(gb, ch)
            ref_evals += ev
        else:
            if min(ch) < 0 or not gb.block_feasible(ch):
                continue
            ch2 = ch
        e = gb.true_energy(ch2)
        if e < best_val - 1e-9:
            best_val, best_ch = e, ch2
    feas_shots = int(sum(1 for row, ok in zip(choices, vmask) if ok and gb.block_feasible(tuple(int(v) for v in row))))
    new = gb.assignment(best_ch) if best_ch is not None else dict(current)
    info.update(runtime_s=time.perf_counter() - t0, shots=cfg.shots, training_evaluations=train_evals,
                training_shots=train_shots, refinement_evaluations=ref_evals,
                valid_code_fraction=float(vmask.mean()), feasible_shot_fraction=feas_shots / cfg.shots,
                improved=best_ch is not None)
    return new, info


# ============================================================================= decompositions
def dual_weights(inst, cand, duals):
    n = inst.n
    W = np.zeros((n, n))
    owners = {}
    for i in range(n):
        seen = set()
        for o in cand[i]:
            for c in inst.cells[(i, o)]:
                if duals[c] > 1e-9 and c not in seen:
                    seen.add(c)
                    owners.setdefault(c, []).append(i)
    for c, ow in owners.items():
        y = duals[c]
        for x in range(len(ow)):
            for z in range(x + 1, len(ow)):
                W[ow[x], ow[z]] += y
                W[ow[z], ow[x]] += y
    return W


def _grow(free, seed, tpb, W, rng):
    blk = [seed]
    free.discard(seed)
    while len(blk) < tpb and free:
        fl = sorted(free)
        score = W[np.ix_(fl, blk)].sum(axis=1) + rng.random(len(fl)) * 1e-9
        nxt = fl[int(np.argmax(score))]
        blk.append(nxt)
        free.discard(nxt)
    return sorted(blk)


def disagreement(inst, current, mass):
    return np.array([1.0 - mass.get((i, current[i]), 0.0) for i in range(inst.n)])


def make_partition(kind, inst, cand, tpb, rng, current, ctx):
    n = inst.n
    if tpb >= n:
        return [list(range(n))]
    if kind == 'base':
        return C1L.partition(inst, cand, tpb, rng)
    W = ctx['Wdual'] + 1e-3 * ctx['Wc1']
    if kind == 'dual':
        free = set(range(n))
        blocks = []
        while free:
            seed = int(rng.choice(sorted(free)))
            blocks.append(_grow(free, seed, tpb, W, rng))
        return blocks
    dis = disagreement(inst, current, ctx['mass'])
    order = sorted(range(n), key=lambda i: (-round(dis[i], 9), rng.random()))
    if kind == 'lpsel':
        free = set(range(n))
        blocks = []
        for sd in order:
            if sd in free:
                blocks.append(_grow(free, sd, tpb, W + np.add.outer(dis, dis) * 1e-6, rng))
        return blocks
    if kind == 'cd':
        return conflict_blocks(inst, cand, tpb, rng, current)
    if kind == 'ovl':
        chain = [order[0]]
        left = set(range(n)) - {order[0]}
        tail = max(1, tpb // 2)
        while left:
            fl = sorted(left)
            sc = W[np.ix_(fl, chain[-tail:])].sum(axis=1)
            if sc.max() <= 0:
                nxt = max(fl, key=lambda i: (round(dis[i], 9), -i))
            else:
                nxt = fl[int(np.argmax(sc + 1e-9 * dis[fl]))]
            chain.append(nxt)
            left.discard(nxt)
        stride = max(1, tpb // 2)
        starts = list(range(0, max(1, n - tpb + 1), stride))
        if starts[-1] + tpb < n:
            starts.append(n - tpb)
        return [sorted(chain[s:s + tpb]) for s in starts]
    raise ValueError(kind)


def conflict_blocks(inst, cand, tpb, rng, current):
    """Constraint-aware (conflict-directed) blocks, rebuilt at every pass from the incumbent.

    Seeds: tasks in decreasing regret = cost(incumbent option) - min cost over candidates
    (ties random).  From a seed, breadth-first: for every candidate option of the task that is
    cheaper than its incumbent option, the tasks whose incumbent options occupy a cell of that
    option which lacks residual capacity (the *blockers*) are added, then their own blockers,
    until tpb tasks.  Remaining room is filled with the tasks sharing the most cells with the
    block.  At most ceil(n / tpb) blocks per pass (the block budget of the base partition);
    blocks may overlap.  A seed already contained in an earlier block of the pass is skipped.
    """
    n = inst.n
    load = inst.load(current)
    users = {}
    for j in range(n):
        for c, _ in inst.use[(j, current[j])]:
            users.setdefault(c, []).append(j)
    regret = np.array([inst.cost[(i, current[i])] - min(inst.cost[(i, o)] for o in cand[i]) for i in range(n)])
    order = sorted(range(n), key=lambda i: (-round(regret[i], 9), rng.random()))
    budget = int(np.ceil(n / tpb))
    covered = set()
    blocks = []
    for sd in order:
        if len(blocks) >= budget:
            break
        if sd in covered:
            continue
        blk = [sd]
        inb = {sd}
        queue = [sd]
        while queue and len(blk) < tpb:
            x = queue.pop(0)
            cx = inst.cost[(x, current[x])]
            better = sorted((o for o in cand[x] if o != current[x] and inst.cost[(x, o)] < cx - 1e-9),
                            key=lambda o: inst.cost[(x, o)])
            for o in better:
                for c, d in inst.use[(x, o)]:
                    own = d if c in {cc for cc, _ in inst.use[(x, current[x])]} else 0
                    if load[c] - own + d <= inst.cap[c]:
                        continue
                    for j in sorted(users.get(c, []), key=lambda j: (regret[j], j)):
                        if j not in inb and len(blk) < tpb:
                            blk.append(j)
                            inb.add(j)
                            queue.append(j)
                if len(blk) >= tpb:
                    break
        if len(blk) < tpb:
            score = np.zeros(n)
            cells_blk = set()
            for x in blk:
                for o in cand[x]:
                    cells_blk |= inst.cells[(x, o)]
            for j in range(n):
                if j in inb:
                    score[j] = -1
                    continue
                cj = set()
                for o in cand[j]:
                    cj |= inst.cells[(j, o)]
                score[j] = len(cj & cells_blk) + 1e-6 * regret[j] + 1e-9 * rng.random()
            for j in np.argsort(-score, kind='stable'):
                if len(blk) >= tpb or score[j] < 0:
                    break
                blk.append(int(j))
                inb.add(int(j))
        covered |= inb
        blocks.append(sorted(blk))
    return blocks


# ============================================================================= LNS driver
def run_lns(inst, start, cand, tpb, passes, partition_kind, cfg: SolverCfg, seed_label, ctx, block_hook=None):
    """Partition RNG depends only on (instance, decomposition, block size) so that runs that differ
    only in the block solver see the same pass-0 partition (paired loss decomposition); the solver
    RNG depends on (instance, decomposition, method, representation) and NOT on the refinement flag,
    so raw and +ref runs draw identical samples until their trajectories diverge.  seed_label is
    kept for provenance only."""
    current = dict(start)
    assert inst.is_feasible(current)
    hist = [inst.schedule_cost(current)]
    tot = dict(blocks=0, accepted=0, shots=0, training_evaluations=0, training_shots=0, refinement_evaluations=0,
               solver_runtime_s=0.0, max_qubits=0, argmin_infeasible=0, argmin_blocks=0)
    part_ss = np.random.SeedSequence([int(inst.seed) % (2 ** 32), stable_code(f'part|{partition_kind}|tpb{tpb}')])
    solve_ss = np.random.SeedSequence([int(inst.seed) % (2 ** 32),
                                       stable_code(f'solve|{partition_kind}|tpb{tpb}|{cfg.method}|{cfg.rep}')])
    part_rngs = [np.random.default_rng(s) for s in part_ss.spawn(passes)]
    rng = np.random.default_rng(solve_ss)
    t0 = time.perf_counter()
    pblock = []
    for p in range(passes):
        blocks = make_partition(partition_kind, inst, cand, tpb, part_rngs[p], current, ctx)
        for bi, block in enumerate(blocks):
            before = inst.schedule_cost(current)
            new, info = solve_block(inst, block, cand, current, cfg, rng)
            after = inst.schedule_cost(new)
            if after < before - 1e-9 and inst.is_feasible(new):
                current = new
                tot['accepted'] += 1
            tot['blocks'] += 1
            for key in ('shots', 'training_evaluations', 'training_shots', 'refinement_evaluations'):
                tot[key] += int(info.get(key, 0) or 0)
            tot['solver_runtime_s'] += info['runtime_s']
            tot['max_qubits'] = max(tot['max_qubits'], int(info.get('qubits') or 0))
            if 'argmin_feasible' in info:
                tot['argmin_blocks'] += 1
                tot['argmin_infeasible'] += int(not info['argmin_feasible'])
            if 'p_block_opt' in info:
                pblock.append((info['p_block_opt'], info['p_uniform_block_opt'], info['p_improving'], info['p_uniform_improving']))
            if block_hook is not None:
                block_hook(p, bi, block, current, info)
        hist.append(inst.schedule_cost(current))
    assert inst.is_feasible(current)
    tot['wall_s'] = time.perf_counter() - t0
    if pblock:
        arr = np.array(pblock)
        tot.update(mean_p_block_opt=float(arr[:, 0].mean()), mean_p_uniform_block_opt=float(arr[:, 1].mean()),
                   mean_p_improving=float(arr[:, 2].mean()), mean_p_uniform_improving=float(arr[:, 3].mean()))
    return current, hist, tot


# ============================================================================= candidates
def lp_candidates(inst, anchor, mass, k):
    """C1 lp_pa rule: anchor option + (k-1) largest-LP-mass other options (ties: cheaper first)."""
    out = {}
    for i in range(inst.n):
        others = [o for o in inst.options[i] if o != anchor[i]]
        others.sort(key=lambda o: (-round(mass[(i, o)], 9), inst.cost[(i, o)], o))
        out[i] = [anchor[i]] + others[:k - 1]
    return out


def cost_candidates(inst, anchor, k):
    out = {}
    for i in range(inst.n):
        others = sorted((o for o in inst.options[i] if o != anchor[i]), key=lambda o: (inst.cost[(i, o)], o))
        out[i] = [anchor[i]] + others[:k - 1]
    return out


def tpb_for(Q, k):
    return max(1, Q // QE.bits_per_task(ENC, k))
