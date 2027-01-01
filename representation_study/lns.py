"""Block decomposition / iterated large-neighbourhood search over a restricted space.

Each pass partitions the tasks into blocks of `tpb` tasks (interaction-aware greedy
clustering, random seed task, seeded RNG), then solves the blocks one after the other with
the other tasks fixed at the incumbent.  A block solution is accepted only if it is feasible
and strictly cheaper (incumbent retention), so every intermediate schedule is feasible.

Block solvers
  exact       compact HiGHS MILP of the block (the ideal block oracle)
  lr          LR-QAOA (training-free linear ramp, transferred delta), ideal statevector, sampled
  trained     QAOA trained with shot-based CVaR (COBYLA), ideal statevector, sampled
  uniform     H^n sampling (QAOA p = 0 control)
  randassign  uniform sampling of block assignments (classical random-sampling control)
  *+ref       same samples followed by the common classical refinement (repair invalid codes and
              conflicts to the incumbent option, then best-improvement 1-move descent inside the
              candidate sets).  Identical post-processing for every encoding and sampler.
"""
from __future__ import annotations

import time

import numpy as np

from qubo_encodings import BlockProblem, EncodedBlock
import qaoa_sim as qs
from instances import block_exact


def interaction_weights(inst, cand: dict) -> np.ndarray:
    n = inst.n
    W = np.zeros((n, n))
    cell_owner = {}
    for i in range(n):
        for o in cand[i]:
            for c in inst.cells[(i, o)]:
                cell_owner.setdefault(c, []).append(i)
    for owners in cell_owner.values():
        for x in range(len(owners)):
            for y in range(x + 1, len(owners)):
                i, j = owners[x], owners[y]
                if i != j:
                    W[i, j] += 1
                    W[j, i] += 1
    return W


def partition(inst, cand: dict, tpb: int, rng: np.random.Generator) -> list:
    n = inst.n
    if tpb >= n:
        return [list(range(n))]
    W = interaction_weights(inst, cand)
    free = set(range(n))
    blocks = []
    while free:
        seed = int(rng.choice(sorted(free)))
        blk = [seed]
        free.remove(seed)
        while len(blk) < tpb and free:
            fl = sorted(free)
            score = W[np.ix_(fl, blk)].sum(axis=1) + rng.random(len(fl)) * 1e-6
            nxt = fl[int(np.argmax(score))]
            blk.append(nxt)
            free.remove(nxt)
        blocks.append(sorted(blk))
    return blocks


# ----------------------------------------------------------------------------- refinement
def repair_and_descend(bp: BlockProblem, choice) -> tuple:
    """Classical refinement in choice space; returns (choice, evaluations)."""
    ch = list(choice)
    cur = bp.current_choice
    for u, a in enumerate(ch):
        if a < 0:
            ch[u] = cur[u]
    evals = 0
    # conflict repair: revert offending tasks (lowest index first) to the incumbent option
    while not bp.block_feasible(ch):
        evals += 1
        bad = [u for u in range(bp.T) if ch[u] != cur[u] and _conflicted(bp, ch, u)]
        if not bad:
            bad = [u for u in range(bp.T) if ch[u] != cur[u]]
        ch[bad[0]] = cur[bad[0]]
    value = bp.true_energy(ch)
    evals += 1
    while True:
        best = (value, None, None)
        for u in range(bp.T):
            old = ch[u]
            for a in range(bp.k[u]):
                if a == old:
                    continue
                ch[u] = a
                evals += 1
                if bp.block_feasible(ch):
                    e = bp.true_energy(ch)
                    if e < best[0] - 1e-9:
                        best = (e, u, a)
            ch[u] = old
        if best[1] is None:
            break
        ch[best[1]] = best[2]
        value = best[0]
    return tuple(ch), evals


def _conflicted(bp, ch, u) -> bool:
    if bp.f[u][ch[u]]:
        return True
    for (x, a, y, b) in bp.s:
        if (x == u or y == u) and ch[x] == a and ch[y] == b:
            return True
    return False


# ----------------------------------------------------------------------------- block solvers
class SolverConfig:
    def __init__(self, method: str, enc: str = None, refine: bool = False, shots: int = 256,
                 p: int = 4, delta: float = 0.5, train_p: int = 2, train_maxiter: int = 40,
                 train_shots: int = 256, alpha: float = 0.25):
        self.method, self.enc, self.refine, self.shots = method, enc, refine, shots
        self.p, self.delta = p, delta
        self.train_p, self.train_maxiter, self.train_shots, self.alpha = train_p, train_maxiter, train_shots, alpha

    @property
    def label(self):
        return self.method + ('+ref' if self.refine else '')


def solve_block(inst, block, cand, current, cfg: SolverConfig, rng: np.random.Generator):
    """Return (new_assignment, info)."""
    t0 = time.perf_counter()
    info = {'tasks': len(block)}
    if cfg.method == 'exact':
        new, cost = block_exact(inst, block, cand, current)
        info.update(runtime_s=time.perf_counter() - t0)
        return new, info
    bp = BlockProblem(inst, block, cand, current)
    eb = EncodedBlock.build(bp, cfg.enc) if cfg.method != 'randassign' else None
    info['qubits'] = eb.nq if eb is not None else None
    evaluations = 0
    train_shots = 0
    if cfg.method in ('lr', 'trained'):
        E = eb.energy_table()
        scale = eb.scale()
        Ehat = (E - bp.C_inc) / scale
        if cfg.method == 'lr':
            g, b = qs.lr_angles(cfg.p, cfg.delta)
        else:
            tr = qs.train_cvar(Ehat, eb.nq, eb.energy_of_indices, cfg.train_p, cfg.delta, rng,
                               shots=cfg.train_shots, alpha=cfg.alpha, maxiter=cfg.train_maxiter)
            g, b = tr['gammas'], tr['betas']
            evaluations, train_shots = tr['evaluations'], tr['training_shots']
        probs = qs.probabilities(Ehat, eb.nq, g, b)
        del Ehat
        smp = qs.sample(probs, cfg.shots, rng)
        # evaluator-only block metrics (exhaustive table never reaches the optimiser)
        emin = float(E.min())
        info.update(block_optimum=emin, p_block_opt=float(probs[E <= emin + 1e-7].sum()),
                    p_improving=float(probs[E < bp.C_inc - 1e-9].sum()),
                    p_uniform_block_opt=float(np.mean(E <= emin + 1e-7)),
                    p_uniform_improving=float(np.mean(E < bp.C_inc - 1e-9)),
                    gammas=list(map(float, g)), betas=list(map(float, b)))
        del probs, E
        choices = eb.decode(smp)
    elif cfg.method == 'lr_noisy':
        import circuits as qc_mod
        scale = eb.scale()
        g, b = qs.lr_angles(cfg.p, cfg.delta)
        circ = qc_mod.qaoa_circuit(eb, g, b, scale, measure=True)
        isa = qc_mod.compile_isa(circ)
        probs, phys = qc_mod.noisy_probs(isa)
        info.update(compiled_cz=qc_mod.two_qubit_stats(isa)['cz'], physical_qubits=phys)
        smp = qs.sample(probs, cfg.shots, rng)
        choices = eb.decode(smp)
    elif cfg.method == 'uniform':
        smp = rng.integers(0, 1 << eb.nq, size=cfg.shots, dtype=np.int64)
        choices = eb.decode(smp)
    elif cfg.method == 'randassign':
        choices = np.stack([rng.integers(0, k, size=cfg.shots) for k in bp.k], axis=1)
    else:
        raise ValueError(cfg.method)
    valid_codes = np.all(choices >= 0, axis=1)
    uniq = {tuple(int(v) for v in row) for row in choices}
    best_val, best_ch = bp.C_inc, None
    n_feasible = 0
    ref_evals = 0
    for ch in uniq:
        if cfg.refine:
            ch2, ev = repair_and_descend(bp, ch)
            ref_evals += ev
            ok = True
        else:
            ch2 = ch
            ok = min(ch) >= 0 and bp.block_feasible(ch)
        if not ok:
            continue
        n_feasible += 1
        e = bp.true_energy(ch2)
        if e < best_val - 1e-9:
            best_val, best_ch = e, ch2
    feas_shots = int(sum(1 for row in choices if min(row) >= 0 and bp.block_feasible(tuple(int(v) for v in row))))
    new = bp.assignment(best_ch) if best_ch is not None else dict(current)
    info.update(runtime_s=time.perf_counter() - t0, shots=cfg.shots, training_evaluations=evaluations,
                training_shots=train_shots, refinement_evaluations=ref_evals,
                valid_code_fraction=float(valid_codes.mean()), feasible_shot_fraction=feas_shots / cfg.shots,
                improved=best_ch is not None)
    return new, info


# ----------------------------------------------------------------------------- LNS driver
def run_lns(inst, start: dict, cand_fn, tpb: int, passes: int, cfg: SolverConfig, seed_seq,
            block_hook=None):
    """cand_fn(current, pass_index) -> candidate dict.  Returns per-pass costs and counters."""
    current = dict(start)
    assert inst.is_feasible(current)
    history = [inst.schedule_cost(current)]
    totals = dict(blocks=0, accepted=0, shots=0, training_evaluations=0, training_shots=0,
                  refinement_evaluations=0, runtime_s=0.0)
    max_qubits = 0
    part_ss, solve_ss = seed_seq.spawn(2)
    part_rngs = [np.random.default_rng(s) for s in part_ss.spawn(passes)]
    solve_rng = np.random.default_rng(solve_ss)
    for p in range(passes):
        cand = cand_fn(current, p)
        blocks = partition(inst, cand, tpb, part_rngs[p])
        for bi, block in enumerate(blocks):
            before = inst.schedule_cost(current)
            new, info = solve_block(inst, block, cand, current, cfg, solve_rng)
            after = inst.schedule_cost(new)
            if after < before - 1e-9 and inst.is_feasible(new):
                current = new
                totals['accepted'] += 1
            totals['blocks'] += 1
            for key in ('shots', 'training_evaluations', 'training_shots', 'refinement_evaluations'):
                totals[key] += int(info.get(key, 0) or 0)
            totals['runtime_s'] += info['runtime_s']
            max_qubits = max(max_qubits, int(info.get('qubits') or 0))
            if block_hook is not None:
                block_hook(p, bi, block, cand, info)
        history.append(inst.schedule_cost(current))
    assert inst.is_feasible(current)
    totals['max_qubits'] = max_qubits
    return current, history, totals
