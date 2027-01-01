"""EXP-01 core: drift indicators, evaluator, shot-based trainer, policies, pair (reuse-loss) study.

All QAOA training is non-circular (qaoa_core.train: COBYLA on 256-shot estimates; the optimizer never
sees the energy table). Evaluation [SIM-ID] uses the exact output distribution of the ideal
statevector at the angles each policy chooses.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np

import exp01_scenarios as S
from qaoa_core import CostOracle, SamplingBackend, TrainConfig, make_starts, train
from qaoa_core.metrics import evaluate_distribution
from qaoa_core.train import linear_ramp
from qaoa_core.variants import select_lr_delta

DEPTH = 2
SHOTS = 256
B_FULL = 120
B_PARTIAL = 20
GAP = 5.0
ANSATZ = ('standard', 'warm')
INDICATORS = ('frob', 'frob_scaled', 'linear', 'quadratic', 'structural', 'degradation', 'operational')
DRIFT20 = 0.20
POLICIES_DEV = ('always', 'frozen', 'periodic5', 'drift20pct', 'lr_qaoa', 'p0')
POLICIES_VAL_BASE = ('always', 'frozen', 'periodic5', 'drift20pct', 'partial', 'lr_qaoa', 'p0')


def stable_int(*parts) -> int:
    """Deterministic 63-bit integer from a tuple (never Python hash())."""
    h = hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).hexdigest()
    return int(h[:15], 16)


def mixer(ansatz):
    return 'warm' if ansatz == 'warm' else 'x'


# ----------------------------------------------------------------------------------------------
# Indicators: window t versus the reference window (QUBO at the last parameter update)
# ----------------------------------------------------------------------------------------------
def _rel(a, b):
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / nb) if nb > 1e-12 else float(np.linalg.norm(a - b) > 1e-12) * 1e6


def _signed_support(q, scale):
    iu = np.triu_indices(S.N)
    v = q[iu]
    keep = np.abs(v) > 1e-9 * max(scale, 1e-12)
    return {(int(i), int(j), int(np.sign(x))) for i, j, x, k in zip(iu[0], iu[1], v, keep) if k}


def indicators(wt, wr) -> dict:
    qt, qr = wt.q8, wr.q8
    iu = np.triu_indices(S.N, 1)
    st, sr = _signed_support(qt, wt.scale), _signed_support(qr, wr.scale)
    union = st | sr
    # degradation of the reference incumbent under the new QUBO (relative 1-flip local-search improvement)
    x = wt.index_of(wr.adopted)
    e = wt.energies
    xl = S.ls_index(e, wt.n, x)
    deg = float((e[x] - e[xl]) / max(abs(e[xl]), 1e-12))
    return {
        'frob': _rel(qt, qr),
        'frob_scaled': _rel(qt / wt.scale, qr / wr.scale),
        'linear': _rel(np.diag(qt), np.diag(qr)),
        'quadratic': _rel(qt[iu], qr[iu]),
        'structural': 1.0 - (len(st & sr) / len(union) if union else 1.0),
        'degradation': deg,
        'operational': float(np.sqrt(np.mean((wt.op - wr.op) ** 2))),
    }


# ----------------------------------------------------------------------------------------------
# Evaluation of a distribution [SIM-ID]
# ----------------------------------------------------------------------------------------------
class Evaluator:
    def __init__(self, problem_kind, windows):
        self.kind = problem_kind
        self.windows = windows
        self._sims = {}

    def backend(self, t, ansatz):
        key = (t, ansatz)
        if key not in self._sims:
            self._sims[key] = SamplingBackend(self.windows[t].problem, mixer=mixer(ansatz))
        return self._sims[key]

    def probs(self, t, ansatz, angles):
        be = self.backend(t, ansatz)
        if angles is None:
            psi = be._sim.initial_state()
        else:
            psi = be._sim.state(angles[0], angles[1])
        p = np.abs(psi) ** 2
        return p / p.sum()

    def pq5(self, t, ansatz, angles):
        """p_quality5 raw and after refinement (fast path used by the pair study)."""
        w = self.windows[t]
        p = self.probs(t, ansatz, angles)
        good = w.qmask & (w.energies <= w.e_opt + GAP / 100 * max(abs(w.e_opt), 1e-12) + 1e-7)
        return float(p[good].sum()), float(p[good[w.refine]].sum())

    def full(self, t, ansatz, angles, sample_seed):
        w = self.windows[t]
        p = self.probs(t, ansatz, angles)
        e = w.energies
        raw = evaluate_distribution(p, e, w.qmask, w.e_opt, None, budgets=(256,), gap_pct=GAP)
        loc = evaluate_distribution(p, e, w.qmask, w.e_opt, w.refine, budgets=(256,), gap_pct=GAP)
        unif = float(e.mean())
        out = dict(p_quality5=raw['p_5pct'], p_opt=raw['p_opt'], p_feasible=float(p[w.valid].sum()),
                   expected_energy=raw['expected_energy'],
                   norm_energy=float((unif - raw['expected_energy']) / (unif - w.e_opt)) if unif > w.e_opt + 1e-12 else 0.0,
                   exp_gap_feasible_pct=raw['expected_gap_feasible_pct'], bestof256_gap_pct=raw['bestof256_expected_gap_pct'],
                   p_quality5_loc=loc['p_5pct'], p_opt_loc=loc['p_opt'], p_feasible_loc=float(p[w.valid[w.refine]].sum()),
                   bestof256_gap_pct_loc=loc['bestof256_expected_gap_pct'])
        ops = w.ops
        r = w.refine
        if self.kind == 'channels':
            out.update(deadline=float(p @ ops['deadline_success']), deadline_loc=float(p @ ops['deadline_success'][r]),
                       critical=float(np.nansum(p * ops['critical_success'])) if np.isfinite(ops['critical_success']).any() else None,
                       sum_rate_mbps=float(p @ ops['sum_rate_mbps']))
        else:
            pf = float(p[w.valid].sum())
            out.update(deadline=float(p @ ops['deadline_rate']), deadline_loc=float(p @ ops['deadline_rate'][r]),
                       edge_fraction=float(p @ ops['edge_fraction']),
                       cost_given_feasible=float(p[w.valid] @ ops['true_cost'][w.valid] / pf) if pf > 1e-12 else None)
        # realised deployed decision: 256 shots, common refinement, best sample (timed)
        be = self.backend(t, ansatz)
        t0 = time.perf_counter()
        if angles is None:
            rng = np.random.default_rng(sample_seed)
            idx = rng.choice(len(p), size=SHOTS, p=p)
        else:
            counts = be.sample(angles[0], angles[1], SHOTS, seed=sample_seed)
            idx = np.repeat(np.fromiter(counts.keys(), int), np.fromiter(counts.values(), int))
        cand = r[idx]
        best = int(cand[np.argmin(e[cand])])
        out['sample_wall_s'] = time.perf_counter() - t0
        out['dec_gap_pct'] = float(100 * (e[best] - w.e_opt) / max(abs(w.e_opt), 1e-12))
        out['dec_within5'] = bool(w.qmask[best] and e[best] <= w.e_opt + GAP / 100 * abs(w.e_opt) + 1e-7)
        out['dec_feasible'] = bool(w.valid[best])
        out['dec_deadline'] = float((ops['deadline_success'] if self.kind == 'channels' else ops['deadline_rate'])[best])
        return out


def classical_rows(kind, windows):
    """[CLÁSS] references per window: exact enumeration, incumbent (A0), incumbent + 1-flip local search."""
    rows = []
    for w in windows:
        e = w.energies
        t0 = time.perf_counter()
        allc = w.problem.cost_of_indices(np.arange(len(e)))
        best = int(np.argmin(np.where(w.qmask, allc, np.inf)))
        t_exact = time.perf_counter() - t0
        inc = w.index_of(w.previous)
        t0 = time.perf_counter()
        ls = S.ls_index(e, w.n, inc)
        t_ls = time.perf_counter() - t0
        for name, idx, wall in (('exact', best, t_exact), ('incumbent', inc, 0.0), ('incumbent_ls', ls, t_ls)):
            dl = (w.ops['deadline_success'] if kind == 'channels' else w.ops['deadline_rate'])[idx]
            rows.append(dict(t=w.t, method=name, gap_pct=float(100 * (e[idx] - w.e_opt) / max(abs(w.e_opt), 1e-12)),
                             within5=bool(w.qmask[idx] and e[idx] <= w.e_opt + GAP / 100 * abs(w.e_opt) + 1e-7),
                             feasible=bool(w.valid[idx]), deadline=float(dl), wall_s=wall))
    return rows


# ----------------------------------------------------------------------------------------------
# LR-QAOA calibration on fixed DEV problems (deterministic; memoised per process)
# ----------------------------------------------------------------------------------------------
_LR_CACHE = {}


def lr_calibration(problem_kind, lrcfg, windows_per_traj):
    key = (problem_kind, json.dumps(lrcfg, sort_keys=True), windows_per_traj)
    if key in _LR_CACHE:
        return _LR_CACHE[key]
    probs = []
    for si, sc in enumerate(lrcfg['scenarios']):
        for k in range(lrcfg['traj_per_scenario']):
            fam = S.FAMILIES[(si + k) % len(S.FAMILIES)] if problem_kind == 'channels' else None
            seed = trajectory_seed(problem_kind, 'dev', sc, fam, k)
            wins, _ = S.build_trajectory(problem_kind, sc, seed, fam, windows=max(lrcfg['windows']) + 1)
            probs += [wins[t].problem for t in lrcfg['windows']]
    out = {}
    for a in ANSATZ:
        r = select_lr_delta(probs, DEPTH, seed=stable_int('lr', problem_kind, a), shots=SHOTS, mixer=mixer(a))
        out[a] = {k: r[k] for k in ('delta_gamma', 'delta_beta', 'score', 'evaluations', 'shots', 'wall_s')}
    out['n_problems'] = len(probs)
    _LR_CACHE[key] = out
    return out


def trajectory_seed(problem_kind, split, scenario, family, k):
    split_id = {'dev': 1, 'val': 2}[split]
    sidx = S.SCENARIO_INDEX[scenario]
    if problem_kind == 'channels':
        return 70_000_000 + 1_000_000 * split_id + 10_000 * sidx + 1_000 * S.FAMILIES.index(family) + k
    return 80_000_000 + 1_000_000 * split_id + 10_000 * sidx + k


# ----------------------------------------------------------------------------------------------
# Trainer (FULL results cached per (window, ansatz) and shared by every policy)
# ----------------------------------------------------------------------------------------------
class Trainer:
    def __init__(self, traj_seed, windows, lr):
        self.seed = traj_seed
        self.windows = windows
        self.lr = lr
        self.full_cache = {}

    def full(self, t, ansatz):
        key = (t, ansatz)
        if key not in self.full_cache:
            w = self.windows[t]
            s = stable_int('full', self.seed, t, ansatz)
            rng = np.random.default_rng(s)
            be = SamplingBackend(w.problem, mixer=mixer(ansatz))
            given = linear_ramp(DEPTH, self.lr[ansatz]['delta_gamma'], self.lr[ansatz]['delta_beta'])
            res = train(be, CostOracle(w.problem), TrainConfig(depth=DEPTH, shots=SHOTS, max_evaluations=B_FULL),
                        make_starts(['given', 'ramp', 'random'], DEPTH, rng, given=given), seed=s,
                        start_labels=['lr', 'ramp', 'random'])
            assert be.circuit_evaluations == res.evaluations
            self.full_cache[key] = (list(res.gammas), list(res.betas), res.evaluations, res.shots, res.wall_s)
        return self.full_cache[key]

    def partial(self, t, ansatz, angles):
        w = self.windows[t]
        s = stable_int('partial', self.seed, t, ansatz, np.round(np.r_[angles[0], angles[1]], 10).tolist())
        rng = np.random.default_rng(s)
        be = SamplingBackend(w.problem, mixer=mixer(ansatz))
        res = train(be, CostOracle(w.problem), TrainConfig(depth=DEPTH, shots=SHOTS, max_evaluations=B_PARTIAL),
                    make_starts(['given'], DEPTH, rng, given=angles), seed=s)
        return list(res.gammas), list(res.betas), res.evaluations, res.shots, res.wall_s


# ----------------------------------------------------------------------------------------------
# Policies
# ----------------------------------------------------------------------------------------------
def run_policy(windows, ansatz, policy, trainer, evaluator, lr, thresholds=None, indicator=None):
    rows = []
    angles, ref, last_full = None, None, None
    for w in windows:
        t = w.t
        ind_val = None
        evals = shots = 0
        wall = 0.0
        if policy == 'p0':
            g, action = None, 'p0'
        elif policy == 'lr_qaoa':
            g, action = tuple(map(list, linear_ramp(DEPTH, lr[ansatz]['delta_gamma'], lr[ansatz]['delta_beta']))), 'lr'
        else:
            if angles is None:
                action = 'full'
            elif policy == 'always':
                action = 'full'
            elif policy == 'frozen':
                action = 'reuse'
            elif policy == 'periodic5':
                action = 'full' if t - last_full >= 5 else 'reuse'
            elif policy == 'drift20pct':
                ind_val = indicators(w, windows[ref])['frob']
                action = 'full' if ind_val >= DRIFT20 else 'reuse'
            elif policy == 'partial':
                action = 'partial'
            elif policy.startswith('ta_'):
                ind_val = indicators(w, windows[ref])[indicator]
                tau1, tau2 = thresholds
                action = 'full' if ind_val >= tau2 else ('partial' if ind_val >= tau1 else 'reuse')
            else:
                raise ValueError(policy)
            if action == 'full':
                gg, bb, evals, shots, wall = trainer.full(t, ansatz)
                ref, last_full = t, t
            elif action == 'partial':
                gg, bb, evals, shots, wall = trainer.partial(t, ansatz, angles)
                ref = t
            else:
                gg, bb = angles
            angles = (gg, bb)
            g = angles
        m = evaluator.full(t, ansatz, g, stable_int('sample', trainer.seed, t, ansatz, policy))
        rows.append(dict(t=t, ansatz=ansatz, policy=policy, action=action, evaluations=int(evals), shots=int(shots),
                         decision_shots=SHOTS, train_wall_s=float(wall), decision_wall_s=float(wall) + m['sample_wall_s'],
                         ref=ref, indicator=indicator, indicator_value=ind_val,
                         gammas=None if g is None else [float(x) for x in g[0]],
                         betas=None if g is None else [float(x) for x in g[1]], **m))
    return rows


def pair_study(windows, trainer, evaluator):
    """All pairs s<t: indicators(Q_t vs Q_s) and p_quality5 at t of the angles fully trained at s
    (reuse) versus fully trained at t (retrain), per ansatz."""
    out = []
    for t in range(len(windows)):
        for s in range(t):
            row = dict(s=s, t=t, **indicators(windows[t], windows[s]))
            for a in ANSATZ:
                gs, bs = trainer.full(s, a)[:2]
                gt, bt = trainer.full(t, a)[:2]
                rr, rl = evaluator.pq5(t, a, (gs, bs))
                fr, fl = evaluator.pq5(t, a, (gt, bt))
                row.update({f'{a}_reuse': rr, f'{a}_retrain': fr, f'{a}_reuse_loc': rl, f'{a}_retrain_loc': fl})
            out.append(row)
    return out


def window_summary(kind, windows):
    out = []
    for w in windows:
        r = dict(w.info)
        r.update(t=w.t, n=w.n, scale=w.scale, e_opt=w.e_opt, feasible_exists=w.feasible_exists,
                 feasible_states=int(w.valid.sum()), quality_reference_states=int(w.qmask.sum()))
        if w.t:
            r.update({f'prev_{k}': v for k, v in indicators(w, windows[w.t - 1]).items()})
            r.update({f'w0_{k}': v for k, v in indicators(w, windows[0]).items()})
        out.append(r)
    return out
