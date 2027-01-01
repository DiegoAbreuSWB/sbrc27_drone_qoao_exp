"""C2 / task T07 - temporal adaptive transfer of QAOA parameters guided by QUBO drift D(t).

Question: along a trajectory of channel-reconfiguration windows (8 links, 20 windows), can a policy
that decides per window between REUSE (0 circuit evaluations), PARTIAL update (few shot-based
iterations from the previous angles) and FULL retraining - driven by the normalised QUBO drift
    D(t) = ||Q(t) - Q(ref)||_F / (||Q(ref)||_F + eps),   ref = window of the last angle update,
keep the quality of always-retraining with far fewer circuit evaluations?

Design (pre-registered in preregistration.json, written by --prereg before any validation run):
  * trajectories: effectiveness_study/channels.py::long_trajectory (4 geometries); CALIBRATION seeds
    9250000 + 1000*f + k and VALIDATION seeds 9200000 + 1000*f + k (k = 0..4; the validation set is
    the trajectory set of the existing temporal study). Thresholds and transferred angles are fitted
    on calibration trajectories only (no temporal leakage into validation).
  * the network state evolves identically for every policy: the operating assignment of window t+1
    is the classical "previous + local search" solution, as in the existing study, so all policies
    see the same QUBO sequence (paired comparisons).
  * QAOA p=2, standard (|+>, X mixer) and warm-start (product state at the operating assignment,
    eps=0.1); training only from shot estimates (qaoa_core.train: COBYLA, 256 shots per circuit
    evaluation; the optimizer never sees the energy table). FULL = 120 evaluations from the
    {ramp, random} starts (one cached result per window/ansatz shared by every policy that retrains
    fully, to avoid optimizer-seed confounding); PARTIAL = 20 evaluations from the previous angles.
  * policies: always, frozen, periodic5, drift20pct (existing rule on pair weights), partial,
    adaptive_D (proposed), transfer_median (median of calibration full-trained angles, 0 evaluations),
    lr_qaoa (linear ramp, Delta selected on calibration windows, 0 evaluations), p0 (no evolution).
  * evaluation [SIM-ID]: exact output distribution at the chosen angles; per-shot P(within 5% of the
    window optimum) raw (PRIMARY), P(optimal), the same after the common local refinement, expected
    normalised energy, expected deadline success (overall / critical); circuit evaluations and shots.
Outputs: temporal_adaptive/results/<run>/{windows.csv, calibration_grid.csv, thresholds.json,
summary_by_policy.csv, tests.csv, manifest.json}.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'effectiveness_study'))

from campaign import ch  # noqa: E402
from channels import long_trajectory  # noqa: E402
from qaoa_core import CostOracle, Problem, SamplingBackend, TrainConfig, make_starts, train  # noqa: E402
from qaoa_core.variants import select_lr_delta, transfer_median  # noqa: E402
from qaoa_core.train import linear_ramp  # noqa: E402

DEPTH = 2
SHOTS = 256
B_FULL = 120
B_PARTIAL = 20
GAP = 1.05
MARGIN_REL = 0.10        # non-inferiority margin: 10% of the always-retrain mean of the primary metric (per ansatz)
WINDOWS = 20
ANSATZ = ('standard', 'warm')
POLICIES = ['always', 'frozen', 'periodic5', 'drift20pct', 'partial', 'adaptive_D', 'transfer_median', 'lr_qaoa', 'p0']
QUANTILES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def seeds(kind):
    base = 9250000 if kind == 'calibration' else 9200000
    return [(fam, base + fi * 1000 + k) for fi, fam in enumerate(ch.FAMILIES) for k in range(5)]


def qmatrix(prob):
    n = prob.n
    q = np.diag(prob.linear.astype(float))
    for (i, j), v in prob.quadratic.items():
        q[i, j] += v / 2
        q[j, i] += v / 2
    return q


def drift(q_now, q_ref):
    return float(np.linalg.norm(q_now - q_ref) / (np.linalg.norm(q_ref) + 1e-12))


def build_windows(fam, seed):
    """Deterministic QUBO sequence of one trajectory (independent of the policies)."""
    data = long_trajectory(fam, seed)
    previous = np.arange(8) % 2
    out = []
    for t in range(WINDOWS):
        current = dict(data, shadow_db=data['shadow_snapshots'][t])
        m = ch.build_model(current, t, previous)
        e = ch.all_energies(m)
        prob = Problem.from_model(m, name=f'{fam}_{seed}_t{t}')
        assert np.allclose(prob.energies(), e, atol=1e-9), 'bit-order mismatch between qaoa_core and model'
        phys = ch.physical_arrays(current, t, m)
        out.append(dict(t=t, model=m, prob=prob, e=e, refine=ch.local_refinement_map(e, 8), phys=phys,
                        q=qmatrix(prob), weights=m.weights.copy()))
        previous, _ = ch.local_search(m, previous)
        previous = previous.copy()
    return out


def evaluate(win, ansatz, gammas, betas):
    prob, e = win['prob'], win['e']
    backend = SamplingBackend(prob, mixer='warm' if ansatz == 'warm' else 'x')
    if gammas is None:     # p = 0: no evolution
        p = np.abs(backend._sim.initial_state()) ** 2
    else:
        p = np.abs(backend._sim.state(gammas, betas)) ** 2
    p = p / p.sum()
    opt = float(e.min())
    good = e <= opt * GAP + 1e-7 if opt >= 0 else e <= opt + abs(opt) * (GAP - 1) + 1e-7
    is_opt = np.isclose(e, opt, atol=1e-7)
    r = win['refine']
    unif = float(e.mean())
    return dict(p_quality5=float(p[good].sum()), p_optimal=float(p[is_opt].sum()),
                p_quality5_local=float(p[good[r]].sum()), p_optimal_local=float(p[is_opt[r]].sum()),
                norm_energy=float((unif - p @ e) / (unif - opt)) if unif > opt else 0.0,
                deadline_success=float(p @ win['phys']['deadline_success']),
                critical_success=float(p @ win['phys']['critical_deadline_success']))


class Trainer:
    """Shot-based training with deterministic seeds; FULL results cached per (window, ansatz)."""

    def __init__(self, seed, lr=None):
        self.seed = seed
        self.lr = lr            # calibrated LR-QAOA schedules (per ansatz), used as one FULL-training start
        self.full_cache = {}

    def full(self, win, ansatz):
        key = (win['t'], ansatz)
        if key not in self.full_cache:
            s = self.seed * 100 + win['t'] * 2 + (ansatz == 'warm')
            rng = np.random.default_rng(s)
            backend = SamplingBackend(win['prob'], mixer='warm' if ansatz == 'warm' else 'x')
            given = linear_ramp(DEPTH, self.lr[ansatz]['delta_gamma'], self.lr[ansatz]['delta_beta'])
            res = train(backend, CostOracle(win['prob']), TrainConfig(depth=DEPTH, shots=SHOTS, max_evaluations=B_FULL),
                        make_starts(['given', 'ramp', 'random'], DEPTH, rng, given=given), seed=s)
            self.full_cache[key] = (res.gammas, res.betas, res.evaluations, res.shots, res.wall_s)
        return self.full_cache[key]

    def partial(self, win, ansatz, angles, policy):
        s = self.seed * 100 + win['t'] * 2 + (ansatz == 'warm') + 7919 * (hash_name(policy) % 1000)
        rng = np.random.default_rng(s)
        backend = SamplingBackend(win['prob'], mixer='warm' if ansatz == 'warm' else 'x')
        res = train(backend, CostOracle(win['prob']), TrainConfig(depth=DEPTH, shots=SHOTS, max_evaluations=B_PARTIAL),
                    make_starts(['given'], DEPTH, rng, given=angles), seed=s)
        return res.gammas, res.betas, res.evaluations, res.shots, res.wall_s


def hash_name(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)   # deterministic (never Python hash())


def run_policy(windows, ansatz, policy, trainer, tau=None, median_angles=None, lr=None):
    rows, angles, ref_q, ref_w, last_t = [], None, None, None, None
    for win in windows:
        t = win['t']
        d_prev = drift(win['q'], windows[t - 1]['q']) if t else 0.0
        d_ref = drift(win['q'], ref_q) if ref_q is not None else np.inf
        action, evals, shots, wall = 'none', 0, 0, 0.0
        if policy == 'p0':
            g = b = None
            action = 'p0'
        elif policy == 'transfer_median':
            g, b = median_angles[ansatz]
            action = 'transfer'
        elif policy == 'lr_qaoa':
            g, b = linear_ramp(DEPTH, lr[ansatz]['delta_gamma'], lr[ansatz]['delta_beta'])
            action = 'lr'
        else:
            if angles is None:
                full = True
            elif policy == 'always':
                full = True
            elif policy == 'frozen':
                full = False
            elif policy == 'periodic5':
                full = (t - last_t) >= 5
            elif policy == 'drift20pct':
                full = float(np.linalg.norm(win['weights'] - ref_w) / max(np.linalg.norm(ref_w), 1e-12)) >= 0.2
            elif policy == 'partial':
                full = False
            elif policy == 'adaptive_D':
                full = d_ref >= tau[1]
            else:
                raise ValueError(policy)
            if full:
                g, b, evals, shots, wall = trainer.full(win, ansatz)
                action, ref_q, ref_w, last_t = 'full', win['q'], win['weights'], t
            elif policy == 'partial' or (policy == 'adaptive_D' and d_ref >= tau[0]):
                g, b, evals, shots, wall = trainer.partial(win, ansatz, angles, policy)
                action, ref_q, ref_w = 'partial', win['q'], win['weights']
            else:
                g, b = angles
                action = 'reuse'
            angles = (g, b)
        rows.append(dict(t=t, ansatz=ansatz, policy=policy, action=action, evaluations=evals, shots=shots,
                         train_wall_s=wall, drift_prev=d_prev, drift_ref=None if not np.isfinite(d_ref) else d_ref,
                         gammas=None if g is None else list(map(float, g)), betas=None if b is None else list(map(float, b)),
                         **evaluate(win, ansatz, g, b)))
    return rows


def trajectory_job(job):
    kind, fam, seed, tau_grid, tau, median_angles, lr, policies = job
    windows = build_windows(fam, seed)
    trainer = Trainer(seed, lr)
    rows = []
    for ansatz in ANSATZ:
        for policy in policies:
            if policy == 'adaptive_D' and tau_grid is not None:
                for tg in tau_grid:
                    for r in run_policy(windows, ansatz, policy, trainer, tau=tg):
                        rows.append(dict(r, tau1=tg[0], tau2=tg[1]))
            else:
                for r in run_policy(windows, ansatz, policy, trainer, tau=tau, median_angles=median_angles, lr=lr):
                    rows.append(dict(r, tau1=None if tau is None else tau[0], tau2=None if tau is None else tau[1]))
    for r in rows:
        r.update(kind=kind, family=fam, seed=seed)
    drifts = [dict(kind=kind, family=fam, seed=seed, t=w['t'], drift_prev=drift(w['q'], windows[w['t'] - 1]['q']) if w['t'] else None)
              for w in windows]
    return rows, drifts


def pool_map(jobs, workers):
    out = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, res in enumerate(pool.map(trajectory_job, jobs), 1):
            out.append(res)
            print(f'  trajectory {k}/{len(jobs)} done', flush=True)
    return out


def bootstrap_ci(x, reps=10000, seed=20261214):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = rng.choice(x, size=(reps, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prereg(out):
    doc = dict(
        task='T07 / C2 temporal adaptive parameter transfer', frozen_utc=datetime.now(timezone.utc).isoformat(),
        primary_endpoint='per-shot P(within 5% of the window optimum), raw distribution (no refinement), mean over the 20 '
                         'windows of each VALIDATION trajectory; unit = trajectory (n=20), per ansatz',
        hypotheses={
            'H1_noninferiority': f'[HIP] adaptive_D is non-inferior to always-retrain on the primary endpoint with margin '
                                 f'{MARGIN_REL:.0%} of the always mean (lower bound of the bootstrap 95% CI of '
                                 'mean(adaptive - always) > -margin), per ansatz',
            'H6_training_free': '[HIP] secondary: the training-free LR-QAOA schedule calibrated on past trajectories is non-inferior '
                                'to always-retrain at zero circuit evaluations (same margin; reported, not used to pick tau)',
            'H2_efficiency': '[HIP] adaptive_D uses fewer circuit evaluations than always-retrain on every validation trajectory',
            'H3_vs_drift20': '[HIP] adaptive_D reaches equal or higher primary quality than drift20pct at lower or equal evaluations',
            'H4_quantum_value': '[HIP] adaptive_D beats the p0 control (no evolution) on the primary endpoint (paired Wilcoxon, Holm)',
            'H5_after_refinement': 'Reported descriptively: after the common local refinement all policies may tie (as in the audit).'},
        design_note='Before freezing, a smoke run on CALIBRATION trajectories only (seeds 9250000-9251004) showed shot-trained '
                    'COBYLA below the LR schedule; the FULL-training starts were therefore set to {LR schedule, ramp, random} '
                    'and the margin made relative. No validation trajectory had been simulated.',
        threshold_rule=f'(tau1, tau2) from quantile grid {QUANTILES} of the calibration drift distribution; choose the pair '
                       f'minimising total evaluations subject to mean relative primary loss vs always <= {MARGIN_REL} on CALIBRATION '
                       'trajectories (both ansatze pooled); ties -> higher quality; if none satisfies, the pair with the highest quality',
        budgets=dict(depth=DEPTH, shots=SHOTS, full_evaluations=B_FULL, partial_evaluations=B_PARTIAL),
        multiple_comparisons='Holm within each ansatz over the pre-specified comparisons '
                             '(adaptive vs always, frozen, periodic5, drift20pct, partial, transfer_median, lr_qaoa, p0)',
        code_sha256={'run_temporal_adaptive.py': sha(__file__)},
        trajectories=dict(calibration=seeds('calibration'), validation=seeds('validation')))
    (out / 'preregistration.json').write_text(json.dumps(doc, indent=1), encoding='utf-8')
    print('preregistration written', doc['frozen_utc'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prereg', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='4 calibration trajectories only (2 as stand-in validation), coarse grid')
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args()
    out = HERE / 'results' / ('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    if args.prereg:
        prereg(HERE)
        return
    if not args.smoke and not (HERE / 'preregistration.json').exists():
        raise SystemExit('write preregistration.json first (--prereg)')
    started = datetime.now(timezone.utc)
    cal, val = seeds('calibration'), seeds('validation')
    if args.smoke:   # smoke never touches VALIDATION trajectories (no peeking before the frozen preregistration)
        cal, val = cal[:2], cal[2:4]

    # ---- calibration 1: LR delta (training-free schedule, also a FULL-training start), drift
    #      distribution and full-trained angles (median transfer) --------------------------------
    lr = {}
    lr_windows = [w for f, s in cal[:4] for w in build_windows(f, s)[::5]]
    for a in ANSATZ:
        lr[a] = select_lr_delta([w['prob'] for w in lr_windows], DEPTH, seed=9250001 + (a == 'warm'), shots=SHOTS,
                                mixer='warm' if a == 'warm' else 'x')
    print('calibration: base policies', flush=True)
    base = pool_map([('calibration', f, s, None, None, None, lr, ['always', 'p0']) for f, s in cal], args.workers)
    cal_rows = pd.DataFrame([r for rows, _ in base for r in rows])
    cal_drift = pd.DataFrame([d for _, ds in base for d in ds]).dropna()
    median_angles = {}
    for a in ANSATZ:
        full = cal_rows[(cal_rows.policy == 'always') & (cal_rows.ansatz == a)]
        median_angles[a] = tuple(np.median(np.array(full[c].tolist()), axis=0).tolist() for c in ('gammas', 'betas'))
    qs = np.quantile(cal_drift.drift_prev.values, [min(q, 1.0) for q in QUANTILES])
    qs[-1] = np.inf
    grid = [(float(qs[i]), float(qs[j])) for i in range(len(qs)) for j in range(i, len(qs))]
    if args.smoke:
        grid = grid[::7]
    print(f'calibration: adaptive grid ({len(grid)} pairs)', flush=True)
    adapt = pool_map([('calibration', f, s, grid, None, None, lr, ['adaptive_D']) for f, s in cal], args.workers)
    ad = pd.DataFrame([r for rows, _ in adapt for r in rows])
    always = cal_rows[cal_rows.policy == 'always'].groupby(['seed', 'ansatz']).p_quality5.mean()
    g = ad.groupby(['tau1', 'tau2', 'seed', 'ansatz']).agg(q=('p_quality5', 'mean'), ev=('evaluations', 'sum')).reset_index()
    always_mean = cal_rows[cal_rows.policy == 'always'].groupby('ansatz').p_quality5.mean()
    g['rel_loss'] = g.apply(lambda r: (always.loc[(r.seed, r.ansatz)] - r.q) / always_mean.loc[r.ansatz], axis=1)
    cg = g.groupby(['tau1', 'tau2']).agg(mean_rel_loss=('rel_loss', 'mean'), total_evaluations=('ev', 'sum'),
                                         mean_quality=('q', 'mean')).reset_index()
    cg.to_csv(out / 'calibration_grid.csv', index=False)
    ok = cg[cg.mean_rel_loss <= MARGIN_REL]
    pick = (ok.sort_values(['total_evaluations', 'mean_quality'], ascending=[True, False]).iloc[0] if len(ok)
            else cg.sort_values('mean_quality', ascending=False).iloc[0])
    tau = (float(pick.tau1), float(pick.tau2))
    json.dump(dict(tau1=tau[0], tau2=tau[1], calibration_mean_rel_loss=float(pick.mean_rel_loss),
                   calibration_total_evaluations=int(pick.total_evaluations), satisfied_margin=bool(len(ok)),
                   drift_quantiles=dict(zip(map(str, QUANTILES), map(float, qs))), median_angles=median_angles,
                   lr_delta={a: {k: lr[a][k] for k in ('delta_gamma', 'delta_beta', 'evaluations', 'shots')} for a in ANSATZ},
                   calibration_cost=dict(always_evaluations=int(cal_rows[cal_rows.policy == 'always'].evaluations.sum()),
                                         lr_evaluations=int(sum(lr[a]['evaluations'] for a in ANSATZ)))),
              open(out / 'thresholds.json', 'w'), indent=1, default=float)
    print('thresholds', tau, flush=True)

    # ---- validation -----------------------------------------------------------------------------
    print('validation', flush=True)
    res = pool_map([('validation', f, s, None, tau, median_angles, lr, POLICIES) for f, s in val], args.workers)
    rows = pd.DataFrame([r for rs, _ in res for r in rs])
    rows.to_csv(out / 'windows.csv', index=False)
    per = rows.groupby(['ansatz', 'policy', 'seed', 'family']).agg(
        p_quality5=('p_quality5', 'mean'), p_optimal=('p_optimal', 'mean'), p_quality5_local=('p_quality5_local', 'mean'),
        p_optimal_local=('p_optimal_local', 'mean'), norm_energy=('norm_energy', 'mean'),
        deadline_success=('deadline_success', 'mean'), critical_success=('critical_success', 'mean'),
        evaluations=('evaluations', 'sum'), shots=('shots', 'sum'), train_wall_s=('train_wall_s', 'sum'),
        full=('action', lambda s: int((s == 'full').sum())), partial=('action', lambda s: int((s == 'partial').sum())),
        reuse=('action', lambda s: int((s == 'reuse').sum()))).reset_index()
    per.to_csv(out / 'per_trajectory.csv', index=False)
    summ = per.groupby(['ansatz', 'policy']).agg(
        trajectories=('seed', 'count'), **{f'{c}_mean': (c, 'mean') for c in
                                           ['p_quality5', 'p_optimal', 'p_quality5_local', 'p_optimal_local', 'norm_energy',
                                            'deadline_success', 'critical_success', 'evaluations', 'shots', 'full', 'partial', 'reuse']}).reset_index()
    summ.to_csv(out / 'summary_by_policy.csv', index=False)
    from scipy.stats import wilcoxon
    tests = []
    for a in ANSATZ:
        A = per[(per.ansatz == a)].pivot(index='seed', columns='policy')
        margin = MARGIN_REL * float(A['p_quality5']['always'].mean())
        block = []
        for other in [p for p in POLICIES if p != 'adaptive_D']:
            for metric in ['p_quality5', 'p_quality5_local', 'evaluations']:
                d = (A[metric]['adaptive_D'] - A[metric][other]).values
                lo, hi = bootstrap_ci(d)
                pv = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                block.append(dict(ansatz=a, comparison=f'adaptive_D - {other}', metric=metric, n=len(d),
                                  mean_diff=float(d.mean()), ci_low=lo, ci_high=hi, median_diff=float(np.median(d)),
                                  wins=int((d > 0).sum()), losses=int((d < 0).sum()), p_wilcoxon=pv,
                                  noninferior_margin=margin if (other == 'always' and metric == 'p_quality5') else None,
                                  noninferior=bool(lo > -margin) if (other == 'always' and metric == 'p_quality5') else None))
        for metric in ['p_quality5', 'p_quality5_local', 'evaluations']:
            sub = [x for x in block if x['metric'] == metric]
            for x, h in zip(sub, holm([x['p_wilcoxon'] for x in sub])):
                x['p_holm'] = float(h)
        tests += block
    pd.DataFrame(tests).to_csv(out / 'tests.csv', index=False)
    import qaoa_core
    json.dump(dict(script='run_temporal_adaptive.py', source_sha256=sha(__file__), args=vars(args),
                   started_utc=started.isoformat(), finished_utc=datetime.now(timezone.utc).isoformat(),
                   preregistration_sha256=sha(HERE / 'preregistration.json') if (HERE / 'preregistration.json').exists() else None,
                   qaoa_core_version=qaoa_core.__version__, python=platform.python_version(),
                   calibration_trajectories=cal, validation_trajectories=val, tau=tau,
                   note='[SIM-ID] ideal simulation; shot-based training; no hardware'),
              open(out / 'manifest.json', 'w'), indent=1)
    print(summ.to_string())


if __name__ == '__main__':
    main()
