"""EXP-01 / HPC-01 contract module: temporal adaptation of QAOA parameters in dynamic UAV networks.

Contract
  EXPERIMENT_ID = 'HPC-01'
  list_tasks(cfg) -> list[dict]          deterministic; one task = one trajectory (problem, scenario, seed)
  run_task(task, cfg) -> dict            pure, deterministic given (task, cfg); JSON-serialisable; writes nothing
  calibrate(dev_results, cfg) -> dict    pre-registered DEV-only rule (indicator + thresholds), deterministic
  analyze(results, cfg, out_dir) -> dict writes tables/, statistics/, figures/ under out_dir

Two stages (STAGES = ('dev', 'val')): 'dev' tasks never need a calibration; 'val' tasks need
cfg['calibration'] (the dict returned by calibrate on the dev results) or cfg['calibration_file'] (a path
RELATIVE to this folder, e.g. the frozen calibration of the standard run, used by the 'extended' HPC
profile, whose task list contains only 'val' tasks). Local driver: run_local.py.

Imports: only repo packages/modules listed in DEPENDS.txt, located relative to this file.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import exp01_scenarios as S  # noqa: E402
import exp01_core as C  # noqa: E402

EXPERIMENT_ID = 'HPC-01'
STAGES = ('dev', 'val')
CALIBRATION_SCENARIOS = ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6')
LOSS_LEVELS = (0.05, 0.10)        # partial-update level (half the NI margin) and full-retrain level (= NI margin)
NI_MARGIN_REL = 0.10
RULE = ('Per problem (channels / offloading), using DEV trajectories of S0-S6 only, pooled over scenarios (the policy '
        'never sees the scenario label). (1) Realised reuse loss of every pair s<t of windows of a trajectory: '
        'L = [p_quality5_t(angles fully trained at t) - p_quality5_t(angles fully trained at s)] / M_a, with M_a the mean '
        'over DEV trajectories of the always-retrain p_quality5 of ansatz a. (2) Indicator choice: the candidate '
        f'indicator {list(C.INDICATORS)} with the largest Spearman correlation between I(Q_t, Q_s) and L, pooled over '
        'both ansatze; ties -> earlier in that list; if no correlation is > 0 -> frob (the C2 indicator). '
        '(3) Thresholds per ansatz and indicator: increasing isotonic regression of L on I (equal I values pooled); '
        f'tau1 = smallest I whose fitted loss >= {LOSS_LEVELS[0]} (half the 10% non-inferiority margin) -> partial '
        f'update; tau2 = smallest I whose fitted loss >= {LOSS_LEVELS[1]} (the margin) -> full retrain; a level never '
        'reached gives tau = infinity. Policy at window t: I(Q_t, Q_ref) with ref = window of the last parameter update; '
        'I >= tau2 -> full, tau1 <= I < tau2 -> partial (20 evaluations from the current angles), else reuse.')


# ----------------------------------------------------------------------------------------------
def _families(group, problem):
    return group.get('families', S.FAMILIES) if problem == 'channels' else [None]


def list_tasks(cfg: dict) -> list:
    tasks = []
    for group in cfg['task_groups']:
        if group['stage'] not in cfg.get('stages', STAGES):
            continue
        for problem in cfg['problems']:
            for sc in group['scenarios']:
                for fam in _families(group, problem):
                    for k in group['k'][problem]:
                        seed = C.trajectory_seed(problem, group['split'], sc, fam, k)
                        tid = f"{group['stage']}__{problem}__{sc}__{fam or 'off'}__{group['split']}{k:03d}__{seed}"
                        tasks.append(dict(task_id=tid, stage=group['stage'], role=group['role'], problem=problem,
                                          scenario=sc, family=fam, split=group['split'], k=int(k), seed=int(seed),
                                          windows=int(cfg['windows'])))
    ids = [t['task_id'] for t in tasks]
    assert len(ids) == len(set(ids)), 'duplicate task ids'
    return tasks


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    return x


def _tau(v):
    return math.inf if v is None else float(v)


def columnar(rows):
    """list of dicts -> {column: [values]} (union of keys, missing -> None); compact JSON / memory."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return {k: [r.get(k) for r in rows] for k in keys}


def table(col):
    """{column: [values]} -> list of row dicts."""
    keys = list(col)
    n = len(col[keys[0]]) if keys else 0
    return [{k: col[k][i] for k in keys} for i in range(n)]


def load_calibration(cfg):
    if cfg.get('calibration') is not None:
        return cfg['calibration']
    if cfg.get('calibration_file'):
        return json.loads((HERE / cfg['calibration_file']).read_text(encoding='utf-8'))
    raise RuntimeError('val tasks need cfg["calibration"] (from calibrate) or cfg["calibration_file"]')


def code_sha256():
    out = {}
    for name in ('exp01_scenarios.py', 'exp01_core.py', 'hpc_module.py'):
        out[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    return out


def run_task(task: dict, cfg: dict) -> dict:
    t_start = time.perf_counter()
    kind = task['problem']
    wins, meta = S.build_trajectory(kind, task['scenario'], task['seed'], task.get('family'), windows=task['windows'])
    lr = C.lr_calibration(kind, cfg['lr_calibration'], task['windows'])
    trainer = C.Trainer(task['seed'], wins, lr)
    ev = C.Evaluator(kind, wins)
    rows = []
    policies = C.POLICIES_DEV if task['stage'] == 'dev' else C.POLICIES_VAL_BASE
    for a in C.ANSATZ:
        for pol in policies:
            rows += C.run_policy(wins, a, pol, trainer, ev, lr)
    cal_sha = None
    if task['stage'] == 'val':
        cal = load_calibration(cfg)
        cal_sha = cal.get('sha256')
        cp = cal['problems'][kind]
        inds = list(C.INDICATORS) if cfg.get('ta_variants', 'all') == 'all' else sorted({cp['chosen_indicator'], 'frob'})
        for a in C.ANSATZ:
            for ind in inds:
                tau = [_tau(v) for v in cp['thresholds'][a][ind]]
                rows += C.run_policy(wins, a, f'ta_{ind}', trainer, ev, lr, thresholds=tau, indicator=ind)
    pairs = C.pair_study(wins, trainer, ev)
    classical = C.classical_rows(kind, wins)
    winfo = C.window_summary(kind, wins)
    return _clean(dict(task_id=task['task_id'], experiment_id=EXPERIMENT_ID, complete=True, task=task,
                       label='[SIM-ID] ideal statevector; shot-based (256-shot) non-circular training; [CLÁSS] references',
                       format='columnar: rows/pairs/classical/windows are {column: [values]}',
                       rows=columnar(rows), pairs=columnar(pairs), classical=columnar(classical), windows=columnar(winfo),
                       events=meta['events'],
                       lr={a: lr[a] for a in C.ANSATZ}, lr_problems=lr['n_problems'], calibration_sha256=cal_sha,
                       code_sha256=code_sha256(), wall_s=time.perf_counter() - t_start,
                       budgets=dict(depth=C.DEPTH, shots=C.SHOTS, full=C.B_FULL, partial=C.B_PARTIAL)))


# ----------------------------------------------------------------------------------------------
def _traj_mean(results, kind, ansatz, policy, metric='p_quality5'):
    vals = []
    for r in results:
        R = r['rows']
        x = [v for a, p, v in zip(R['ansatz'], R['policy'], R[metric]) if a == ansatz and p == policy]
        if x:
            vals.append(float(np.mean(x)))
    return float(np.mean(vals))


def iso_thresholds(x, y, levels=LOSS_LEVELS):
    from scipy.optimize import isotonic_regression
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    ux, inv = np.unique(x, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    mean = np.bincount(inv, y) / cnt
    fit = isotonic_regression(mean, weights=cnt, increasing=True).x
    taus = []
    for m in levels:
        idx = np.flatnonzero(fit >= m - 1e-12)
        taus.append(float(ux[idx[0]]) if len(idx) else math.inf)
    return taus, ux, fit


def calibrate(dev_results: list, cfg: dict) -> dict:
    from scipy.stats import spearmanr
    scen = tuple(cfg.get('calibration_scenarios', CALIBRATION_SCENARIOS))
    out = dict(experiment_id=EXPERIMENT_ID, rule=RULE, loss_levels=list(LOSS_LEVELS), calibration_scenarios=list(scen),
               problems={})
    for kind in cfg['problems']:
        res = [r for r in dev_results if r['task']['problem'] == kind and r['task']['stage'] == 'dev'
               and r['task']['scenario'] in scen]
        res = sorted(res, key=lambda r: r['task']['task_id'])
        if not res:
            continue
        m_a = {a: _traj_mean(res, kind, a, 'always') for a in C.ANSATZ}
        X = {ind: [] for ind in C.INDICATORS}
        L = {a: [] for a in C.ANSATZ}
        for r in res:
            P = r['pairs']
            for ind in C.INDICATORS:
                X[ind] += [np.nan if v is None else v for v in P[ind]]
            for a in C.ANSATZ:
                L[a] += [(fr - ru) / m_a[a] for fr, ru in zip(P[f'{a}_retrain'], P[f'{a}_reuse'])]
        rho = {}
        for ind in C.INDICATORS:
            x = np.r_[X[ind], X[ind]]
            y = np.r_[L['standard'], L['warm']]
            ok = np.isfinite(x) & np.isfinite(y)
            r_ = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 2 and np.ptp(x[ok]) > 0 else float('nan')
            rho[ind] = float(r_) if np.isfinite(r_) else None
        valid = [(rho[i], -k) for k, i in enumerate(C.INDICATORS) if rho[i] is not None]
        best = max(valid) if valid else None
        chosen = C.INDICATORS[-best[1]] if best is not None and best[0] > 0 else 'frob'
        thr = {}
        for a in C.ANSATZ:
            thr[a] = {}
            for ind in C.INDICATORS:
                taus, _, _ = iso_thresholds(X[ind], L[a])
                thr[a][ind] = [None if not math.isfinite(v) else v for v in taus]
        lr0 = res[0]['lr']
        out['problems'][kind] = dict(chosen_indicator=chosen, spearman=rho, thresholds=thr, always_mean_p_quality5=m_a,
                                     n_trajectories=len(res), n_pairs=len(X['frob']), lr=lr0,
                                     dev_task_ids=[r['task']['task_id'] for r in res])
    out['sha256'] = hashlib.sha256(json.dumps(_clean(out), sort_keys=True).encode()).hexdigest()
    return _clean(out)


def analyze(results: list, cfg: dict, out_dir: str) -> dict:
    import exp01_analysis
    return exp01_analysis.analyze(results, cfg, out_dir)
