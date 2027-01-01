"""T10 - ablation A0..A6 of the temporal channel pipeline (A7 = A6 + C3 compilation + REM is hardware-only, E2).

The ablation is ASSEMBLED from the C2 validation run (temporal_adaptive/results/full/windows.csv, 20
validation trajectories x 20 windows, [SIM-ID], shot-trained, non-circular) plus one new, deterministic
classical arm computed here (A0). No QAOA run is repeated and no number of C2 is changed.

Arms (rows):
  A0_keep  keep the previous operating assignment (no optimisation)                       [CLASS]
  A0_ls    incumbent: steepest-descent local search from the previous assignment (ms)     [CLASS]
  A1       standard ansatz, p = 0 (uniform sampling)                     = C2 policy p0 / standard
  A2       warm-start ansatz, p = 0 (product state at the incumbent)     = C2 policy p0 / warm
  A3       standard QAOA p=2 retrained every window                      = C2 always / standard
  A4       warm QAOA p=2 retrained every window                          = C2 always / warm
  A5       frozen transfer (train at window 0, reuse)                    = C2 frozen / both ansaetze
  A6       adaptive transfer gated by D(t)                               = C2 adaptive_D / both ansaetze
Metrics per arm (mean over trajectories of the per-trajectory window mean):
  q5_raw     per-shot P(within 5% of the window optimum), raw samples
  q5_local   same after the common one-flip local refinement of every sample
  best5_S    P(at least one of S shots within 5%) after refinement = 1-(1-q5_local)^S, S in {1,16,256}
             (exact for independent shots of the exact distribution). For the deterministic A0 arms this
             is the indicator of the single solution, independent of S.
  deadline, critical: expected deadline success (overall / critical links) of one raw shot
  evaluations, shots: on-line circuit evaluations and shots per trajectory (0 for A0/A1/A2).
The paired comparisons below are fixed in this file BEFORE reading the assembled table, but the C2 data
already existed: they are EXPLORATORY (not pre-registered); Wilcoxon signed-rank per trajectory (n = 20)
+ Holm over the whole list + bootstrap 95% CI.
Outputs: ablation/results/{ablation_arms.csv, ablation_per_trajectory.csv, ablation_tests.csv, manifest.json}
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'temporal_adaptive'))
import run_temporal_adaptive as TA  # noqa: E402

SRC = REPO / 'temporal_adaptive' / 'results' / 'full'
OUT = HERE / 'results'
S_LIST = (1, 16, 256)
MAP = [('A1', 'standard', 'p0'), ('A2', 'warm', 'p0'), ('A3', 'standard', 'always'), ('A4', 'warm', 'always'),
       ('A5', 'standard', 'frozen'), ('A5', 'warm', 'frozen'), ('A6', 'standard', 'adaptive_D'),
       ('A6', 'warm', 'adaptive_D')]
# (metric, arm_a/ansatz, arm_b/ansatz, question)
COMPARISONS = [
    ('best5_16', 'A1/standard', 'A0_ls/-', 'uniform sampling + local (16 shots) vs classical incumbent'),
    ('q5_raw', 'A2/warm', 'A1/standard', 'warm product state vs uniform, raw'),
    ('q5_local', 'A2/warm', 'A1/standard', 'warm product state vs uniform, after local'),
    ('q5_raw', 'A3/standard', 'A1/standard', 'standard QAOA vs its p=0, raw'),
    ('q5_local', 'A3/standard', 'A1/standard', 'standard QAOA vs its p=0, after local'),
    ('q5_raw', 'A4/warm', 'A2/warm', 'warm QAOA vs its p=0, raw'),
    ('q5_local', 'A4/warm', 'A2/warm', 'warm QAOA vs its p=0, after local'),
    ('q5_raw', 'A6/standard', 'A3/standard', 'adaptive transfer vs retrain, standard, raw'),
    ('q5_raw', 'A6/warm', 'A4/warm', 'adaptive transfer vs retrain, warm, raw'),
    ('best5_16', 'A6/warm', 'A0_ls/-', 'warm adaptive QAOA + local (16 shots) vs classical incumbent'),
    ('deadline', 'A6/warm', 'A0_ls/-', 'deadline success of one raw warm-QAOA shot vs incumbent'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classical_arms():
    rows = []
    for fam, seed in TA.seeds('validation'):
        for win in TA.build_windows(fam, seed):
            m, e, r, phys = win['model'], win['e'], win['refine'], win['phys']
            opt = float(e.min())
            good = e <= opt * TA.GAP + 1e-7 if opt >= 0 else e <= opt + abs(opt) * (TA.GAP - 1) + 1e-7
            unif = float(e.mean())
            x_keep = np.asarray(m.previous, int)
            x_ls, _ = TA.ch.local_search(m, x_keep)
            for arm, x in (('A0_keep', x_keep), ('A0_ls', np.asarray(x_ls, int))):
                idx = int((x << np.arange(len(x))).sum())
                assert np.isclose(e[idx], m.cost(x), atol=1e-9), 'bit-order mismatch'
                q5 = float(good[idx])
                q5l = float(good[r[idx]])
                row = dict(arm=arm, ansatz='-', seed=seed, family=fam, t=win['t'], q5_raw=q5, q5_local=q5l,
                           opt_raw=float(np.isclose(e[idx], opt, atol=1e-7)),
                           norm_energy=float((unif - e[idx]) / (unif - opt)) if unif > opt else 0.0,
                           deadline=float(phys['deadline_success'][idx]),
                           critical=float(phys['critical_deadline_success'][idx]), evaluations=0, shots=0)
                for s in S_LIST:
                    row[f'best5_{s}'] = q5l
                rows.append(row)
    return pd.DataFrame(rows)


def quantum_arms():
    w = pd.read_csv(SRC / 'windows.csv')
    w = w[w.kind == 'validation']
    rows = []
    for arm, ans, pol in MAP:
        d = w[(w.ansatz == ans) & (w.policy == pol)]
        assert len(d) == 400, (arm, ans, pol, len(d))
        for _, x in d.iterrows():
            row = dict(arm=arm, ansatz=ans, seed=int(x.seed), family=x.family, t=int(x.t), q5_raw=x.p_quality5,
                       q5_local=x.p_quality5_local, opt_raw=x.p_optimal, norm_energy=x.norm_energy,
                       deadline=x.deadline_success, critical=x.critical_success,
                       evaluations=int(x.evaluations), shots=int(x.shots))
            for s in S_LIST:
                row[f'best5_{s}'] = 1.0 - (1.0 - x.p_quality5_local) ** s
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    win = pd.concat([classical_arms(), quantum_arms()], ignore_index=True)
    metrics = ['q5_raw', 'q5_local'] + [f'best5_{s}' for s in S_LIST] + ['opt_raw', 'norm_energy', 'deadline',
                                                                          'critical']
    agg = {m: 'mean' for m in metrics}
    agg.update(evaluations='sum', shots='sum')
    traj = win.groupby(['arm', 'ansatz', 'seed', 'family']).agg(agg).reset_index()
    traj.to_csv(OUT / 'ablation_per_trajectory.csv', index=False)
    arms = traj.groupby(['arm', 'ansatz']).agg({**{m: 'mean' for m in metrics}, 'evaluations': 'mean',
                                                 'shots': 'mean', 'seed': 'count'}).rename(
        columns={'seed': 'trajectories'}).reset_index()
    arms.to_csv(OUT / 'ablation_arms.csv', index=False)

    tests = []
    for metric, a, b, question in COMPARISONS:
        (arm_a, ans_a), (arm_b, ans_b) = a.split('/'), b.split('/')
        xa = traj[(traj.arm == arm_a) & (traj.ansatz == ans_a)].set_index('seed')[metric]
        xb = traj[(traj.arm == arm_b) & (traj.ansatz == ans_b)].set_index('seed')[metric]
        d = (xa - xb.reindex(xa.index)).to_numpy()
        assert len(d) == 20 and not np.isnan(d).any()
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        lo, hi = TA.bootstrap_ci(d)
        tests.append(dict(metric=metric, a=a, b=b, question=question, n=len(d), mean_a=float(xa.mean()),
                          mean_b=float(xb.mean()), mean_diff=float(d.mean()), ci_low=lo, ci_high=hi,
                          wins=int((d > 0).sum()), losses=int((d < 0).sum()), p_wilcoxon=p))
    t = pd.DataFrame(tests)
    t['p_holm'] = TA.holm(t.p_wilcoxon.to_numpy())
    t.to_csv(OUT / 'ablation_tests.csv', index=False)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), label='[SIM-ID] + [CLASS]',
        source_windows=str((SRC / 'windows.csv').relative_to(REPO)), source_sha256=sha(SRC / 'windows.csv'),
        script_sha256=sha(__file__), comparisons='exploratory, fixed in code, Holm over all',
        trajectories=int(traj.seed.nunique())), indent=2), encoding='utf-8')
    pd.set_option('display.width', 220)
    print(arms.round(4).to_string(index=False))
    print(t[['metric', 'a', 'b', 'mean_a', 'mean_b', 'mean_diff', 'ci_low', 'ci_high', 'wins', 'losses',
             'p_holm']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
