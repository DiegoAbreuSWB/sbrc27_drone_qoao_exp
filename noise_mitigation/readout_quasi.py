"""Phase 10: readout-error mitigation (REM) of the round-1 hardware counts, extended.  [HW + post-processing]

Extends nisq_analysis/readout_mitigation.py (imported, unchanged) with:
  * quasi_full : tensored inverse WITHOUT projection -> quasi-probability vector (may have
                 negative entries). For uncorrelated per-qubit readout this is the exact
                 inverse that M3 approximates; the 'mthree' package is NOT installed, so M3
                 itself was not run.
  * quasi_m3   : our M3-style implementation (nation2021m3): assignment matrix restricted to
                 the observed bitstrings, columns renormalized within that subspace, solved
                 directly (no Hamming truncation, n <= 8).
  * proj       : the existing tensored inverse + Euclidean simplex projection (reproduced and
                 checked against nisq_analysis/results/rem_per_circuit.csv).
Calibration age: S5 readout (2026-11-08 04:53 -03, ~27 h before execution) versus S3 readout
(2026-11-06 22:20 -03, ~57 h before); S3 and S5 differ only in readout (audit A7/F8).
A mitigated vector is an ESTIMATE, never 'shots'. Per-circuit uncertainty: multinomial bootstrap
of the 1024 counts (B resamples).

Usage: python readout_quasi.py [--smoke] [--boot 200]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as K  # noqa: E402
import readout_mitigation as RM  # noqa: E402  (nisq_analysis, read-only)

CALS = {'S5': 'readout calibration ~27 h before execution', 'S3': 'readout calibration ~57 h before execution'}
SEED = 9740000


def confusion(phys, cal):
    return [np.array([[1 - cal.p01[q], cal.p10[q]], [cal.p01[q], 1 - cal.p10[q]]]) for q in phys]


def tensored_apply(p, mats):
    n = len(mats)
    t = np.asarray(p, float).reshape((2,) * n)
    for k, a in enumerate(mats):
        t = np.moveaxis(np.tensordot(a, t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    return t.reshape(-1)


def quasi_full(p, mats_inv):
    return tensored_apply(p, mats_inv)


def quasi_m3(p, mats):
    """M3-style: solve A_S x = p_S on the observed subspace S with column-renormalized A_S."""
    n = len(mats)
    S = np.nonzero(p > 0)[0]
    bits = ((S[:, None] >> np.arange(n)) & 1).astype(int)          # (|S|, n), bit k = clbit k
    A = np.ones((len(S), len(S)))
    for k, a in enumerate(mats):
        A *= a[bits[:, k][:, None], bits[:, k][None, :]]             # P(read s_i | true s_j)
    A /= A.sum(axis=0, keepdims=True)
    x = np.linalg.solve(A, p[S])
    out = np.zeros_like(p, dtype=float)
    out[S] = x
    return out


def gamma_overhead(mats_inv):
    return float(np.prod([np.abs(a).sum(axis=0).max() for a in mats_inv]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--boot', type=int, default=200)
    args = ap.parse_args()
    out = K.RESULTS / ('smoke' if args.smoke else 'full') / 'readout'
    man = K.Manifest(__file__, vars(args), dict(bootstrap=SEED), out,
                     extra_inputs=['nisq_analysis/readout_mitigation.py', 'nisq_analysis/results/rem_per_circuit.csv',
                                   'effectiveness_study/results/hardware/round1/counts_000.json'])
    t0 = time.time()
    plan = K.load(K.H / 'plan.json')
    order = K.load(K.H / 'round1/order.json')
    circuits = K.C.load_campaign_circuits('expanded_round1')
    cals = {k: K.C.load_snapshot(k) for k in CALS}
    insts = {i.name: i for i in K.hardware_plan_instances()}
    pubs = list(range(len(order)))
    if args.smoke:
        pubs = pubs[:12]
    rng = np.random.default_rng(SEED)
    rows, boot_rows = [], []
    for pub in pubs:
        r = plan[order[pub]]
        inst = insts[r['instance']]
        m = inst.model
        counts = K.load(K.H / f'round1/counts_{pub:03d}.json')
        p, total = K.bitprobs(counts, m.qubits)
        phys = K.C.measured_physical_qubits(circuits[pub])
        ideal = np.abs(K.qa.state(m, r['gammas'], r['betas'], energies=inst.energies, start=r['start'])) ** 2
        im = K.quality_metrics(ideal, inst, ideal)
        imarg = RM.marginals(ideal, m.qubits)
        est = {'raw': p}
        info = {'raw': dict(estimate_type='raw counts (1024 shots)')}
        mats_all = {}
        for k, cal in cals.items():
            mats = confusion(phys, cal)
            inv = [np.linalg.inv(a) for a in mats]
            mats_all[k] = (mats, inv)
            est[f'proj[{k}]'] = RM.mitigate(p, phys, cal)
            est[f'quasi_full[{k}]'] = quasi_full(p, inv)
            est[f'quasi_m3[{k}]'] = quasi_m3(p, mats)
            g = gamma_overhead(inv)
            info[f'proj[{k}]'] = dict(estimate_type='mitigated distribution (simplex-projected)', gamma=g)
            info[f'quasi_full[{k}]'] = dict(estimate_type='mitigated quasi-probability estimate', gamma=g)
            info[f'quasi_m3[{k}]'] = dict(estimate_type='mitigated quasi-probability estimate (M3-style subspace)',
                                          gamma=g)
        for name, v in est.items():
            mm = K.quality_metrics(v, inst, ideal)
            rows.append(dict(pub=pub, instance=inst.name, problem=inst.problem, ansatz=r['ansatz'], depth=r['depth'],
                             method=name.split('[')[0], calibration=name[name.find('[') + 1:-1] if '[' in name else '',
                             label='[HW]' if name == 'raw' else '[HW] post-processed', **info[name], **mm,
                             energy_quality_error=mm['energy_quality'] - im['energy_quality'],
                             abs_energy_quality_error=abs(mm['energy_quality'] - im['energy_quality']),
                             p_quality5_error=mm['p_quality5'] - im['p_quality5'],
                             abs_p_quality5_error=abs(mm['p_quality5'] - im['p_quality5']),
                             marginal_error=float(np.mean(np.abs(RM.marginals(v, m.qubits) - imarg))),
                             negative_mass=float(-v[v < 0].sum()), total_mass=float(v.sum()),
                             ideal_energy_quality=im['energy_quality'], ideal_p_quality5=im['p_quality5'],
                             measured_physical=' '.join(map(str, phys))))
        # multinomial bootstrap of the counts: standard error of each estimator
        cnt = np.round(p * total).astype(int)
        res = rng.multinomial(total, cnt / total, size=args.boot) / total
        bvals = {name: [] for name in est}
        for b in res:
            bvals['raw'].append(K.quality_metrics(b, inst)['energy_quality'])
            for k, (mats, inv) in mats_all.items():
                bvals[f'proj[{k}]'].append(K.quality_metrics(RM.mitigate(b, phys, cals[k]), inst)['energy_quality'])
                bvals[f'quasi_full[{k}]'].append(K.quality_metrics(quasi_full(b, inv), inst)['energy_quality'])
                bvals[f'quasi_m3[{k}]'].append(K.quality_metrics(quasi_m3(b, mats), inst)['energy_quality'])
        for name, vals in bvals.items():
            boot_rows.append(dict(pub=pub, instance=inst.name, problem=inst.problem, ansatz=r['ansatz'],
                                  depth=r['depth'], method=name, se_energy_quality=float(np.std(vals, ddof=1)),
                                  boot=args.boot))
        if pub % 20 == 0:
            print('pub', pub, f'{time.time() - t0:.0f}s', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / 'rem_quasi_per_circuit.csv', index=False)
    bs = pd.DataFrame(boot_rows)
    bs.to_csv(out / 'rem_quasi_bootstrap_se.csv', index=False)

    # Check: projected REM reproduces the existing nisq_analysis result (p_quality5, raw refinement)
    old = pd.read_csv(K.REPO / 'nisq_analysis/results/rem_per_circuit.csv')
    old = old[(old.refinement == 'raw') & old.source.str.startswith('IBM+REM')]
    chk = []
    for x in old.itertuples():
        cal = x.source[x.source.find('[') + 1:-1]
        mine = d[(d.instance == x.instance) & (d.ansatz == x.ansatz) & (d.depth == x.depth) & (d.method == 'proj')
                 & (d.calibration == cal)]
        if len(mine):
            chk.append(abs(float(mine.p_quality5.iloc[0]) - x.p_quality5))
    reproduction = dict(rows_compared=len(chk), max_abs_diff_p_quality5=float(max(chk)) if chk else None)

    # Tests (unit: instance)
    tests = []

    def paired(hyp, family, a, b, sub, metric='abs_energy_quality_error', groupers=('ansatz',)):
        A = sub[sub.key == a].groupby('instance')[metric].mean()
        B = sub[sub.key == b].groupby('instance')[metric].mean()
        diff = (A - B.loc[A.index]).to_numpy()
        w = K.wilcoxon_paired(diff)
        lo, hi = K.bootstrap_ci(diff)
        tests.append(dict(hypothesis=hyp, family=family, comparison=f'{metric}: {a} - {b}', n=w['n'],
                          mean_diff=w['mean'], ci95_low=lo, ci95_high=hi, first_lower=w['negative'],
                          first_higher=w['positive'], wilcoxon_p=w['p'], rank_biserial=w['rank_biserial'],
                          dz=w['dz'], label='[HW] post-processed'))
    d['key'] = d.method + np.where(d.calibration != '', '[' + d.calibration + ']', '')
    for problem in ['offloading', 'channels']:
        s0 = d[(d.problem == problem) & (d.depth == 0)]
        paired('H6', 'p0_primary', 'quasi_full[S5]', 'raw', s0.assign(problem=problem))
        tests[-1]['problem'] = problem
        paired('H6', 'p0_primary', 'quasi_full[S5]', 'proj[S5]', s0)
        tests[-1]['problem'] = problem
        s12 = d[(d.problem == problem) & (d.depth >= 1)]
        paired('H6', 'p12_secondary', 'quasi_full[S5]', 'raw', s12)
        tests[-1]['problem'] = problem
        paired('H6', 'p12_secondary', 'quasi_full[S5]', 'proj[S5]', s12)
        tests[-1]['problem'] = problem
        sp = d[d.problem == problem]
        paired('H7', 'calibration_age', 'quasi_full[S5]', 'quasi_full[S3]', sp)
        tests[-1]['problem'] = problem
        paired('H7', 'calibration_age_secondary', 'proj[S5]', 'proj[S3]', sp)
        tests[-1]['problem'] = problem
        paired('H6', 'p0_secondary_quality', 'quasi_full[S5]', 'raw', s0, metric='abs_p_quality5_error')
        tests[-1]['problem'] = problem
    t = pd.DataFrame(tests)
    t['holm_p'] = np.nan
    for _, g in t.groupby(['hypothesis', 'family']):
        t.loc[g.index, 'holm_p'] = K.holm(g.wilcoxon_p.to_numpy())
    t.to_csv(out / 'rem_quasi_tests.csv', index=False)
    summ = d.groupby(['problem', 'ansatz', 'depth', 'key'])[[
        'energy_quality', 'abs_energy_quality_error', 'p_quality5', 'abs_p_quality5_error', 'tv_to_ideal',
        'marginal_error', 'negative_mass']].mean().reset_index()
    summ.to_csv(out / 'rem_quasi_summary.csv', index=False)
    se = bs.groupby(['problem', 'depth', 'method']).se_energy_quality.mean().unstack('method')
    se.to_csv(out / 'rem_quasi_se_summary.csv')
    m3_vs_full = float((d[d.method == 'quasi_m3'].set_index(['pub', 'calibration']).energy_quality -
                        d[d.method == 'quasi_full'].set_index(['pub', 'calibration']).energy_quality).abs().max())
    gam = d[d.method == 'quasi_full'].groupby('calibration').gamma.describe()
    K.json_dump(out / 'rem_quasi_checks.json', dict(reproduction_of_existing_projected_rem=reproduction,
                                                     max_abs_energy_quality_diff_m3_vs_full=m3_vs_full,
                                                     gamma_overhead=gam.to_dict(),
                                                     mthree_installed=False))
    print(reproduction, 'm3 vs full max diff', m3_vs_full)
    print(t.round(5).to_string())
    print(se.round(4).to_string())
    man.finish(circuits=len(pubs), boot=args.boot, wall_s=time.time() - t0, reproduction=reproduction)


if __name__ == '__main__':
    main()
