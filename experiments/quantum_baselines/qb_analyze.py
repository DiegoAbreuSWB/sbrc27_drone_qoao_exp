"""qb_analyze: analysis of run_baselines.py outputs following the preregistered plan (ANALYSIS_PLAN).

Writes into the results folder: rows.csv, instance_level.csv, summary_by_arm.csv,
summary_by_arm_n.csv, tests.csv, training_exposure.csv, family_offline_cost.csv, summary.md.
Every number is [SIM-ID] (ideal simulation); EXH_*, PLAN_* and RQAOA_exh are CIRCULAR references.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from qaoa_core.stats import paired_test, holm, bootstrap_ci  # noqa: E402

KEY = ['instance', 'problem', 'family', 'n', 'arm', 'p', 'refinement']
METRICS = ['p_opt', 'p_5pct', 'p_feasible', 'approx_ratio', 'approx_ratio_feasible', 'expected_gap_feasible_pct',
           'bestof16_p_opt', 'bestof16_p_5pct', 'bestof64_p_opt', 'bestof64_p_5pct', 'bestof256_p_opt',
           'bestof256_p_5pct', 'bestof16_expected_gap_pct', 'bestof64_expected_gap_pct', 'bestof256_expected_gap_pct',
           'bestof64_p_feasible', 'train_evaluations', 'train_shots', 'train_evaluations_cum', 'train_shots_cum',
           'train_wall_s', 'rqaoa_gap_pct', 'objective_estimate', 'exact_expectation', 'best_seen_gap_pct']
PRIMARY = [('SHOT_std', 'EXH_std'), ('SHOT_warm', 'EXH_warm'), ('CVAR10_std', 'SHOT_std'), ('LR_std', 'SHOT_std'),
           ('TR_std', 'SHOT_std')]
CLASSES = ['offloading', 'channels']


def load_rows(outdir):
    rows = []
    meta = []
    for f in sorted((Path(outdir) / 'instances').glob('*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        rows.extend(d['rows'])
        meta.append({'instance': d['instance'], 'problem': d['meta']['problem'], 'family': d['meta']['family'],
                     'n': d['meta']['n'], 'n_states': d['n_states'], 'n_feasible': d['n_feasible'],
                     'n_optimal_states': d['n_optimal_states'], 'n_within_5pct': d['n_within_5pct'],
                     'training_shots_per_depth': d['training_shots_per_depth'], 'wall_s': d['wall_s'],
                     **{f'uniform_equal_shots_{k}_{m}': v[m] for k, v in d['uniform_equal_shots'].items()
                        for m in ('p_opt', 'p_5pct')}})
    return pd.DataFrame(rows), pd.DataFrame(meta)


def instance_level(df):
    num = [c for c in METRICS if c in df.columns]
    agg = df.groupby(KEY, as_index=False)[num].mean(numeric_only=True)
    if 'opt_seen_in_training' in df.columns:
        seen = df.dropna(subset=['opt_seen_in_training']).copy()
        seen['opt_seen_in_training'] = seen['opt_seen_in_training'].astype(float)
        s = seen.groupby(KEY, as_index=False)['opt_seen_in_training'].mean()
        agg = agg.merge(s, on=KEY, how='left')
    reps = df.groupby(KEY, as_index=False)['replicate'].nunique().rename(columns={'replicate': 'replicates'})
    return agg.merge(reps, on=KEY)


def _vector(il, cls, arm, p, metric, refinement):
    sel = il[(il.problem == cls) & (il.arm == arm) & (il.p == p) & (il.refinement == refinement)]
    return sel.set_index('instance')[metric]


def compare(il, family, cls, a, pa, b, pb, metric, refinement='raw', seed=0, note=''):
    va = _vector(il, cls, a, pa, metric, refinement)
    vb = _vector(il, cls, b, pb, metric, refinement)
    common = va.index.intersection(vb.index)
    if len(common) == 0:
        return None
    r = paired_test(va.loc[common].values, vb.loc[common].values, seed=seed)
    return dict(family=family, cls=cls, arm_a=a, p_a=pa, arm_b=b, p_b=pb, metric=metric, refinement=refinement,
                note=note, **r)


def run_tests(il, design):
    tests = []
    depths = design['depths']
    pd_primary = 2 if 2 in depths else depths[-1]
    s = 0
    for cls in CLASSES:
        for a, b in PRIMARY:
            s += 1
            t = compare(il, 'primary', cls, a, pd_primary, b, pd_primary, 'p_5pct', 'raw', seed=s)
            if t:
                tests.append(t)
    for cls in CLASSES:
        for p in depths:
            for ref in ('raw', 'local'):
                for a, b in (('SHOT_std', 'U0'), ('SHOT_warm', 'W0')):
                    s += 1
                    t = compare(il, 'S1_controls', cls, a, p, b, 0, 'p_5pct', ref, seed=s)
                    if t:
                        tests.append(t)
        for p in [q for q in depths if q != pd_primary]:
            for a, b in PRIMARY:
                s += 1
                t = compare(il, 'S2_other_depths', cls, a, p, b, p, 'p_5pct', 'raw', seed=s)
                if t:
                    tests.append(t)
        for a, b in PRIMARY:
            for metric, ref in (('p_opt', 'raw'), ('approx_ratio_feasible', 'raw'), ('bestof64_p_5pct', 'raw'),
                                ('p_5pct', 'local')):
                s += 1
                t = compare(il, 'S3_other_metrics', cls, a, pd_primary, b, pd_primary, metric, ref, seed=s)
                if t:
                    tests.append(t)
        sens = [('SPSA_std', 'SHOT_std'), ('CVAR25_std', 'SHOT_std'), ('CVAR10_std', 'CVAR25_std'),
                ('TR_warm', 'SHOT_warm'), ('LR_std', 'EXH_std'), ('TR_std', 'EXH_std')]
        sens += [(f'SHOT_std_s{x}', 'SHOT_std') for x in design['sens_shots']]
        for a, b in sens:
            s += 1
            t = compare(il, 'S4_optimizers_budgets', cls, a, design['sens_depth'], b, design['sens_depth'], 'p_5pct',
                        'raw', seed=s)
            if t:
                tests.append(t)
        for p in design['lr_extra_depths']:
            for b, pb in (('LR_std', depths[-1]), ('SHOT_std', depths[-1])):
                s += 1
                t = compare(il, 'S6_lr_depth_exploratory', cls, 'LR_std', p, b, pb, 'p_5pct', 'raw', seed=s)
                if t:
                    tests.append(t)
    # RQAOA (channels)
    cls = 'channels'
    rq = _vector(il, cls, 'RQAOA_shot', 1, 'rqaoa_gap_pct', 'raw')
    for b, metric, pb in (('RQAOA_exh', 'rqaoa_gap_pct', 1), ('SHOT_std', 'bestof256_expected_gap_pct', 1),
                          ('U0', 'bestof256_expected_gap_pct', 0)):
        vb = _vector(il, cls, b, pb, metric, 'raw')
        common = rq.index.intersection(vb.index)
        if len(common):
            s += 1
            r = paired_test(rq.loc[common].values, vb.loc[common].values, seed=s)
            tests.append(dict(family='S5_rqaoa', cls=cls, arm_a='RQAOA_shot', p_a=1, arm_b=b, p_b=pb,
                              metric=f'rqaoa_gap_pct vs {metric}', refinement='raw', note='lower is better', **r))
    out = pd.DataFrame(tests)
    out['p_holm'] = np.nan
    for fam, idx in out.groupby('family').groups.items():
        out.loc[idx, 'p_holm'] = holm(out.loc[idx, 'p_value'].values)
    out['significant_holm_0.05'] = out['p_holm'] < 0.05
    # non-inferiority rule for H1/H2 (primary rows only)
    out['non_inferior_20pct'] = None
    for i, r in out.iterrows():
        if r['family'] in ('primary', 'S2_other_depths') and r['arm_b'].startswith('EXH'):
            out.at[i, 'non_inferior_20pct'] = bool(r['ci95_low'] > -0.2 * r['mean_b'])
    return out


def summarize(il, by):
    rows = []
    for key, g in il.groupby(by):
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        r['instances'] = g['instance'].nunique()
        for m in ('p_opt', 'p_5pct', 'p_feasible', 'approx_ratio', 'approx_ratio_feasible', 'bestof16_p_opt',
                  'bestof64_p_opt', 'bestof256_p_opt', 'bestof64_p_5pct', 'bestof256_p_5pct',
                  'bestof64_expected_gap_pct', 'bestof256_expected_gap_pct', 'train_evaluations', 'train_shots',
                  'train_evaluations_cum', 'train_shots_cum', 'train_wall_s', 'rqaoa_gap_pct', 'opt_seen_in_training'):
            if m in g.columns:
                v = g[m].astype(float).dropna()
                r[m] = float(v.mean()) if len(v) else np.nan
        for m in ('p_5pct', 'p_opt'):
            v = g[m].astype(float).dropna().values
            lo, hi = bootstrap_ci(v, seed=17) if len(v) > 1 else (np.nan, np.nan)
            r[f'{m}_ci95_low'], r[f'{m}_ci95_high'] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'NA'
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f'{x:.{nd}g}' if abs(x) < 1e-3 and x != 0 else f'{x:.{nd}f}'


def markdown_table(df, cols):
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(_fmt(r[c]) if not isinstance(r[c], str) else r[c] for c in cols) + ' |')
    return '\n'.join(lines)


def analyze(outdir, mode):
    outdir = Path(outdir)
    sys.path.insert(0, str(HERE))
    from run_baselines import DESIGN  # noqa: E402
    design = DESIGN[mode]
    df, meta = load_rows(outdir)
    if df.empty:
        print('no rows')
        return
    df.to_csv(outdir / 'rows.csv', index=False)
    il = instance_level(df)
    il.to_csv(outdir / 'instance_level.csv', index=False)
    s_cls = summarize(il, ['problem', 'arm', 'p', 'refinement'])
    s_cls.to_csv(outdir / 'summary_by_arm.csv', index=False)
    s_n = summarize(il, ['problem', 'n', 'arm', 'p', 'refinement'])
    s_n.to_csv(outdir / 'summary_by_arm_n.csv', index=False)
    tests = run_tests(il, design)
    tests.to_csv(outdir / 'tests.csv', index=False)
    meta.to_csv(outdir / 'instance_meta.csv', index=False)
    # training exposure: did the training shots alone already contain the optimum?
    tr = df[df['arm'].isin(['SHOT_std', 'SHOT_warm', 'CVAR10_std', 'CVAR25_std', 'SPSA_std']) &
            (df['refinement'] == 'raw')].copy()
    tr['opt_seen_in_training'] = tr['opt_seen_in_training'].astype(float)
    exposure = tr.groupby(['problem', 'n', 'arm', 'p'], as_index=False).agg(
        runs=('instance', 'size'), opt_seen_rate=('opt_seen_in_training', 'mean'),
        mean_best_seen_gap_pct=('best_seen_gap_pct', 'mean'), mean_train_shots=('train_shots', 'mean'))
    ue = meta.groupby(['problem', 'n'], as_index=False).agg(
        instances=('instance', 'size'), n_states=('n_states', 'first'),
        mean_optimal_states=('n_optimal_states', 'mean'), mean_feasible=('n_feasible', 'mean'),
        uniform_equal_shots_N256_p_opt=('uniform_equal_shots_N256_p_opt', 'mean'),
        uniform_equal_shots_N256_p_5pct=('uniform_equal_shots_N256_p_5pct', 'mean'))
    exposure.to_csv(outdir / 'training_exposure.csv', index=False)
    ue.to_csv(outdir / 'uniform_equal_shots.csv', index=False)
    fam_rows = []
    for f in sorted((outdir / 'families').glob('*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        for p, v in d['lr'].items():
            fam_rows.append(dict(family=d['family'], p=int(p), lr_delta_gamma=v['delta_gamma'],
                                 lr_delta_beta=v['delta_beta'], lr_score=v['score'], lr_evaluations=v['evaluations'],
                                 lr_shots=v['shots'], training_instances=len(d['training_instances']),
                                 transfer_evaluations_total=d['offline_cost']['transfer_evaluations'],
                                 transfer_shots_total=d['offline_cost']['transfer_shots'], family_wall_s=d['wall_s']))
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(outdir / 'family_offline_cost.csv', index=False)
    # markdown summary
    md = [f'# Quantum baselines ({mode}) — all numbers [SIM-ID]', '',
          'EXH_*, PLAN_*, RQAOA_exh are CIRCULAR references (exact expectation / exhaustive table in the optimizer).', '',
          f'Rows: {len(df)}; instances: {meta.shape[0]}.', '']
    main_cols = ['problem', 'arm', 'p', 'instances', 'p_opt', 'p_5pct', 'p_5pct_ci95_low', 'p_5pct_ci95_high',
                 'p_feasible', 'approx_ratio_feasible', 'bestof64_p_5pct', 'bestof256_expected_gap_pct',
                 'train_evaluations', 'train_shots', 'train_wall_s']
    for ref in ('raw', 'local'):
        md += [f'## Summary by class, refinement = {ref}', '',
               markdown_table(s_cls[s_cls.refinement == ref].sort_values(['problem', 'p', 'arm']),
                              [c for c in main_cols if c in s_cls.columns]), '']
    tcols = ['family', 'cls', 'arm_a', 'p_a', 'arm_b', 'p_b', 'metric', 'refinement', 'n', 'mean_a', 'mean_b',
             'mean_diff', 'ci95_low', 'ci95_high', 'wins', 'ties', 'losses', 'rank_biserial', 'p_value', 'p_holm',
             'non_inferior_20pct']
    for famname in tests['family'].unique():
        md += [f'## Tests: {famname}', '', markdown_table(tests[tests.family == famname], tcols), '']
    md += ['## Training exposure (optimum already among training samples)', '',
           markdown_table(exposure, list(exposure.columns)), '', '## Uniform sampling with the training shot budget', '',
           markdown_table(ue, list(ue.columns)), '']
    if not fam.empty:
        md += ['## Family-level offline cost (LR slope selection and transfer)', '',
               markdown_table(fam, list(fam.columns)), '']
    (outdir / 'summary.md').write_text('\n'.join(md), encoding='utf-8')
    print('analysis written to', outdir)
    prim = tests[tests.family == 'primary']
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(prim[['cls', 'arm_a', 'arm_b', 'n', 'mean_a', 'mean_b', 'mean_diff', 'ci95_low', 'ci95_high', 'p_value',
                    'p_holm', 'non_inferior_20pct']])


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('--mode', default='full')
    a = ap.parse_args()
    analyze(a.outdir, a.mode)
