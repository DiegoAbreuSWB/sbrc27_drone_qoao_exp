"""Pre-registered analysis of the representation study (C1 / T04), preregistration.json frozen 2026-12-14T01:33Z.

Reads results/<run>/{oracle,lns_exact,qaoa,noise}/*.json (EVAL cases = TEST cohort: n = 16, 32 x 10 seeds).
  H4 (control)  LP relaxation of the full model integral per instance?
  H1 (primary)  joint restricted oracle gap, generator from selection.json, k = 3, vs the priority-aware greedy
                gap on the same instance (one-sided Wilcoxon, less) + bootstrap CI of the mean gap.
  H2            LP-guided vs cost-ranked candidates at equal k (lp_pa vs cost_pa: one-sided, Holm across k;
                lp_ga vs cost_ga reported in the same family table as secondary).
  H3            error decomposition at Q = 8 (descriptive, bootstrap CIs): selection error (restricted oracle),
                LNS error (exact block oracle, 2 passes, minus selection), QAOA error (ideal LR-QAOA LNS minus
                exact LNS at the same blocks), noise error (S5-noisy minus ideal LR-QAOA, when available).
  Secondary     gap vs Q and solver (LR / trained / uniform / random-assignment controls, +local refinement);
                block-level P(block optimum) of LR-QAOA vs uniform; qubits and Ising terms per encoding; network
                metrics.
Deviation noted: results/full/selection.json was computed on the EVAL oracle (the rule text says DEV); the
DEV-only smoke selection (results/smoke/selection.json, observed before the freeze) chose the same generator.
Outputs: results/<run>/analysis/{summary.json, h1_h2_tests.csv, qaoa_by_config.csv, qaoa_tests.csv,
decomposition.csv, resources.csv, lp_integrality.csv}
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stats_utils import boot_ci, holm, paired_test

HERE = Path(__file__).resolve().parent


def jl(folder):
    return [json.loads(Path(f).read_text(encoding='utf-8')) for f in sorted(glob.glob(str(folder / '*.json')))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='full')
    a = ap.parse_args()
    R = HERE / 'results' / a.run
    out = R / 'analysis'
    out.mkdir(exist_ok=True)
    gen = json.loads((R / 'selection.json').read_text(encoding='utf-8'))['selected']
    smoke_sel = R.parent / 'smoke' / 'selection.json'
    smoke_gen = json.loads(smoke_sel.read_text(encoding='utf-8'))['selected'] if smoke_sel.exists() else None
    oracle = jl(R / 'oracle')
    S = dict(run=a.run, generator=gen, smoke_dev_generator=smoke_gen, instances=len(oracle))

    # ---------------- H4: LP integrality
    lp = pd.DataFrame([dict(instance=o['instance'], n=o['n'], lp_integral=o['lp_integral'],
                            lp_fractional_tasks=o['lp_fractional_tasks'], lp_gap_pct=o['lp_gap_pct'],
                            full_runtime_s=o['full_runtime_s'], options_per_task=o['options_per_task'])
                       for o in oracle])
    lp.to_csv(out / 'lp_integrality.csv', index=False)
    S['H4'] = dict(integral=int(lp.lp_integral.sum()), of=len(lp),
                   by_n={int(n): int(g.lp_integral.sum()) for n, g in lp.groupby('n')},
                   lp_gap_pct_mean=float(lp.lp_gap_pct.mean()), lp_gap_pct_max=float(lp.lp_gap_pct.max()),
                   fractional_tasks_mean=float(lp.lp_fractional_tasks.mean()),
                   milp_runtime_s_max=float(lp.full_runtime_s.max()), options_per_task_mean=float(lp.options_per_task.mean()))

    # ---------------- restricted oracle table
    rr = pd.DataFrame([dict(instance=o['instance'], n=o['n'], **{k: v for k, v in r.items() if k not in ('assignment', 'qubits')},
                            q_onehot=r['qubits']['onehot'], q_binary=r['qubits']['binary'],
                            q_domainwall=r['qubits']['domainwall'],
                            pa_gap=o['anchors']['priority_aware']['gap_pct'],
                            ga_gap=o['anchors']['greedy_arrival']['gap_pct'])
                       for o in oracle for r in o['restricted']])
    rr.to_csv(out / 'restricted_oracle.csv', index=False)
    tab = rr.groupby(['generator', 'k']).agg(gap_mean=('gap_pct', 'mean'), gap_median=('gap_pct', 'median'),
                                             coverage=('coverage_full_opt', 'mean'), q_binary_16=('q_binary', 'min'),
                                             q_binary_32=('q_binary', 'max')).reset_index()
    S['restricted_table'] = tab.round(4).to_dict('records')

    # ---------------- H1
    h1 = rr[(rr.generator == gen) & (rr.k == 3)].sort_values('instance')
    t = paired_test(h1.gap_pct, h1.pa_gap, alternative='less')
    m, lo, hi = boot_ci(h1.gap_pct)
    rows = [dict(test='H1', a=f'{gen} k=3 restricted oracle', b='priority_aware greedy', **t,
                 mean_a=float(h1.gap_pct.mean()), mean_b=float(h1.pa_gap.mean()), mean_a_ci=(lo, hi))]
    v2 = rr[(rr.generator == 'v2') & (rr.k == 2)].sort_values('instance')
    S['H1'] = dict(mean_gap_pct=m, ci=(lo, hi), priority_aware_mean_gap_pct=float(h1.pa_gap.mean()),
                   p_one_sided=t['p'], wins=t['wins_a_lower'], losses=t['wins_b_lower'],
                   threshold_34_38_below=bool(hi < 34.38),
                   v2_fixed_k2_mean_gap_pct=float(v2.gap_pct.mean()),
                   by_n={int(n): float(g.gap_pct.mean()) for n, g in h1.groupby('n')})

    # ---------------- H2 (Holm across k for each pair; both pairs in one family table)
    h2 = []
    for lpg, cg in (('lp_pa', 'cost_pa'), ('lp_ga', 'cost_ga')):
        for k in (2, 3, 4):
            x = rr[(rr.generator == lpg) & (rr.k == k)].sort_values('instance')
            y = rr[(rr.generator == cg) & (rr.k == k)].sort_values('instance')
            assert list(x.instance) == list(y.instance)
            h2.append(dict(test='H2', a=f'{lpg} k={k}', b=f'{cg} k={k}', pair=lpg, k=k,
                           mean_a=float(x.gap_pct.mean()), mean_b=float(y.gap_pct.mean()),
                           **paired_test(x.gap_pct.values, y.gap_pct.values, alternative='less')))
    h2 = pd.DataFrame(h2)
    for pair, g in h2.groupby('pair'):
        h2.loc[g.index, 'p_holm_within_pair'] = holm(g.p.values)
    tests = pd.concat([pd.DataFrame(rows), h2], ignore_index=True)
    tests.to_csv(out / 'h1_h2_tests.csv', index=False)
    S['H2'] = h2[['a', 'b', 'mean_a', 'mean_b', 'p', 'p_holm_within_pair', 'wins_a_lower', 'wins_b_lower']].round(6).to_dict('records')

    # ---------------- resources (joint encodings, whole instance in one QUBO)
    res = pd.DataFrame([dict(instance=o['instance'], n=o['n'], **r) for o in oracle for r in o['joint_resources']])
    res = res[res.generator.isin([gen, 'v2'])]
    rtab = res.groupby(['generator', 'k', 'encoding', 'n']).agg(
        qubits=('qubits', 'mean'), ising_2body=('ising_2body', 'mean'), ising_higher=('ising_higher', 'mean'),
        max_order=('pubo_max_order', 'max'), logical_cx=('logical_cx', 'mean'),
        penalty_to_spread=('penalty_to_spread', 'mean')).reset_index()
    rtab.to_csv(out / 'resources.csv', index=False)

    # ---------------- LNS exact
    lx = pd.DataFrame([dict(instance=r['instance'], n=r['n'], generator=r['generator'], k=r['k'], tpb=r['tpb'],
                            gap2=r['gap_history_pct'][min(2, len(r['gap_history_pct']) - 1)],
                            gap_final=r['gap_history_pct'][-1], start_gap=r['gap_history_pct'][0],
                            restricted_gap=(None if r['restricted_cost'] is None else
                                            100 * (r['restricted_cost'] - r['full_cost']) / abs(r['full_cost'])))
                       for f in jl(R / 'lns_exact') for r in f['rows']])
    lx.to_csv(out / 'lns_exact.csv', index=False)
    S['lns_exact'] = lx.groupby(['generator', 'k', 'tpb']).agg(gap2=('gap2', 'mean'), gap_final=('gap_final', 'mean'),
                                                              start=('start_gap', 'mean')).reset_index().query(
        'generator in [@gen, "v2"]').round(4).to_dict('records')

    # ---------------- QAOA LNS (ideal) and noise
    def qrows(folder, tag):
        rows = []
        for f in jl(folder):
            for r in f['rows']:
                rows.append(dict(world=tag, instance=r['instance'], n=r['n'], generator=r['generator'], k=r['k'],
                                 encoding=r['encoding'], Q=r['Q'], tpb=r['tpb'], solver=r['solver'],
                                 gap_final=r['gap_history_pct'][-1], start_gap=r['gap_history_pct'][0],
                                 shots=r.get('shots'), training_shots=r.get('training_shots'), wall_s=r.get('wall_s'),
                                 accepted=r.get('accepted'), blocks=r.get('blocks')))
        return rows
    q = pd.DataFrame(qrows(R / 'qaoa', 'ideal') + (qrows(R / 'noise', 'noise') if (R / 'noise').exists() else []))
    q.to_csv(out / 'qaoa_rows.csv', index=False)
    cfg = q.groupby(['world', 'generator', 'k', 'encoding', 'Q', 'solver']).agg(
        instances=('instance', 'nunique'), gap=('gap_final', 'mean'), start=('start_gap', 'mean'),
        shots=('shots', 'mean')).reset_index()
    cfg.to_csv(out / 'qaoa_by_config.csv', index=False)

    # paired tests on the ideal world: LR vs uniform, LR vs random assignment, trained vs LR; raw and +ref
    qt = []
    ideal = q[q.world == 'ideal']
    for (g, k, enc, Q), d in ideal.groupby(['generator', 'k', 'encoding', 'Q']):
        piv = d.pivot_table(index='instance', columns='solver', values='gap_final')
        for a_, b_ in (('lr', 'uniform'), ('lr', 'randassign'), ('trained', 'lr'),
                       ('lr+ref', 'uniform+ref'), ('lr+ref', 'randassign+ref'), ('trained+ref', 'lr+ref')):
            if a_ in piv and b_ in piv:
                pp = piv[[a_, b_]].dropna()
                if len(pp) >= 5:
                    qt.append(dict(generator=g, k=k, encoding=enc, Q=Q, a=a_, b=b_, mean_a=float(pp[a_].mean()),
                                   mean_b=float(pp[b_].mean()), **paired_test(pp[a_].values, pp[b_].values)))
    qt = pd.DataFrame(qt)
    if len(qt):
        qt['p_holm'] = holm(qt.p.values)
    qt.to_csv(out / 'qaoa_tests.csv', index=False)
    if len(qt):
        S['qaoa_tests_summary'] = dict(
            comparisons=len(qt), holm_significant=int((qt.p_holm < 0.05).sum()),
            lr_better_than_uniform_raw=int(((qt.a == 'lr') & (qt.b == 'uniform') & (qt.p_holm < 0.05) & (qt.mean_diff < 0)).sum()),
            lr_worse_than_uniform_raw=int(((qt.a == 'lr') & (qt.b == 'uniform') & (qt.p_holm < 0.05) & (qt.mean_diff > 0)).sum()),
            lrref_vs_uniformref_sig=int(((qt.a == 'lr+ref') & (qt.b == 'uniform+ref') & (qt.p_holm < 0.05)).sum()),
            n_lr_uniform_raw=int(((qt.a == 'lr') & (qt.b == 'uniform')).sum()),
            n_lrref_uniformref=int(((qt.a == 'lr+ref') & (qt.b == 'uniform+ref')).sum()))

    # block-level probability of the block optimum (ideal LR vs uniform reference)
    blocks = []
    for f in jl(R / 'qaoa'):
        for b in f['blocks']:
            if b.get('solver') == 'lr':
                blocks.append(dict(instance=f['instance'], k=b['k'], encoding=b['encoding'], Q=b['Q'],
                                   p_opt=b.get('p_block_opt'), p_unif=b.get('p_uniform_block_opt'),
                                   valid=b.get('valid_code_fraction'), feasible=b.get('feasible_shot_fraction')))
    bl = pd.DataFrame(blocks)
    if len(bl):
        bt = bl.groupby(['k', 'encoding', 'Q']).agg(p_opt=('p_opt', 'mean'), p_unif=('p_unif', 'mean'),
                                                    valid=('valid', 'mean'), feasible=('feasible', 'mean'),
                                                    blocks=('p_opt', 'size')).reset_index()
        bt['ratio'] = bt.p_opt / bt.p_unif
        bt.to_csv(out / 'blocks_lr_vs_uniform.csv', index=False)
        S['blocks_lr_vs_uniform'] = bt.round(5).to_dict('records')

    # ---------------- H3 decomposition at Q = 8 (selected generator, k in {2, 3}, every encoding)
    dec = []
    for (k, enc), d in ideal[(ideal.generator == gen) & (ideal.Q == 8)].groupby(['k', 'encoding']):
        tpb = int(d.tpb.iloc[0])
        sel = rr[(rr.generator == gen) & (rr.k == k)].set_index('instance').gap_pct
        ex = lx[(lx.generator == gen) & (lx.k == k) & (lx.tpb == tpb)].set_index('instance').gap2
        lr_ = d[d.solver == 'lr'].set_index('instance').gap_final
        noi = q[(q.world == 'noise') & (q.generator == gen) & (q.k == k) & (q.encoding == enc) & (q.Q == 8)]
        lrn = noi[noi.solver == 'lr_noisy'].set_index('instance').gap_final
        lri = noi[noi.solver == 'lr'].set_index('instance').gap_final
        idx = sel.index.intersection(ex.index).intersection(lr_.index)
        comp = dict(selection=sel.loc[idx], lns=ex.loc[idx] - sel.loc[idx], qaoa=lr_.loc[idx] - ex.loc[idx])
        if len(lrn):
            j = lrn.index.intersection(lri.index)
            comp['noise'] = lrn.loc[j] - lri.loc[j]
        for name, v in comp.items():
            mm, l2, h2_ = boot_ci(v.values)
            dec.append(dict(k=k, encoding=enc, tpb=tpb, component=name, instances=len(v), mean_pct=mm, ci_low=l2, ci_high=h2_))
    dec = pd.DataFrame(dec)
    dec.to_csv(out / 'decomposition.csv', index=False)
    S['H3'] = dec.round(4).to_dict('records')
    S['noise_world_available'] = bool((q.world == 'noise').any())
    S['noise_instances'] = int(q[q.world == 'noise'].instance.nunique()) if S['noise_world_available'] else 0
    (out / 'summary.json').write_text(json.dumps(S, indent=1, default=float), encoding='utf-8')
    pd.set_option('display.width', 220)
    print(json.dumps({k: S[k] for k in ('generator', 'smoke_dev_generator', 'H4', 'H1')}, indent=1, default=float))
    print(h2[['a', 'b', 'mean_a', 'mean_b', 'p', 'p_holm_within_pair', 'wins_a_lower', 'wins_b_lower']].round(4).to_string(index=False))
    print(tab.round(3).to_string(index=False))
    print(cfg[(cfg.generator == gen)].round(3).to_string(index=False))
    if len(qt):
        print(qt[['k', 'encoding', 'Q', 'a', 'b', 'mean_a', 'mean_b', 'p_holm']].round(4).to_string(index=False))
    print(dec.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
