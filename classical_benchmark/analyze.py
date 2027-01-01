"""Analysis of the TA4 benchmark: summaries, reproduction checks and paired tests (Wilcoxon + Holm).

Statistical units: offloading -> instance (20); channels static -> scenario (36 = geometry x size x
seed, mean over its 3 snapshots) with window-level counts reported descriptively; scale -> instance;
temporal -> trajectory (20). Replicates of stochastic methods are averaged within the unit first.

Usage: python analyze.py --mode smoke|full
"""
import argparse
import sys
from pathlib import Path

import cb_common as C

import numpy as np
import pandas as pd

from stats_utils import add_holm, paired_test

LABEL = {'offloading': '[CLÁSS]', 'channels': '[CLÁSS]'}


def _paired(df, unit, method_col, value_col, a, b, family, seed, extra=None):
    pa = df[df[method_col] == a].groupby(unit)[value_col].mean()
    pb = df[df[method_col] == b].groupby(unit)[value_col].mean()
    idx = pa.index.intersection(pb.index)
    r = paired_test(pa.loc[idx].values, pb.loc[idx].values, seed)
    row = dict(family=family, a=a, b=b, metric=value_col, unit='/'.join(unit) if isinstance(unit, list) else unit, **r)
    if extra:
        row.update(extra)
    return row


# ======================================================================================
def offloading(mode, out):
    d = C.RESULTS / mode / 'offloading'
    if not (d / 'global_methods.csv').exists():
        return {}
    ref = pd.read_csv(d / 'references.csv')
    g = pd.read_csv(d / 'global_methods.csv')
    sa = pd.read_csv(d / 'sa_grid.csv')
    bf = pd.read_csv(d / 'block_final.csv')
    bs = pd.read_csv(d / 'block_steps.csv')
    hw = pd.read_csv(d / 'hardware_incumbent_control.csv')
    res = {}
    # ---- global summary (replicates averaged per instance first)
    per = g.groupby(['method', 'tasks', 'seed']).agg(gap=('gap_full_pct', 'mean'), feasible=('feasible', 'min'),
                                                     beats=('beats_restricted_oracle', 'mean'), runtime=('runtime_s', 'median'),
                                                     evals=('evaluations', 'median'),
                                                     deadline=('net_deadline_success', 'mean'),
                                                     crit_viol=('net_critical_deadline_violations', 'mean'),
                                                     resp=('net_mean_response_slots', 'mean'),
                                                     p95=('net_p95_response_slots', 'mean'),
                                                     cloud=('net_cloud_share', 'mean'),
                                                     edge_u=('net_edge_utilization', 'mean')).reset_index()
    rows = []
    for meth, s in per.groupby('method'):
        rows.append(dict(method=meth, instances=len(s), mean_gap_full_pct=s.gap.mean(), median_gap_full_pct=s.gap.median(),
                         mean_gap_16=s[s.tasks == 16].gap.mean(), mean_gap_32=s[s.tasks == 32].gap.mean(),
                         optimal_instances=int((s.gap <= 1e-9).sum()), within5_instances=int((s.gap <= 5 + 1e-9).sum()),
                         beats_restricted_oracle_mean_count=float(s.beats.sum()), all_feasible=bool(s.feasible.all()),
                         runtime_median_s=s.runtime.median(), runtime_max_s=s.runtime.max(), evaluations_median=s.evals.median(),
                         deadline_success=s.deadline.mean(), critical_violations=s.crit_viol.mean(),
                         mean_response_slots=s.resp.mean(), p95_response_slots=s.p95.mean(), cloud_share=s.cloud.mean(),
                         edge_utilization=s.edge_u.mean(), label='[CLÁSS]'))
    glob = pd.DataFrame(rows).sort_values('mean_gap_full_pct')
    C.write_csv(out / 'offloading_global_summary.csv', glob.to_dict('records'))
    # ---- SA dispute grid
    sa_rows = []
    for (init, cfg), s in sa.groupby(['init', 'config']):
        k0 = s[s.sa_seed == s.seed]
        by_seed = s.groupby('sa_seed').agg(gap=('gap_full_pct', 'mean'), beats=('beats_restricted_oracle', 'sum'))
        seed_means = s.groupby(s.sa_seed - s.seed).agg(gap=('gap_full_pct', 'mean'), beats=('beats_restricted_oracle', 'sum'))
        sa_rows.append(dict(init=init, config=cfg, seeds=s.sa_seed.sub(s.seed).nunique(),
                            seed_k0_mean_gap_pct=k0.gap_full_pct.mean(), seed_k0_beats_oracle=int(k0.beats_restricted_oracle.sum()),
                            all_seeds_mean_gap_pct=s.gap_full_pct.mean(),
                            seed_mean_gap_min=seed_means.gap.min(), seed_mean_gap_max=seed_means.gap.max(),
                            beats_oracle_min=int(seed_means.beats.min()), beats_oracle_max=int(seed_means.beats.max()),
                            infeasible_runs=int((~s.feasible.astype(bool)).sum()), runs=len(s),
                            runtime_median_s=s.runtime_s.median()))
    del by_seed
    sa_tab = pd.DataFrame(sa_rows)
    C.write_csv(out / 'offloading_sa_dispute.csv', sa_tab.to_dict('records'))
    # ---- block summary
    bper = bf.groupby(['arm', 'tasks', 'seed']).agg(final=('final_cost', 'mean'), gapf=('gap_full_pct', 'mean'),
                                                    gapr=('gap_restricted_pct', 'mean'), acc=('accepted_steps', 'mean'),
                                                    ev=('evaluations', 'mean'), wall=('wall_s', 'mean'),
                                                    dl=('net_deadline_success', 'mean')).reset_index()
    exact = bper[bper.arm == 'Exact block'].set_index(['tasks', 'seed']).final
    a0 = bper[bper.arm == 'A0 incumbent only'].set_index(['tasks', 'seed']).final
    brows = []
    for arm, s in bper.groupby('arm'):
        s = s.set_index(['tasks', 'seed'])
        brows.append(dict(arm=arm, instances=len(s), mean_gap_full_pct=s.gapf.mean(), median_gap_full_pct=s.gapf.median(),
                          mean_gap_restricted_pct=s.gapr.mean(), equals_exact_block=int((np.abs(s.final - exact.loc[s.index]) < 1e-6).sum()),
                          better_than_A0=int((s.final < a0.loc[s.index] - 1e-6).sum()),
                          mean_accepted_steps=s.acc.mean(), mean_evaluations_per_instance=s.ev.mean(),
                          mean_wall_s=s.wall.mean(), deadline_success=s.dl.mean(), label='[CLÁSS]'))
    st = bs.groupby('arm').agg(block_found_optimum_rate=('block_found_optimum', 'mean'),
                               incumbent_is_block_optimum_rate=('incumbent_is_block_optimum', 'mean'))
    btab = pd.DataFrame(brows).set_index('arm').join(st).reset_index().sort_values('mean_gap_full_pct')
    C.write_csv(out / 'offloading_block_summary.csv', btab.to_dict('records'))
    # ---- reproduction of the original integration arms
    orig = pd.read_csv(C.REPO / 'effectiveness_study/results/offloading_integration/results.csv')
    repro = []
    for arm in ['Uniform', 'Warm P0', 'Uniform + local', 'Warm P0 + local', 'Exact block', 'Local block']:
        mine = bf[(bf.arm == arm) & (bf.replicate == 0)].set_index(['tasks', 'seed']).final_cost
        theirs = orig[orig.method == arm].set_index(['tasks', 'seed']).final_cost
        idx = mine.index.intersection(theirs.index)
        repro.append(dict(arm=arm, instances=len(idx), identical=int((np.abs(mine.loc[idx] - theirs.loc[idx]) < 1e-6).sum())))
    C.write_csv(out / 'offloading_reproduction_check.csv', repro)
    # existing QAOA rows (SIM-ID, circular training) joined for comparison
    qrows = orig[orig.method.str.startswith('QAOA')][['tasks', 'seed', 'method', 'final_cost', 'gap_full_pct', 'gap_restricted_pct']]
    qrows = qrows.rename(columns={'method': 'arm', 'final_cost': 'final'}).assign(source='existing results.csv [SIM-ID, circular training]')
    # ---- paired tests
    seed = 20261213
    gtests = []
    gp = per.copy()
    unit = ['tasks', 'seed']
    pairs = [('Greedy priority_aware', 'Restricted oracle (MILP, 2 alternatives)'),
             ('Greedy priority_aware', 'A0 incumbent only (= greedy_arrival)'),
             ('Multistart LS (6000 evals)', 'Greedy priority_aware'),
             ('GRASP (6000 evals, RCL 3)', 'Greedy priority_aware'),
             ('SA 2000x3 from greedy_arrival', 'SA 2000x3 from priority_aware'),
             ('SA 2000x3 from random', 'SA 2000x3 from greedy_arrival'),
             ('SA 6000x1 from greedy_arrival', 'SA 6000x1 from priority_aware'),
             ('SA 6000x1 from random', 'SA 6000x1 from greedy_arrival'),
             ('SA 2000x3 from best_greedy', 'Greedy best_greedy'),
             ('CP-SAT (OR-Tools, 1 worker)', 'Full MILP (HiGHS)')]
    for a, b in pairs:
        if a in set(gp.method) and b in set(gp.method):
            gtests.append(_paired(gp, unit, 'method', 'gap', a, b, 'OFF-G (gap_full_pct)', seed,
                                  {'primary': (a, b) == ('Greedy priority_aware', 'Restricted oracle (MILP, 2 alternatives)')}))
    # block: Exact block vs priority_aware (H2) uses global table
    eb = bper[bper.arm == 'Exact block'][['tasks', 'seed', 'gapf']].rename(columns={'gapf': 'gap'}).assign(method='Exact block (pipeline)')
    pa = gp[gp.method == 'Greedy priority_aware'][['tasks', 'seed', 'gap']].assign(method='Greedy priority_aware')
    both = pd.concat([eb, pa])
    gtests.append(_paired(both, unit, 'method', 'gap', 'Greedy priority_aware', 'Exact block (pipeline)', 'OFF-G (gap_full_pct)', seed,
                          {'primary': True, 'hypothesis': 'H2'}))
    add_holm(gtests)
    btests = []
    arms = sorted(set(bper.arm))
    bb = bper.rename(columns={'final': 'final_cost'})
    for arm in arms:
        if arm != 'Exact block':
            btests.append(_paired(bb, unit, 'arm', 'final_cost', arm, 'Exact block', 'OFF-B vs Exact block', seed, {'hypothesis': 'H3'}))
    for arm in arms:
        if arm != 'A0 incumbent only':
            btests.append(_paired(bb, unit, 'arm', 'final_cost', arm, 'A0 incumbent only', 'OFF-B vs A0', seed, {'hypothesis': 'H4'}))
    qq = pd.concat([bb[['tasks', 'seed', 'arm', 'final_cost']], qrows.rename(columns={'final': 'final_cost'})[['tasks', 'seed', 'arm', 'final_cost']]])
    for qa_arm in ['QAOA standard', 'QAOA standard + local', 'QAOA warm + local']:
        for cl in ['Uniform + local [eval256]', 'SA block (incumbent start)', 'Multistart block', 'A0 incumbent only']:
            btests.append(_paired(qq, unit, 'arm', 'final_cost', qa_arm, cl, 'OFF-B QAOA(existing, circular) vs classical', seed,
                                  {'note': 'QAOA rows from effectiveness_study/results/offloading_integration/results.csv [SIM-ID]'}))
    for fam in set(r['family'] for r in btests):
        add_holm([r for r in btests if r['family'] == fam])
    satests = []
    sa_inst = sa.groupby(['tasks', 'seed', 'init', 'config']).gap_full_pct.mean().reset_index()
    for cfg in sorted(set(sa_inst.config)):
        s = sa_inst[sa_inst.config == cfg]
        for a, b in [('greedy_arrival', 'priority_aware'), ('greedy_arrival', 'random'), ('priority_aware', 'random'),
                     ('best_greedy', 'priority_aware')]:
            satests.append(_paired(s, unit, 'init', 'gap_full_pct', a, b, f'OFF-SA init ({cfg}, seed-averaged)', seed,
                                   {'hypothesis': 'H5', 'config': cfg}))
    add_holm(satests)
    C.write_csv(out / 'offloading_paired_tests.csv', gtests + btests + satests)
    # ---- hardware incumbent-only control
    ho = hw[hw.problem == 'offloading']
    hc = hw[hw.problem == 'channels']
    hrow = dict(offloading_instances=len(ho), offloading_incumbent_within5=int(ho.incumbent_within5_restricted.sum()),
                offloading_incumbent_is_optimum=int(ho.incumbent_is_restricted_optimum.sum()),
                offloading_mean_restricted_vs_full_gap_pct=float(ho.restricted_vs_full_gap_pct.mean()),
                offloading_priority_aware_within5_full=int(ho.priority_aware_within5_full.sum()),
                offloading_priority_aware_mean_gap_full_pct=float(ho.priority_aware_gap_full_pct.mean()),
                channels_instances=len(hc), channels_incumbent_within5=int(hc.incumbent_within5_restricted.sum()),
                channels_incumbent_is_optimum=int(hc.incumbent_is_restricted_optimum.sum()))
    for col in [c for c in hw.columns if c.startswith('HW_')]:
        hrow[f'offloading_{col}_mean'] = float(ho[col].mean())
        hrow[f'channels_{col}_mean'] = float(hc[col].mean())
    C.save_json(out / 'offloading_hardware_incumbent_summary.json', hrow)
    res.update(global_summary=glob, block_summary=btab, sa=sa_tab, repro=repro, hardware=hrow,
               refs=dict(milp_optimal=int((ref.milp_status == 'OPTIMAL').sum()), milp_max_s=float(ref.milp_runtime_s.max()),
                         restricted_gap_mean=float(ref.restricted_oracle_gap_pct.mean()),
                         restricted_gap_median=float(ref.restricted_oracle_gap_pct.median())))
    return res


# ======================================================================================
def channels(mode, out):
    d = C.RESULTS / mode / 'channels'
    res = {}
    seed = 20261214
    tests = []
    summaries = []
    for name in ['static108', 'scale84', 'temporal']:
        f = d / f'{name}_methods.csv'
        if not f.exists():
            continue
        m = pd.read_csv(f)
        m['within_window'] = m.runtime_s <= 2.0
        keys = ['set', 'links', 'method']
        agg = m.groupby(keys).agg(rows=('cost', 'size'), solved=('solved', 'mean'), mean_gap_pct=('gap_pct', 'mean'),
                                  max_gap_pct=('gap_pct', 'max'), optimal_rate=('is_optimal', 'mean'),
                                  mean_gap_best_known_pct=('gap_best_known_pct', 'mean'),
                                  deadline_success=('deadline_success', 'mean'), critical_success=('critical_deadline_success', 'mean'),
                                  min_sinr_db=('min_sinr_db', 'mean'), sum_rate_mbps=('sum_rate_mbps', 'mean'),
                                  switches=('switches', 'mean'), tx_energy_j=('tx_energy_j', 'mean'),
                                  mean_latency_ms=('mean_latency_ms', 'mean'), p95_latency_ms=('p95_latency_ms', 'mean'),
                                  runtime_median_s=('runtime_s', 'median'), runtime_max_s=('runtime_s', 'max'),
                                  within_2s_window=('within_window', 'mean')).reset_index()
        agg['label'] = '[CLÁSS]'
        summaries.append(agg)
        # statistical unit
        if name == 'static108':
            unit = ['scenario']
        elif name == 'scale84':
            m['instance'] = m.family + '_' + m.links.astype(str) + '_' + m.seed_offset.astype(str)
            unit = ['instance']
        else:
            unit = ['trajectory']
        value = 'gap_pct' if name != 'scale84' else 'gap_best_known_pct'
        sub = m if name != 'scale84' else m[m.links >= 24]
        base_method = 'Exact enumeration' if name != 'scale84' else 'GW-SDP + local'
        fam = f'CH-{name} ({value})'
        fam_tests = []
        for meth in sorted(set(sub.method)):
            if meth == base_method:
                continue
            fam_tests.append(_paired(sub, unit, 'method', value, meth, base_method, fam, seed, {'hypothesis': 'H7/H8'}))
        add_holm(fam_tests)
        tests += fam_tests
        if name == 'scale84':
            cert = m[m.method.isin(['MILP (HiGHS)', 'CP-SAT (1 worker)'])].copy()
            cert['certified'] = cert['status'] == 'OPTIMAL'
            res['scale_certification'] = cert.groupby(['method', 'links']).certified.mean().unstack().round(3).to_dict()
    if summaries:
        C.write_csv(out / 'channel_methods_summary.csv', pd.concat(summaries).to_dict('records'))
    # ---- service alignment
    al_rows = []
    srv_tests = []
    for name, unit in [('static108', 'scenario'), ('scale84', None), ('temporal', 'trajectory')]:
        f = d / f'{name}_service_alignment.csv'
        if not f.exists() or f.stat().st_size == 0:
            continue
        a = pd.read_csv(f)
        if name == 'scale84':
            a['instance'] = a.family + '_' + a.links.astype(str) + '_' + a.seed_offset.astype(str)
        for n, s in list(a.groupby('n')) + [('all', a)]:
            row = dict(set=name, n=n, windows=len(s), service_feasible_95=int(s.service_feasible_95.sum()))
            for v in ['proxy', 'threshold_weighted', 'service_lex', 'service_constrained']:
                if f'{v}_deadline_shortfall_pp' not in s:
                    continue
                row[f'{v}_misses_reachable'] = int(s[f'{v}_misses_reachable_deadline'].fillna(False).astype(bool).sum())
                row[f'{v}_deadline_shortfall_pp_mean'] = float(s[f'{v}_deadline_shortfall_pp'].mean())
                row[f'{v}_critical_shortfall_pp_mean'] = float(s[f'{v}_critical_shortfall_pp'].mean())
                row[f'{v}_min_sinr_shortfall_db_median'] = float(s[f'{v}_min_sinr_shortfall_db'].median())
                row[f'{v}_proxy_gap_pct_mean'] = float(s[f'{v}_proxy_gap_pct'].mean())
                row[f'{v}_meets_service_95'] = int(s[f'{v}_meets_service_95'].fillna(False).astype(bool).sum())
                row[f'{v}_deadline_success_mean'] = float(s[f'{v}_deadline_success'].mean())
                row[f'{v}_critical_success_mean'] = float(s[f'{v}_critical_deadline_success'].mean())
            al_rows.append(row)
        if unit is None:
            continue
        long = []
        for v in ['proxy', 'threshold_weighted', 'service_lex']:
            t = a[[unit, f'{v}_deadline_shortfall_pp', f'{v}_critical_shortfall_pp', f'{v}_proxy_gap_pct', f'{v}_min_sinr_shortfall_db']].copy()
            t.columns = [unit, 'deadline_shortfall_pp', 'critical_shortfall_pp', 'proxy_gap_pct', 'min_sinr_shortfall_db']
            t['variant'] = v
            long.append(t)
        long = pd.concat(long)
        fam = []
        for metric in ['deadline_shortfall_pp', 'critical_shortfall_pp', 'proxy_gap_pct', 'min_sinr_shortfall_db']:
            fam.append(_paired(long, [unit], 'variant', metric, 'threshold_weighted', 'proxy', f'CH-SERVICE {name}', seed,
                               {'hypothesis': 'H11', 'primary': metric in ('deadline_shortfall_pp', 'critical_shortfall_pp')}))
        add_holm(fam)
        srv_tests += fam
        # window-level sensitivity (not the primary unit)
        wl = long.copy()
        wl['window'] = np.tile(np.arange(len(a)), 3)
        for metric in ['deadline_shortfall_pp', 'critical_shortfall_pp']:
            srv_tests.append(_paired(wl, ['window'], 'variant', metric, 'threshold_weighted', 'proxy',
                                     f'CH-SERVICE {name} (window-level sensitivity)', seed, {'hypothesis': 'H11-sens'}))
    C.write_csv(out / 'channel_service_alignment_summary.csv', al_rows)
    # ---- closed loop
    f = d / 'temporal_closed_loop.csv'
    cl_tests = []
    if f.exists():
        c = pd.read_csv(f)
        c['within_window'] = c.runtime_s <= 2.0
        cagg = c.groupby('policy').agg(windows=('cost', 'size'), mean_gap_pct=('gap_pct', 'mean'),
                                       switches_per_window=('switches', 'mean'), deadline_success=('deadline_success', 'mean'),
                                       critical_success=('critical_deadline_success', 'mean'), min_sinr_db=('min_sinr_db', 'mean'),
                                       sum_rate_mbps=('sum_rate_mbps', 'mean'), tx_energy_j=('tx_energy_j', 'mean'),
                                       mean_latency_ms=('mean_latency_ms', 'mean'), p95_latency_ms=('p95_latency_ms', 'mean'),
                                       runtime_median_s=('runtime_s', 'median'), runtime_max_s=('runtime_s', 'max'),
                                       within_2s_window=('within_window', 'mean')).reset_index()
        C.write_csv(out / 'channel_closed_loop_summary.csv', cagg.to_dict('records'))
        for metric in ['switches', 'gap_pct', 'deadline_success', 'critical_deadline_success', 'min_sinr_db', 'tx_energy_j']:
            fam = []
            for pol in sorted(set(c.policy)):
                if pol != 'Exact (myopic re-solve)':
                    fam.append(_paired(c, ['trajectory'], 'policy', metric, pol, 'Exact (myopic re-solve)',
                                       f'CH-CLOSED-LOOP {metric}', seed, {'hypothesis': 'H9/H11'}))
            add_holm(fam)
            cl_tests += fam
        res['closed_loop'] = cagg
    C.write_csv(out / 'channel_paired_tests.csv', tests + srv_tests + cl_tests)
    res['alignment'] = al_rows
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    args = ap.parse_args()
    out = C.RESULTS / args.mode / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    started = C.now()
    o = offloading(args.mode, out)
    c = channels(args.mode, out)
    summary = {}
    if o:
        summary['offloading'] = dict(references=o['refs'], hardware_incumbent=o['hardware'], reproduction=o['repro'])
    if c:
        summary['channels'] = dict(alignment=c.get('alignment'), scale_certification=c.get('scale_certification'))
    C.save_json(out / 'summary.json', summary)
    C.write_manifest(out, script='classical_benchmark/analyze.py', args=vars(args), seeds={'bootstrap': [20261213, 20261214]},
                     started_utc=started, ended_utc=C.now(), extra={'status': 'complete'})
    print('analysis written to', out)


if __name__ == '__main__':
    sys.exit(main())
