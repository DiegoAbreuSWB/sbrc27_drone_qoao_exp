"""EXP-03 analysis: per-instance tables, loss decomposition, pre-registered tests, figures.

Reference value per instance (stated in every table as `ref_type`):
  'optimum'      MILP (HiGHS) or CP-SAT proved optimality -> gaps are gaps to the optimum;
  'best_known'   neither proved optimality in its time limit -> gaps are to the best feasible
                 cost found by any method, and `gap_lb_pct` is reported against the best
                 certified lower bound (max of MILP / CP-SAT / LP bounds).
Statistics: unit = instance; bootstrap 95% CI of means (10 000 resamples); paired two-sided
Wilcoxon signed-rank (zeros dropped); Holm within each pre-registered family
(classical_benchmark/stats_utils.py).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from classical_benchmark import stats_utils as SU

LEVEL_ORDER = ['c1', 'het', 'comm', 'energy', 'full']
LEVEL_LABEL = {'c1': 'C1 (controle)', 'het': 'het', 'comm': '+com', 'energy': '+energia', 'full': '+variação temporal'}
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
TEXT = '#191919'
TEXT2 = '#666666'
GRID = '#e6e6e6'
BOOT_SEED = 20261214
# C1 control instances (C1 EVAL seeds) that were run during the EXP-03 design exploration, before the
# pre-registration (declared in preregistration.json); a sensitivity analysis excludes them.
EXPLORED_C1 = {'c1_n16_s9101600', 'c1_n16_s9101601', 'c1_n16_s9101602', 'c1_n32_s9103200', 'c1_n32_s9103201',
               'c1_n32_s9103202'}


# ============================================================================= helpers
def _save_csv(path, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r)) if rows else []
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    tmp.replace(path)


def _save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_default), encoding='utf-8')
    tmp.replace(path)


def _default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def gap(v, ref):
    if v is None or ref is None:
        return None
    return 100.0 * (v - ref) / abs(ref)


def mean_ci(vals, seed=BOOT_SEED):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return dict(n=0, mean=None, ci_low=None, ci_high=None, median=None)
    lo, hi = SU.bootstrap_ci(v, seed)
    return dict(n=int(len(v)), mean=float(v.mean()), ci_low=lo, ci_high=hi, median=float(np.median(v)))


# ============================================================================= assembly
def method_names(cfg):
    Q, d, p = cfg['Q'], cfg['dstar'], cfg['passes']
    return dict(
        pipeline=f'LNS lr+ref Q{Q} {d} x{p}', pipeline_raw=f'LNS lr Q{Q} {d} x{p}',
        exact_d=f'LNS exact Q{Q} {d} x{p}', exact_base=f'LNS exact Q{Q} base x{p}',
        exact_base4=f"LNS exact Q{Q} base x{cfg['passes_more']}",
        argmin_d=f'LNS argmin2l Q{Q} {d} x{p}', argmin_base=f'LNS argmin2l Q{Q} base x{p}',
        lr_base=f'LNS lr Q{Q} base x{p}', lrref_base=f'LNS lr+ref Q{Q} base x{p}',
        std=f'LNS standard Q{Q} {d} x{p}', stdref=f'LNS standard+ref Q{Q} {d} x{p}',
        warm=f'LNS warm Q{Q} {d} x{p}', warmref=f'LNS warm+ref Q{Q} {d} x{p}',
        unif=f'LNS uniform Q{Q} {d} x{p}', unifref=f'LNS uniform+ref Q{Q} {d} x{p}',
        unif_base=f'LNS uniform Q{Q} base x{p}', unifref_base=f'LNS uniform+ref Q{Q} base x{p}',
        lrex=f'LNS lr[exact] Q{Q} {d} x{p}', lrexref=f'LNS lr+ref[exact] Q{Q} {d} x{p}')


def assemble(results, cfg):
    by = {}
    for r in results:
        by.setdefault(r['instance']['name'], {})[r['part']] = r
    insts, rows = [], []
    for name in sorted(by):
        parts = by[name]
        if 'ref' not in parts or 'pipe' not in parts:
            continue
        ref, pipe = parts['ref'], parts['pipe']
        spec, summ = ref['instance'], ref['instance_summary']
        mrows = [dict(r) for r in ref['rows'] if r['method'] != 'LP relaxation'] + [dict(r) for r in pipe['rows']]
        lp = next(r for r in ref['rows'] if r['method'] == 'LP relaxation')
        milp = next(r for r in ref['rows'] if r['method'] == 'MILP (HiGHS)')
        cps = next(r for r in ref['rows'] if r['method'].startswith('CP-SAT'))
        feas_costs = [r['cost'] for r in mrows if r.get('cost') is not None and r.get('feasible', True)]
        best = min(feas_costs)
        bounds = [b for b in (lp['bound'], milp.get('bound'), cps.get('bound')) if b is not None]
        lb = max(bounds)
        if milp.get('optimal'):
            F, rtype = milp['cost'], 'optimum'
        elif cps.get('optimal'):
            F, rtype = cps['cost'], 'optimum'
        else:
            F, rtype = best, 'best_known'
        assert best >= F - 1e-6 * abs(F), f'{name}: a method beat the proven optimum'
        sel = {(s['generator'], s['k']): s for s in pipe['selection']}
        r3 = sel.get(('lp_pa', cfg['k']))
        inst = dict(instance=name, level=spec['level'], n=spec['n'], rho=spec['rho'], seed=spec['seed'],
                    cohort=spec['cohort'], options_per_task=summ['options_per_task'], cells=summ['cells'],
                    realised_rho_edge=summ.get('realised_rho_edge'), realised_rho_link=summ.get('realised_rho_link'),
                    ref_value=F, ref_type=rtype, best_lower_bound=lb, best_known=best,
                    certified_gap_of_ref_pct=gap(F, lb), milp_status=milp.get('status'), milp_time_s=milp['runtime_s'],
                    milp_optimal=milp.get('optimal'), cpsat_status=cps.get('status'), cpsat_time_s=cps['runtime_s'],
                    cpsat_optimal=cps.get('optimal'), lp_gap_pct=gap(F, lp['bound']),
                    lp_integral=lp.get('lp_integral'), lp_fractional_tasks=lp.get('lp_fractional_tasks'),
                    start_cost=pipe['start_cost'], start_gap_pct=gap(pipe['start_cost'], F),
                    restricted_cost=r3['cost'] if r3 else None, restricted_optimal=r3['optimal'] if r3 else None,
                    joint_qubits=spec['n'] * (cfg['k'] - 1), explored_during_design=name in EXPLORED_C1)
        for (g_, k_), s in sel.items():
            inst[f'sel_{g_}_k{k_}_gap_pct'] = gap(s['cost'], F)
            inst[f'sel_{g_}_k{k_}_optimal'] = s['optimal']
        for rr in pipe.get('resources', []):
            for key in ('qubits', 'twol_2body', 'twol_logical_cx_per_layer', 'exact_terms', 'exact_logical_cx_per_layer',
                        'exact_max_weight', 'penalty_to_spread', 'feasible_choice_fraction'):
                inst.setdefault(f'res_{key}', []).append(rr[key])
        for key in [k for k in inst if k.startswith('res_')]:
            inst[key] = float(np.mean(inst[key]))
        insts.append(inst)
        for r in mrows:
            m = r.get('metrics') or {}
            rows.append(dict(instance=name, level=spec['level'], n=spec['n'], rho=spec['rho'], method=r['method'],
                             family=r['family'], cost=r.get('cost'), feasible=r.get('feasible'),
                             gap_pct=gap(r.get('cost'), F), gap_lb_pct=gap(r.get('cost'), lb), ref_type=rtype,
                             runtime_s=r['runtime_s'], status=r.get('status'), blocks=r.get('blocks'),
                             accepted=r.get('accepted'), shots=r.get('shots'),
                             training_evaluations=r.get('training_evaluations'), training_shots=r.get('training_shots'),
                             refinement_evaluations=r.get('refinement_evaluations'), max_qubits=r.get('max_qubits'),
                             argmin_infeasible=r.get('argmin_infeasible'), argmin_blocks=r.get('argmin_blocks'),
                             mean_p_block_opt=r.get('mean_p_block_opt'),
                             mean_p_uniform_block_opt=r.get('mean_p_uniform_block_opt'),
                             mean_p_improving=r.get('mean_p_improving'),
                             mean_p_uniform_improving=r.get('mean_p_uniform_improving'),
                             served_tasks=m.get('served_tasks'), dropped_tasks=m.get('dropped_tasks'),
                             deadline_violations=m.get('deadline_violations'),
                             critical_violations=m.get('critical_violations'),
                             latency_mean_s=m.get('latency_mean_s'), latency_mean_slots=m.get('latency_mean_slots'),
                             uav_energy_J=m.get('uav_energy_J'), edge_utilization=m.get('edge_utilization'),
                             link_utilization=m.get('link_utilization'), cell_utilization=m.get('cell_utilization'),
                             local_utilization=m.get('local_utilization'), bat_utilization=m.get('bat_utilization'),
                             cloud_tasks=m.get('cloud_tasks'), edge_tasks=m.get('edge_tasks'),
                             local_tasks=m.get('local_tasks')))
    return insts, rows


def pivot(rows, key='gap_pct'):
    out = {}
    for r in rows:
        out.setdefault(r['instance'], {})[r['method']] = r[key]
    return out


# ============================================================================= loss decomposition
def decomposition(insts, piv, M):
    rows = []
    for inst in insts:
        p = piv[inst['instance']]
        F = 0.0
        sel = inst['sel_lp_pa_k3_gap_pct'] if 'sel_lp_pa_k3_gap_pct' in inst else None
        for dname, ex, am, lr, lrr in (('dstar', M['exact_d'], M['argmin_d'], M['pipeline_raw'], M['pipeline']),
                                       ('base', M['exact_base'], M['argmin_base'], M['lr_base'], M['lrref_base'])):
            if any(x not in p for x in (ex, am, lr, lrr)) or sel is None:
                continue
            row = dict(instance=inst['instance'], level=inst['level'], n=inst['n'], rho=inst['rho'], decomp=dname,
                       ref_type=inst['ref_type'], start_gap=inst['start_gap_pct'],
                       selection=sel - F, decomposition=p[ex] - sel, representation=p[am] - p[ex],
                       algorithm=p[lr] - p[am], noise=None, refinement=p[lrr] - p[lr], final_raw=p[lr], final=p[lrr],
                       exact_lns=p[ex])
            for tag, raw in (('standard', M['std']), ('warm', M['warm']), ('uniform', M['unif'])):
                if dname == 'dstar' and raw in p:
                    row[f'algorithm_{tag}'] = p[raw] - p[am]
            if dname == 'dstar' and M['lrex'] in p:
                row['algorithm_lr_exactrep'] = p[M['lrex']] - p[ex]
            rows.append(row)
    return rows


# ============================================================================= statistics
def paired(piv, insts, a, b, label, family, subset=None, seed=BOOT_SEED):
    names = [i['instance'] for i in insts if (subset is None or subset(i))]
    xa = [piv[nm].get(a) for nm in names]
    xb = [piv[nm].get(b) for nm in names]
    ok = [(x, y) for x, y in zip(xa, xb) if x is not None and y is not None]
    if len(ok) < 2:
        return None
    xa, xb = zip(*ok)
    t = SU.paired_test(xa, xb, seed)
    t.update(comparison=label, a=a, b=b, family=family, metric='gap_pct (a - b; negative = a better)')
    return t


def tests(insts, piv, M, cfg):
    ext = lambda i: i['level'] != 'c1'  # noqa: E731
    c1 = lambda i: i['level'] == 'c1'  # noqa: E731
    fam = []
    spec = [
        ('H1 decomposition: D* vs base (exact oracle), ext', M['exact_d'], M['exact_base'], ext),
        ('H1 decomposition: D* vs base (exact oracle), C1', M['exact_d'], M['exact_base'], c1),
        ('H1b equal block budget: D* x2 vs base x4 (exact oracle), ext', M['exact_d'], M['exact_base4'], ext),
        ('H2 representation: 2-local argmin vs exact oracle (D*), ext', M['argmin_d'], M['exact_d'], ext),
        ('H3 algorithm: LR-QAOA raw vs 2-local argmin (D*), ext', M['pipeline_raw'], M['argmin_d'], ext),
        ('H3 algorithm: LR-QAOA raw vs uniform raw (D*), ext', M['pipeline_raw'], M['unif'], ext),
        ('H3 algorithm: LR-QAOA+ref vs uniform+ref (D*), ext', M['pipeline'], M['unifref'], ext),
        ('H3 algorithm: standard QAOA raw vs LR raw (D*), ext', M['std'], M['pipeline_raw'], ext),
        ('H3 algorithm: warm-start QAOA raw vs LR raw (D*), ext', M['warm'], M['pipeline_raw'], ext),
        ('H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs SA, ext', M['pipeline'], 'SA', ext),
        ('H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs PA greedy, ext', M['pipeline'], 'Greedy priority_aware', ext),
        ('H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs exact-oracle LNS (D*), ext', M['pipeline'], M['exact_d'], ext),
        ('H4 hybrid vs classical: TA-QAOA (LR+ref, D*) vs SA, C1', M['pipeline'], 'SA', c1),
    ]
    for label, a, b, sub in spec:
        t = paired(piv, insts, a, b, label, 'primary', sub)
        if t:
            fam.append(t)
    SU.add_holm(fam, 'p_value', 'p_holm')
    # sensitivity: C1 comparisons without the instances seen during the design exploration
    sens = []
    c1x = lambda i: i['level'] == 'c1' and i['instance'] not in EXPLORED_C1  # noqa: E731
    for label, a, b in (('H1 D* vs base (exact), C1 without explored', M['exact_d'], M['exact_base']),
                        ('H4 TA-QAOA vs SA, C1 without explored', M['pipeline'], 'SA')):
        t = paired(piv, insts, a, b, label, 'sensitivity', c1x)
        if t:
            sens.append(t)
    # exploratory: key comparisons per regime (Holm within this family)
    exp = []
    regimes = []
    for lv in LEVEL_ORDER:
        regimes.append((f'level={lv}', lambda i, lv=lv: i['level'] == lv))
    for n in sorted({i['n'] for i in insts}):
        regimes.append((f'n={n} ext', lambda i, n=n: i['n'] == n and i['level'] != 'c1'))
    for rho in sorted({i['rho'] for i in insts if i['level'] == 'full' and i['rho'] is not None}):
        regimes.append((f'full rho={rho}', lambda i, rho=rho: i['level'] == 'full' and i['rho'] == rho))
    for rlabel, sub in regimes:
        for label, a, b in (('D* vs base (exact)', M['exact_d'], M['exact_base']),
                            ('TA-QAOA vs SA', M['pipeline'], 'SA'),
                            ('LR raw vs uniform raw', M['pipeline_raw'], M['unif']),
                            ('argmin2l vs exact', M['argmin_d'], M['exact_d'])):
            t = paired(piv, insts, a, b, f'{label} [{rlabel}]', 'exploratory', sub)
            if t:
                exp.append(t)
    SU.add_holm(exp, 'p_value', 'p_holm')
    return fam, exp + sens


def trends(insts, piv, M):
    from scipy.stats import spearmanr
    out = []

    def corr(label, xs, ys):
        xy = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
        if len(xy) < 5 or len({x for x, _ in xy}) < 2:
            return
        x, y = zip(*xy)
        r = spearmanr(x, y)
        out.append(dict(trend=label, n=len(xy), spearman_rho=float(r.statistic), p_value=float(r.pvalue)))

    ext = [i for i in insts if i['level'] != 'c1']
    d = lambda i, a, b: (piv[i['instance']].get(a) - piv[i['instance']].get(b)  # noqa: E731
                         if piv[i['instance']].get(a) is not None and piv[i['instance']].get(b) is not None else None)
    corr('TA-QAOA minus SA gap vs n (ext)', [i['n'] for i in ext], [d(i, M['pipeline'], 'SA') for i in ext])
    full = [i for i in ext if i['level'] == 'full']
    corr('TA-QAOA minus SA gap vs rho (full)', [i['rho'] for i in full], [d(i, M['pipeline'], 'SA') for i in full])
    lad = [i for i in ext if i['rho'] == 1.0]
    corr('TA-QAOA minus SA gap vs ladder level index (rho=1)', [LEVEL_ORDER.index(i['level']) for i in lad],
         [d(i, M['pipeline'], 'SA') for i in lad])
    corr('decomposition loss (exact D*) vs n (ext)', [i['n'] for i in ext],
         [(piv[i['instance']].get(M['exact_d']) - i['sel_lp_pa_k3_gap_pct']) if piv[i['instance']].get(M['exact_d']) is not None else None for i in ext])
    corr('selection loss (k=3) vs ladder level index (rho=1)', [LEVEL_ORDER.index(i['level']) for i in lad],
         [i.get('sel_lp_pa_k3_gap_pct') for i in lad])
    corr('selection loss (k=3) vs rho (full)', [i['rho'] for i in full], [i.get('sel_lp_pa_k3_gap_pct') for i in full])
    corr('MILP time vs n (ext)', [i['n'] for i in ext], [i['milp_time_s'] for i in ext])
    return out


# ============================================================================= summaries
def regime_key(i):
    return (i['level'], i['n'], i['rho'])


def summaries(insts, rows, piv, M, dec_rows):
    methods = sorted({r['method'] for r in rows})
    out = []
    groups = {}
    for i in insts:
        groups.setdefault(('all-ext' if i['level'] != 'c1' else 'all-c1',), []).append(i)
        groups.setdefault((f"level={i['level']}",), []).append(i)
        groups.setdefault((f"level={i['level']}", f"n={i['n']}"), []).append(i)
        if i['level'] != 'c1':
            groups.setdefault((f"n={i['n']} ext",), []).append(i)
        if i['level'] == 'full':
            groups.setdefault((f"full rho={i['rho']}",), []).append(i)
            groups.setdefault((f"full rho={i['rho']}", f"n={i['n']}"), []).append(i)
    rt = {}
    for r in rows:
        rt.setdefault((r['instance'], r['method']), r)
    for g, members in sorted(groups.items()):
        for m in methods:
            vals = [piv[i['instance']].get(m) for i in members]
            if all(v is None for v in vals):
                continue
            mc = mean_ci(vals)
            times = [rt[(i['instance'], m)]['runtime_s'] for i in members if (i['instance'], m) in rt]
            extra = {}
            for key in ('served_tasks', 'deadline_violations', 'dropped_tasks', 'latency_mean_s', 'uav_energy_J',
                        'edge_utilization', 'link_utilization', 'blocks', 'shots', 'training_evaluations',
                        'training_shots', 'max_qubits', 'mean_p_block_opt', 'mean_p_uniform_block_opt'):
                xs = [rt[(i['instance'], m)][key] for i in members if (i['instance'], m) in rt
                      and rt[(i['instance'], m)].get(key) is not None]
                extra[key] = float(np.mean(xs)) if xs else None
            out.append(dict(group=' & '.join(g), method=m, n_inst=mc['n'], gap_mean=mc['mean'], gap_ci_low=mc['ci_low'],
                            gap_ci_high=mc['ci_high'], gap_median=mc['median'],
                            runtime_median_s=float(np.median(times)) if times else None,
                            runtime_mean_s=float(np.mean(times)) if times else None, **extra))
    dsum = []
    dgroups = {}
    for r in dec_rows:
        dgroups.setdefault((r['decomp'], 'all-ext' if r['level'] != 'c1' else 'all-c1'), []).append(r)
        dgroups.setdefault((r['decomp'], f"level={r['level']}"), []).append(r)
        if r['level'] != 'c1':
            dgroups.setdefault((r['decomp'], f"n={r['n']} ext"), []).append(r)
        if r['level'] == 'full':
            dgroups.setdefault((r['decomp'], f"full rho={r['rho']}"), []).append(r)
    comps = ['selection', 'decomposition', 'representation', 'algorithm', 'refinement', 'final_raw', 'final', 'start_gap',
             'algorithm_standard', 'algorithm_warm', 'algorithm_uniform', 'algorithm_lr_exactrep']
    for (dn, g), members in sorted(dgroups.items()):
        row = dict(decomp=dn, group=g, n_inst=len(members))
        for c in comps:
            mc = mean_ci([m.get(c) for m in members])
            row[c] = mc['mean']
            row[f'{c}_ci'] = [mc['ci_low'], mc['ci_high']]
        dsum.append(row)
    return out, dsum


# ============================================================================= figures
def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                         'ytick.color': TEXT2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'lines.linewidth': 2.0, 'lines.markersize': 5,
                         'axes.axisbelow': True})
    return plt


def _savefig(fig, fdir, name):
    fdir.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(fdir / f'{name}.{ext}', dpi=200 if ext == 'png' else None, bbox_inches='tight')


def _line(ax, xs, groups, piv, methods, labels, xlabel, ylabel, logy=False, value=None):
    for j, (m, lab) in enumerate(zip(methods, labels)):
        mx, my, lo, hi = [], [], [], []
        for x, members in zip(xs, groups):
            vals = [value(i, m) if value else piv[i['instance']].get(m) for i in members]
            mc = mean_ci(vals)
            if mc['mean'] is None:
                continue
            mx.append(x)
            my.append(mc['mean'])
            lo.append(mc['ci_low'])
            hi.append(mc['ci_high'])
        if not mx:
            continue
        c = PALETTE[j % len(PALETTE)]
        ax.plot(mx, my, color=c, marker=MARKERS[j % len(MARKERS)], label=lab, zorder=3)
        ax.fill_between(mx, lo, hi, color=c, alpha=0.12, linewidth=0, zorder=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale('log')


def figures(insts, rows, piv, M, dec_rows, fdir, cfg):
    plt = _style()
    ext = [i for i in insts if i['level'] != 'c1']
    c1 = [i for i in insts if i['level'] == 'c1']
    sizes = sorted({i['n'] for i in insts})
    meth = ['Greedy priority_aware', 'SA', M['exact_base'], M['exact_d'], M['pipeline_raw'], M['pipeline'], M['unifref']]
    labs = ['Guloso PA', 'SA', 'LNS exato (base)', f'LNS exato ({cfg["dstar"]})', 'TA-QAOA LR bruto',
            'TA-QAOA LR + ref.', 'Uniforme + ref.']
    # ---- F1 gap vs size
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for ax, members, title in ((axs[0], ext, 'Instâncias estendidas (todas)'), (axs[1], c1, 'Controle C1')):
        xs = [n for n in sizes if any(i['n'] == n for i in members)]
        _line(ax, xs, [[i for i in members if i['n'] == n] for n in xs], piv, meth, labs, 'tarefas (n)',
              'gap ao ótimo / melhor conhecido (%)')
        ax.set_xscale('log', base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_title(title, color=TEXT, fontsize=9)
    axs[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=7.5)
    fig.text(0.0, -0.10, 'MILP e CP-SAT: gap 0 (ótimo provado em todas as instâncias onde ref_type=optimum). Faixa: IC95% bootstrap.',
             fontsize=6.5, color=TEXT2)
    _savefig(fig, fdir, 'fig1_gap_vs_size')
    plt.close(fig)
    # ---- F2 time to solution vs size
    tmeth = ['MILP (HiGHS)', 'CP-SAT (1 worker)', 'SA', M['exact_d'], M['pipeline']]
    tlabs = ['MILP (HiGHS)', 'CP-SAT', 'SA', f'LNS exato ({cfg["dstar"]})', 'TA-QAOA LR + ref. (simulado)']
    rt = {(r['instance'], r['method']): r['runtime_s'] for r in rows}
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    xs = [n for n in sizes if any(i['n'] == n for i in ext)]
    _line(ax, xs, [[i for i in ext if i['n'] == n] for n in xs], piv, tmeth, tlabs, 'tarefas (n)',
          'tempo de parede (s), média', logy=True, value=lambda i, m: rt.get((i['instance'], m)))
    ax.set_xscale('log', base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=7.5)
    ax.set_title('Tempo até a solução (instâncias estendidas)', color=TEXT, fontsize=9)
    _savefig(fig, fdir, 'fig2_time_vs_size')
    plt.close(fig)
    # ---- F3 loss decomposition stacked
    comps = [('selection', 'seleção de alternativas'), ('decomposition', 'decomposição (LNS)'),
             ('representation', 'representação (QUBO 2-local)'), ('algorithm', 'algoritmo (LR-QAOA)'),
             ('refinement', 'refinamento clássico')]
    cats = []
    for lv in LEVEL_ORDER:
        for n in sizes:
            mem = [r for r in dec_rows if r['decomp'] == 'dstar' and r['level'] == lv and r['n'] == n
                   and (lv != 'full' or r['rho'] == 1.0)]
            if mem:
                cats.append((f"n={n}", mem, lv))
    if cats:
        fig, ax = plt.subplots(figsize=(max(6.0, 0.42 * len(cats) + 1.5), 3.4))
        # layout only (post-run fix): one "n=" tick per bar, one level label per group, gaps between groups
        xs, prev, off = [], None, 0.0
        for _, _, lv in cats:
            if prev is not None and lv != prev:
                off += 0.8
            xs.append(len(xs) + off)
            prev = lv
        x = np.array(xs)
        for lv in dict.fromkeys(c[2] for c in cats):
            xg = [xx for xx, c in zip(x, cats) if c[2] == lv]
            ax.text(float(np.mean(xg)), -0.13, LEVEL_LABEL[lv], transform=ax.get_xaxis_transform(), ha='center',
                    va='top', fontsize=7.5, color=TEXT)
        for a_, b_, ca, cb in zip(x[:-1], x[1:], cats[:-1], cats[1:]):
            if ca[2] != cb[2]:
                ax.axvline((a_ + b_) / 2, color=GRID, linewidth=0.8, zorder=0)
        pos = np.zeros(len(cats))
        neg = np.zeros(len(cats))
        for j, (c, lab) in enumerate(comps):
            v = np.array([np.mean([m[c] for m in mem if m.get(c) is not None]) if any(m.get(c) is not None for m in mem) else 0.0
                          for _, mem, _ in cats])
            bottom = np.where(v >= 0, pos, neg)
            ax.bar(x, v, bottom=bottom, color=PALETTE[j], width=0.72, label=lab, edgecolor='white', linewidth=0.8)
            pos += np.where(v >= 0, v, 0)
            neg += np.where(v < 0, v, 0)
        fin = [np.mean([m['final'] for m in mem]) for _, mem, _ in cats]
        ax.scatter(x, fin, marker='_', s=160, color=TEXT, zorder=5, label='gap final (TA-QAOA + ref.)')
        ax.axhline(0, color=TEXT2, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([c for c, _, _ in cats], fontsize=6.3)
        ax.set_ylabel('contribuição ao gap (p.p.)')
        ax.set_title(f'Decomposição da perda (Q={cfg["Q"]}, k={cfg["k"]}, D*={cfg["dstar"]}, ρ=1; ruído não avaliado)',
                     color=TEXT, fontsize=9)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=7)
        _savefig(fig, fdir, 'fig3_loss_decomposition')
        plt.close(fig)
    # ---- F4 contention / heterogeneity
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    full = [i for i in ext if i['level'] == 'full']
    rhos = sorted({i['rho'] for i in full})
    m4 = ['Greedy priority_aware', 'SA', M['exact_d'], M['pipeline']]
    l4 = ['Guloso PA', 'SA', f'LNS exato ({cfg["dstar"]})', 'TA-QAOA LR + ref.']
    _line(axs[0], rhos, [[i for i in full if i['rho'] == r] for r in rhos], piv, m4, l4, 'contenção nominal ρ',
          'gap (%)')
    sel_m = '__sel__'
    _line(axs[0], rhos, [[i for i in full if i['rho'] == r] for r in rhos], piv, [sel_m], ['ótimo restrito k=3'],
          'contenção nominal ρ', 'gap (%)', value=lambda i, m: i.get('sel_lp_pa_k3_gap_pct'))
    axs[0].lines[-1].set_color(PALETTE[4])
    axs[0].lines[-1].set_marker(MARKERS[4])
    axs[0].set_title('Contenção (nível +variação temporal)', color=TEXT, fontsize=9)
    lad_levels = [lv for lv in LEVEL_ORDER if any(i['level'] == lv for i in insts)]
    groups = [[i for i in insts if i['level'] == lv and (lv == 'c1' or i['rho'] == 1.0)] for lv in lad_levels]
    _line(axs[1], list(range(len(lad_levels))), groups, piv, m4, l4, 'nível de restrições', 'gap (%)')
    _line(axs[1], list(range(len(lad_levels))), groups, piv, [sel_m], ['ótimo restrito k=3'], 'nível de restrições',
          'gap (%)', value=lambda i, m: i.get('sel_lp_pa_k3_gap_pct'))
    axs[1].lines[-1].set_color(PALETTE[4])
    axs[1].lines[-1].set_marker(MARKERS[4])
    axs[1].set_xticks(range(len(lad_levels)))
    axs[1].set_xticklabels([LEVEL_LABEL[lv] for lv in lad_levels], fontsize=7, rotation=15)
    axs[1].set_title('Heterogeneidade (ρ=1)', color=TEXT, fontsize=9)
    axs[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=7.5)
    _savefig(fig, fdir, 'fig4_contention_heterogeneity')
    plt.close(fig)
    # ---- F5 decomposition comparison
    Q, p, pm = cfg['Q'], cfg['passes'], cfg['passes_more']
    dm = [(f'LNS exact Q{Q} {d} x{p}', f'{d} ×{p}') for d in cfg['decomps']] + \
         [(f'LNS exact Q{Q} {d} x{pm}', f'{d} ×{pm}') for d in ('base', 'ovl', 'cd')] + \
         [(f'LNS exact Q{cfg["Q_small"]} {d} x{p}', f'{d} ×{p}, Q={cfg["Q_small"]}') for d in sorted({'base', cfg['dstar']})] + \
         [(f'LNS exact Q{cfg["Q_large"]} {d} x{p}', f'{d} ×{p}, Q={cfg["Q_large"]}') for d in sorted({'base', cfg['dstar']})]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, members, title in ((axs[0], ext, 'Estendidas'), (axs[1], c1, 'Controle C1')):
        labs_, means, los, his, cols = [], [], [], [], []
        for j, (m, lab) in enumerate(dm):
            mc = mean_ci([piv[i['instance']].get(m) for i in members])
            if mc['mean'] is None:
                continue
            labs_.append(lab)
            means.append(mc['mean'])
            los.append(mc['mean'] - mc['ci_low'])
            his.append(mc['ci_high'] - mc['mean'])
            cols.append(PALETTE[0] if 'base' in lab else PALETTE[1])
        y = np.arange(len(labs_))
        ax.barh(y, means, xerr=[los, his], color=cols, height=0.64, edgecolor='white', error_kw=dict(ecolor=TEXT2, lw=0.8))
        rsel = mean_ci([i.get('sel_lp_pa_k3_gap_pct') for i in members])['mean']
        if rsel is not None:
            ax.axvline(rsel, color=TEXT, linestyle='--', linewidth=1.0)
            ax.text(rsel, len(labs_) - 0.4, ' ótimo restrito k=3', fontsize=6.5, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels(labs_, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel('gap médio, oráculo de bloco exato (%)')
        ax.set_title(title, color=TEXT, fontsize=9)
    fig.text(0.0, -0.10, 'Azul: partição base (C1); laranja: variantes clássicas melhoradas. Barras: IC95% bootstrap.',
             fontsize=6.5, color=TEXT2)
    _savefig(fig, fdir, 'fig5_lns_decomposition')
    plt.close(fig)


# ============================================================================= entry point
def run(results, cfg, out_dir):
    out = Path(out_dir)
    tdir, sdir, fdir = out / 'tables', out / 'statistics', out / 'figures'
    M = method_names(cfg)
    insts, rows = assemble(results, cfg)
    if not insts:
        _save_json(sdir / 'summary.json', dict(instances=0))
        return dict(instances=0)
    piv = pivot(rows)
    dec_rows = decomposition(insts, piv, M)
    summ, dsum = summaries(insts, rows, piv, M, dec_rows)
    fam, exp = tests(insts, piv, M, cfg)
    tr = trends(insts, piv, M)
    _save_csv(tdir / 'instances.csv', insts)
    _save_csv(tdir / 'per_instance_methods.csv', rows)
    _save_csv(tdir / 'loss_decomposition_per_instance.csv', dec_rows)
    _save_csv(tdir / 'summary_by_regime.csv', summ)
    _save_csv(tdir / 'loss_decomposition_summary.csv', dsum)
    res_rows = []
    for r in results:
        if r['part'] == 'pipe':
            for b in r.get('resources', []):
                res_rows.append(dict(instance=r['instance']['name'], level=r['instance']['level'], n=r['instance']['n'],
                                     rho=r['instance']['rho'], **b))
    _save_csv(tdir / 'qaoa_block_resources.csv', res_rows)
    _save_json(sdir / 'tests_primary.json', fam)
    _save_json(sdir / 'tests_exploratory.json', exp)
    _save_json(sdir / 'trends.json', tr)
    try:
        figures(insts, rows, piv, M, dec_rows, fdir, cfg)
        fig_ok = True
    except Exception as exc:  # noqa: BLE001
        import traceback
        fig_ok = traceback.format_exc()
    key = {}
    for g in ('all-ext', 'all-c1'):
        for nm in ('pipeline', 'pipeline_raw', 'exact_d', 'exact_base', 'argmin_d', 'unifref', 'unif', 'std', 'warm'):
            mc = mean_ci([piv[i['instance']].get(M[nm]) for i in insts if (i['level'] != 'c1') == (g == 'all-ext')])
            key[f'{g}:{nm}'] = mc
        for m in ('SA', 'Greedy priority_aware', 'Multistart LS', 'GRASP', 'MILP (HiGHS)', 'CP-SAT (1 worker)',
                  'Incumbent A0 (arrival greedy)', 'Uniform sampling (global)'):
            key[f'{g}:{m}'] = mean_ci([piv[i['instance']].get(m) for i in insts if (i['level'] != 'c1') == (g == 'all-ext')])
    summary = dict(instances=len(insts), instances_ext=sum(i['level'] != 'c1' for i in insts),
                   instances_c1=sum(i['level'] == 'c1' for i in insts),
                   ref_types={t: sum(i['ref_type'] == t for i in insts) for t in ('optimum', 'best_known')},
                   milp_optimal=sum(bool(i['milp_optimal']) for i in insts),
                   cpsat_optimal=sum(bool(i['cpsat_optimal']) for i in insts),
                   milp_time_max_s=max(i['milp_time_s'] for i in insts),
                   restricted_not_optimal=sum(1 for i in insts if i['restricted_optimal'] is False),
                   key_gaps=key, decomposition_summary=[d for d in dsum if d['group'] in ('all-ext', 'all-c1')],
                   primary_tests=[{k: t[k] for k in ('comparison', 'n', 'mean_diff', 'ci95_low', 'ci95_high', 'a_lower',
                                                     'ties', 'a_higher', 'p_value', 'p_holm')} for t in fam],
                   trends=tr, figures_ok=fig_ok, method_names=M)
    _save_json(sdir / 'summary.json', summary)
    return summary
