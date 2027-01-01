"""EXP-01 analysis: tables/, statistics/, figures/ from the task results (columnar JSON).

Units of analysis: the trajectory (paired comparisons between policies on the SAME QUBO sequence).
Confirmatory set: role == 'confirmatory' (validation seeds, S0-S6 pooled; per-scenario secondary).
S7 (dimension change) is exploratory and reported separately. Labels: [SIM-ID] QAOA policies,
[CLÁSS] classical references.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import exp01_core as C
from qaoa_core.stats import bootstrap_ci, holm, paired_test

SEED = 20261214
CAL = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6']
POLICY_ORDER = ['always', 'frozen', 'periodic5', 'drift20pct', 'partial', 'ta_qaoa', 'lr_qaoa', 'p0']
COLORS = {'always': '#257de0', 'frozen': '#f47230', 'ta_qaoa': '#00b894', 'lr_qaoa': '#f2a600',
          'periodic5': '#ee7fac', 'drift20pct': '#008a17', 'partial': '#6a4ce2', 'p0': '#ec4647'}
ACTION_COLORS = {'reuse': '#257de0', 'partial': '#f47230', 'full': '#00b894'}
PROBLEM_COLORS = {'channels': '#257de0', 'offloading': '#f47230'}
TEXT = '#191919'
TEXT2 = '#666666'
GRID = '#e6e6e6'
QUALITY = ['p_quality5', 'p_quality5_loc', 'p_opt', 'p_opt_loc', 'p_feasible', 'p_feasible_loc', 'norm_energy',
           'expected_energy', 'bestof256_gap_pct', 'bestof256_gap_pct_loc', 'exp_gap_feasible_pct', 'deadline',
           'deadline_loc', 'critical', 'sum_rate_mbps', 'edge_fraction', 'cost_given_feasible', 'dec_gap_pct',
           'dec_within5', 'dec_feasible', 'dec_deadline']
COSTS = ['evaluations', 'shots', 'decision_shots', 'train_wall_s', 'decision_wall_s']
TEST_METRICS = ['p_quality5', 'p_quality5_loc', 'bestof256_gap_pct_loc', 'deadline', 'evaluations']


# ----------------------------------------------------------------------------------------------
def analysis_role(t):
    """dev | confirmatory (val, S0-S6) | exploratory (val, S7) | intensity (extended variants)."""
    if t['stage'] == 'dev':
        return 'dev'
    if t['scenario'] == 'S7':
        return 'exploratory'
    if t['role'] == 'intensity':
        return 'intensity'
    return 'confirmatory'


def _meta(r):
    t = r['task']
    return dict(task_id=r['task_id'], stage=t['stage'], role=analysis_role(t), task_role=t['role'], problem=t['problem'],
                scenario=t['scenario'], family=t.get('family'), split=t['split'], seed=t['seed'])


def frames(results):
    rows, pairs, cls, wins = [], [], [], []
    for r in results:
        m = _meta(r)
        for key, store in (('rows', rows), ('pairs', pairs), ('classical', cls), ('windows', wins)):
            df = pd.DataFrame(r[key])
            for k, v in m.items():
                df[k] = v
            store.append(df)
    cat = lambda lst: pd.concat(lst, ignore_index=True) if lst else pd.DataFrame()
    return cat(rows), cat(pairs), cat(cls), cat(wins)


def alias_ta(rows, cal):
    """policy 'ta_qaoa' := TA with the calibrated (chosen) indicator of each problem."""
    extra = []
    for kind, cp in cal['problems'].items():
        sub = rows[(rows.problem == kind) & (rows.policy == f"ta_{cp['chosen_indicator']}")].copy()
        sub['policy'] = 'ta_qaoa'
        extra.append(sub)
    return pd.concat([rows] + extra, ignore_index=True) if extra else rows


def per_trajectory(rows):
    rows = rows.copy()
    rows['shots_total'] = rows['shots'] + rows['decision_shots']
    for a in ('full', 'partial', 'reuse'):
        rows[f'n_{a}'] = (rows['action'] == a).astype(int)
    keys = ['problem', 'scenario', 'role', 'stage', 'task_id', 'family', 'seed', 'ansatz', 'policy']
    agg = {c: 'mean' for c in QUALITY if c in rows}
    agg.update({c: 'sum' for c in COSTS + ['shots_total', 'n_full', 'n_partial', 'n_reuse']})
    for c in QUALITY:
        if c in rows:
            rows[c] = pd.to_numeric(rows[c], errors='coerce')
    return rows.groupby(keys, dropna=False).agg(agg).reset_index()


def summarize(per, by):
    cols = [c for c in QUALITY + COSTS + ['shots_total', 'n_full', 'n_partial', 'n_reuse'] if c in per]
    g = per.groupby(by, dropna=False)
    out = g[cols].mean()
    out.insert(0, 'trajectories', g.size())
    return out.reset_index()


def _pivot(per, metric):
    return per.pivot_table(index='task_id', columns='policy', values=metric, aggfunc='first')


# ----------------------------------------------------------------------------------------------
def comparisons(per, treat, controls, metrics, family_keys, label):
    out = []
    for keys, sub in per.groupby(family_keys):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for metric in metrics:
            P = _pivot(sub, metric)
            block = []
            for c in controls:
                if treat not in P or c not in P or c == treat:
                    continue
                ok = P[[treat, c]].dropna()
                if len(ok) < 2:
                    continue
                res = paired_test(ok[treat].values, ok[c].values, SEED)
                block.append(dict(zip(family_keys, keys), set=label, treatment=treat, control=c, metric=metric, **res))
            for x, h in zip(block, holm([b['p_value'] for b in block])):
                x['p_holm'] = float(h)
            out += block
    return out


def noninferiority(per, treat, control, family_keys, label, margin_rel=0.10, metric='p_quality5'):
    out = []
    for keys, sub in per.groupby(family_keys):
        keys = keys if isinstance(keys, tuple) else (keys,)
        P = _pivot(sub, metric)
        if treat not in P or control not in P:
            continue
        ok = P[[treat, control]].dropna()
        d = ok[treat].values - ok[control].values
        lo, hi = bootstrap_ci(d, SEED)
        margin = margin_rel * float(ok[control].mean())
        ev = _pivot(sub, 'evaluations')[[treat, control]].dropna()
        out.append(dict(zip(family_keys, keys), set=label, treatment=treat, control=control, metric=metric, n=len(d),
                        mean_treatment=float(ok[treat].mean()), mean_control=float(ok[control].mean()),
                        mean_diff=float(d.mean()), ci95_low=lo, ci95_high=hi, margin=margin,
                        rel_diff=float(d.mean() / ok[control].mean()) if ok[control].mean() else None,
                        noninferior=bool(lo > -margin),
                        evals_treatment=float(ev[treat].mean()), evals_control=float(ev[control].mean()),
                        evals_reduction=float(1 - ev[treat].mean() / ev[control].mean()) if ev[control].mean() else None))
    return out


# ----------------------------------------------------------------------------------------------
def _cluster_spearman(df, xcol, ycol, reps=400, seed=SEED):
    from scipy.stats import spearmanr
    ok = df[[xcol, ycol, 'task_id']].dropna()
    if len(ok) < 3 or ok[xcol].nunique() < 2:
        return dict(rho=None, ci95_low=None, ci95_high=None, n_pairs=len(ok), n_traj=ok['task_id'].nunique())
    rho = float(spearmanr(ok[xcol], ok[ycol]).statistic)
    groups = [g[[xcol, ycol]].values for _, g in ok.groupby('task_id')]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        arr = np.concatenate([groups[i] for i in pick])
        if np.ptp(arr[:, 0]) > 0:
            bs.append(spearmanr(arr[:, 0], arr[:, 1]).statistic)
    lo, hi = (float(np.quantile(bs, .025)), float(np.quantile(bs, .975))) if bs else (None, None)
    return dict(rho=rho, ci95_low=lo, ci95_high=hi, n_pairs=len(ok), n_traj=len(groups))


def pair_losses(pairs, cal):
    rows = []
    for a in C.ANSATZ:
        sub = pairs.copy()
        sub['ansatz'] = a
        m = sub['problem'].map(lambda k: cal['problems'][k]['always_mean_p_quality5'][a])
        sub['loss_rel'] = (sub[f'{a}_retrain'] - sub[f'{a}_reuse']) / m
        sub['loss_abs'] = sub[f'{a}_retrain'] - sub[f'{a}_reuse']
        sub['loss_rel_loc'] = (sub[f'{a}_retrain_loc'] - sub[f'{a}_reuse_loc']) / m
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def association(pl, label):
    out = []
    for kind, sub in pl.groupby('problem'):
        for ind in C.INDICATORS:
            out.append(dict(problem=kind, set=label, scope='pooled', ansatz='both', indicator=ind,
                            **_cluster_spearman(sub, ind, 'loss_rel')))
            for a, sa in sub.groupby('ansatz'):
                out.append(dict(problem=kind, set=label, scope='pooled', ansatz=a, indicator=ind,
                                **_cluster_spearman(sa, ind, 'loss_rel', reps=200)))
        for sc, ss in sub.groupby('scenario'):
            for ind in C.INDICATORS:
                out.append(dict(problem=kind, set=label, scope=sc, ansatz='both', indicator=ind,
                                **_cluster_spearman(ss, ind, 'loss_rel', reps=100)))
    return out


def binned(pl, xcol, label, nbins=10, reps=1000):
    out = []
    rng = np.random.default_rng(SEED)
    for kind, sub in pl.groupby('problem'):
        x = sub[xcol].values
        edges = np.unique(np.quantile(x[np.isfinite(x)], np.linspace(0, 1, nbins + 1)))
        b = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2)
        sub = sub.assign(bin=b)
        for k in range(len(edges) - 1):
            sb = sub[sub.bin == k]
            if not len(sb):
                continue
            tr = sb.groupby('task_id')['loss_rel'].agg(['sum', 'count'])
            s, c = tr['sum'].values, tr['count'].values
            bs = []
            for _ in range(reps):
                i = rng.integers(0, len(s), len(s))
                bs.append(s[i].sum() / c[i].sum())
            out.append(dict(problem=kind, set=label, x=xcol, bin=k, lo_edge=float(edges[k]), hi_edge=float(edges[k + 1]),
                            x_median=float(np.median(sb[xcol])), n_pairs=len(sb), n_traj=len(s),
                            mean_loss_rel=float(sb.loss_rel.mean()), ci95_low=float(np.quantile(bs, .025)),
                            ci95_high=float(np.quantile(bs, .975))))
    return out


def onset(bins, level):
    """Smallest bin (by x) whose mean relative loss >= level, and smallest whose CI lower bound > 0."""
    out = {}
    if not bins:  # post-freeze fix (2026-12-14): a VAL-only run (frozen calibration, no DEV tasks) has no DEV bins
        return out
    for (kind, x), sub in pd.DataFrame(bins).groupby(['problem', 'x']):
        sub = sub.sort_values('bin')
        first_lvl = sub[sub.mean_loss_rel >= level]
        first_sig = sub[sub.ci95_low > 0]
        out[f'{kind}:{x}'] = dict(
            first_bin_mean_ge_level=None if first_lvl.empty else dict(lo=first_lvl.iloc[0].lo_edge, hi=first_lvl.iloc[0].hi_edge),
            first_bin_ci_above_zero=None if first_sig.empty else dict(lo=first_sig.iloc[0].lo_edge, hi=first_sig.iloc[0].hi_edge))
    return out


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                         'ytick.color': TEXT2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'lines.linewidth': 2.0,
                         'axes.titlesize': 8, 'axes.titlecolor': TEXT, 'figure.dpi': 150})
    return plt


def _top_legend(fig, ax, ncol, _unused):
    """One shared legend centred above the panels (below any suptitle at y >= 1.08)."""
    h, lab = ax.get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False)


def _save(fig, d, name):
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(Path(d) / f'{name}.{ext}', bbox_inches='tight', dpi=200 if ext == 'png' else None)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return name


def figures(rows, per, pl_val, wins, bins_rows, assoc, cal, fig_dir):
    plt = _style()
    made = []
    scen_all = [s for s in CAL + ['S7'] if s in set(wins.scenario)]
    val = rows[rows.stage == 'val']
    # F1: D(t) over time (consecutive Frobenius drift, median + IQR)
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, sc in zip(axes.ravel(), scen_all):
        for kind in ('channels', 'offloading'):
            w = wins[(wins.scenario == sc) & (wins.problem == kind) & (wins.stage == 'val') & (wins.t > 0)]
            if w.empty:
                continue
            g = w.groupby('t')['prev_frob']
            med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
            ax.plot(med.index, np.maximum(med.values, 1e-5), color=PROBLEM_COLORS[kind], label=kind)
            ax.fill_between(med.index, np.maximum(q1.values, 1e-5), np.maximum(q3.values, 1e-5), color=PROBLEM_COLORS[kind],
                            alpha=.18, lw=0)
        ax.set_yscale('log')
        ax.set_title(sc)
        for e in (7, 14):
            ax.axvline(e, color=TEXT2, lw=.6, ls=':')
    _top_legend(fig, axes[0, 0], 2, None)
    fig.supxlabel('janela t (2 s)')
    fig.supylabel('D(t) = ||Q_t - Q_{t-1}||_F / ||Q_{t-1}||_F')
    made.append(_save(fig, fig_dir, 'F1_drift_over_time'))

    # F2: per-window TA decisions (fraction of trajectories)
    for kind in ('channels', 'offloading'):
        sub = val[(val.problem == kind) & (val.policy == 'ta_qaoa')]
        if sub.empty:
            continue
        fig, axes = plt.subplots(2, len(scen_all), figsize=(1.35 * len(scen_all) + 1, 3.6), sharex=True, sharey=True)
        for i, a in enumerate(C.ANSATZ):
            for j, sc in enumerate(scen_all):
                ax = axes[i, j]
                s = sub[(sub.ansatz == a) & (sub.scenario == sc)]
                if s.empty:
                    continue
                frac = s.groupby('t')['action'].value_counts(normalize=True).unstack(fill_value=0)
                bottom = np.zeros(len(frac))
                for act in ('reuse', 'partial', 'full'):
                    v = frac[act].values if act in frac else np.zeros(len(frac))
                    ax.bar(frac.index, v, bottom=bottom, color=ACTION_COLORS[act], width=.86, label=act,
                           edgecolor='white', linewidth=.5)
                    bottom += v
                ax.grid(False)
                if i == 0:
                    ax.set_title(sc)
                if j == 0:
                    ax.set_ylabel(a)
        _top_legend(fig, axes[0, 0], 3, None)
        fig.supxlabel('janela t')
        fig.suptitle(f'TA-QAOA ({kind}, indicador {cal["problems"][kind]["chosen_indicator"]}): fração de trajetórias por ação',
                     y=1.12, color=TEXT)
        made.append(_save(fig, fig_dir, f'F2_decisions_{kind}'))

    # F3: quality over windows
    show = ['always', 'frozen', 'ta_qaoa', 'lr_qaoa']
    for kind in ('channels', 'offloading'):
        fig, axes = plt.subplots(2, len(scen_all), figsize=(1.45 * len(scen_all) + 1, 3.8), sharex=True, sharey='row')
        for i, a in enumerate(C.ANSATZ):
            for j, sc in enumerate(scen_all):
                ax = axes[i, j]
                s = val[(val.problem == kind) & (val.ansatz == a) & (val.scenario == sc)]
                for pol in show:
                    m = s[s.policy == pol].groupby('t')['p_quality5'].mean()
                    if len(m):
                        ax.plot(m.index, m.values, color=COLORS[pol], lw=1.4, label=pol)
                for e in (7, 14):
                    ax.axvline(e, color=TEXT2, lw=.6, ls=':')
                if i == 0:
                    ax.set_title(sc)
                if j == 0:
                    ax.set_ylabel(f'{a}\np_quality5')
        _top_legend(fig, axes[0, 0], 4, None)
        fig.supxlabel('janela t')
        fig.suptitle(f'Qualidade por janela [SIM-ID], {kind}', y=1.12, color=TEXT)
        made.append(_save(fig, fig_dir, f'F3_quality_over_windows_{kind}'))

    # F4: evaluations per trajectory (confirmatory pooled)
    conf = per[(per.role == 'confirmatory') & per.policy.isin(POLICY_ORDER)]
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.6))
    for i, kind in enumerate(('channels', 'offloading')):
        for j, a in enumerate(C.ANSATZ):
            ax = axes[i, j]
            s = conf[(conf.problem == kind) & (conf.ansatz == a)]
            pols = [p for p in POLICY_ORDER if p in set(s.policy)]
            means = [s[s.policy == p].evaluations.mean() for p in pols]
            cis = [bootstrap_ci(s[s.policy == p].evaluations.values, SEED) for p in pols]
            y = np.arange(len(pols))
            ax.barh(y, means, color=[COLORS[p] for p in pols], height=.6)
            ax.errorbar(means, y, xerr=[[m - c[0] for m, c in zip(means, cis)], [c[1] - m for m, c in zip(means, cis)]],
                        fmt='none', ecolor=TEXT, elinewidth=.8, capsize=2)
            for yy, m in zip(y, means):
                ax.text(m + max(means) * .02, yy, f'{m:.0f}', va='center', color=TEXT, fontsize=7)
            ax.set_yticks(y, pols)
            ax.invert_yaxis()
            ax.set_xlim(0, max(means) * 1.18 + 1)
            ax.set_title(f'{kind} / {a}')
            ax.grid(axis='y', visible=False)
    fig.supxlabel('avaliações de circuito por trajetória (20 janelas), média e IC95%')
    made.append(_save(fig, fig_dir, 'F4_evaluations'))

    # F5: quality vs training-cost frontier (paired difference to always-retrain, per trajectory)
    markers = {'always': 'o', 'frozen': 's', 'periodic5': 'D', 'drift20pct': 'v', 'partial': 'P', 'ta_qaoa': '*',
               'lr_qaoa': '^', 'p0': 'X'}
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4))
    for i, kind in enumerate(('channels', 'offloading')):
        for j, a in enumerate(C.ANSATZ):
            ax = axes[i, j]
            s = conf[(conf.problem == kind) & (conf.ansatz == a)]
            P = _pivot(s, 'p_quality5')
            E = _pivot(s, 'evaluations')
            if 'always' not in P:
                continue
            base = P['always'].mean()
            for p in [p for p in POLICY_ORDER if p in P]:
                d = ((P[p] - P['always']) / base).dropna().values
                lo, hi = bootstrap_ci(d, SEED)
                x = E[p].mean() + 1
                ax.errorbar([x], [d.mean()], yerr=[[d.mean() - lo], [hi - d.mean()]], fmt=markers[p], ms=7 if p != 'ta_qaoa' else 10,
                            color=COLORS[p], mec='white', mew=1.0, elinewidth=1, label=p)
            ax.axhline(0, color=TEXT2, lw=.8)
            ax.axhline(-.10, color=TEXT2, lw=.8, ls='--')
            ax.set_xscale('log')
            ax.set_title(f'{kind} / {a}')
            ax.set_ylabel('(política - always) / always')
    fig.subplots_adjust(hspace=0.4)
    _top_legend(fig, axes[0, 0], 8, None)
    fig.supxlabel('avaliações de circuito por trajetória + 1 (escala log); tracejado = margem de não inferioridade (10%)')
    made.append(_save(fig, fig_dir, 'F5_quality_cost_frontier'))

    # F6: smooth vs intense mobility
    fig, axes = plt.subplots(2, 2, figsize=(8, 4.6))
    for i, kind in enumerate(('channels', 'offloading')):
        w = wins[(wins.problem == kind) & (wins.stage == 'val') & wins.scenario.isin(['S0', 'S1', 'S2']) & (wins.t > 0)]
        dmean = w.groupby(['scenario', 'task_id'])['prev_frob'].mean().reset_index()
        ax = axes[i, 0]
        data = [dmean[dmean.scenario == s].prev_frob.values for s in ('S0', 'S1', 'S2')]
        ax.boxplot(data, tick_labels=['S0 (10 m/s)', 'S1 (20 m/s)', 'S2 (30 m/s)'], widths=.5,
                   medianprops=dict(color=PROBLEM_COLORS[kind], lw=2), flierprops=dict(ms=3))
        ax.set_yscale('log')
        ax.set_ylabel(f'{kind}\nD(t) médio por trajetória')
        ax = axes[i, 1]
        p = conf[(conf.problem == kind) & conf.scenario.isin(['S0', 'S1', 'S2'])]
        for k, a in enumerate(C.ANSATZ):
            for si, sc in enumerate(('S0', 'S1', 'S2')):
                P = _pivot(p[(p.ansatz == a) & (p.scenario == sc)], 'p_quality5')
                if 'frozen' not in P or 'always' not in P:
                    continue
                d = (P['frozen'] - P['always']) / P['always'].mean()
                lo, hi = bootstrap_ci(d.values, SEED)
                x = si + (k - .5) * .25
                ax.errorbar([x], [d.mean()], yerr=[[d.mean() - lo], [hi - d.mean()]], fmt='o', ms=6,
                            color=['#257de0', '#f47230'][k], mec='white', label=a if si == 0 else None)
        ax.axhline(0, color=TEXT2, lw=.8)
        ax.axhline(-.10, color=TEXT2, lw=.8, ls='--')
        ax.set_xticks([0, 1, 2], ['S0', 'S1', 'S2'])
        ax.set_ylabel('(frozen - always) / always')
        if i == 0:
            ax.legend()
    fig.suptitle('Mobilidade suave vs intensa: deriva e perda dos parâmetros congelados (linha tracejada = margem 10%)',
                 color=TEXT)
    made.append(_save(fig, fig_dir, 'F6_smooth_vs_intense_mobility'))

    # F7: behaviour around abrupt events
    ev_sc = [s for s in ('S3', 'S4', 'S5', 'S6') if s in set(val.scenario)]
    fig, axes = plt.subplots(2, len(ev_sc), figsize=(2.3 * len(ev_sc) + 1, 4.2), sharex=True)
    axes = np.atleast_2d(axes)
    for i, kind in enumerate(('channels', 'offloading')):
        for j, sc in enumerate(ev_sc):
            ax = axes[i, j]
            s = val[(val.problem == kind) & (val.scenario == sc) & (val.ansatz == 'standard')]
            for pol in ('always', 'frozen', 'ta_qaoa'):
                m = s[s.policy == pol].groupby('t')['p_quality5'].mean()
                if len(m):
                    ax.plot(m.index, m.values, color=COLORS[pol], lw=1.6, label=pol)
            for e in (7, 14):
                ax.axvspan(e - .5, e + .5, color=GRID, lw=0)
            ax.set_xlim(3.5, 17.5)
            if i == 0:
                ax.set_title(sc)
            if j == 0:
                ax.set_ylabel(f'{kind}\np_quality5 (padrão)')
    _top_legend(fig, axes[0, 0], 3, None)
    fig.supxlabel('janela t (eventos em 7 e 14)')
    made.append(_save(fig, fig_dir, 'F7_abrupt_events'))

    # F8: indicator association (Spearman, DEV and VAL)
    A = pd.DataFrame(assoc)
    A = A[(A.scope == 'pooled') & (A.ansatz == 'both')]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, kind in zip(axes, ('channels', 'offloading')):
        for k, (lab, col) in enumerate((('dev', '#257de0'), ('val', '#f47230'))):
            s = A[(A.problem == kind) & (A.set == lab)].set_index('indicator').reindex(C.INDICATORS)
            y = np.arange(len(C.INDICATORS)) + (k - .5) * .25
            r = s.rho.astype(float).values
            ax.errorbar(r, y, xerr=[r - s.ci95_low.astype(float).values, s.ci95_high.astype(float).values - r], fmt='o',
                        ms=6, color=col, mec='white', label=lab.upper(), elinewidth=1)
        ax.axvline(0, color=TEXT2, lw=.8)
        ax.set_yticks(np.arange(len(C.INDICATORS)), C.INDICATORS)
        ax.invert_yaxis()
        ax.set_title(f'{kind}: Spearman(indicador, perda de reuso)')
    _top_legend(fig, axes[0], 2, None)
    made.append(_save(fig, fig_dir, 'F8_indicator_association'))

    # F9: loss vs operational change intensity
    B = pd.DataFrame(bins_rows)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, kind in zip(axes, ('channels', 'offloading')):
        for lab, col in (('val', '#257de0'),):
            s = B[(B.problem == kind) & (B.set == lab) & (B.x == 'operational')]
            if s.empty:
                continue
            ax.errorbar(s.x_median, s.mean_loss_rel, yerr=[s.mean_loss_rel - s.ci95_low, s.ci95_high - s.mean_loss_rel],
                        fmt='o-', ms=6, color=col, mec='white', lw=1.4)
        ax.axhline(0, color=TEXT2, lw=.8)
        ax.axhline(.05, color=TEXT2, lw=.8, ls=':')
        ax.axhline(.10, color=TEXT2, lw=.8, ls='--')
        ax.set_xscale('symlog', linthresh=0.1)
        ax.set_title(f'{kind}')
        ax.set_xlabel('intensidade operacional desde a última atualização (RMS, dB)')
    axes[0].set_ylabel('perda relativa de reuso (VAL, média por decil)')
    made.append(_save(fig, fig_dir, 'F9_loss_vs_operational_intensity'))
    return made


# ----------------------------------------------------------------------------------------------
def analyze(results, cfg, out_dir):
    out = Path(out_dir)
    tdir, sdir, fdir = out / 'tables', out / 'statistics', out / 'figures'
    for d in (tdir, sdir, fdir):
        d.mkdir(parents=True, exist_ok=True)
    cal = cfg['calibration']
    rows, pairs, cls, wins = frames(results)
    rows = alias_ta(rows, cal)
    per = per_trajectory(rows)
    per.to_csv(tdir / 'per_trajectory.csv', index=False)
    rows[['task_id', 'problem', 'scenario', 'role', 'ansatz', 'policy', 't', 'action', 'ref', 'indicator', 'indicator_value',
          'evaluations', 'shots', 'train_wall_s', 'decision_wall_s', 'p_quality5', 'p_quality5_loc', 'gammas', 'betas']
         ].to_csv(tdir / 'decision_log.csv', index=False)
    wins.to_csv(tdir / 'windows.csv', index=False)
    summ_s = summarize(per, ['problem', 'role', 'scenario', 'ansatz', 'policy'])
    summ_s.to_csv(tdir / 'summary_by_scenario.csv', index=False)
    conf = per[per.role == 'confirmatory']
    summ_p = summarize(conf, ['problem', 'ansatz', 'policy'])
    summ_p.to_csv(tdir / 'summary_pooled_confirmatory.csv', index=False)
    # classical references
    cls['within5'] = cls['within5'].astype(float)
    cls['feasible'] = cls['feasible'].astype(float)
    ctab = cls.groupby(['problem', 'role', 'scenario', 'method'])[['gap_pct', 'within5', 'feasible', 'deadline', 'wall_s']] \
        .mean().reset_index()
    ctab.to_csv(tdir / 'classical_by_scenario.csv', index=False)
    cls[cls.role == 'confirmatory'].groupby(['problem', 'method'])[['gap_pct', 'within5', 'feasible', 'deadline', 'wall_s']] \
        .mean().reset_index().to_csv(tdir / 'classical_pooled_confirmatory.csv', index=False)
    # drift summary per scenario
    w = wins[wins.t > 0]
    dcols = [c for c in w.columns if c.startswith('prev_') or c.startswith('w0_')]
    w.groupby(['problem', 'stage', 'scenario'])[dcols].median().reset_index().to_csv(tdir / 'drift_by_scenario_median.csv',
                                                                                    index=False)

    # ---- statistics
    ta_vars = sorted({p for p in per.policy if p.startswith('ta_') and p != 'ta_qaoa'})
    controls = [p for p in POLICY_ORDER if p != 'ta_qaoa'] + ta_vars
    tests = comparisons(conf, 'ta_qaoa', controls, TEST_METRICS, ['problem', 'ansatz'], 'confirmatory_pooled')
    tests_s = comparisons(conf, 'ta_qaoa', controls, ['p_quality5', 'evaluations'], ['problem', 'ansatz', 'scenario'],
                          'confirmatory_per_scenario')
    pd.DataFrame(tests).to_csv(sdir / 'tests_ta_vs_policies_pooled.csv', index=False)
    pd.DataFrame(tests_s).to_csv(sdir / 'tests_ta_vs_policies_per_scenario.csv', index=False)
    ni = noninferiority(conf, 'ta_qaoa', 'always', ['problem', 'ansatz'], 'confirmatory_pooled')
    ni += noninferiority(conf, 'ta_qaoa', 'always', ['problem', 'ansatz', 'scenario'], 'confirmatory_per_scenario')
    for p in ['frozen', 'lr_qaoa', 'partial', 'periodic5', 'drift20pct'] + ta_vars:
        ni += noninferiority(conf, p, 'always', ['problem', 'ansatz'], 'confirmatory_pooled')
    pd.DataFrame(ni).to_csv(sdir / 'noninferiority.csv', index=False)
    # Q1: frozen vs always per scenario (Holm across scenarios within problem x ansatz)
    q1 = []
    for (kind, a), sub in conf.groupby(['problem', 'ansatz']):
        block = []
        for sc, ss in sub.groupby('scenario'):
            P = _pivot(ss, 'p_quality5')[['frozen', 'always']].dropna()
            res = paired_test(P['frozen'].values, P['always'].values, SEED)
            block.append(dict(problem=kind, ansatz=a, scenario=sc, rel_diff=res['mean_diff'] / P['always'].mean(),
                              margin=0.10 * P['always'].mean(), within_margin=bool(res['ci95_low'] > -0.10 * P['always'].mean()),
                              **res))
        for x, h in zip(block, holm([b['p_value'] for b in block])):
            x['p_holm'] = float(h)
        q1 += block
    pd.DataFrame(q1).to_csv(sdir / 'q1_frozen_vs_always_by_scenario.csv', index=False)
    # Q1 per window (frozen - always, relative)
    pw = rows[(rows.role == 'confirmatory') & rows.policy.isin(['frozen', 'always'])] \
        .pivot_table(index=['problem', 'scenario', 'ansatz', 'task_id', 't'], columns='policy', values='p_quality5').reset_index()
    pw['d'] = pw['frozen'] - pw['always']
    pw.groupby(['problem', 'scenario', 'ansatz', 't'])[['frozen', 'always', 'd']].mean().reset_index() \
        .to_csv(sdir / 'q1_frozen_minus_always_by_window.csv', index=False)
    # Q2 / Q6: pairs
    pl = pair_losses(pairs, cal)
    pl_dev = pl[(pl.stage == 'dev') & pl.scenario.isin(CAL)]
    pl_val = pl[(pl.role == 'confirmatory')]
    assoc = association(pl_dev, 'dev') + association(pl_val, 'val')
    pd.DataFrame(assoc).to_csv(sdir / 'q2_indicator_association.csv', index=False)
    bins_rows = []
    for lab, src in (('dev', pl_dev), ('val', pl_val)):
        for x in ('operational', 'frob', 'frob_scaled', 'degradation', cal['problems'].get('channels', {}).get('chosen_indicator', 'frob'),
                  cal['problems'].get('offloading', {}).get('chosen_indicator', 'frob')):
            if any(b['x'] == x and b['set'] == lab for b in bins_rows):
                continue
            bins_rows += binned(src, x, lab)
    pd.DataFrame(bins_rows).to_csv(sdir / 'q6_loss_by_intensity_bins.csv', index=False)
    onsets = {lab: {f'level_{lv}': onset([b for b in bins_rows if b['set'] == lab], lv) for lv in (0.05, 0.10)}
              for lab in ('dev', 'val')}
    # frozen-from-window-0 loss vs drift since window 0 (pairs with s = 0)
    pl0 = pl_val[pl_val.s == 0]
    bins0 = binned(pl0, 'operational', 'val_s0') + binned(pl0, 'frob', 'val_s0')
    pd.DataFrame(bins0).to_csv(sdir / 'q1_frozen_from_w0_loss_bins.csv', index=False)
    # S7 exploratory
    expl = per[per.role == 'exploratory']
    s7 = summarize(expl, ['problem', 'ansatz', 'policy']) if len(expl) else pd.DataFrame()
    s7.to_csv(tdir / 'summary_S7_exploratory.csv', index=False)
    s7t = comparisons(expl, 'ta_qaoa', ['always', 'frozen', 'lr_qaoa', 'p0'], ['p_quality5', 'evaluations'],
                      ['problem', 'ansatz'], 'exploratory_S7') if len(expl) else []
    pd.DataFrame(s7t).to_csv(sdir / 'tests_S7_exploratory.csv', index=False)
    # decision counts of TA
    dc = rows[(rows.policy == 'ta_qaoa') & (rows.stage == 'val')].groupby(['problem', 'role', 'scenario', 'ansatz', 'action']) \
        .size().unstack(fill_value=0).reset_index()
    dc.to_csv(tdir / 'ta_decision_counts.csv', index=False)
    json.dump(cal, open(sdir / 'calibration_used.json', 'w'), indent=1)

    made = figures(rows, per, pl_val, wins, bins_rows, assoc, cal, fdir)

    # ---- summary dict
    def pick(df, **kw):
        s = df
        for k, v in kw.items():
            s = s[s[k] == v]
        return s
    summary = dict(experiment_id='HPC-01', label='[SIM-ID] QAOA policies; [CLÁSS] classical references',
                   n_tasks=len(results), n_confirmatory_trajectories=int(conf.task_id.nunique()),
                   calibration={k: dict(chosen_indicator=v['chosen_indicator'],
                                        thresholds={a: v['thresholds'][a][v['chosen_indicator']] for a in C.ANSATZ},
                                        spearman_dev=v['spearman']) for k, v in cal['problems'].items()},
                   noninferiority_pooled=[x for x in ni if x['set'] == 'confirmatory_pooled' and x['treatment'] == 'ta_qaoa'],
                   ta_decisions={f'{r.problem}/{r.ansatz}': {c: int(r[c]) for c in ('full', 'partial', 'reuse') if c in dc}
                                 for _, r in dc[dc.role == 'confirmatory'].groupby(['problem', 'ansatz'])
                                 [[c for c in ('full', 'partial', 'reuse') if c in dc]].sum().reset_index().iterrows()},
                   onsets=onsets, figures=made)
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1, default=lambda x: None if x is None else float(x))
    return summary
