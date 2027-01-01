"""Tables, paired tests and figures for the transpilation and resource-scaling studies."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import common as C

INK, INK2 = '#191919', '#666666'
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']  # fixed slot order
LABEL = {'S0_fixed_prefix': 'S0 prefixo fixo (executado)', 'S1_noise_aware': 'S1 ciente de ruído',
         'S2_noise_aware_best8': 'S2 ciente de ruído, melhor de 8', 'S3_swapnet_best_line': 'S3 rede de SWAP, melhor linha',
         'S4_swapnet_prefix': 'S4 rede de SWAP, prefixo', 'S5_frac_swapnet_line': 'S5 RZZ fracionário + rede de SWAP',
         'S6_frac_noise_aware': 'S6 RZZ fracionário + ciente de ruído'}


def holm(p):
    p = np.asarray(p, float)
    out = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def transpilation():
    d = pd.read_csv(C.OUT / 'transpilation_per_circuit.csv')
    d['esp'] = np.exp(d.log_esp)
    d['sim_rel_quality'] = d.sim_p_quality5_raw / d.ideal_p_quality5_raw
    q = d[d.depth > 0]
    summary = (q.groupby(['problem', 'depth', 'strategy'])
               .agg(circuits=('id', 'size'), two_qubit=('two_qubit', 'mean'), cz=('cz', 'mean'), rzz=('rzz', 'mean'),
                    depth_2q=('depth_2q', 'mean'), esp=('esp', 'mean'), sim_p_quality5=('sim_p_quality5_raw', 'mean'),
                    ideal_p_quality5=('ideal_p_quality5_raw', 'mean'), sim_tv_to_ideal=('sim_tv_to_ideal', 'mean'),
                    sim_p_feasible=('sim_p_feasible_raw', 'mean'))
               .reset_index())
    summary.to_csv(C.OUT / 'transpilation_summary.csv', index=False)

    tests = []
    for (problem, depth), g in q.groupby(['problem', 'depth']):
        base = g[g.strategy == 'S0_fixed_prefix'].set_index('id')
        for s in [x for x in LABEL if x != 'S0_fixed_prefix']:
            other = g[g.strategy == s].set_index('id').loc[base.index]
            for metric, better in [('sim_tv_to_ideal', -1), ('sim_p_quality5_raw', 1), ('two_qubit', -1)]:
                diff = (other[metric] - base[metric]).to_numpy()
                tests.append(dict(problem=problem, depth=depth, strategy=s, metric=metric, n=len(diff),
                                  mean_difference=float(diff.mean()),
                                  relative_change_pct=float(100 * diff.mean() / base[metric].mean()) if base[metric].mean() else np.nan,
                                  better_count=int((better * diff > 1e-12).sum()), worse_count=int((better * diff < -1e-12).sum()),
                                  wilcoxon_p=float(wilcoxon(diff).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0))
    t = pd.DataFrame(tests)
    t['holm_p'] = np.nan
    for _, g in t.groupby('metric'):
        t.loc[g.index, 'holm_p'] = holm(g.wilcoxon_p)
    t.to_csv(C.OUT / 'transpilation_paired_tests.csv', index=False)

    # How predictive is the calibration-based noise model of the real execution (S0 only)?
    s0 = d[(d.strategy == 'S0_fixed_prefix') & (d.depth > 0)]
    val = {}
    for problem, g in s0.groupby('problem'):
        rho, pval = spearmanr(g.sim_p_quality5_raw, g.ibm_p_quality5_raw)
        val[problem] = dict(circuits=len(g), spearman_rho=float(rho), spearman_p=float(pval),
                            mean_sim=float(g.sim_p_quality5_raw.mean()), mean_ibm=float(g.ibm_p_quality5_raw.mean()),
                            mean_ideal=float(g.ideal_p_quality5_raw.mean()),
                            sim_overestimates_ibm=int((g.sim_p_quality5_raw > g.ibm_p_quality5_raw).sum()),
                            mean_tv_sim_vs_ibm=float(g.tv_sim_vs_ibm.mean()))
    # ESP-guided selector: per circuit, the strategy with the highest estimated success probability.
    pick = q.loc[q.groupby('id').log_esp.idxmax()]
    val['esp_selector_choices'] = pick.strategy.value_counts().to_dict()
    sel = pick.set_index('id')
    base = q[q.strategy == 'S0_fixed_prefix'].set_index('id').loc[sel.index]
    val['esp_selector'] = dict(mean_two_qubit=float(sel.two_qubit.mean()), s0_two_qubit=float(base.two_qubit.mean()),
                               mean_tv=float(sel.sim_tv_to_ideal.mean()), s0_tv=float(base.sim_tv_to_ideal.mean()),
                               tv_better=int((sel.sim_tv_to_ideal < base.sim_tv_to_ideal - 1e-12).sum()), n=len(sel))
    val['esp_vs_tv_spearman'] = float(spearmanr(q.log_esp, -q.sim_tv_to_ideal)[0])
    (C.OUT / 'noise_model_validation.json').write_text(json.dumps(val, indent=1), encoding='utf-8')

    # Figure: two-qubit gates, ESP and noisy distance to ideal per strategy (p=1,2 pooled per problem).
    plt.rcParams.update({'font.size': 7, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6))
    strategies = list(LABEL)
    problems = ['channels', 'offloading']
    names = {'channels': 'Canais (6 qubits)', 'offloading': 'Offloading (8 qubits)'}
    metrics = [('two_qubit', 'Portas de 2 qubits'), ('esp', 'ESP (calibração S5)'), ('sim_tv_to_ideal', 'TV ao ideal (sim. ruidosa)')]
    width = 0.11
    for ax, (metric, title) in zip(axes, metrics):
        for k, s in enumerate(strategies):
            vals = [q[(q.problem == pb) & (q.strategy == s)][metric].mean() for pb in problems]
            ax.bar(np.arange(len(problems)) + (k - 3) * width, vals, width * 0.86, color=SERIES[k],
                   label=LABEL[s] if metric == 'two_qubit' else None)
        ax.set_xticks(range(len(problems)))
        ax.set_xticklabels([names[p] for p in problems], fontsize=6.3)
        ax.set_title(title, fontsize=7.5, loc='left', color=INK)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.legend(loc='lower center', ncol=3, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, -0.13))
    fig.text(0.01, -0.2, 'Médias sobre os 80 circuitos com p=1,2 da rodada ampliada (ângulos congelados). '
             'S0 = circuitos efetivamente executados; S1–S6 = recompilação offline, sem execução física.',
             fontsize=5.8, color=INK2)
    fig.tight_layout()
    fig.savefig(C.OUT / 'fig_transpilation.pdf', bbox_inches='tight')
    fig.savefig(C.OUT / 'fig_transpilation.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    return summary, t, val


def scaling():
    path = C.OUT / 'resource_scaling.csv'
    if not path.exists():
        return None
    r = pd.read_csv(path)
    r = r[r.depth_p == 2]
    plt.rcParams.update({'font.size': 7, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    names = {'R0_prefix_opt1': 'Prefixo, opt. 1 (estudo anterior)', 'R2_noise_aware': 'Ciente de ruído, opt. 3',
             'R3_swapnet_line': 'Rede de SWAP, melhor linha', 'R4_frac_swapnet': 'RZZ fracionário + rede de SWAP'}
    for k, (s, lab) in enumerate(names.items()):
        g = r[r.strategy == s].sort_values('links')
        axes[0].plot(g.links, g.two_qubit, marker='o', ms=4, lw=1.6, color=SERIES[k], label=lab)
        axes[1].plot(g.links, g['log10_esp_lambda_1.0'], marker='o', ms=4, lw=1.6, color=SERIES[k])
    best = r[r.strategy == 'R4_frac_swapnet'].sort_values('links')
    for lam, ls in [(0.5, (0, (4, 2))), (0.2, (0, (2, 2))), (0.1, (0, (1, 1.5)))]:
        axes[1].plot(best.links, best[f'log10_esp_lambda_{lam}'], ls=ls, lw=1.2, color=SERIES[3])
        last = best.iloc[-1]
        axes[1].text(last.links + 1, last[f'log10_esp_lambda_{lam}'], f'erros ×{lam}', fontsize=5.8, color=INK2, va='center')
    axes[1].axhline(-2, color=INK2, lw=0.8, ls=(0, (1, 2)))
    axes[1].text(9, -1.7, 'ESP = 1%', fontsize=5.8, color=INK2)
    axes[0].set_yscale('log')
    axes[0].set_title('Portas de 2 qubits, p=2', fontsize=7.5, loc='left')
    axes[1].set_title('log10 ESP, p=2 (tracejado: projeção com erros reduzidos)', fontsize=7.5, loc='left')
    for ax in axes:
        ax.set_xlabel('Enlaces (qubits)')
        ax.grid(color='#e6e6e6', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(C.OUT / 'fig_resource_scaling.pdf', bbox_inches='tight')
    fig.savefig(C.OUT / 'fig_resource_scaling.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    return r


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    summary, tests, val = transpilation()
    print(summary.round(4).to_string())
    print(tests[tests.metric != 'two_qubit'].round(4).to_string())
    print(json.dumps(val, indent=1))
    r = scaling()
    if r is not None:
        print(r[['links', 'strategy', 'two_qubit', 'depth_2q', 'log10_esp_lambda_1.0', 'log10_esp_lambda_0.1']].round(2).to_string())
