"""EXP-02 figures from REAL campaign files (no IBM calls). Usage: python exp02_ibm/figures.py --tags D1 [D2]

fig_exp02_device_<tag>: readout error, CZ error, T1, T2 of ibm_fez at EXECUTION (properties(datetime=running)),
                         inoperable elements marked; same colour scales for every date.
fig_exp02_layouts_<tag>: physical-qubit usage per arm over the 80 logical circuits (all arms EXECUTED in <tag>);
                         background = CZ error at execution.
fig_exp02_quality_<tag>: F (normalized overlap), p_quality5 raw and after the same local refinement, per arm,
                         raw and readout-mitigated; ideal reference.
fig_exp02_resources_<tag>: two-qubit gates, 2q depth, estimated duration, log ESP per arm (compile-time metrics).
fig_exp02_dates: Nov 9 (R1 execution calibration) vs <tags> execution calibration: error distributions, and E1
                 per-circuit F (same ISA circuits) R1 vs <tag>.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'nisq_analysis'))
import common as CM  # noqa: E402
import maps as MP  # noqa: E402

OUT = HERE / 'figures'
ARMS = ['A_S0', 'B_default_cz', 'Bf_default_frac', 'C_esp_cz', 'D_esp_frac', 'E_dur_frac']
ARM_LABEL = {'A_S0': 'A: layout R1\n(prefixo q0-q7)', 'B_default_cz': 'B: Qiskit o3\n(CZ)',
             'Bf_default_frac': 'B$_f$: Qiskit o3\n(RZZ frac.)', 'C_esp_cz': 'C: ESP\n(CZ)',
             'D_esp_frac': 'D: ESP\n(RZZ frac.)', 'E_dur_frac': 'E: menor duração\n(RZZ frac.)'}
NORMS = dict(readout=LogNorm(3e-3, 1e-1), cz=LogNorm(1e-3, 3e-2), t1=Normalize(0, 350), t2=Normalize(0, 350))


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def cal_of(props):
    return CM.Calibration(props)


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=200 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)


def device_figure(tag, props, label):
    cal = cal_of(props)
    xy, edges = MP.device_geometry()
    inop = MP.inoperable_sets(cal)
    plt.rcParams.update(MP.RC)
    fig, axs = plt.subplots(2, 2, figsize=(MP.FIGURE_WIDTH, 4.6))
    panels = [('readout', 'Erro de leitura por qubit', {q: cal.readout[q] for q in range(cal.n)}, None),
              ('cz', 'Erro CZ por acoplador', None, {tuple(e): cal.cz.get(tuple(e), cal.cz.get(tuple(e[::-1]))) for e in edges}),
              ('t1', 'T1 (µs)', {q: cal.t1[q] for q in range(cal.n)}, None),
              ('t2', 'T2 (µs)', {q: cal.t2[q] for q in range(cal.n)}, None)]
    for ax, (key, title, nv, ev) in zip(axs.flat, panels):
        cmap = MP.ORANGE if key == 'cz' else MP.BLUE
        MP.draw_device(ax, xy, edges, node_vals=nv, node_cmap=cmap, node_norm=NORMS[key], node_size=14,
                       edge_vals=ev, edge_cmap=cmap, edge_norm=NORMS[key], edge_lw=1.6, inop=inop)
        ax.set_title(title)
        ax.set_axis_off()
        sm = plt.cm.ScalarMappable(norm=NORMS[key], cmap=cmap)
        fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.01)
    fig.suptitle(f'ibm_fez — calibração em vigor na execução ({label}; last_update {cal.date}) [HW, metadados]', fontsize=8)
    save(fig, f'fig_exp02_device_{tag}')


def layouts_figure(tag, plan, props):
    cal = cal_of(props)
    xy, edges = MP.device_geometry()
    inop = MP.inoperable_sets(cal)
    use = {a: {} for a in ARMS}
    for m in plan['mapping']:
        if m['arm'] in use and m.get('metrics') and m['metrics'].get('physical'):
            for q in map(int, str(m['metrics']['physical']).split()):
                use[m['arm']][q] = use[m['arm']].get(q, 0) + 1
    plt.rcParams.update(MP.RC)
    fig, axs = plt.subplots(3, 2, figsize=(MP.FIGURE_WIDTH, 6.2))
    ev = {tuple(e): cal.cz.get(tuple(e), cal.cz.get(tuple(e[::-1]))) for e in edges}
    norm_u = Normalize(1, 80)
    for ax, arm in zip(axs.flat, ARMS):
        MP.draw_device(ax, xy, edges, node_vals={q: use[arm].get(q) for q in range(cal.n)}, node_cmap=MP.BLUE,
                       node_norm=norm_u, node_size=14, edge_vals=ev, edge_cmap=MP.ORANGE, edge_norm=NORMS['cz'],
                       edge_lw=1.2, inop=inop)
        ax.set_title(f'{ARM_LABEL[arm].replace(chr(10), " ")}: {len(use[arm])} qubits distintos')
        ax.set_axis_off()
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.09, hspace=0.18, wspace=0.04)
    for x0, sm, lab in ((0.08, plt.cm.ScalarMappable(norm=norm_u, cmap=MP.BLUE), 'nº de circuitos (de 80) que usam o qubit'),
                        (0.56, plt.cm.ScalarMappable(norm=NORMS['cz'], cmap=MP.ORANGE), 'erro CZ (calibração na execução)')):
        fig.colorbar(sm, cax=fig.add_axes([x0, 0.045, 0.36, 0.012]), orientation='horizontal', label=lab)
    fig.suptitle(f'Qubits físicos usados por braço em {tag} (80 circuitos lógicos por braço) [HW]', fontsize=8)
    save(fig, f'fig_exp02_layouts_{tag}')


def quality_figure(tag, inst):
    plt.rcParams.update(MP.RC)
    fig, axs = plt.subplots(1, 3, figsize=(MP.FIGURE_WIDTH, 2.4), sharey=False)
    arms = ['ideal'] + ARMS
    for ax, metric, title in zip(axs, ['F', 'p_quality5', 'p_quality5_refined'],
                                 ['F (sobreposição normalizada)', 'p_quality5 bruto', 'p_quality5 após refino']):
        for j, (mit, mk) in enumerate([('raw', 'o'), ('rem', 's')]):
            for i, arm in enumerate(arms):
                sel = inst[(inst.arm == arm) & (inst.mitigation == ('ideal' if arm == 'ideal' else mit))]
                if sel.empty or (arm == 'ideal' and j == 1):
                    continue
                v = sel[metric].to_numpy()
                boot = np.random.default_rng(1).choice(v, (5000, len(v))).mean(1)
                x = i + (0.18 if mit == 'rem' else -0.18) * (arm != 'ideal')
                ax.errorbar(x, v.mean(), yerr=[[v.mean() - np.quantile(boot, .025)], [np.quantile(boot, .975) - v.mean()]],
                            fmt=mk, ms=3.5, color='#666666' if arm == 'ideal' else MP.CAT[j], lw=1,
                            label=(('sem mitigação' if mit == 'raw' else 'com REM') if i == 1 else None))
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(['ideal'] + [a.split('_')[0] if a != 'Bf_default_frac' else 'Bf' for a in ARMS], fontsize=6.5)
        ax.set_title(title)
        ax.grid(axis='y', lw=0.3, color='#dddddd')
    axs[0].legend(fontsize=6, frameon=False)
    fig.suptitle(f'Qualidade por estratégia em hardware ({tag}; média de 20 instâncias, IC95% bootstrap) [HW]', fontsize=8)
    fig.tight_layout()
    save(fig, f'fig_exp02_quality_{tag}')


def resources_figure(tag, plan):
    """Executed circuits per arm, plus the full compiled candidate pool (compiled only, never executed) in grey."""
    rows = [dict(arm=m['arm'], **m['metrics']) for m in plan['mapping'] if m['arm'] in ARMS and m.get('metrics')]
    df = pd.DataFrame(rows)
    pools = load(HERE / 'runs' / tag / 'candidate_pools.json')
    pool = pd.DataFrame([c for cands in pools.values() for c in cands
                         if not c.get('error') and not c.get('uses_inoperable') and c['family'] != 'S0_executed'])
    plt.rcParams.update(MP.RC)
    fig, axs = plt.subplots(1, 4, figsize=(MP.FIGURE_WIDTH, 2.3))
    labels = ['pool', 'A', 'B', 'Bf', 'C', 'D', 'E']
    for ax, col, title in zip(axs, ['two_qubit', 'depth_2q', 'duration_us', 'log_esp'],
                              ['portas de 2 qubits', 'profundidade 2q', 'duração estimada (µs)', 'log ESP']):
        data = [pool[col].astype(float).dropna().to_numpy()] + \
               [df[df.arm == a][col].astype(float).dropna().to_numpy() for a in ARMS]
        bp = ax.boxplot(data, widths=0.6, showfliers=False, medianprops=dict(color=MP.CAT[1]), patch_artist=True)
        for k, box in enumerate(bp['boxes']):
            box.set_facecolor('#e6e6e6' if k == 0 else 'white')
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_title(title)
        ax.grid(axis='y', lw=0.3, color='#dddddd')
    n_pool = len(pool)
    fig.suptitle(f'Recursos por braço ({tag}; calibração do planejamento) [COMP]\n'
                 f'cinza: pool de {n_pool} candidatos válidos apenas compilados; demais: circuitos executados', fontsize=7.5)
    fig.tight_layout()
    save(fig, f'fig_exp02_resources_{tag}')


def frac_figure(tag, inst):
    """2x2 control: (Qiskit default | ESP selection) x (CZ | fractional RZZ), paired by instance [HW]."""
    plt.rcParams.update(MP.RC)
    fig, axs = plt.subplots(1, 2, figsize=(MP.FIGURE_WIDTH * 0.75, 2.3), sharey=True)
    cells = [('B_default_cz', 'Bf_default_frac', 'Qiskit o3'), ('C_esp_cz', 'D_esp_frac', 'seleção ESP')]
    for ax, mit in zip(axs, ['raw', 'rem']):
        w = inst[inst.mitigation == mit].pivot(index='instance', columns='arm', values='F')
        for j, (cz, fr, lab) in enumerate(cells):
            for _, r in w.iterrows():
                ax.plot([0 + 2.4 * j, 1 + 2.4 * j], [r[cz], r[fr]], color='#cccccc', lw=0.5, zorder=1)
            for k, arm in enumerate((cz, fr)):
                v = w[arm].to_numpy()
                ax.scatter(np.full(len(v), k + 2.4 * j), v, s=5, color=MP.CAT[k], zorder=2,
                           label=(('CZ' if k == 0 else 'RZZ fracionária') if j == 0 else None))
                ax.plot([k + 2.4 * j - 0.25, k + 2.4 * j + 0.25], [v.mean()] * 2, color='black', lw=1.2, zorder=3)
        ax.set_xticks([0.5, 2.9])
        ax.set_xticklabels([c[2] for c in cells])
        ax.set_title('sem mitigação' if mit == 'raw' else 'com REM')
        ax.grid(axis='y', lw=0.3, color='#dddddd')
    axs[0].set_ylabel('F por instância (média de 4 circuitos)')
    axs[0].legend(fontsize=6, frameon=False, loc='lower right')
    fig.suptitle(f'Conjunto de portas convencional vs fracionário, por compilador ({tag}; 20 instâncias) [HW]', fontsize=8)
    fig.tight_layout()
    save(fig, f'fig_exp02_frac2x2_{tag}')


def sim_figure(tag, pc, sim):
    """Ideal (F = 1 by definition) vs noisy simulation at the execution calibration vs hardware, per arm."""
    plt.rcParams.update(MP.RC)
    hw = pc[(pc.mitigation == 'raw') & (pc.depth >= 1) & pc.arm.isin(ARMS)][['plan_index', 'arm', 'unique_index', 'F']]
    sim = sim[sim.error.isna()]
    fig, axs = plt.subplots(1, 2, figsize=(MP.FIGURE_WIDTH, 2.5), gridspec_kw=dict(width_ratios=[1.4, 1]))
    x = np.arange(len(ARMS))
    for j, (lab, src) in enumerate([('hardware', None), ('sim. calibração bruta', 'unfitted'),
                                    ('sim. calibração ajustada', 'fitted')]):
        if src is None:
            d = hw
        else:
            d = hw.drop(columns='F').merge(sim[sim.world == src][['unique_index', 'F']], on='unique_index')
        m = d.groupby('arm').F.mean().reindex(ARMS)
        axs[0].plot(x, m.to_numpy(), marker=['o', 's', '^'][j], ms=3.5, lw=1, color=MP.CAT[j], label=lab)
    axs[0].axhline(1.0, color='#666666', lw=0.8, ls=':', label='ideal (F = 1)')
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(['A', 'B', 'Bf', 'C', 'D', 'E'])
    axs[0].set_ylabel('F médio (80 circuitos)')
    axs[0].legend(fontsize=6, frameon=False)
    axs[0].grid(axis='y', lw=0.3, color='#dddddd')
    for j, src in enumerate(['unfitted', 'fitted']):
        d = hw.drop_duplicates('unique_index').merge(sim[sim.world == src][['unique_index', 'F']],
                                                     on='unique_index', suffixes=('_hw', '_sim'))
        axs[1].scatter(d.F_sim, d.F_hw, s=4, color=MP.CAT[j + 1], alpha=0.7,
                       label=f'{"bruta" if src == "unfitted" else "ajustada"} (n={len(d)})')
    axs[1].plot([0, 1], [0, 1], color='#999999', lw=0.6, ls='--')
    axs[1].set_xlabel('F simulado')
    axs[1].set_ylabel('F em hardware')
    axs[1].legend(fontsize=6, frameon=False)
    axs[1].grid(lw=0.3, color='#dddddd')
    fig.suptitle(f'Ideal vs simulação ruidosa (calibração na execução) vs hardware ({tag}) [HW][SIM-R]', fontsize=8)
    fig.tight_layout()
    save(fig, f'fig_exp02_sim_vs_hw_{tag}')


def dates_figure(tags):
    hist = REPO / 'exp02_ibm' / 'historical'
    r1 = load(hist / 'ibm_fez_properties_at_execution_dbof02lt7fqc7387p6ag.json')
    cals = [('R1 (09/11)', cal_of(r1))]
    for t in tags:
        f = HERE / 'runs' / t / 'calibration_at_execution.json'
        if f.exists():
            cals.append((t, cal_of(load(f))))
    plt.rcParams.update(MP.RC)
    fig, axs = plt.subplots(1, 3, figsize=(MP.FIGURE_WIDTH, 2.3))
    for j, (lab, c) in enumerate(cals):
        ro = np.sort(c.readout[np.isfinite(c.readout)])
        cz = np.sort([v for v in c.cz.values() if v is not None and np.isfinite(v) and v < 0.5])
        axs[0].plot(ro, np.linspace(0, 1, len(ro)), color=MP.CAT[j % 3], lw=1.2, label=lab)
        axs[1].plot(cz, np.linspace(0, 1, len(cz)), color=MP.CAT[j % 3], lw=1.2, label=lab)
    for ax, t in zip(axs[:2], ['erro de leitura (CDF)', 'erro CZ operante (CDF)']):
        ax.set_xscale('log')
        ax.set_title(t)
        ax.grid(lw=0.3, color='#dddddd')
    axs[0].legend(fontsize=6, frameon=False)
    for j, t in enumerate(tags):
        f = HERE / 'runs' / t / 'analysis' / 'e1_vs_r1.csv'
        if f.exists():
            e1 = pd.read_csv(f)
            axs[2].scatter(e1['F_R1'], e1[f'F_{t}'], s=6, color=MP.CAT[(j + 1) % 3], label=f'{t} vs R1')
    lim = axs[2].get_xlim()
    axs[2].plot(lim, lim, color='#999999', lw=0.6, ls='--')
    axs[2].set_xlabel('F em R1 (09/11/2026)')
    axs[2].set_ylabel('F na nova data')
    axs[2].set_title('E1: mesmos 120 circuitos ISA')
    fig.suptitle('Variabilidade entre datas: calibração na execução e réplica congelada [HW]', fontsize=8)
    fig.tight_layout()
    save(fig, 'fig_exp02_dates')


def main(tags):
    for t in tags:
        run = HERE / 'runs' / t
        plan = load(run / 'plan.json')
        props = load(run / 'calibration_at_execution.json') if (run / 'calibration_at_execution.json').exists() \
            else load(run / 'calibration_at_planning.json')
        label = 'execução' if (run / 'calibration_at_execution.json').exists() else 'planejamento'
        device_figure(t, props, label)
        layouts_figure(t, plan, props)
        resources_figure(t, plan)
        f = run / 'analysis' / 'per_instance.csv'
        if f.exists():
            inst = pd.read_csv(f)  # already holds the 'ideal' reference rows (one per instance)
            quality_figure(t, inst)
            frac_figure(t, inst)
            simf = run / 'analysis' / 'sim_at_execution.csv'
            if simf.exists():
                sim_figure(t, pd.read_csv(run / 'analysis' / 'per_circuit.csv'), pd.read_csv(simf))
    dates_figure(tags)
    print('figures in', OUT)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', default=['D1'])
    main(ap.parse_args().tags)
