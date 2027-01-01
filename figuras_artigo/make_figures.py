"""Figures of the SBRC 2027 article, built only from result files of this repository (vector PDF + PNG).

  fig_mapa.pdf      ibm_fez S5 error map (node = readout error, edge = CZ error) + physical layouts:
                    (a) executed round-1 prefix layout (qubits 0-7); (b) layouts chosen by the C3 selector (v3, S5)
  fig_c2.pdf        C2 (first study, channels only): online training cost vs raw p_quality5 per policy
  fig_c2_exp01.pdf  C2 / EXP-01 (S0-S6, 2 problems x 2 ansatz): relative p_quality5 vs always, with CI, vs evaluations
  fig_escala.pdf    compile-only scaling (8-64 links): log10 ESP per strategy, with lambda projections
  fig_c3.pdf        C3: noisy-simulated p_quality5 per selector vs executed layout (v3, S5 test split)
  fig_c3_hw.pdf     C3 on hardware (EXP-02 D1, ibm_fez 2026-12-14): (a) F per instance and arm; (b) frozen replay E1
                    (same ISA circuits, 2026-11-09 vs 2026-12-14); (c) noisy simulation at execution vs hardware
Palette and drawing helpers come from nisq_analysis/maps.py (categorical slots validated there).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nisq_analysis'))
import maps as M  # noqa: E402
import common as C  # noqa: E402

OUT = Path(__file__).resolve().parent / 'figures'
INK, INK2 = '#1f1f1f', '#5f5f5f'
CAT = M.CAT
plt.rcParams.update(M.RC)
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8a8a', 'axes.linewidth': 0.6, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.5})


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{stem}.png', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('wrote', stem)


# ---------------------------------------------------------------------------------------------- C2
def fig_c2():
    d = pd.read_csv(ROOT / 'temporal_adaptive/results/full/summary_by_policy.csv')
    names = {'always': 're-treino sempre', 'adaptive_D': 'adaptativa D(t)\n(= congelada)', 'frozen': None,
             'periodic5': 'periódica (5)', 'drift20pct': 'deriva 20%', 'partial': 'parcial',
             'transfer_median': 'transf. mediana', 'lr_qaoa': 'rampa LR', 'p0': 'p = 0'}
    group = {'always': 0, 'adaptive_D': 0, 'periodic5': 0, 'drift20pct': 0, 'partial': 0,
             'transfer_median': 1, 'lr_qaoa': 1, 'p0': 2}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35))
    for ax, ans, title in zip(axes, ['standard', 'warm'], ['(a) ansatz padrão', '(b) ansatz warm-start']):
        x = d[d.ansatz == ans].set_index('policy')
        for pol, g in group.items():
            ev, q = x.loc[pol, 'evaluations_mean'], x.loc[pol, 'p_quality5_mean']
            ax.scatter(ev, q, s=26, color=CAT[g], edgecolor='white', linewidth=0.8, zorder=3)
        lab = [('adaptive_D', 'adaptativa D(t)\n= congelada', (-3, -12 if ans == 'warm' else -25, 'left')),
               ('always', 're-treino\nsempre', (7, 0, 'left')),
               ('partial', 'parcial', (0, 7, 'center')) if ans == 'standard' else ('drift20pct', '', (0, 0, 'center')),
               ('drift20pct', 'periódica / deriva' if ans == 'standard' else 'periódica / deriva / parcial',
                (0, -9, 'center') if ans == 'standard' else (-4, 9, 'center')),
               ('transfer_median', 'transf. mediana', (8, 5, 'left')), ('lr_qaoa', 'rampa LR', (8, -8, 'left')),
               ('p0', 'p = 0', (8, 0, 'left'))]
        for pol, text, (dx, dy, ha) in lab:
            ax.annotate(text, (x.loc[pol, 'evaluations_mean'], x.loc[pol, 'p_quality5_mean']),
                        textcoords='offset points', xytext=(dx, dy), ha=ha, va='center', fontsize=6.3,
                        color=INK2, linespacing=1.15)
        ax.set_xscale('symlog', linthresh=10)
        ax.set_xlim(-2, 30000)
        ax.set_xticks([0, 10, 100, 1000])
        ax.set_xticklabels(['0', '10', '100', '1000'])
        ax.set_xlabel('avaliações on-line por trajetória (20 janelas)')
        ax.set_title(title, fontsize=8, loc='left')
        ax.grid(True, axis='y')
    axes[0].set_ylabel('p_quality5 bruto [SIM-ID]')
    handles = [plt.Line2D([], [], marker='o', ls='', color=CAT[i], label=l) for i, l in
               enumerate(['QAOA com treino on-line', 'QAOA sem treino on-line', 'controle p = 0'])]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(w_pad=2.0)
    save(fig, 'fig_c2')


def fig_c2_exp01():
    """EXP-01 (S0-S6 pooled, 140 VAL trajectories per cell): relative p_quality5 difference vs re-training
    every window, with bootstrap 95% CI, against online evaluations per trajectory. Source:
    exp01_temporal/results/standard/analysis/statistics/noninferiority.csv (rows set == confirmatory_pooled)."""
    d = pd.read_csv(ROOT / 'exp01_temporal/results/standard/analysis/statistics/noninferiority.csv')
    d = d[d.set == 'confirmatory_pooled']
    # (label, marker, colour slot, size, filled)
    sty = {'always': ('re-treino sempre', 'o', 0, 26, True), 'periodic5': ('periódica (5)', 'D', 0, 18, True),
           'drift20pct': ('deriva 20%', 'v', 0, 22, True), 'partial': ('parcial', 'P', 0, 30, True),
           'frozen': ('congelada', 's', 1, 46, False), 'ta_qaoa': ('TA-QAOA', '*', 1, 40, True),
           'lr_qaoa': ('rampa LR', '^', 2, 24, True)}
    cells = [('channels', 'standard', '(a) canais, padrão'), ('channels', 'warm', '(b) canais, warm'),
             ('offloading', 'standard', '(c) offloading, padrão'), ('offloading', 'warm', '(d) offloading, warm')]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.95), sharex=True)
    for ax, (prob, ans, title) in zip(axes, cells):
        g = d[(d.problem == prob) & (d.ansatz == ans)].set_index('treatment')
        ctrl_ev = g.evals_control.iloc[0]
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axhline(-10, color=INK2, lw=0.6, ls=(0, (3, 2)))
        for pol, (lab, mk, c, s, filled) in sty.items():
            if pol == 'always':
                ev, y, lo, hi = ctrl_ev, 0.0, 0.0, 0.0
            else:
                r = g.loc[pol]
                ev, y = r.evals_treatment, 100 * r.rel_diff
                lo, hi = 100 * r.ci95_low / r.mean_control, 100 * r.ci95_high / r.mean_control
            ax.plot([ev, ev], [lo, hi], color=CAT[c], lw=0.9, zorder=2)
            ax.scatter(ev, y, s=s, marker=mk, zorder=4 if pol == 'ta_qaoa' else 3,
                       facecolor=CAT[c] if filled else 'none', edgecolor=CAT[c] if not filled else 'white',
                       linewidth=1.0 if not filled else 0.5)
        ax.set_xscale('symlog', linthresh=10)
        ax.set_xlim(-2, 6000)
        ax.set_xticks([0, 10, 100, 1000])
        ax.set_xticklabels(['0', '10', '100', '1000'])
        ax.set_title(title, fontsize=7.5, loc='left')
        ax.grid(True, axis='y')
        ax.set_ylim(min(-13, ax.get_ylim()[0]), max(6, ax.get_ylim()[1]))
    axes[0].set_ylabel('$\\Delta$ rel. de $p_{q5}$ bruto (%)')
    fig.tight_layout(w_pad=0.8, rect=(0, 0.1, 1, 1))
    fig.text(0.5, 0.135, 'avaliações on-line por trajetória de 20 janelas (escala log)', ha='center', va='top',
             fontsize=7.5)
    handles = [plt.Line2D([], [], marker=mk, ls='', markersize=5 if mk != '*' else 7,
                          markerfacecolor=CAT[c] if f else 'none', markeredgecolor=CAT[c], label=lab)
               for lab, mk, c, s, f in sty.values()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.075), ncol=7, frameon=False,
               fontsize=6.8, handletextpad=0.2, columnspacing=1.0)
    save(fig, 'fig_c2_exp01')


# ---------------------------------------------------------------------------------------------- scaling
def fig_escala():
    d = pd.read_csv(ROOT / 'nisq_analysis/results/v3/resource_scaling_v3.csv')
    arms = [('R0_prefix_opt1', 'prefixo fixo, opt. 1 (circuitos executados)', 0),
            ('R2b_noise_aware_v3', 'Sabre opt. 3 ciente de ruído (mesmo alvo, sem inoperantes)', 1),
            ('R5_swapnet_cz', 'rede de SWAP verdadeira em linha (C3)', 2)]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, p in zip(axes, (1, 2)):
        x = d[d.depth_p == p]
        for arm, label, k in arms:
            s = x[x.strategy == arm].sort_values('links')
            y = s['log10_esp_lambda_1.0'].replace(-np.inf, np.nan)
            ax.plot(s.links, y, marker='o', ms=3.2, lw=1.4, color=CAT[k], label=label)
            if arm == 'R0_prefix_opt1':
                bad = s[~np.isfinite(s['log10_esp_lambda_1.0'])]
                ax.plot(bad.links, [-57] * len(bad), ls='', marker='x', ms=5, mew=1.3, color=M.CRITICAL)
            if arm == 'R5_swapnet_cz':
                ax.plot(s.links, s['log10_esp_lambda_0.1'], ls=(0, (3, 2)), lw=1.2, color=CAT[k])
                last = s.iloc[-1]
                ax.annotate('λ = 0,1 [PROJ]', (last.links, last['log10_esp_lambda_0.1']), textcoords='offset points',
                            xytext=(-2, 7), ha='right', fontsize=6.3, color=INK2)
        ax.axhline(-1, color='#9a9a9a', lw=0.6, ls=':')
        ax.text(8, -1.6, 'ESP = 10%', fontsize=6.0, color=INK2, va='top')
        ax.set_xscale('log', base=2)
        ax.set_xticks([8, 16, 32, 64])
        ax.set_xticklabels(['8', '16', '32', '64'])
        ax.set_xlabel('enlaces (qubits)')
        ax.set_title(f'({"ab"[p - 1]}) p = {p}', fontsize=8, loc='left')
        ax.grid(True, axis='y')
    axes[0].set_ylabel('log$_{10}$ ESP [COMP], snapshot S5')
    axes[0].set_ylim(-60, 1)
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=M.CRITICAL, marker='x', ls='', ms=5))
    l.append('usa elemento inoperante (ESP = 0)')
    fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=6.8)
    fig.tight_layout(w_pad=1.5)
    save(fig, 'fig_escala')


# ---------------------------------------------------------------------------------------------- map
def _layouts_c3():
    p = ROOT / 'nisq_analysis/results/v3/transpilation_v3_selection.csv'
    if not p.exists():
        return None
    s = pd.read_csv(p)
    sel = json.loads((ROOT / 'nisq_analysis/results/v3/frozen_selector.json').read_text())['selector'] \
        if (ROOT / 'nisq_analysis/results/v3/frozen_selector.json').exists() else 'sel_idle_esp'
    s = s[(s.snapshot == 'S5') & (s.selector == sel)]
    return s, sel


def fig_mapa():
    cals = M.load_snapshots()
    cal = cals['S5']
    inop = M.inoperable_sets(cal)
    xy, edges = M.device_geometry(0.62)
    ro = {q: cal.readout[q] for q in xy if q not in inop['qubits']}
    cz = {e: cal.cz.get(e) for e in edges if cal.cz.get(e) is not None and cal.cz.get(e) < 0.5}
    c3 = _layouts_c3()
    panels = [('(a) executados em 09/11: prefixo fixo q0–q7', [list(range(8))])]
    if c3 is not None:
        s, sel = c3
        lays = [[int(q) for q in str(v).split()] for v in s.physical]
        panels.append((f'(b) seletor C3 congelado (máx. ESP), S5: {len(lays)} circuitos, p ≥ 1', lays))
    # side by side: the heavy-hex map is wide, so two columns use the text width far better than two rows
    fig = plt.figure(figsize=(6.5, 2.05))
    w = 1.0 / len(panels)
    for k, (title, lays) in enumerate(panels):
        ax = fig.add_axes([k * w + 0.01, 0.13, w - 0.02, 0.80])
        M.draw_device(ax, xy, edges, node_vals=ro, node_cmap=M.BLUE, node_norm=M.READOUT_NORM, node_size=16,
                      edge_vals=cz, edge_cmap=M.ORANGE, edge_norm=M.CZ_NORM, edge_lw=1.5, base_lw=0.6, inop=inop,
                      ys=0.62)
        use = {}
        for lay in lays:
            for q in lay:
                use[q] = use.get(q, 0) + 1
        for q, c in use.items():
            ax.scatter(*xy[q], s=16 + 5 * min(c, 12), facecolors='none', edgecolors=INK, linewidths=0.9, zorder=7)
        ax.set_title(title, fontsize=7.2, loc='left', pad=2)
    M.log_colorbar(fig, [0.06, 0.035, 0.38, 0.03], M.BLUE, M.READOUT_NORM, 'erro de leitura do qubit (S5)',
                   M.READOUT_TICKS)
    M.log_colorbar(fig, [0.56, 0.035, 0.38, 0.03], M.ORANGE, M.CZ_NORM, 'erro CZ do acoplador (S5)', M.CZ_TICKS)
    fig.text(0.0, -0.20, 'Círculo preto = qubit usado (maior = mais circuitos). × e linhas tracejadas vermelhas = '
             'elementos inoperantes no S5 (qubits 72 e 148; acoplador 32–33).', fontsize=6.3, color=INK2)
    save(fig, 'fig_mapa')


# ---------------------------------------------------------------------------------------------- C3 hardware
def fig_c3_hw():
    run = ROOT / 'exp02_ibm/runs/D1/analysis'
    inst = pd.read_csv(run / 'per_instance.csv')
    pc = pd.read_csv(run / 'per_circuit.csv')
    sim = pd.read_csv(run / 'sim_at_execution.csv')
    e1 = pd.read_csv(run / 'e1_vs_r1.csv')
    arms = ['A_S0', 'B_default_cz', 'Bf_default_frac', 'C_esp_cz', 'D_esp_frac', 'E_dur_frac']
    labels = ['A\nR1', 'B\no3', 'B$_f$\no3 frac', 'C\nESP', 'D\nESP frac', 'E\ndur. frac']
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.25), gridspec_kw=dict(width_ratios=[1.7, 1, 1]))
    ax = axes[0]
    w = inst[inst.mitigation == 'raw'].pivot(index='instance', columns='arm', values='F')[arms]
    rng = np.random.default_rng(3)
    for i, a in enumerate(arms):
        v = w[a].to_numpy()
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=6, color=CAT[0] if a != 'A_S0' else INK2,
                   alpha=0.55, linewidth=0, zorder=2)
        boot = np.random.default_rng(20261214).choice(v, (5000, len(v))).mean(1)
        ax.errorbar(i, v.mean(), yerr=[[v.mean() - np.quantile(boot, .025)], [np.quantile(boot, .975) - v.mean()]],
                    fmt='o', ms=3.5, color=INK, lw=1, capsize=0, zorder=3)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel('F (sobreposição com o ideal)')
    ax.set_title('(a) braços em hardware (20 instâncias)', fontsize=7.5)
    ax.grid(axis='y')
    ax = axes[1]
    ok = e1.depth >= 1
    ax.scatter(e1.F_R1[ok], e1.F_D1[ok], s=6, color=CAT[1], linewidth=0, alpha=0.8)
    ax.plot([0.1, 1], [0.1, 1], color=INK2, lw=0.6, ls='--')
    ax.set_xlabel('F em 09/11/2026')
    ax.set_ylabel('F em 14/12/2026')
    ax.set_title('(b) mesmo circuito, 35 dias', fontsize=7.5)
    ax.grid()
    ax = axes[2]
    hw = pc[(pc.mitigation == 'raw') & (pc.depth >= 1) & pc.arm.isin(arms)].drop_duplicates('unique_index')
    for j, (world, lab) in enumerate([('unfitted', 'calibração bruta'), ('fitted', 'modelo ajustado')]):
        d = hw[['unique_index', 'F']].merge(sim[(sim.world == world) & sim.error.isna()][['unique_index', 'F']],
                                            on='unique_index', suffixes=('_hw', '_sim'))
        ax.scatter(d.F_sim, d.F_hw, s=4, color=CAT[j + 1], linewidth=0, alpha=0.6, label=lab)
    ax.plot([0.1, 1], [0.1, 1], color=INK2, lw=0.6, ls='--')
    ax.set_xlabel('F simulado (calib. da execução)')
    ax.set_ylabel('F em hardware')
    ax.set_title('(c) simulação vs hardware', fontsize=7.5)
    ax.legend(fontsize=6, frameon=False, loc='upper left', handletextpad=0.2)
    ax.grid()
    fig.tight_layout(w_pad=0.8)
    save(fig, 'fig_c3_hw')


if __name__ == '__main__':
    which = sys.argv[1:] or ['c2', 'c2_exp01', 'escala', 'mapa', 'c3_hw']
    for w in which:
        globals()[f'fig_{w}']()
