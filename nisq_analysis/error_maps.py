"""ibm_fez error maps, calibration drift and physical-qubit layouts of every executed campaign.

Inputs: calibration snapshots and ISA circuits already saved in the repository.
Outputs (nisq_analysis/results/): calibration_summary.csv, used_qubits.csv,
layout_usage.csv, fig_error_map.{pdf,png}, fig_calibration_drift.{pdf,png}.
"""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
import numpy as np

from common import (OUT, SNAPSHOTS, fez_coordinates, load_campaign_circuits, load_snapshot,
                    measured_physical_qubits, two_qubit_edges)

BLUE = LinearSegmentedColormap.from_list('blue', ['#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#0e3d7e'])
ORANGE = LinearSegmentedColormap.from_list('orange', ['#fde3d3', '#f8a77c', '#f47230', '#c4541a', '#7a3009'])
CRITICAL = '#dc3c3d'
INK = '#191919'
INK2 = '#666666'
INOPERABLE = 0.5  # IBM reports gate_error = 1 for couplers that are not usable


def campaign_layouts():
    """Physical qubits and couplers used by each executed campaign."""
    usage = {}
    for name in ['pilot_offloading', 'replication', 'channel_pilot4', 'expanded_round1']:
        circuits = load_campaign_circuits(name)
        qubits, edges, rows = set(), {}, []
        for i, c in enumerate(circuits):
            meas = measured_physical_qubits(c)
            e2 = two_qubit_edges(c)
            qubits.update(meas)
            for e, k in e2.items():
                qubits.update(e)
                edges[e] = edges.get(e, 0) + k
            rows.append(dict(campaign=name, circuit=i, name=c.name, measured_physical=' '.join(map(str, meas)),
                             two_qubit_gates=sum(e2.values()),
                             couplers=' '.join(f'{a}-{b}:{k}' for (a, b), k in sorted(e2.items()))))
        usage[name] = dict(qubits=sorted(qubits), edges=edges, rows=rows, circuits=len(circuits))
    return usage


def summarize_snapshots():
    rows = []
    for key in SNAPSHOTS:
        cal = load_snapshot(key)
        cz = np.array([v for v in cal.cz.values()])
        ok = cz[cz < INOPERABLE]
        rows.append(dict(snapshot=key, used_by=SNAPSHOTS[key]['used_by'], last_update=cal.date,
                         executed_utc=SNAPSHOTS[key]['executed_utc'],
                         median_readout_error=float(np.nanmedian(cal.readout)),
                         p90_readout_error=float(np.nanpercentile(cal.readout, 90)),
                         median_sx_error=float(np.nanmedian(cal.sx)),
                         median_cz_error=float(np.median(ok)), p90_cz_error=float(np.percentile(ok, 90)),
                         inoperable_couplers=int((cz >= INOPERABLE).sum()), couplers=len(cz),
                         median_t1_us=float(np.nanmedian(cal.t1)), median_t2_us=float(np.nanmedian(cal.t2))))
    return rows


def used_qubit_table(usage):
    campaign_snapshot = {'pilot_offloading': ['S1'], 'replication': ['S2', 'S3'],
                         'channel_pilot4': ['S4'], 'expanded_round1': ['S5']}
    rows = []
    for name, keys in campaign_snapshot.items():
        for key in keys:
            cal = load_snapshot(key)
            q = usage[name]['qubits']
            used_cz = [cal.edge_error(a, b) for (a, b) in usage[name]['edges']]
            pct = lambda arr, v: float((np.asarray(arr)[np.isfinite(arr)] < v).mean() * 100)
            rows.append(dict(campaign=name, snapshot=key, physical_qubits=' '.join(map(str, q)),
                             mean_readout_error_used=float(np.mean(cal.readout[q])),
                             median_readout_error_device=float(np.nanmedian(cal.readout)),
                             readout_percentile_of_used_mean=pct(cal.readout, float(np.mean(cal.readout[q]))),
                             mean_cz_error_used=float(np.mean(used_cz)) if used_cz else float('nan'),
                             max_cz_error_used=float(np.max(used_cz)) if used_cz else float('nan'),
                             median_cz_error_device=float(np.median([v for v in cal.cz.values() if v < INOPERABLE])),
                             mean_t1_us_used=float(np.mean(cal.t1[q])), mean_t2_us_used=float(np.mean(cal.t2[q]))))
    return rows


def draw_map(ax, cal, usage, xy, edges, title):
    rmin, rmax = 2e-3, 1e-1
    cmin, cmax = 1e-3, 3e-2
    for a, b in edges:
        err = cal.edge_error(a, b)
        (x0, y0), (x1, y1) = xy[a], xy[b]
        if not np.isfinite(err) or err >= INOPERABLE:
            ax.plot([x0, x1], [y0, y1], color=CRITICAL, lw=1.2, ls=(0, (2, 1.5)), zorder=1)
        else:
            ax.plot([x0, x1], [y0, y1], color=ORANGE(LogNorm(cmin, cmax, clip=True)(err)), lw=2.6,
                    solid_capstyle='round', zorder=1)
    xs = np.array([xy[i][0] for i in range(cal.n)])
    ys = np.array([xy[i][1] for i in range(cal.n)])
    sc = ax.scatter(xs, ys, c=np.clip(cal.readout, rmin, rmax), cmap=BLUE, norm=LogNorm(rmin, rmax), s=38,
                    edgecolors='white', linewidths=0.8, zorder=3)
    styles = {'expanded_round1': dict(marker='s', s=150, label='Campanha ampliada R1 (qubits 0–7, layout fixo)'),
              'replication': dict(marker='o', s=150, label='Replicação (layout ciente de ruído, opt. 3)'),
              'pilot_offloading': dict(marker='D', s=120, label='Piloto offloading (opt. 3)')}
    for name, st in styles.items():
        q = usage[name]['qubits']
        ax.scatter(xs[q], ys[q], facecolors='none', edgecolors=INK, linewidths=1.3, zorder=4,
                   marker=st['marker'], s=st['s'])
    for i in range(cal.n):
        ax.text(xs[i] + 0.17, ys[i] + 0.14, str(i), ha='left', va='bottom', fontsize=3.8, color=INK2, zorder=5)
    ax.set_title(title, fontsize=8, color=INK, loc='left')
    ax.set_aspect('equal')
    ax.axis('off')
    handles = [Line2D([], [], marker=st['marker'], ls='none', mfc='none', mec=INK, mew=1.2, ms=7, label=st['label'])
               for st in styles.values()]
    handles.append(Line2D([], [], color=CRITICAL, ls=(0, (2, 1.5)), lw=1.2, label='Acoplador inoperante (erro CZ = 1)'))
    return sc, handles, (cmin, cmax)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 7, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2})
    usage = campaign_layouts()
    xy, edges = fez_coordinates()

    summary = summarize_snapshots()
    used = used_qubit_table(usage)
    layout_rows = [r for u in usage.values() for r in u['rows']]
    for path, rows in [('calibration_summary.csv', summary), ('used_qubits.csv', used), ('layout_usage.csv', layout_rows)]:
        with open(OUT / path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # Figure 1: error map of the snapshot taken when the expanded round was submitted.
    cal = load_snapshot('S5')
    fig = plt.figure(figsize=(6.6, 5.0))
    ax = fig.add_axes([0.02, 0.25, 0.96, 0.70])
    sc, handles, (cmin, cmax) = draw_map(ax, cal, usage, xy, edges,
                                         f'ibm_fez — calibração reportada em {cal.date[:16]} (snapshot S5)')
    cax1 = fig.add_axes([0.07, 0.17, 0.38, 0.022])
    cax2 = fig.add_axes([0.56, 0.17, 0.38, 0.022])
    cb1 = fig.colorbar(sc, cax=cax1, orientation='horizontal')
    cb1.set_label('Erro de leitura por qubit (log)', fontsize=7)
    sm = plt.cm.ScalarMappable(norm=LogNorm(cmin, cmax), cmap=ORANGE)
    cb2 = fig.colorbar(sm, cax=cax2, orientation='horizontal')
    cb2.set_label('Erro de CZ por acoplador (log)', fontsize=7)
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_linewidth(0.4)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=6.3)
    fig.savefig(OUT / 'fig_error_map.pdf', bbox_inches='tight')
    fig.savefig(OUT / 'fig_error_map.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: drift across the five snapshots, device distribution vs the fixed qubits 0-7.
    keys = list(SNAPSHOTS)
    cals = [load_snapshot(k) for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    line = [(i, i + 1) for i in range(7)]
    series = [
        ('Erro de leitura', [c.readout[np.isfinite(c.readout)] for c in cals], [c.readout[:8] for c in cals], 'qubits 0–7'),
        ('Erro de CZ (operantes)', [np.array([v for v in c.cz.values() if v < INOPERABLE]) for c in cals],
         [np.array([c.edge_error(a, b) for a, b in line]) for c in cals], 'acopladores 0–1 … 6–7'),
    ]
    for ax, (label, dist, used_vals, used_label) in zip(axes, series):
        ax.boxplot(dist, positions=range(len(keys)), widths=0.5, showfliers=False,
                   medianprops=dict(color=INK, lw=1.2), boxprops=dict(color=INK2, lw=0.8),
                   whiskerprops=dict(color=INK2, lw=0.8), capprops=dict(color=INK2, lw=0.8))
        for k, vals in enumerate(used_vals):
            jitter = np.linspace(-0.16, 0.16, len(vals))
            ax.scatter(k + jitter, vals, s=14, color='#257de0', edgecolors='white', linewidths=0.6, zorder=3,
                       label=used_label if k == 0 else None)
        ax.set_yscale('log')
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([f'{k}\n{c.date[5:10]} {c.date[11:16]}' for k, c in zip(keys, cals)], fontsize=6)
        ax.set_title(label, fontsize=8, loc='left', color=INK)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=6.3, loc='upper right')
    axes[0].set_ylabel('Taxa de erro (log)')
    fig.text(0.01, -0.04, 'Caixas: distribuição nos 156 qubits / acopladores operantes do ibm_fez (sem outliers). '
             'Pontos: elementos físicos usados pela campanha ampliada.', fontsize=6, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_calibration_drift.pdf', bbox_inches='tight')
    fig.savefig(OUT / 'fig_calibration_drift.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    for r in summary:
        print(r['snapshot'], r['last_update'][:16], 'ro_med %.4f cz_med %.4f inop %d T1 %.0f' % (
            r['median_readout_error'], r['median_cz_error'], r['inoperable_couplers'], r['median_t1_us']))
    for r in used:
        print(r['campaign'], r['snapshot'], 'q=', r['physical_qubits'][:60], '| ro used %.4f (pct %.0f) vs dev %.4f | cz used %.4f max %.4f vs dev %.4f' % (
            r['mean_readout_error_used'], r['readout_percentile_of_used_mean'], r['median_readout_error_device'],
            r['mean_cz_error_used'], r['max_cz_error_used'], r['median_cz_error_device']))


if __name__ == '__main__':
    main()
