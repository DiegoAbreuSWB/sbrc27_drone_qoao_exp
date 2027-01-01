"""Render markdown tables for REPORT.md from results/<profile>/analysis (no new computation).

  python report_tables.py --profile standard   -> results/<profile>/analysis/tables/report_tables.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rd(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fnum(x, d=2):
    if x in (None, '', 'None'):
        return '–'
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return '–'
    return f'{v:.{d}f}'.replace('.', ',')


def ci(row, key):
    return f"{fnum(row[key + '_mean'] if key + '_mean' in row else row[key])} [{fnum(row[key + '_ci_low'])}; {fnum(row[key + '_ci_high'])}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='standard')
    a = ap.parse_args()
    base = HERE / 'results' / a.profile / 'analysis'
    T, St = base / 'tables', base / 'statistics'
    summ = json.loads((St / 'summary.json').read_text(encoding='utf-8'))
    M = summ['method_names']
    insts = rd(T / 'instances.csv')
    reg = rd(T / 'summary_by_regime.csv')
    dsum = rd(T / 'loss_decomposition_summary.csv')
    prim = json.loads((St / 'tests_primary.json').read_text(encoding='utf-8'))
    expl = json.loads((St / 'tests_exploratory.json').read_text(encoding='utf-8'))
    trends = json.loads((St / 'trends.json').read_text(encoding='utf-8'))
    res = rd(T / 'qaoa_block_resources.csv')
    out = []
    P = out.append
    P(f"# Tabelas geradas de `results/{a.profile}/analysis` (report_tables.py)\n")
    P(f"Instâncias: {summ['instances']} ({summ['instances_ext']} estendidas, {summ['instances_c1']} C1). "
      f"Referência: {summ['ref_types']}. MILP ótimo em {summ['milp_optimal']}, CP-SAT ótimo em {summ['cpsat_optimal']}; "
      f"tempo máximo do MILP {fnum(summ['milp_time_max_s'], 3)} s; ótimos restritos não provados: {summ['restricted_not_optimal']}.\n")
    # ---- reference solve times by n
    P('## Tempo dos solvers exatos por tamanho (instâncias estendidas)\n')
    P('| n | instâncias | MILP mediana (s) | MILP máx (s) | CP-SAT mediana (s) | CP-SAT máx (s) | MILP ótimo | opções/tarefa |')
    P('|---|---|---|---|---|---|---|---|')
    for n in sorted({int(i['n']) for i in insts}):
        g = [i for i in insts if int(i['n']) == n and i['level'] != 'c1']
        if not g:
            continue
        mt = [float(i['milp_time_s']) for i in g]
        ct = [float(i['cpsat_time_s']) for i in g]
        P(f"| {n} | {len(g)} | {fnum(np.median(mt), 3)} | {fnum(max(mt), 3)} | {fnum(np.median(ct), 3)} | {fnum(max(ct), 3)} | "
          f"{sum(i['milp_optimal'] == 'True' for i in g)}/{len(g)} | {fnum(np.mean([float(i['options_per_task']) for i in g]), 1)} |")
    P('')
    # ---- gaps by method and group
    meths = [('Incumbent A0 (arrival greedy)', 'Incumbente A0 (guloso chegada)'), ('Greedy priority_aware', 'Guloso PA (início do LNS)'),
             ('SA', 'SA'), ('Multistart LS', 'Multistart LS'), ('GRASP', 'GRASP'), ('Uniform sampling (global)', 'Amostragem uniforme global'),
             ('CP-SAT (1 worker)', 'CP-SAT'), (M['exact_base'], 'LNS exato, base ×2'), (M['exact_d'], 'LNS exato, D* ×2'),
             (M['argmin_d'], 'LNS argmin QUBO 2-local, D*'), (M['pipeline_raw'], 'TA-QAOA LR bruto (D*)'),
             (M['pipeline'], 'TA-QAOA LR + ref. (D*)'), (M['std'], 'QAOA padrão bruto (D*)'), (M['stdref'], 'QAOA padrão + ref.'),
             (M['warm'], 'QAOA warm bruto (D*)'), (M['warmref'], 'QAOA warm + ref.'), (M['unif'], 'Uniforme bruto (D*)'),
             (M['unifref'], 'Uniforme + ref. (D*)'), (M['lrex'], 'LR bruto, repr. exata'), (M['lrexref'], 'LR + ref., repr. exata'),
             (M['lr_base'], 'TA-QAOA LR bruto (base)'), (M['lrref_base'], 'TA-QAOA LR + ref. (base)')]
    groups = ['all-ext', 'all-c1'] + [f'n={n} ext' for n in sorted({int(i['n']) for i in insts})]
    idx = {(r['group'], r['method']): r for r in reg}
    P('## Gap médio [IC95%] por método (% do ótimo; `ref_type` em instances.csv)\n')
    P('| método | ' + ' | '.join(groups) + ' |')
    P('|---|' + '---|' * len(groups))
    for m, lab in meths:
        cells = []
        for g in groups:
            r = idx.get((g, m))
            cells.append(f"{fnum(r['gap_mean'])} [{fnum(r['gap_ci_low'])}; {fnum(r['gap_ci_high'])}]" if r else '–')
        P(f'| {lab} | ' + ' | '.join(cells) + ' |')
    P('')
    # ---- runtime by method and n
    P('## Tempo de parede mediano (s) por método e tamanho (estendidas)\n')
    tm = [('MILP (HiGHS)', 'MILP'), ('CP-SAT (1 worker)', 'CP-SAT'), ('SA', 'SA'), (M['exact_d'], 'LNS exato D*'),
          (M['pipeline'], 'TA-QAOA LR + ref. (simulado)'), (M['stdref'], 'QAOA padrão + ref. (simulado)'),
          (M['warmref'], 'QAOA warm + ref. (simulado)')]
    ns = [f'n={n} ext' for n in sorted({int(i['n']) for i in insts})]
    P('| método | ' + ' | '.join(ns) + ' |')
    P('|---|' + '---|' * len(ns))
    for m, lab in tm:
        P(f'| {lab} | ' + ' | '.join(fnum(idx[(g, m)]['runtime_median_s'], 3) if (g, m) in idx else '–' for g in ns) + ' |')
    P('')
    # ---- selection loss
    P('## Perda de seleção de alternativas: ótimo restrito conjunto (gap %, média) [CLÁSS]\n')
    sel_cols = [c for c in insts[0] if c.startswith('sel_') and c.endswith('_gap_pct')]
    lv_groups = [('c1', None), ('het', 1.0), ('comm', 1.0), ('energy', 1.0), ('full', 0.6), ('full', 1.0), ('full', 1.5)]
    P('| grupo | instâncias | ' + ' | '.join(c.replace('sel_', '').replace('_gap_pct', '') for c in sel_cols) + ' |')
    P('|---|---|' + '---|' * len(sel_cols))
    for lv, rho in lv_groups:
        g = [i for i in insts if i['level'] == lv and (rho is None or float(i['rho']) == rho)]
        if not g:
            continue
        P(f"| {lv}{'' if rho is None else f' ρ={rho}'} | {len(g)} | " + ' | '.join(
            fnum(np.mean([float(i[c]) for i in g if i[c] not in ('', 'None')])) for c in sel_cols) + ' |')
    P('')
    # ---- decomposition variants
    P('## LNS com oráculo exato: gap médio [IC95%] por decomposição [CLÁSS]\n')
    dvars = sorted({r['method'] for r in reg if r['method'].startswith('LNS exact')},
                   key=lambda s: (int(s.split('Q')[1].split()[0]), s))
    P('| variante | estendidas | C1 | blocos/execução (ext) |')
    P('|---|---|---|---|')
    for m in dvars:
        e, c = idx.get(('all-ext', m)), idx.get(('all-c1', m))
        P(f"| {m.replace('LNS exact ', '')} | " + (f"{fnum(e['gap_mean'])} [{fnum(e['gap_ci_low'])}; {fnum(e['gap_ci_high'])}]" if e else '–')
          + ' | ' + (f"{fnum(c['gap_mean'])} [{fnum(c['gap_ci_low'])}; {fnum(c['gap_ci_high'])}]" if c else '–')
          + ' | ' + (fnum(e['blocks'], 1) if e else '–') + ' |')
    P('')
    # ---- loss decomposition
    P('## Decomposição da perda (p.p. do ótimo; média [IC95%]) — cadeia F* → R_sel → LNS exato → argmin 2-local → QAOA bruto → QAOA + ref.\n')
    comps = ['start_gap', 'selection', 'decomposition', 'representation', 'algorithm', 'refinement', 'final']
    P('| D | grupo | inst. | gap do início (PA) | seleção | decomposição | representação | algoritmo (LR) | ruído | refinamento | gap final |')
    P('|---|---|---|---|---|---|---|---|---|---|---|')
    order = ['all-c1', 'all-ext'] + [f'level={lv}' for lv in ('het', 'comm', 'energy', 'full')] + \
            [f'n={n} ext' for n in sorted({int(i['n']) for i in insts})] + [f'full rho={r}' for r in ('0.6', '1.0', '1.5')]
    for dn in ('dstar', 'base'):
        for g in order:
            r = next((x for x in dsum if x['decomp'] == dn and x['group'] == g), None)
            if not r:
                continue
            vals = []
            for c in comps:
                lo, hi = json.loads(r[c + '_ci']) if r[c + '_ci'] else (None, None)
                vals.append(f"{fnum(r[c])} [{fnum(lo)}; {fnum(hi)}]")
            vals.insert(5, 'não avaliado')
            P(f"| {dn} | {g} | {r['n_inst']} | " + ' | '.join(vals) + ' |')
    P('')
    P('Perda de algoritmo para outros resolvedores de bloco (D*, p.p.; média):\n')
    P('| grupo | LR | padrão | warm | uniforme | LR na repr. exata (vs LNS exato) |')
    P('|---|---|---|---|---|---|')
    for g in ('all-ext', 'all-c1'):
        r = next((x for x in dsum if x['decomp'] == 'dstar' and x['group'] == g), None)
        if r:
            P(f"| {g} | {fnum(r['algorithm'])} | {fnum(r['algorithm_standard'])} | {fnum(r['algorithm_warm'])} | "
              f"{fnum(r['algorithm_uniform'])} | {fnum(r['algorithm_lr_exactrep'])} |")
    P('')
    # ---- tests
    P('## Testes pré-registrados (Wilcoxon pareado bicaudal, Holm na família primária)\n')
    P('| comparação (a − b) | n | dif. média (p.p.) [IC95%] | a<b / empates / a>b | p | p Holm |')
    P('|---|---|---|---|---|---|')
    for t in prim:
        P(f"| {t['comparison']} | {t['n']} | {fnum(t['mean_diff'])} [{fnum(t['ci95_low'])}; {fnum(t['ci95_high'])}] | "
          f"{t['a_lower']}/{t['ties']}/{t['a_higher']} | {t['p_value']:.2g} | {t['p_holm']:.2g} |")
    P('')
    P('## Testes exploratórios e de sensibilidade (Holm dentro da família exploratória; sensibilidade sem correção)\n')
    P('| comparação | n | dif. média | a<b/emp./a>b | p | p Holm |')
    P('|---|---|---|---|---|---|')
    for t in expl:
        P(f"| {t['comparison']} | {t['n']} | {fnum(t['mean_diff'])} | {t['a_lower']}/{t['ties']}/{t['a_higher']} | "
          f"{t['p_value']:.2g} | {fnum(t.get('p_holm'), 3) if t.get('p_holm') is not None else '–'} |")
    P('')
    P('## Tendências (Spearman, exploratório)\n')
    P('| tendência | n | ρ_s | p |')
    P('|---|---|---|---|')
    for t in trends:
        P(f"| {t['trend']} | {t['n']} | {fnum(t['spearman_rho'], 3)} | {t['p_value']:.2g} |")
    P('')
    # ---- QAOA block metrics and training
    P('## QAOA nos blocos: probabilidade no ótimo do bloco e custo de treino (média por execução, estendidas, D*) [SIM-ID]\n')
    P('| resolvedor | p(ótimo do bloco) | p uniforme | blocos | shots | avaliações de circuito de treino | shots de treino |')
    P('|---|---|---|---|---|---|---|')
    for m, lab in ((M['pipeline_raw'], 'LR-QAOA'), (M['lrex'], 'LR-QAOA repr. exata'), (M['std'], 'QAOA padrão'),
                   (M['warm'], 'QAOA warm'), (M['unif'], 'uniforme')):
        for g in ('all-ext', 'all-c1'):
            r = idx.get((g, m))
            if r:
                P(f"| {lab} ({g}) | {fnum(r['mean_p_block_opt'], 4)} | {fnum(r['mean_p_uniform_block_opt'], 5)} | {fnum(r['blocks'], 1)} | "
                  f"{fnum(r['shots'], 0)} | {fnum(r['training_evaluations'], 0)} | {fnum(r['training_shots'], 0)} |")
    P('')
    # ---- resources
    P('## Recursos lógicos por bloco de Q = 16 qubits (dois primeiros blocos completos da passada 0, D*)\n')
    P('| grupo | blocos | qubits | termos 2-corpos (QUBO 2-local) | CX lógicos/camada (2-local) | termos Z (repr. exata) | CX lógicos/camada (exata) | peso máx. (exata) | fração de escolhas viáveis |')
    P('|---|---|---|---|---|---|---|---|---|')
    for lv in ('c1', 'het', 'comm', 'energy', 'full'):
        g = [r for r in res if r['level'] == lv]
        if g:
            P(f"| {lv} | {len(g)} | {fnum(np.mean([float(r['qubits']) for r in g]), 1)} | {fnum(np.mean([float(r['twol_2body']) for r in g]), 1)} | "
              f"{fnum(np.mean([float(r['twol_logical_cx_per_layer']) for r in g]), 1)} | {fnum(np.mean([float(r['exact_terms']) for r in g]), 0)} | "
              f"{fnum(np.mean([float(r['exact_logical_cx_per_layer']) for r in g]), 0)} | {fnum(np.mean([float(r['exact_max_weight']) for r in g]), 1)} | "
              f"{fnum(np.mean([float(r['feasible_choice_fraction']) for r in g]), 4)} |")
    P('')
    # ---- network metrics
    P('## Métricas de rede (médias por instância, estendidas)\n')
    P('| método | servidas | descartadas | violações de prazo | latência média (s) | energia UAV (J) | utiliz. borda | utiliz. enlace |')
    P('|---|---|---|---|---|---|---|---|')
    for m, lab in (('MILP (HiGHS)', 'MILP (ótimo)'), (M['pipeline'], 'TA-QAOA LR + ref.'), ('SA', 'SA'),
                   ('Greedy priority_aware', 'Guloso PA'), ('Incumbent A0 (arrival greedy)', 'Incumbente A0')):
        r = idx.get(('all-ext', m))
        if r:
            P(f"| {lab} | {fnum(r['served_tasks'], 1)} | {fnum(r['dropped_tasks'], 2)} | {fnum(r['deadline_violations'], 2)} | "
              f"{fnum(r['latency_mean_s'], 3)} | {fnum(r['uav_energy_J'], 2)} | {fnum(r['edge_utilization'], 3)} | {fnum(r['link_utilization'], 3)} |")
    P('')
    # ---- regime verdict table (numbers from summary_by_regime.csv + exploratory tests)
    P('## Clássico vs híbrido por regime (gap médio %, tempo mediano s; teste = TA-QAOA − SA, Holm exploratório)\n')
    P('| regime | inst. | MILP gap / t | CP-SAT t | SA gap / t | LNS exato D* gap | TA-QAOA LR+ref gap / t (sim.) | Uniforme+ref gap | dif. TA−SA | p Holm |')
    P('|---|---|---|---|---|---|---|---|---|---|')
    tx = {t['comparison']: t for t in expl}
    regs = [('level=c1', 'level=c1'), ('level=het', 'level=het'), ('level=comm', 'level=comm'), ('level=energy', 'level=energy'),
            ('level=full', 'level=full'), ('full rho=0.6', 'full rho=0.6'), ('full rho=1.0', 'full rho=1.0'),
            ('full rho=1.5', 'full rho=1.5')] + [(f'n={n} ext', f'n={n} ext') for n in (8, 16, 32, 64)]
    for g, tl in regs:
        r_m, r_c, r_s = idx.get((g, 'MILP (HiGHS)')), idx.get((g, 'CP-SAT (1 worker)')), idx.get((g, 'SA'))
        r_e, r_t, r_u = idx.get((g, M['exact_d'])), idx.get((g, M['pipeline'])), idx.get((g, M['unifref']))
        t = tx.get(f'TA-QAOA vs SA [{tl}]')
        if not (r_m and r_s and r_t):
            continue
        P(f"| {g} | {r_t['n_inst']} | {fnum(r_m['gap_mean'])} / {fnum(r_m['runtime_median_s'], 3)} | {fnum(r_c['runtime_median_s'], 3)} | "
          f"{fnum(r_s['gap_mean'])} / {fnum(r_s['runtime_median_s'], 2)} | {fnum(r_e['gap_mean'])} | "
          f"{fnum(r_t['gap_mean'])} / {fnum(r_t['runtime_median_s'], 2)} | {fnum(r_u['gap_mean'])} | "
          f"{fnum(t['mean_diff']) if t else '–'} | {fnum(t['p_holm'], 3) if t else '–'} |")
    P('')
    # ---- post hoc (NOT pre-registered; written after the EVAL run; exploratory only)
    import sys
    sys.path.insert(0, str(HERE.parent))
    sys.path.insert(0, str(HERE))
    import analysis as A
    from classical_benchmark import stats_utils as SU
    P('## Pós-hoc (NÃO pré-registrado; exploratório; escrito após a execução EVAL)\n')
    dec = rd(T / 'loss_decomposition_per_instance.csv')
    f = lambda x: float(x) if x not in ('', 'None') else None  # noqa: E731
    P('### (a) Efeito líquido representação + algoritmo = LNS LR bruto(D) − LNS exato(D) (p.p.; média [IC95%])\n')
    P('| D | grupo | inst. | líquido bruto | LR+ref − exato |')
    P('|---|---|---|---|---|')
    sel_groups = [('all-ext', lambda r: r['level'] != 'c1'), ('all-c1', lambda r: r['level'] == 'c1')] + \
                 [(f'n={n} ext', (lambda r, n=n: r['level'] != 'c1' and int(r['n']) == n)) for n in (8, 16, 32, 64)]
    for dn in ('dstar', 'base'):
        for g, sub in sel_groups:
            mem = [r for r in dec if r['decomp'] == dn and sub(r)]
            a = A.mean_ci([f(r['final_raw']) - f(r['exact_lns']) for r in mem])
            b = A.mean_ci([f(r['final']) - f(r['exact_lns']) for r in mem])
            P(f"| {dn} | {g} | {a['n']} | {fnum(a['mean'])} [{fnum(a['ci_low'])}; {fnum(a['ci_high'])}] | "
              f"{fnum(b['mean'])} [{fnum(b['ci_low'])}; {fnum(b['ci_high'])}] |")
    P('')
    rows = rd(T / 'per_instance_methods.csv')
    P('### (b) Blocos em que o argmin do QUBO 2-local é inviável nas restrições reais (D*, 2 passadas)\n')
    P('| grupo | blocos argmin | inviáveis | fração |')
    P('|---|---|---|---|')
    for g, sub in [('c1', lambda r: r['level'] == 'c1')] + [(lv, (lambda r, lv=lv: r['level'] == lv)) for lv in ('het', 'comm', 'energy', 'full')] + \
                  [(f'n={n} ext', (lambda r, n=n: r['level'] != 'c1' and int(r['n']) == n)) for n in (8, 16, 32, 64)]:
        mem = [r for r in rows if r['method'] == M['argmin_d'] and sub(r) and r['argmin_blocks'] not in ('', 'None')]
        tb = sum(int(float(r['argmin_blocks'])) for r in mem)
        ti = sum(int(float(r['argmin_infeasible'])) for r in mem)
        P(f"| {g} | {tb} | {ti} | {fnum(ti / tb if tb else None, 3)} |")
    P('')
    piv = A.pivot([dict(instance=r['instance'], method=r['method'], gap_pct=f(r['gap_pct'])) for r in rows])
    insts_d = [dict(instance=i['instance'], level=i['level']) for i in insts]
    P('### (c) Decomposição `cd` (escolhida pela calibração v0 com bug; não é D*) — Wilcoxon pareado, sem correção\n')
    P('| comparação (a − b), oráculo exato Q16 | n | dif. média [IC95%] | a<b/emp./a>b | p |')
    P('|---|---|---|---|---|')
    cmp_ = [('cd x2 vs base x2', 'LNS exact Q16 cd x2', 'LNS exact Q16 base x2'),
            ('cd x2 vs ovl x2 (D*)', 'LNS exact Q16 cd x2', 'LNS exact Q16 ovl x2'),
            ('cd x4 vs base x4', 'LNS exact Q16 cd x4', 'LNS exact Q16 base x4'),
            ('ovl x4 vs base x4', 'LNS exact Q16 ovl x4', 'LNS exact Q16 base x4'),
            ('ovl Q24 x2 vs base Q24 x2', 'LNS exact Q24 ovl x2', 'LNS exact Q24 base x2')]
    for lab, a_, b_ in cmp_:
        for g, sub in (('ext', lambda i: i['level'] != 'c1'), ('C1', lambda i: i['level'] == 'c1'),
                       ('C1 sem exploradas', lambda i: i['level'] == 'c1' and i['instance'] not in A.EXPLORED_C1)):
            t = A.paired(piv, insts_d, a_, b_, lab, 'posthoc', sub)
            if t:
                P(f"| {lab} [{g}] | {t['n']} | {fnum(t['mean_diff'])} [{fnum(t['ci95_low'])}; {fnum(t['ci95_high'])}] | "
                  f"{t['a_lower']}/{t['ties']}/{t['a_higher']} | {t['p_value']:.2g} |")
    P('')
    base_dec = next(x for x in dsum if x['decomp'] == 'base' and x['group'] == 'all-ext')
    d_dec = next(x for x in dsum if x['decomp'] == 'dstar' and x['group'] == 'all-ext')
    red = (float(base_dec['decomposition']) - float(d_dec['decomposition'])) / float(base_dec['decomposition'])
    P(f"Redução da perda de decomposição (ext, média): base {fnum(base_dec['decomposition'])} → D* {fnum(d_dec['decomposition'])} p.p. "
      f"= {fnum(100 * red, 1)} % da perda da partição base.\n")
    unif = [r for r in rows if r['method'] == 'Uniform sampling (global)']
    nf = [r for r in unif if r['cost'] in ('', 'None')]
    P(f"Amostragem uniforme global sem nenhuma amostra viável: {len(nf)}/{len(unif)} instâncias "
      f"(por n: {dict(sorted(((int(n), sum(1 for r in nf if int(r['n']) == n)) for n in {int(r['n']) for r in unif})))}); "
      f"as médias dessa linha são condicionais às instâncias com amostra viável.\n")
    p = T / 'report_tables.md'
    p.write_text('\n'.join(out), encoding='utf-8')
    print(p)


if __name__ == '__main__':
    main()
