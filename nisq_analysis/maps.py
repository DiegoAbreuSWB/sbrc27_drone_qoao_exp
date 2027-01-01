"""Mapas do ibm_fez com dados reais (TA5 / Fase 8 do plano mestre).

Lê SOMENTE arquivos já existentes no repositório (snapshots de calibração salvos com os
jobs, circuitos ISA executados, metadados de runtime e o CSV v2 de transpilação). Nada é
submetido à IBM e nenhuma credencial é lida.

Figuras (PDF + SVG + PNG 300 dpi) e CSVs em nisq_analysis/results/maps/:
  A  topologia heavy-hex com IDs físicos e elementos inoperantes
  B  erro de leitura por qubit                      [HW, metadados de calibração]
  C  erro de CZ por acoplador                       [HW, metadados de calibração]
  D  T1 e T2 por qubit (mesma escala)               [HW, metadados de calibração]
  E  layouts e acopladores usados pelos circuitos ISA executados em cada campanha IBM
  F  layouts escolhidos por estratégias de compilação (S0 executado vs S1/S2/S6 v2) [COMP]
  G  variabilidade entre os estados de calibração distintos (snapshots deduplicados)
  H  linha do tempo dos 7 jobs IBM (UTC e BRT)

Uso:
  python maps.py --prereg          grava preregistration.json (antes da execução completa)
  python maps.py --smoke           execução rápida (subpasta smoke/, 150 dpi, 3 circuitos em F)
  python maps.py                   execução completa (retomável: cache da recompilação v2)
  python maps.py --only A,H        apenas algumas figuras (iteração visual)

Estratégias de compilação: ver STRATEGY_SOURCES. As estratégias v2 S3/S4/S5 são inválidas
(achado F1, results/LEIA_v2_STATUS.md) e ficam fora. Estratégias v3 (results/v3/) entram
automaticamente com --include-v3 quando existir um CSV com colunas strategy/pub/measured_physical
(e, opcionalmente, couplers no formato "a-b:k a-b:k").
"""
import argparse
import hashlib
import textwrap
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

OUT_DEFAULT = HERE / 'results' / 'maps'
BRT = ZoneInfo('America/Sao_Paulo')
INOPERABLE = 0.5            # erro >= 0,5 => elemento inoperante (IBM reporta 1,0)
MAIN_SNAPSHOT = 'S5'        # snapshot da campanha ampliada R1 (principal campanha SBRC)
BACKEND = 'ibm_fez'
BACKEND_LONG = 'ibm_fez (IBM Heron r2, 156 qubits, heavy-hex)'
BOOT_SEED = 20261213
YS = 0.58                   # compressão vertical do desenho heavy-hex (cosmética)

# ---------------------------------------------------------------------------------------
# Paleta (skill dataviz): rampas sequenciais de um matiz, divergente azul<->laranja com
# meio cinza, status crítico reservado para elementos inoperantes. Validadas com
# validate_palette.js (ver REPORT_maps.md).
# ---------------------------------------------------------------------------------------
INK, INK2 = '#191919', '#666666'
GRID, AXIS = '#e7e7e7', '#c2c2c2'
BASE_EDGE, BASE_NODE = '#dcdcdc', '#f2f2f2'
CRITICAL = '#dc3c3d'
CAT = ['#257de0', '#f47230', '#00b894']            # slots 1-3 (validados all-pairs)
BLUE_STEPS = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
ORANGE_STEPS = ['#fee1d4', '#feba9d', '#ff8f5c', '#e96d2f', '#c15b29', '#9b4a23', '#76391c']
MID_GRAY = '#efefef'
BLUE = LinearSegmentedColormap.from_list('azul', BLUE_STEPS[1:])       # começa no passo 200
ORANGE = LinearSegmentedColormap.from_list('laranja', ORANGE_STEPS[1:])
DIVERGING = LinearSegmentedColormap.from_list(
    'azul_laranja', ['#0e3d7e', '#2370cd', '#6aabf1', '#b6d5f8', MID_GRAY,
                     '#feba9d', '#ff8f5c', '#c15b29', '#76391c'])

FIGURE_WIDTH = 6.3  # polegadas: largura útil de texto do modelo SBC (16 cm)

RC = {'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
      'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.edgecolor': AXIS,
      'axes.linewidth': 0.6, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK,
      'text.color': INK, 'svg.hashsalt': 'ta5-maps', 'pdf.fonttype': 42, 'path.simplify': False}

# ---------------------------------------------------------------------------------------
# Inventário IBM (fontes: runtime_metrics.json / job.json de cada pasta; conferido contra
# docs/audit_parts/ibm_campaigns.csv nos testes).
# ---------------------------------------------------------------------------------------
JOBS = [
    dict(key='piloto', exp='HW-01', label='Piloto offloading', folder='ibm_quantum/runs/pilot',
         snapshot='S1', campaign='pilot_offloading', ownership='compartilhado (surrogate IJNM)'),
    dict(key='rep_r1_basic', exp='HW-02', label='Replicação R1 basic',
         folder='ibm_quantum/runs/replication_coupled/round1_basic', snapshot='S2', campaign='replication',
         ownership='compartilhado (12 pares IJNM + 9 coupled_v2 SBRC)'),
    dict(key='rep_r1_suppressed', exp='HW-02', label='Replicação R1 suppressed',
         folder='ibm_quantum/runs/replication_coupled/round1_suppressed', snapshot='S2', campaign='replication',
         ownership='compartilhado (12 pares IJNM + 9 coupled_v2 SBRC)'),
    dict(key='rep_r2_suppressed', exp='HW-02', label='Replicação R2 suppressed',
         folder='ibm_quantum/runs/replication_coupled/round2_suppressed', snapshot='S3', campaign='replication',
         ownership='compartilhado (12 pares IJNM + 9 coupled_v2 SBRC)'),
    dict(key='rep_r2_basic', exp='HW-02', label='Replicação R2 basic',
         folder='ibm_quantum/runs/replication_coupled/round2_basic', snapshot='S3', campaign='replication',
         ownership='compartilhado (12 pares IJNM + 9 coupled_v2 SBRC)'),
    dict(key='canais_pilot4', exp='HW-03', label='Canais pilot4', folder='uav_channel_reconfiguration/results/ibm_pilot4',
         snapshot='S4', campaign='channel_pilot4', ownership='SBRC'),
    dict(key='ampliada_r1', exp='HW-04', label='Ampliada R1', folder='effectiveness_study/results/hardware/round1',
         snapshot='S5', campaign='expanded_round1', ownership='SBRC'),
]
SNAPSHOT_FILES = {  # arquivo efetivamente salvo por job (as cópias basic/suppressed são idênticas)
    'S1': 'ibm_quantum/runs/pilot/backend_properties.json',
    'S2': 'ibm_quantum/runs/replication_coupled/round1_basic/backend_properties.json',
    'S3': 'ibm_quantum/runs/replication_coupled/round2_basic/backend_properties.json',
    'S4': 'uav_channel_reconfiguration/results/ibm_pilot4/live_properties.json',
    'S5': 'effectiveness_study/results/hardware/round1/backend_properties.json',
}

# Grupos de circuitos para a figura E (os circuitos ISA de cada campanha, separados pela
# natureza do modelo; o piloto e os 12 pares da replicação são o surrogate do IJNM).
E_GROUPS = [
    dict(key='piloto', panel='(a)', exp='HW-01', title='Piloto offloading', campaign='pilot_offloading',
         select=None, snapshots=['S1'], jobs=['piloto'], ownership='surrogate de pares do IJNM: apenas layout',
         sbrc=False),
    dict(key='rep_coupled_v2', panel='(b)', exp='HW-02', title='Replicação: 9 circ. coupled_v2',
         campaign='replication', select='coupled_v2', snapshots=['S2', 'S3'],
         jobs=['rep_r1_basic', 'rep_r1_suppressed', 'rep_r2_suppressed', 'rep_r2_basic'],
         ownership='SBRC (mesmos ISA nos 4 jobs)', sbrc=True),
    dict(key='rep_pares', panel='(c)', exp='HW-02', title='Replicação: 12 circ. de pares',
         campaign='replication', select='independent_pairs', snapshots=['S2', 'S3'],
         jobs=['rep_r1_basic', 'rep_r1_suppressed', 'rep_r2_suppressed', 'rep_r2_basic'],
         ownership='surrogate de pares do IJNM: apenas layout', sbrc=False),
    dict(key='canais_pilot4', panel='(d)', exp='HW-03', title='Canais pilot4', campaign='channel_pilot4',
         select=None, snapshots=['S4'], jobs=['canais_pilot4'], ownership='SBRC', sbrc=True),
    dict(key='ampliada_r1', panel='(e)', exp='HW-04', title='Ampliada R1', campaign='expanded_round1',
         select=None, snapshots=['S5'], jobs=['ampliada_r1'], ownership='SBRC', sbrc=True),
]

# Estratégias de compilação (figura F). 'source' define o carregador. Para acrescentar v3,
# basta um CSV em results/v3/ (ver discover_v3_strategies) ou uma entrada nova aqui.
V2_CSV = 'nisq_analysis/results/transpilation_per_circuit.csv'
STRATEGY_SOURCES = [
    dict(key='S0', csv_name='S0_fixed_prefix', source='executed_qpy', version='executado',
         label='S0 · executado: prefixo fixo 0..n−1, O3', kind='[HW-layout]'),
    dict(key='S1', csv_name='S1_noise_aware', source='v2_csv_recompile', version='v2',
         label='S1 · layout ciente de ruído (O3, 1 semente)', kind='[COMP]'),
    dict(key='S2', csv_name='S2_noise_aware_best8', source='v2_csv_recompile', version='v2',
         label='S2 · S1 com 8 sementes, maior ESP', kind='[COMP]'),
    dict(key='S6', csv_name='S6_frac_noise_aware', source='v2_csv_recompile', version='v2',
         label='S6 · S1 com RZZ fracionário', kind='[COMP]'),
]
EXCLUDED_V2 = {'S3_swapnet_best_line': 'F1: não é rede de SWAP (ElidePermutations); ver LEIA_v2_STATUS.md',
               'S4_swapnet_prefix': 'F1: idem', 'S5_frac_swapnet_line': 'F1: idem'}

# Hipóteses pré-registradas (gravadas por --prereg ANTES da execução completa).
PREREG = {
    'track': 'TA5_maps_registry_provenance',
    'nature': 'verificações descritivas sobre metadados de calibração e circuitos ISA já executados; '
              'nenhum dado novo de hardware; números rotulados [HW] (metadados), [COMP] (compilação) ou [INF].',
    'hypotheses': [
        dict(id='H1', label='[HIP]', statement='Nenhum dos circuitos ISA executados (pilot 12, replicação 21 '
             'reutilizados em 4 jobs, pilot4 2, ampliada R1 120) aplica instrução em qubit ou acoplador '
             'inoperante (erro >= 0,5) do snapshot salvo com o job.', test='contagem exata; esperado 0'),
        dict(id='H2', label='[HIP]', statement='Os 5 snapshots (S1..S5), comparados em T1, T2, erro de leitura, '
             'P(1|0), P(0|1), erro sx, erro CZ e erro RZZ, formam exatamente 3 estados distintos: '
             '{S1,S2}, {S3}, {S4,S5}.', test='impressão digital SHA-256 dos valores'),
        dict(id='H3', label='[HIP]', statement='A recompilação determinística de S1/S2/S6 (mesmo código v2, '
             'mesmas sementes, Qiskit 2.4.2) reproduz exatamente measured_physical, cz, rzz e two_qubit do '
             'CSV v2 em 120/120 circuitos.', test='igualdade exata; log_esp |diff| < 1e-9'),
        dict(id='Q4', label='[HIP] (sem direção)', statement='Fração de circuitos S1/S2/S6 (v2) que tocam '
             'elementos inoperantes do snapshot S5 (F2 latente no Target de transpilation_study.py).',
             test='contagem; sem expectativa direcional, reportar qualquer valor'),
        dict(id='H5', label='[HIP]', statement='O erro médio de leitura dos qubits 0..7 (prefixo fixo da '
             'ampliada R1) é maior que a mediana do dispositivo no snapshot S5.', test='comparação direta'),
        dict(id='H6', label='[HIP]', statement='Por instância (n=20, média dos circuitos p>=1), S1, S2 e S6 '
             'escolhem qubits medidos com erro médio de leitura (S5) menor que S0.',
             test='Wilcoxon pareado bilateral por instância + Holm (3 comparações x 3 métricas: leitura, '
                  'erro 2q ponderado por porta, log ESP do CSV), IC bootstrap 95% da mediana da diferença, '
                  'efeito rank-biserial; alfa 0,05'),
        dict(id='H7', label='[HIP]', statement='As 7 execuções ocorreram em no máximo 3 janelas separadas '
             '(lacuna entre janelas > 1 h, dispersão interna < 1 h) e cabem em <= 34 h.',
             test='timestamps running/finished de runtime_metrics.json'),
    ],
    'statistical_unit': 'instância (H6); circuito como análise secundária exploratória',
    'bootstrap_seed': BOOT_SEED,
}


# ---------------------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def utc(s):
    return datetime.fromisoformat(s.replace('Z', '+00:00')).astimezone(timezone.utc)


def fmt_num(v, nd=None):
    """Número com vírgula decimal (artigo em português)."""
    if nd is None:
        s = f'{v:g}'
    else:
        s = f'{v:.{nd}f}'
    return s.replace('.', ',')


def wrap(text, width=118):
    return '\n'.join(textwrap.wrap(text, width=width))


def is_connector(q):
    """Qubits 20k+16..20k+19 ligam as linhas k e k+1 do heavy-hex do Heron r2."""
    return q < 140 and q % 20 >= 16


def brt(dt):
    return dt.astimezone(BRT)


def relpath(p):
    p = Path(p).resolve()
    try:
        return p.relative_to(C.REPO).as_posix()
    except ValueError:
        return p.as_posix()


def text_color_on(hexcolor_or_rgba):
    rgba = matplotlib.colors.to_rgba(hexcolor_or_rgba)
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return INK if lum > 0.30 else '#ffffff'


def save_figure(fig, out, stem, dpi, written):
    paths = []
    for ext in ('pdf', 'svg', 'png'):
        p = out / f'{stem}.{ext}'
        meta = {'pdf': {'CreationDate': None, 'ModDate': None, 'Producer': None},
                'svg': {'Date': None}, 'png': {'Software': None}}[ext]
        fig.savefig(p, dpi=dpi if ext == 'png' else None, bbox_inches='tight', pad_inches=0.03,
                    metadata=meta, facecolor='white')
        paths.append(p)
    plt.close(fig)
    written.extend(paths)
    return paths


def write_csv(df, out, name, written):
    p = out / name
    df.to_csv(p, index=False, lineterminator='\n')
    written.append(p)
    return p


# ---------------------------------------------------------------------------------------
# Dados de calibração
# ---------------------------------------------------------------------------------------
def load_snapshots():
    cals = {k: C.load_snapshot(k) for k in C.SNAPSHOTS}
    for k, cal in cals.items():
        assert C.SNAPSHOTS[k]['path'] == SNAPSHOT_FILES[k], k
        assert cal.props.get('backend_name') == BACKEND, k
    return cals


def calibration_fingerprint(cal):
    """SHA-256 dos valores usados nos mapas (independe de datas e limiares de medida)."""
    h = hashlib.sha256()
    for f in ('t1', 't2', 'readout', 'p01', 'p10', 'sx'):
        arr = np.asarray(getattr(cal, f), float)
        h.update(f.encode())
        h.update(np.where(np.isfinite(arr), arr, -1.0).tobytes())
    for f in ('cz', 'rzz'):
        d = getattr(cal, f)
        for e in sorted(d):
            h.update(f'{f}{e}{d[e]!r}'.encode())
    return h.hexdigest()


def calibration_states(cals):
    """Agrupa snapshots com valores idênticos. Retorna (lista de estados, mapa snapshot->estado)."""
    states, of = [], {}
    for k, cal in cals.items():
        fp = calibration_fingerprint(cal)
        for st in states:
            if st['fingerprint'] == fp:
                st['members'].append(k)
                of[k] = st['name']
                break
        else:
            name = f'K{len(states) + 1}'
            states.append(dict(name=name, fingerprint=fp, members=[k]))
            of[k] = name
    return states, of


def inoperable_sets(cal, thr=INOPERABLE):
    qubits = set(int(q) for q in np.where(np.nan_to_num(cal.sx, nan=0) >= thr)[0])
    qubits |= set(int(q) for q in np.where(np.nan_to_num(cal.readout, nan=0) >= thr)[0])
    cz = {e for e, v in cal.cz.items() if not np.isfinite(v) or v >= thr}
    rzz = {e for e, v in cal.rzz.items() if not np.isfinite(v) or v >= thr}
    incident = {e for e in cal.cz if (e[0] in qubits or e[1] in qubits) and e not in cz}
    return dict(qubits=qubits, cz=cz, rzz=rzz, incident=incident)


def element_dates(cal):
    """Data individual (BRT) de cada parâmetro por qubit/acoplador, a partir das propriedades brutas."""
    q = {}
    for i, entries in enumerate(cal.props['qubits']):
        q[i] = {e['name']: e.get('date') for e in entries}
    g = {}
    for gate in cal.props['gates']:
        if gate['gate'] in ('cz', 'rzz', 'sx'):
            key = (gate['gate'], tuple(sorted(gate['qubits'])))
            g[key] = next((p.get('date') for p in gate['parameters'] if p['name'] == 'gate_error'), None)
    return q, g


def device_geometry(ys=YS):
    xy, edges = C.fez_coordinates()
    xy = {q: (x, y * ys) for q, (x, y) in xy.items()}
    return xy, [tuple(e) for e in edges]


# ---------------------------------------------------------------------------------------
# Jobs / linha do tempo
# ---------------------------------------------------------------------------------------
def load_jobs(cals, of_state):
    rows = []
    for j in JOBS:
        job = C.load_json(f"{j['folder']}/job.json")
        rm = C.load_json(f"{j['folder']}/runtime_metrics.json")
        ts = rm['timestamps']
        cal = cals[j['snapshot']]
        last = datetime.fromisoformat(cal.date)
        created, running, finished = utc(ts['created']), utc(ts['running']), utc(ts['finished'])
        rows.append(dict(
            job=j['key'], experimento=j['exp'], rotulo=j['label'], job_id=job['job_id'], backend=job['backend'],
            criado_utc=created.isoformat(), execucao_inicio_utc=running.isoformat(),
            execucao_fim_utc=finished.isoformat(), criado_brt=brt(created).isoformat(),
            execucao_inicio_brt=brt(running).isoformat(), execucao_fim_brt=brt(finished).isoformat(),
            fila_h=(running - created).total_seconds() / 3600, parede_s=(finished - running).total_seconds(),
            qpu_s=rm['usage']['quantum_seconds'], snapshot=j['snapshot'], estado_calibracao=of_state[j['snapshot']],
            snapshot_arquivo=SNAPSHOT_FILES[j['snapshot']] if j['key'] not in ('rep_r1_suppressed', 'rep_r2_suppressed')
            else f"{j['folder']}/backend_properties.json",
            calibracao_last_update=cal.date, calibracao_last_update_utc=last.astimezone(timezone.utc).isoformat(),
            defasagem_calibracao_h=(running - last.astimezone(timezone.utc)).total_seconds() / 3600,
            propriedade=j['ownership']))
    return pd.DataFrame(rows)


def execution_windows(jobs, gap_h=1.0):
    """Agrupa execuções separadas por menos de gap_h horas."""
    ev = sorted((utc(r.execucao_inicio_utc), utc(r.execucao_fim_utc), r.job) for r in jobs.itertuples())
    windows = []
    for s, e, k in ev:
        if windows and (s - windows[-1]['fim']).total_seconds() / 3600 < gap_h:
            windows[-1]['fim'] = max(windows[-1]['fim'], e)
            windows[-1]['jobs'].append(k)
        else:
            windows.append(dict(inicio=s, fim=e, jobs=[k]))
    for i, w in enumerate(windows, 1):
        w['nome'] = f'J{i}'
        w['duracao_min'] = (w['fim'] - w['inicio']).total_seconds() / 60
    return windows


# ---------------------------------------------------------------------------------------
# Circuitos ISA executados (figura E)
# ---------------------------------------------------------------------------------------
def circuit_footprint(isa, physical_of_index=None):
    """Qubits tocados/medidos e acopladores (com contagem por tipo de porta) de um circuito ISA."""
    phys = physical_of_index or (lambda i: i)
    touched, edges, gate_names = set(), {}, {}
    for inst in isa.data:
        name = inst.operation.name
        if name == 'barrier':
            continue
        qs = [phys(isa.find_bit(q).index) for q in inst.qubits]
        touched.update(qs)
        if len(qs) == 2:
            e = tuple(sorted(qs))
            edges[e] = edges.get(e, 0) + 1
            gate_names.setdefault(e, {})
            gate_names[e][name] = gate_names[e].get(name, 0) + 1
    measured = [phys(q) for q in C.measured_physical_qubits(isa)]
    return dict(touched=sorted(touched), measured=measured, edges=edges, gates=gate_names)


def is_invalid(fp, inop):
    bad_q = sorted(set(fp['touched']) & inop['qubits'])
    bad_e = []
    for e, names in fp['gates'].items():
        if ('cz' in names and e in inop['cz']) or ('rzz' in names and e in inop['rzz']):
            bad_e.append(e)
        elif e in inop['incident']:
            bad_e.append(e)
    return bad_q, sorted(bad_e)


def campaign_footprints(cals):
    """Uma linha por circuito ISA executado (as 4 cópias da replicação compartilham o mesmo ISA)."""
    plans = {'replication': C.load_json('ibm_quantum/runs/replication_coupled/plan.json'),
             'pilot_offloading': C.load_json('ibm_quantum/runs/pilot/plan.json'),
             'channel_pilot4': C.load_json('uav_channel_reconfiguration/results/ibm_pilot4/plan.json')}
    exp_plan = C.load_json('effectiveness_study/results/hardware/plan.json')
    exp_order = C.load_json('effectiveness_study/results/hardware/round1/order.json')
    rows = []
    for name in C.CAMPAIGN_CIRCUITS:
        circuits = C.load_campaign_circuits(name)
        for i, isa in enumerate(circuits):
            if name == 'expanded_round1':
                entry = exp_plan[exp_order[i]]
                kind = entry['problem']
            else:
                entry = plans[name][i]
                kind = entry.get('kind', 'channels' if name == 'channel_pilot4' else 'independent_pairs')
            fp = circuit_footprint(isa)  # restricted_target = prefixo físico: índice == qubit físico
            snaps = {'pilot_offloading': ['S1'], 'replication': ['S2', 'S3'], 'channel_pilot4': ['S4'],
                     'expanded_round1': ['S5']}[name]
            bad = [is_invalid(fp, inoperable_sets(cals[s])) for s in snaps]
            rows.append(dict(campaign=name, circuit=i, plan_id=entry['id'], kind=kind,
                             depth_p=entry.get('depth'), isa_qubits=isa.num_qubits,
                             measured_physical=' '.join(map(str, fp['measured'])),
                             touched_physical=' '.join(map(str, fp['touched'])),
                             couplers=' '.join(f'{a}-{b}:{k}' for (a, b), k in sorted(fp['edges'].items())),
                             two_qubit_gates=int(sum(fp['edges'].values())), physical_depth=isa.depth(),
                             invalid_qubits=' '.join(str(q) for b in bad for q in b[0]),
                             invalid_couplers=' '.join(f'{a}-{b2}' for b in bad for (a, b2) in b[1]),
                             invalid=any(b[0] or b[1] for b in bad), _fp=fp))
    return rows


def aggregate_usage(records):
    """Contagem por qubit (circuitos que o tocam / medem) e por acoplador (portas 2q, circuitos)."""
    qt, qm, eg, ec = {}, {}, {}, {}
    for r in records:
        fp = r['_fp']
        for q in fp['touched']:
            qt[q] = qt.get(q, 0) + 1
        for q in fp['measured']:
            qm[q] = qm.get(q, 0) + 1
        for e, k in fp['edges'].items():
            eg[e] = eg.get(e, 0) + k
            ec[e] = ec.get(e, 0) + 1
    return qt, qm, eg, ec


# ---------------------------------------------------------------------------------------
# Estratégias de compilação (figura F)
# ---------------------------------------------------------------------------------------
def parse_couplers(s):
    out = {}
    if not isinstance(s, str) or not s.strip():
        return out
    for tok in s.split():
        e, k = tok.split(':')
        a, b = e.split('-')
        out[tuple(sorted((int(a), int(b))))] = int(k)
    return out


def discover_v3_strategies(repo=C.REPO):
    """Lista estratégias de CSVs v3 (results/v3/*per_circuit*.csv), se existirem."""
    found = []
    v3 = repo / 'nisq_analysis' / 'results' / 'v3'
    if not v3.exists():
        return found
    for csv_path in sorted(v3.glob('*per_circuit*.csv')):
        try:
            head = pd.read_csv(csv_path, nrows=5)
        except Exception:  # noqa: BLE001 - CSV em escrita por outra trilha
            continue
        if not {'strategy', 'pub', 'measured_physical'} <= set(head.columns):
            continue
        for s in sorted(pd.read_csv(csv_path, usecols=['strategy'])['strategy'].unique()):
            found.append(dict(key=f'v3:{s}', csv_name=s, source='csv', version='v3', csv=relpath(csv_path),
                              label=f'{s} (v3)', kind='[COMP]'))
    return found


def recompile_v2(pubs, cache_path, log=print):
    """Recompila S1/S2/S6 com exatamente o código v2 (transpilation_study.py, não modificado) para
    recuperar os acopladores usados, que o CSV v2 não guarda. Resultados em cache (retomável)."""
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            cache[(item['pub'], item['strategy'])] = item
    todo = [p for p in pubs if any((p, s) not in cache for s in ('S1_noise_aware', 'S2_noise_aware_best8',
                                                                    'S6_frac_noise_aware'))]
    if not todo:
        return cache
    import transpilation_study as TS  # importa hardware.py/campaign.py (só definições; nada é submetido)
    from qiskit.transpiler import generate_preset_pass_manager
    cal = C.load_snapshot(TS.SNAP)
    target, frac = TS.snapshot_targets(cal)
    plan, order = TS.load(TS.H / 'plan.json'), TS.load(TS.H / 'round1/order.json')

    def pm(t, seed=TS.SEED):
        return generate_preset_pass_manager(target=t, optimization_level=3, seed_transpiler=seed,
                                            initial_layout=None)
    t0 = time.time()
    with cache_path.open('a', encoding='utf-8') as fh:
        for k, pub in enumerate(todo, 1):
            r = plan[order[pub]]
            m = TS.decode(r)
            logical = TS.qa.circuit(m, r['gammas'], r['betas'], r['start'], measure=True)
            compiled = {}
            compiled['S1_noise_aware'] = pm(target).run(logical)
            compiled['S2_noise_aware_best8'] = max(
                [pm(target, seed=TS.SEED + s).run(logical) for s in range(8)],
                key=lambda c: TS.log_esp(c, target, C.measured_physical_qubits(c)))
            compiled['S6_frac_noise_aware'] = TS.fold_fractional(pm(frac).run(logical), frac)
            for sname, isa in compiled.items():
                fp = circuit_footprint(isa)
                t_eval = frac if sname.startswith('S6') else target
                item = dict(pub=pub, strategy=sname, id=r['id'], measured=fp['measured'], touched=fp['touched'],
                            couplers={f'{a}-{b}': v for (a, b), v in sorted(fp['edges'].items())},
                            gates={f'{a}-{b}': g for (a, b), g in sorted(fp['gates'].items())},
                            cz=sum(g.get('cz', 0) for g in fp['gates'].values()),
                            rzz=sum(g.get('rzz', 0) for g in fp['gates'].values()),
                            two_qubit=int(sum(fp['edges'].values())),
                            log_esp=TS.log_esp(isa, t_eval, fp['measured']))
                cache[(pub, sname)] = item
                fh.write(json.dumps(item) + '\n')
            fh.flush()
            if k % 10 == 0 or k == len(todo):
                log(f'  recompilação v2: {k}/{len(todo)} circuitos ({time.time() - t0:.0f} s)')
    return cache


def strategy_records(cals, smoke=False, include_v3=False, cache_path=None, log=print):
    """Registros por (estratégia, circuito) com qubits medidos, acopladores e validade."""
    cal = cals[MAIN_SNAPSHOT]
    inop = inoperable_sets(cal)
    v2 = pd.read_csv(C.REPO / V2_CSV)
    plan = C.load_json('effectiveness_study/results/hardware/plan.json')
    order = C.load_json('effectiveness_study/results/hardware/round1/order.json')
    pubs = list(range(len(order)))
    if smoke:
        pubs = [p for p in pubs if plan[order[p]]['depth'] > 0][:3]
    executed = C.load_campaign_circuits('expanded_round1')
    sources = list(STRATEGY_SOURCES) + (discover_v3_strategies() if include_v3 else [])
    need_recompile = any(s['source'] == 'v2_csv_recompile' for s in sources)
    cache = recompile_v2(pubs, cache_path, log=log) if need_recompile else {}
    records, checks = [], []
    for src in sources:
        for pub in pubs:
            r = plan[order[pub]]
            rec = dict(strategy=src['key'], strategy_name=src['csv_name'], version=src['version'], pub=pub,
                       id=r['id'], instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'],
                       depth_p=r['depth'], kind=src['kind'])
            if src['source'] == 'executed_qpy':
                fp = circuit_footprint(executed[pub])
            elif src['source'] == 'v2_csv_recompile':
                item = cache[(pub, src['csv_name'])]
                fp = dict(measured=item['measured'], touched=item['touched'],
                          edges={tuple(int(x) for x in k.split('-')): v for k, v in item['couplers'].items()},
                          gates={tuple(int(x) for x in k.split('-')): v for k, v in item['gates'].items()})
                row = v2[(v2.pub == pub) & (v2.strategy == src['csv_name'])].iloc[0]
                same = dict(pub=pub, strategy=src['key'],
                            measured_ok=row.measured_physical == ' '.join(map(str, item['measured'])),
                            cz_ok=int(row.cz) == item['cz'], rzz_ok=int(row.rzz) == item['rzz'],
                            two_qubit_ok=int(row.two_qubit) == item['two_qubit'],
                            log_esp_absdiff=abs(float(row.log_esp) - item['log_esp']))
                checks.append(same)
                rec['log_esp_v2'] = float(row.log_esp)
            else:  # 'csv' genérico (v3)
                d = pd.read_csv(C.REPO / src['csv'])
                row = d[(d.pub == pub) & (d.strategy == src['csv_name'])].iloc[0]
                meas = [int(x) for x in str(row.measured_physical).split()]
                edges = parse_couplers(row.get('couplers', ''))
                fp = dict(measured=meas, touched=sorted(set(meas) | {q for e in edges for q in e}), edges=edges,
                          gates={e: {'2q': k} for e, k in edges.items()})
                rec['log_esp_v2'] = float(row.log_esp) if 'log_esp' in row else float('nan')
            if src['key'] == 'S0':
                row = v2[(v2.pub == pub) & (v2.strategy == 'S0_fixed_prefix')].iloc[0]
                rec['log_esp_v2'] = float(row.log_esp)
                assert row.measured_physical == ' '.join(map(str, fp['measured'])), pub
            bad_q, bad_e = is_invalid(fp, inop)
            ro = cal.readout[fp['measured']]
            gate_err = []
            for e, names in fp['gates'].items():
                for gname, k in names.items():
                    err = cal.rzz.get(e) if gname == 'rzz' else cal.cz.get(e)
                    gate_err.extend([err] * k)
            rec.update(measured_physical=' '.join(map(str, fp['measured'])),
                       couplers=' '.join(f'{a}-{b}:{k}' for (a, b), k in sorted(fp['edges'].items())),
                       two_qubit=int(sum(fp['edges'].values())),
                       mean_readout_measured=float(np.mean(ro)),
                       mean_2q_error_gate_weighted=float(np.mean(gate_err)) if gate_err else float('nan'),
                       invalid=bool(bad_q or bad_e), invalid_qubits=' '.join(map(str, bad_q)),
                       invalid_couplers=' '.join(f'{a}-{b}' for a, b in bad_e), _fp=fp)
            records.append(rec)
    return records, checks


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_stats(records):
    """S0 vs S1/S2/S6, unidade = instância (média dos circuitos p>=1); circuito = exploratório."""
    from scipy.stats import wilcoxon
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')} for r in records])
    df = df[df.depth_p > 0]
    metrics = [('mean_readout_measured', 'erro médio de leitura dos qubits medidos (S5)'),
               ('mean_2q_error_gate_weighted', 'erro 2q médio ponderado por porta (S5)'),
               ('log_esp_v2', 'log ESP (CSV v2; S5)')]
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for unit in ('instancia', 'circuito'):
        key = 'instance' if unit == 'instancia' else 'id'
        g = df.groupby(['strategy', key])[[m for m, _ in metrics]].mean().reset_index()
        base = g[g.strategy == 'S0'].set_index(key)
        for s in [x for x in g.strategy.unique() if x != 'S0']:
            other = g[g.strategy == s].set_index(key)
            for m, desc in metrics:
                a, b = base[m].align(other[m], join='inner')
                d = (b - a).to_numpy()
                d = d[np.isfinite(d)]
                if len(d) < 5:
                    continue
                nz = d[d != 0]
                p = float(wilcoxon(d).pvalue) if len(nz) else 1.0
                ranks = pd.Series(np.abs(nz)).rank().to_numpy()
                rbc = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()) if len(nz) else 0.0
                boots = np.median(rng.choice(d, size=(4000, len(d)), replace=True), axis=1)
                rows.append(dict(unidade=unit, comparacao=f'{s} - S0', metrica=m, descricao=desc, n=len(d),
                                 mediana_diferenca=float(np.median(d)), media_diferenca=float(np.mean(d)),
                                 ic95_mediana_inf=float(np.quantile(boots, 0.025)),
                                 ic95_mediana_sup=float(np.quantile(boots, 0.975)),
                                 n_menor=int((d < 0).sum()), n_maior=int((d > 0).sum()), n_igual=int((d == 0).sum()),
                                 wilcoxon_p=p, rank_biserial=rbc, rotulo='[COMP]'))
    out = pd.DataFrame(rows)
    for unit in out.unidade.unique():
        sel = out.unidade == unit
        out.loc[sel, 'holm_p'] = holm(out.loc[sel, 'wilcoxon_p'])
    out['exploratorio'] = out.unidade == 'circuito'
    return out


# ---------------------------------------------------------------------------------------
# Desenho do dispositivo
# ---------------------------------------------------------------------------------------
def draw_device(ax, xy, edges, *, node_vals=None, node_cmap=BLUE, node_norm=None, node_size=60.0,
                node_size_unused=None, edge_vals=None, edge_cmap=ORANGE, edge_norm=None, edge_lw=2.4,
                base_lw=0.9, inop=None, labels=None, label_inside=False, label_size=5.5, missing=None,
                show_rzz=False, xlim=(-0.7, 15.7), ys=YS):
    """Desenha o heavy-hex. node_vals/edge_vals: dict -> valores (None = elemento não usado/sem cor)."""
    inop = inop or dict(qubits=set(), cz=set(), rzz=set(), incident=set())
    node_size_unused = node_size if node_size_unused is None else node_size_unused
    base, colored, colors, lws = [], [], [], []
    for e in edges:
        seg = [xy[e[0]], xy[e[1]]]
        if e in inop['cz'] or e in inop['incident']:
            continue
        v = None if edge_vals is None else edge_vals.get(e)
        if v is None or not np.isfinite(v):
            base.append(seg)
        else:
            colored.append(seg)
            colors.append(edge_cmap(edge_norm(v)))
            lws.append(edge_lw)
    ax.add_collection(LineCollection(base, colors=BASE_EDGE, linewidths=base_lw, zorder=1, capstyle='round'))
    if colored:
        ax.add_collection(LineCollection(colored, colors=colors, linewidths=lws, zorder=2, capstyle='round'))
    # elementos inoperantes: status crítico + ícone (x) + legenda, nunca só cor
    for e in sorted(inop['cz']):
        (x0, y0), (x1, y1) = xy[e[0]], xy[e[1]]
        ax.plot([x0, x1], [y0, y1], color=CRITICAL, lw=1.3, ls=(0, (2.2, 1.6)), zorder=2)
        ax.plot([(x0 + x1) / 2], [(y0 + y1) / 2], marker='x', ms=4.2, mew=1.3, color=CRITICAL, zorder=6)
    for e in sorted(inop['incident']):
        (x0, y0), (x1, y1) = xy[e[0]], xy[e[1]]
        ax.plot([x0, x1], [y0, y1], color=CRITICAL, lw=0.8, ls=(0, (0.6, 1.4)), zorder=2)
    if show_rzz:
        for e in sorted(inop['rzz'] - inop['cz'] - inop['incident']):
            (x0, y0), (x1, y1) = xy[e[0]], xy[e[1]]
            ax.plot([(x0 + x1) / 2], [(y0 + y1) / 2], marker='D', ms=3.2, mfc='white', mec=CRITICAL, mew=0.9,
                    zorder=6)
    qs = sorted(xy)
    xa = np.array([xy[q][0] for q in qs])
    ya = np.array([xy[q][1] for q in qs])
    fills, sizes, rings = [], [], []
    for q in qs:
        v = None if node_vals is None else node_vals.get(q)
        if q in inop['qubits']:
            fills.append('#ffffff')
            sizes.append(node_size)
            rings.append(CRITICAL)
        elif missing is not None and q in missing:
            fills.append('#ffffff')
            sizes.append(node_size)
            rings.append(INK2)
        elif v is None or not np.isfinite(v):
            small = node_size_unused < node_size
            fills.append('#d0d0d0' if small else BASE_NODE)
            sizes.append(node_size_unused)
            rings.append('none' if small else AXIS)
        else:
            fills.append(node_cmap(node_norm(v)))
            sizes.append(node_size)
            rings.append('#ffffff')
    lw_ring = [1.1 if r == CRITICAL else (0.8 if r == INK2 else (0.0 if r == 'none' else 0.45)) for r in rings]
    ax.scatter(xa, ya, s=sizes, c=fills, edgecolors=rings, linewidths=lw_ring, zorder=4)
    for q in sorted(inop['qubits']):  # ícone (x) sobreposto ao nó inoperante
        x, y = xy[q]
        ax.plot([x], [y], marker='x', ms=np.sqrt(node_size) * 0.55, mew=1.1, color=CRITICAL, zorder=7)
    conn_above = {b if is_connector(a) else a for a, b in edges
                  if is_connector(a) != is_connector(b) and xy[a if is_connector(a) else b][1] > xy[b if is_connector(a) else a][1]}
    if labels is not None:
        lab = qs if labels == 'all' else sorted(labels)
        for q in lab:
            x, y = xy[q]
            if q in inop['qubits'] and label_inside:
                ax.text(x, y - 0.24 - 0.1 * ys, str(q), ha='center', va='top', fontsize=label_size - 0.5,
                        color=CRITICAL, zorder=8, fontweight='bold')
                continue
            if label_inside:
                idx = qs.index(q)
                ax.text(x, y, str(q), ha='center', va='center', fontsize=label_size,
                        color=text_color_on(fills[idx]), zorder=8)
            else:
                if is_connector(q):
                    ax.text(x + 0.28, y, str(q), ha='left', va='center', fontsize=label_size, color=INK, zorder=8)
                elif q in conn_above:  # cada qubit de linha tem no máximo um vizinho vertical
                    ax.text(x, y - 0.22, str(q), ha='center', va='top', fontsize=label_size, color=INK, zorder=8)
                else:
                    ax.text(x, y + 0.20, str(q), ha='center', va='bottom', fontsize=label_size, color=INK, zorder=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(min(ya) - 0.55, max(ya) + 0.55)
    ax.set_aspect('equal')
    ax.axis('off')


def log_colorbar(fig, rect, cmap, norm, label, ticks):
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_label(label, fontsize=7, color=INK)
    cb.ax.xaxis.set_major_locator(FixedLocator(ticks))
    cb.ax.xaxis.set_minor_locator(FixedLocator([]))
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_num(v)))
    cb.ax.tick_params(labelsize=6.5, length=2, width=0.5, color=INK2)
    cb.outline.set_linewidth(0.4)
    cb.outline.set_edgecolor(AXIS)
    return cb


def inop_legend_handles(cal_label, with_rzz=False, missing_label=None):
    h = [Line2D([], [], marker='o', ls='none', mfc='white', mec=CRITICAL, mew=1.1, ms=6.5,
                label=f'Qubit inoperante (erro sx = 1,0 em {cal_label}): 72, 148'),
         Line2D([], [], color=CRITICAL, lw=1.3, ls=(0, (2.2, 1.6)), marker='x', ms=4, mew=1.2,
                label='Acoplador inoperante (erro CZ = 1,0): 32–33'),
         Line2D([], [], color=CRITICAL, lw=0.8, ls=(0, (0.6, 1.4)),
                label='Acoplador incidente a qubit inoperante (inutilizável)')]
    if with_rzz:
        h.append(Line2D([], [], marker='D', ls='none', mfc='white', mec=CRITICAL, mew=0.9, ms=4,
                        label='RZZ fracionário inoperante (CZ operante)'))
    if missing_label:
        h.append(Line2D([], [], marker='o', ls='none', mfc='white', mec=INK2, mew=0.8, ms=6, label=missing_label))
    return h


def cal_caption(cal, key):
    d = datetime.fromisoformat(cal.date)
    return f'{key}: last_update_date {d.strftime("%d/%m/%Y %H:%M:%S")} BRT'


# ---------------------------------------------------------------------------------------
# Figuras A-D (calibração S5)
# ---------------------------------------------------------------------------------------
def figure_A(cals, out, dpi, written, ctx):
    cal = cals[MAIN_SNAPSHOT]
    inop = inoperable_sets(cal)
    xy, edges = device_geometry(0.74)
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.0))
    ax = fig.add_axes([0.0, 0.11, 1.0, 0.78])
    draw_device(ax, xy, edges, node_vals={q: 0.0 for q in xy}, node_cmap=LinearSegmentedColormap.from_list(
        'n', [MID_GRAY, MID_GRAY]), node_norm=Normalize(0, 1), node_size=150, base_lw=1.3, inop=inop,
        labels='all', label_inside=True, label_size=5.6, ys=0.74)
    fig.text(0.0, 0.985, f'Topologia do {BACKEND_LONG}: IDs físicos dos qubits', fontsize=8.5,
             fontweight='bold', va='top')
    fig.text(0.0, 0.95, wrap(f'Elementos inoperantes segundo o snapshot {cal_caption(cal, MAIN_SNAPSHOT)} '
             f'(salvo na submissão da campanha ampliada R1, job dbof02lt7fqc7387p6ag). '
             f'Linhas de 16 qubits (0–15, 20–35, …) ligadas por 4 qubits conectores por nível.'),
             fontsize=6.8, color=INK2, va='top')
    fig.legend(handles=inop_legend_handles(MAIN_SNAPSHOT), loc='lower left', bbox_to_anchor=(0.0, 0.0),
               ncol=2, frameon=False, fontsize=6.8, handlelength=2.6, columnspacing=1.4)
    save_figure(fig, out, 'fig_A_topologia', dpi, written)
    nodes = pd.DataFrame([dict(qubit=q, x=xy[q][0], y_desenho=xy[q][1],
                               tipo='conector' if abs(round(xy[q][1] / YS)) % 2 else 'linha',
                               erro_sx=cal.sx[q], erro_leitura=cal.readout[q],
                               inoperante=q in inop['qubits'],
                               motivo='erro sx >= 0,5' if q in inop['qubits'] else '') for q in sorted(xy)])
    ed = pd.DataFrame([dict(a=a, b=b, erro_cz=cal.cz.get((a, b)), erro_rzz=cal.rzz.get((a, b)),
                            duracao_cz_ns=cal.cz_length_ns.get((a, b)),
                            cz_inoperante=(a, b) in inop['cz'], rzz_inoperante=(a, b) in inop['rzz'],
                            incidente_a_qubit_inoperante=(a, b) in inop['incident']) for a, b in edges])
    write_csv(nodes, out, 'data_A_qubits.csv', written)
    write_csv(ed, out, 'data_A_acopladores.csv', written)
    ctx['inoperable_S5'] = dict(qubits=sorted(inop['qubits']), cz=[list(e) for e in sorted(inop['cz'])],
                                rzz=[list(e) for e in sorted(inop['rzz'])],
                                incident=[list(e) for e in sorted(inop['incident'])])


READOUT_NORM = LogNorm(1e-3, 5e-1, clip=True)
READOUT_TICKS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
CZ_NORM = LogNorm(1e-3, 2e-1, clip=True)
CZ_TICKS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.2]
T_NORM = Normalize(0, 300, clip=True)


def figure_B(cals, out, dpi, written, ctx):
    cal = cals[MAIN_SNAPSHOT]
    inop = inoperable_sets(cal)
    xy, edges = device_geometry()
    fig = plt.figure(figsize=(FIGURE_WIDTH, 4.45))
    ax = fig.add_axes([0.0, 0.215, 1.0, 0.68])
    draw_device(ax, xy, edges, node_vals={q: cal.readout[q] for q in xy}, node_norm=READOUT_NORM,
                node_size=135, base_lw=1.1, inop=inop, labels='all', label_inside=True, label_size=5.3)
    fig.text(0.0, 0.985, f'Erro de leitura por qubit — {BACKEND} [HW, metadado de calibração]', fontsize=8.5,
             fontweight='bold', va='top')
    med = float(np.nanmedian(cal.readout))
    p90 = float(np.nanpercentile(cal.readout, 90))
    worst = np.argsort(-np.nan_to_num(cal.readout))[:3]
    fig.text(0.0, 0.94, wrap(f'Snapshot {cal_caption(cal, MAIN_SNAPSHOT)} (salvo na submissão da ampliada R1; a '
             f'execução ocorreu 13,4 h depois). Mediana {fmt_num(100 * med, 2)}%, p90 {fmt_num(100 * p90, 2)}%; '
             f'maiores: ' + ', '.join(f'q{q} {fmt_num(100 * cal.readout[q], 1)}%' for q in worst) + '.'),
             fontsize=6.8, color=INK2, va='top')
    log_colorbar(fig, [0.06, 0.135, 0.42, 0.025], BLUE, READOUT_NORM,
                 'Erro de leitura (probabilidade; escala log)', READOUT_TICKS)
    fig.legend(handles=inop_legend_handles(MAIN_SNAPSHOT)[:1] + inop_legend_handles(MAIN_SNAPSHOT)[1:3],
               loc='lower left', bbox_to_anchor=(0.53, 0.0), ncol=1, frameon=False, fontsize=6.5, handlelength=2.6)
    save_figure(fig, out, 'fig_B_erro_leitura', dpi, written)
    qd, _ = element_dates(cal)
    df = pd.DataFrame([dict(qubit=q, erro_leitura=cal.readout[q], p_1_dado_0=cal.p01[q], p_0_dado_1=cal.p10[q],
                            data_medicao_leitura=qd[q].get('readout_error'), inoperante=q in inop['qubits'],
                            snapshot=MAIN_SNAPSHOT, last_update_date=cal.date) for q in sorted(xy)])
    write_csv(df, out, 'data_B_erro_leitura_S5.csv', written)


def figure_C(cals, out, dpi, written, ctx):
    cal = cals[MAIN_SNAPSHOT]
    inop = inoperable_sets(cal)
    xy, edges = device_geometry(0.95)
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.55))
    ax = fig.add_axes([0.0, 0.18, 1.0, 0.72])
    draw_device(ax, xy, edges, node_vals={q: 0.0 for q in xy}, node_cmap=LinearSegmentedColormap.from_list(
        'n', [MID_GRAY, MID_GRAY]), node_norm=Normalize(0, 1), node_size=110,
        edge_vals={e: cal.cz[e] for e in edges}, edge_norm=CZ_NORM, edge_lw=3.4, inop=inop, labels='all',
        label_inside=True, label_size=5.0, show_rzz=True, ys=0.95)
    usable = {e: v for e, v in cal.cz.items() if e not in inop['cz'] and e not in inop['incident']}
    ok = np.array(list(usable.values()))
    emax = max(usable, key=usable.get)
    fig.text(0.0, 0.985, f'Erro de CZ por acoplador — {BACKEND} [HW, metadado de calibração]', fontsize=8.5,
             fontweight='bold', va='top')
    fig.text(0.0, 0.95, wrap(f'Snapshot {cal_caption(cal, MAIN_SNAPSHOT)}. {len(cal.cz)} acopladores, {len(ok)} '
             f'utilizáveis: mediana {fmt_num(1000 * np.median(ok), 2)}×10⁻³, p90 '
             f'{fmt_num(1000 * np.percentile(ok, 90), 2)}×10⁻³, máx. {fmt_num(usable[emax], 4)} '
             f'(acoplador {emax[0]}–{emax[1]}).'), fontsize=6.8, color=INK2, va='top')
    log_colorbar(fig, [0.06, 0.115, 0.42, 0.02], ORANGE, CZ_NORM, 'Erro de porta CZ (probabilidade; escala log)',
                 CZ_TICKS)
    fig.legend(handles=inop_legend_handles(MAIN_SNAPSHOT, with_rzz=True), loc='lower left',
               bbox_to_anchor=(0.53, 0.0), ncol=1, frameon=False, fontsize=6.5, handlelength=2.6)
    save_figure(fig, out, 'fig_C_erro_cz', dpi, written)
    _, gd = element_dates(cal)
    df = pd.DataFrame([dict(a=a, b=b, erro_cz=cal.cz[(a, b)], erro_rzz=cal.rzz.get((a, b)),
                            duracao_cz_ns=cal.cz_length_ns.get((a, b)), data_medicao_cz=gd.get(('cz', (a, b))),
                            cz_inoperante=(a, b) in inop['cz'], rzz_inoperante=(a, b) in inop['rzz'],
                            incidente_a_qubit_inoperante=(a, b) in inop['incident'], snapshot=MAIN_SNAPSHOT,
                            last_update_date=cal.date) for a, b in edges])
    write_csv(df, out, 'data_C_erro_cz_S5.csv', written)


def figure_D(cals, out, dpi, written, ctx):
    cal = cals[MAIN_SNAPSHOT]
    inop = inoperable_sets(cal)
    xy, edges = device_geometry()
    fig = plt.figure(figsize=(FIGURE_WIDTH, 3.0))
    w = 0.495
    for i, (field, name) in enumerate([('t1', 'T1'), ('t2', 'T2')]):
        vals = getattr(cal, field)
        missing = {q for q in xy if not np.isfinite(vals[q]) and q not in inop['qubits']}
        ax = fig.add_axes([i * (w + 0.01), 0.215, w, 0.53])
        draw_device(ax, xy, edges, node_vals={q: vals[q] for q in xy}, node_norm=T_NORM, node_size=26,
                    base_lw=0.7, inop=inop, missing=missing)
        # guias de leitura: ID do primeiro qubit de cada linha (IDs completos na figura A)
        for k in range(8):
            ax.text(-0.75, xy[20 * k][1], str(20 * k), ha='right', va='center', fontsize=5.6, color=INK2)
        med = np.nanmedian(np.where([q in inop['qubits'] for q in range(cal.n)], np.nan, vals))
        ax.set_title(f'({"ab"[i]}) {name} por qubit — mediana {fmt_num(med, 0)} µs', fontsize=7.5, loc='left',
                     color=INK, pad=2)
    fig.text(0.0, 0.995, f'Tempos de coerência T1 e T2 — {BACKEND} [HW, metadado de calibração]', fontsize=8.5,
             fontweight='bold', va='top')
    fig.text(0.0, 0.93, wrap(f'Snapshot {cal_caption(cal, MAIN_SNAPSHOT)}; mesma escala linear nos dois painéis; '
             f'número à esquerda = ID do primeiro qubit da linha (IDs completos na figura A).'),
             fontsize=6.8, color=INK2, va='top')
    cb = log_colorbar(fig, [0.06, 0.12, 0.36, 0.03], BLUE, T_NORM, 'T1 / T2 (µs; escala linear)',
                      [0, 50, 100, 150, 200, 250, 300])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f}'))
    hs = [inop_legend_handles(MAIN_SNAPSHOT)[0],
          Line2D([], [], marker='o', ls='none', mfc='white', mec=INK2, mew=0.8, ms=5.5,
                 label='T2 não reportado (q72; também inoperante)')]
    fig.legend(handles=hs[:1] + inop_legend_handles(MAIN_SNAPSHOT)[1:2], loc='lower left',
               bbox_to_anchor=(0.50, 0.0), frameon=False, fontsize=6.5, handlelength=2.6)
    save_figure(fig, out, 'fig_D_t1_t2', dpi, written)
    qd, _ = element_dates(cal)
    df = pd.DataFrame([dict(qubit=q, t1_us=cal.t1[q], t2_us=cal.t2[q], data_t1=qd[q].get('T1'),
                            data_t2=qd[q].get('T2'), inoperante=q in inop['qubits'], snapshot=MAIN_SNAPSHOT,
                            last_update_date=cal.date) for q in sorted(xy)])
    write_csv(df, out, 'data_D_t1_t2_S5.csv', written)


# ---------------------------------------------------------------------------------------
# Grade de painéis (polegadas -> fração da figura)
# ---------------------------------------------------------------------------------------
HALF_YS = 0.66              # compressão vertical nos painéis de meia largura


def map_aspect(ys):
    return (14 * ys + 1.1) / 16.4


def panel_grid(n_slots, ncols=2, ys=HALF_YS, title_h=0.42, head_h=0.46, foot_h=0.0, gap_x=0.22,
               width=FIGURE_WIDTH):
    nrows = int(np.ceil(n_slots / ncols))
    pw = (width - gap_x * (ncols - 1)) / ncols
    mh = pw * map_aspect(ys)
    H = title_h + nrows * (head_h + mh) + foot_h
    slots = []
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        x = c * (pw + gap_x)
        y0 = H - title_h - r * (head_h + mh) - head_h - mh
        slots.append(dict(ax=(x / width, y0 / H, pw / width, mh / H),
                          slot=(x / width, y0 / H, pw / width, (mh + head_h) / H)))
    return H, slots


def panel_header(ax, title, sub_lines):
    sub = '\n'.join(sub_lines)
    n = len(sub_lines)
    ax.annotate(sub, xy=(0, 1), xycoords='axes fraction', xytext=(0, 2.5), textcoords='offset points',
                va='bottom', ha='left', fontsize=6.2, color=INK2, linespacing=1.15)
    ax.annotate(title, xy=(0, 1), xycoords='axes fraction', xytext=(0, 3.5 + n * 7.4), textcoords='offset points',
                va='bottom', ha='left', fontsize=7.3, color=INK, fontweight='bold')


def figure_header(fig, H, title, subtitle=None, width_chars=118):
    fig.text(0.0, 1 - 0.02 / H, title, fontsize=8.2, fontweight='bold', va='top')
    if subtitle:
        fig.text(0.0, 1 - 0.20 / H, wrap(subtitle, width_chars), fontsize=6.4, color=INK2, va='top',
                 linespacing=1.2)


def colorbar_inches(fig, H, x_in, y_in, w_in, cmap, norm, label, ticks, h_in=0.075):
    return log_colorbar(fig, [x_in / FIGURE_WIDTH, y_in / H, w_in / FIGURE_WIDTH, h_in / H], cmap, norm, label, ticks)


# ---------------------------------------------------------------------------------------
# Figura E: layouts das campanhas executadas
# ---------------------------------------------------------------------------------------
E_NODE_NORM = LogNorm(1, 120, clip=True)
E_EDGE_NORM = LogNorm(1, 2000, clip=True)
E_NODE_TICKS = [1, 2, 5, 10, 20, 50, 120]
E_EDGE_TICKS = [1, 3, 10, 30, 100, 300, 1000]


def e_panel_texts(g, recs, cals):
    snaps = g['snapshots']
    cal_txt = ' / '.join(f'{s} {datetime.fromisoformat(cals[s].date).strftime("%d/%m %H:%M")}' for s in snaps)
    nj = len(g['jobs'])
    ncz = sum(r['two_qubit_gates'] for r in recs)
    title = f"{g['panel']} {g['exp']} {g['title']}"
    lines = [f"{nj} job{'s' if nj > 1 else ''} · {len(recs)} circ. ISA · {ncz} portas CZ · inválidos "
             f"{sum(r['invalid'] for r in recs)}", f'calibração salva: {cal_txt} BRT']
    if not g['sbrc']:
        lines.append(g['ownership'])
    return title, lines


def legend_slot(fig, H, slot, node_label, edge_label, extra_text, node_norm=E_NODE_NORM, node_ticks=E_NODE_TICKS,
                edge_ticks=E_EDGE_TICKS):
    x0, y0, w, h = slot
    xi, yi, wi, hi = x0 * FIGURE_WIDTH, y0 * H, w * FIGURE_WIDTH, h * H
    top = yi + hi
    fig.text((xi + 0.12) / FIGURE_WIDTH, (top - 0.12) / H, 'Como ler', fontsize=7.3, fontweight='bold', va='top')
    fig.text((xi + 0.12) / FIGURE_WIDTH, (top - 0.30) / H, extra_text, fontsize=6.3, color=INK2, va='top',
             linespacing=1.3)
    colorbar_inches(fig, H, xi + 0.2, top - 1.30, wi - 0.45, BLUE, node_norm, node_label, node_ticks)
    colorbar_inches(fig, H, xi + 0.2, top - 1.82, wi - 0.45, ORANGE, E_EDGE_NORM, edge_label, edge_ticks)
    fig.legend(handles=[inop_legend_handles('cada snapshot')[0], inop_legend_handles('')[1],
                        inop_legend_handles('')[2]], loc='upper left',
               bbox_to_anchor=((xi + 0.06) / FIGURE_WIDTH, (top - 2.02) / H), frameon=False, fontsize=6.0,
               handlelength=2.4, borderaxespad=0)


def figure_E(cals, out, dpi, written, ctx, jobs_df):
    recs_all = campaign_footprints(cals)
    xy, edges = device_geometry(HALF_YS)
    groups = {}
    for g in E_GROUPS:
        groups[g['key']] = [r for r in recs_all if r['campaign'] == g['campaign']
                            and (g['select'] is None or r['kind'] == g['select'])]
    explain = wrap('Nó colorido = qubit físico tocado pelos circuitos ISA executados (cor = nº de circuitos). '
                   'Aresta colorida = acoplador com portas CZ (cor = total de portas). Números = IDs físicos. '
                   'Cinza = não usado.', 62)
    for stem, glist in (('fig_E_layouts_campanhas', E_GROUPS), ('fig_E_layouts_sbrc', [g for g in E_GROUPS if g['sbrc']])):
        H, slots = panel_grid(len(glist) + 1)
        fig = plt.figure(figsize=(FIGURE_WIDTH, H))
        for s, g in zip(slots, glist):
            ax = fig.add_axes(s['ax'])
            recs = groups[g['key']]
            qt, qm, eg, ec = aggregate_usage(recs)
            draw_device(ax, xy, edges, node_vals={q: float(k) for q, k in qt.items()}, node_norm=E_NODE_NORM,
                        node_size=24, node_size_unused=3.5, edge_vals={e: float(k) for e, k in eg.items()},
                        edge_norm=E_EDGE_NORM, edge_lw=2.2, base_lw=0.5, inop=inoperable_sets(cals[g['snapshots'][-1]]),
                        labels=sorted(qt), label_size=5.3, ys=HALF_YS)
            title, lines = e_panel_texts(g, recs, cals)
            panel_header(ax, title, lines)
        legend_slot(fig, H, slots[len(glist)]['slot'], 'Circuitos que tocam o qubit (log)',
                    'Portas CZ no acoplador, soma dos circuitos (log)', explain)
        figure_header(fig, H, f'Layouts físicos dos circuitos ISA executados no {BACKEND}, por campanha '
                      f'[HW-layout; arquivos .qpy submetidos]')
        save_figure(fig, out, stem, dpi, written)
    circ = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')} for r in recs_all])
    write_csv(circ, out, 'data_E_circuitos_isa.csv', written)
    qrows, erows, summary = [], [], []
    for g in E_GROUPS:
        recs = groups[g['key']]
        qt, qm, eg, ec = aggregate_usage(recs)
        cal = cals[g['snapshots'][-1]]
        for q in sorted(qt):
            qrows.append(dict(grupo=g['key'], experimento=g['exp'], qubit=q, circuitos_tocam=qt[q],
                              circuitos_medem=qm.get(q, 0), snapshot=g['snapshots'][-1],
                              erro_leitura=cal.readout[q], t1_us=cal.t1[q], t2_us=cal.t2[q],
                              propriedade=g['ownership']))
        for e in sorted(eg):
            erows.append(dict(grupo=g['key'], experimento=g['exp'], a=e[0], b=e[1], portas_2q=eg[e],
                              circuitos=ec[e], snapshot=g['snapshots'][-1], erro_cz=cal.cz.get(e),
                              propriedade=g['ownership']))
        used = sorted(qm)
        summary.append(dict(grupo=g['key'], experimento=g['exp'], circuitos=len(recs),
                            qubits_tocados=len(qt), qubits_medidos=len(qm), acopladores=len(eg),
                            portas_2q=sum(eg.values()), invalidos=sum(r['invalid'] for r in recs),
                            erro_leitura_medio_medidos=float(np.mean(cal.readout[used])),
                            erro_leitura_mediana_dispositivo=float(np.nanmedian(cal.readout)),
                            erro_cz_max_usado=float(max(cal.cz[e] for e in eg)) if eg else float('nan'),
                            erro_cz_mediana_dispositivo=float(np.median([v for v in cal.cz.values() if v < INOPERABLE])),
                            snapshot=g['snapshots'][-1], propriedade=g['ownership']))
    write_csv(pd.DataFrame(qrows), out, 'data_E_uso_qubits.csv', written)
    write_csv(pd.DataFrame(erows), out, 'data_E_uso_acopladores.csv', written)
    write_csv(pd.DataFrame(summary), out, 'data_E_resumo.csv', written)
    ctx['E_invalid_circuits'] = int(sum(r['invalid'] for r in recs_all))
    ctx['E_circuits'] = len(recs_all)
    ctx['E_summary'] = summary


# ---------------------------------------------------------------------------------------
# Figura F: estratégias de compilação
# ---------------------------------------------------------------------------------------
def figure_F(cals, out, dpi, written, ctx, smoke, include_v3, log):
    cache_path = out / 'cache_recompilacao_v2.jsonl'
    recs, checks = strategy_records(cals, smoke=smoke, include_v3=include_v3, cache_path=cache_path, log=log)
    written.append(cache_path)
    cal = cals[MAIN_SNAPSHOT]
    inop = inoperable_sets(cal)
    xy, edges = device_geometry(HALF_YS)
    keys = list(dict.fromkeys(r['strategy'] for r in recs))
    n_circ = len({r['pub'] for r in recs})
    node_norm = LogNorm(1, max(n_circ, 2), clip=True)
    labels_by_key = {s['key']: s for s in STRATEGY_SOURCES}
    foot = 0.62
    H, slots = panel_grid(len(keys), title_h=0.62, foot_h=foot)
    fig = plt.figure(figsize=(FIGURE_WIDTH, H))
    summary = []
    for i, k in enumerate(keys):
        ax = fig.add_axes(slots[i]['ax'])
        sub = [r for r in recs if r['strategy'] == k]
        src = labels_by_key.get(k, dict(label=k, kind='[COMP]', csv_name=k))
        nq = len({q for r in sub for q in r['_fp']['measured']})
        inval = sum(r['invalid'] for r in sub)
        mean2q = np.mean([r['two_qubit'] for r in sub])
        qt, qm, eg, ec = aggregate_usage(sub)
        thr = max(3, 0.1 * len(sub))
        draw_device(ax, xy, edges, node_vals={q: float(v) for q, v in qm.items()}, node_norm=node_norm,
                    node_size=24, node_size_unused=3.5, edge_vals={e: float(v) for e, v in eg.items()},
                    edge_norm=E_EDGE_NORM, edge_lw=2.1, base_lw=0.5, inop=inop, show_rzz=(k == 'S6'),
                    labels=[q for q, v in qm.items() if v >= thr], label_size=5.2, ys=HALF_YS)
        panel_header(ax, f"({'abcdefgh'[i]}) {src['label']} {src['kind']}",
                     [f"{len(sub)} circ. · {nq} qubits distintos medidos · 2q médio {fmt_num(mean2q, 1)}",
                      f"inválidos (tocam elemento inoperante): {inval}/{len(sub)} · rótulos: qubits em ≥{thr:g} circ."])
        summary.append(dict(estrategia=k, nome=src.get('csv_name', k), rotulo=src['kind'], circuitos=len(sub),
                            qubits_distintos_medidos=nq, acopladores_distintos=len(eg),
                            media_2q=mean2q, invalidos=inval,
                            erro_leitura_medio=float(np.mean([r['mean_readout_measured'] for r in sub])),
                            erro_2q_medio_ponderado=float(np.nanmean([r['mean_2q_error_gate_weighted'] for r in sub])),
                            log_esp_medio_v2=float(np.nanmean([r.get('log_esp_v2', np.nan) for r in sub]))))
    figure_header(fig, H, f'Layouts escolhidos por estratégia de compilação para os {n_circ} circuitos congelados '
                  f'da ampliada R1 [COMP]',
                  f'Alvo: snapshot {cal_caption(cal, MAIN_SNAPSHOT)}. Cor do nó = nº de circuitos que medem o qubit; '
                  f'cor da aresta = total de portas 2q (CZ ou RZZ). S0 = layout executado; S1/S2/S6 = recompilações '
                  f'offline do estudo v2 (acopladores recuperados por recompilação determinística, conferida contra o '
                  f'CSV v2). Estratégias v2 S3–S5 excluídas (achado F1).')
    colorbar_inches(fig, H, 0.25, 0.30, 2.6, BLUE, node_norm, 'Circuitos que medem o qubit (log)',
                    [t for t in E_NODE_TICKS if t <= max(n_circ, 2)])
    colorbar_inches(fig, H, 3.45, 0.30, 2.6, ORANGE, E_EDGE_NORM, 'Portas 2q no acoplador, soma dos circuitos (log)',
                    E_EDGE_TICKS)
    save_figure(fig, out, 'fig_F_estrategias_compilacao', dpi, written)
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')} for r in recs])
    write_csv(df, out, 'data_F_circuitos_por_estrategia.csv', written)
    write_csv(pd.DataFrame(summary), out, 'data_F_resumo_estrategias.csv', written)
    usage = []
    for k in keys:
        qt, qm, eg, ec = aggregate_usage([r for r in recs if r['strategy'] == k])
        usage += [dict(estrategia=k, elemento='qubit', a=q, b='', circuitos=qm.get(q, 0), portas_2q='',
                       erro=cal.readout[q]) for q in sorted(qt)]
        usage += [dict(estrategia=k, elemento='acoplador', a=e[0], b=e[1], circuitos=ec[e], portas_2q=eg[e],
                       erro=cal.cz.get(e)) for e in sorted(eg)]
    write_csv(pd.DataFrame(usage), out, 'data_F_uso_elementos.csv', written)
    chk = pd.DataFrame(checks)
    write_csv(chk, out, 'data_F_verificacao_recompilacao.csv', written)
    stats = paired_stats(recs) if not smoke else pd.DataFrame()
    if len(stats):
        write_csv(stats, out, 'data_F_testes_pareados.csv', written)
    ctx['F_summary'] = summary
    ctx['F_recompile_check'] = dict(
        rows=len(chk), measured_ok=int(chk.measured_ok.sum()) if len(chk) else 0,
        cz_ok=int(chk.cz_ok.sum()) if len(chk) else 0, rzz_ok=int(chk.rzz_ok.sum()) if len(chk) else 0,
        two_qubit_ok=int(chk.two_qubit_ok.sum()) if len(chk) else 0,
        max_log_esp_absdiff=float(chk.log_esp_absdiff.max()) if len(chk) else None)
    ctx['F_stats'] = stats.to_dict('records') if len(stats) else []
    ctx['F_invalid'] = {s['estrategia']: s['invalidos'] for s in summary}


# ---------------------------------------------------------------------------------------
# Figura G: variabilidade temporal entre estados de calibração distintos
# ---------------------------------------------------------------------------------------
def worsening(field, old, new):
    """log2 do fator de piora: erros -> new/old; tempos de coerência -> old/new."""
    old, new = np.asarray(old, float), np.asarray(new, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log2(old / new) if field in ('t1', 't2') else np.log2(new / old)


def short_date(cal):
    return datetime.fromisoformat(cal.date).strftime('%d/%m %H:%M')


def figure_G(cals, out, dpi, written, ctx, states, of_state):
    rep = {st['name']: cals[st['members'][-1]] for st in states}
    names = [st['name'] for st in states]
    xy, edges = device_geometry(HALF_YS)
    inop = inoperable_sets(cals[MAIN_SNAPSHOT])
    transitions = list(zip(names, names[1:]))
    q_fields = [('readout', 'erro de leitura'), ('p01', 'P(1|0)'), ('p10', 'P(0|1)'), ('sx', 'erro sx'),
                ('t1', 'T1'), ('t2', 'T2')]
    e_fields = [('cz', 'erro CZ'), ('rzz', 'erro RZZ')]
    qrows, erows, summ = [], [], []
    for q in range(156):
        row = dict(qubit=q, inoperante=q in inop['qubits'])
        for n in names:
            for f, _ in q_fields:
                row[f'{f}_{n}'] = getattr(rep[n], f)[q]
        qrows.append(row)
    for e in edges:
        row = dict(a=e[0], b=e[1], cz_inoperante=e in inop['cz'], rzz_inoperante=e in inop['rzz'],
                   incidente=e in inop['incident'])
        for n in names:
            for f, _ in e_fields:
                row[f'{f}_{n}'] = getattr(rep[n], f).get(e)
        erows.append(row)
    qdf, edf = pd.DataFrame(qrows), pd.DataFrame(erows)
    for a, b in transitions:
        for f, desc in q_fields + e_fields:
            is_q = (f, desc) in q_fields
            src = qdf if is_q else edf
            excl = src.inoperante if is_q else (src.cz_inoperante | src.incidente | (src.rzz_inoperante if f == 'rzz' else False))
            old, new = src[f'{f}_{a}'].to_numpy(float), src[f'{f}_{b}'].to_numpy(float)
            m = (~excl).to_numpy() & np.isfinite(old) & np.isfinite(new)
            changed = old[m] != new[m]
            pos = m & (old > 0) & (new > 0)
            w = worsening(f, old[pos], new[pos])
            summ.append(dict(metrica=f, descricao=desc, transicao=f'{a}->{b}', elementos=int(m.sum()),
                             alterados=int(changed.sum()), fracao_alterada=float(changed.mean()),
                             elementos_razao_definida=int(pos.sum()),
                             mediana_log2_piora=float(np.median(w)), p10_log2_piora=float(np.quantile(w, 0.1)),
                             p90_log2_piora=float(np.quantile(w, 0.9)),
                             mediana_abs_variacao_relativa=float(np.median(np.abs(new[pos] / old[pos] - 1))),
                             pioraram=int((w > 0).sum()), melhoraram=int((w < 0).sum()),
                             mediana_antes=float(np.median(old[m])), mediana_depois=float(np.median(new[m]))))
    sdf = pd.DataFrame(summ)
    panels = [(r.metrica, r.transicao, r.descricao, r) for r in sdf.itertuples()
              if r.alterados > 0 and r.metrica in ('readout', 'cz', 't1', 't2')]
    order = {'cz': 0, 'readout': 1, 't1': 2, 't2': 3}
    panels.sort(key=lambda p: order[p[0]])
    norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
    st_label = {st['name']: '≡'.join(st['members']) for st in states}
    foot = 0.95
    H, slots = panel_grid(len(panels), title_h=0.66, foot_h=foot)
    fig = plt.figure(figsize=(FIGURE_WIDTH, H))
    for i, (f, tr, desc, r) in enumerate(panels):
        a, b = tr.split('->')
        ax = fig.add_axes(slots[i]['ax'])
        if f in ('cz', 'rzz'):
            vals = {e: float(worsening(f, getattr(rep[a], f)[e], getattr(rep[b], f)[e])) for e in edges
                    if e not in inop['cz'] and e not in inop['incident']}
            draw_device(ax, xy, edges, node_vals={q: 0.0 for q in xy},
                        node_cmap=LinearSegmentedColormap.from_list('n', ['#d6d6d6', '#d6d6d6']),
                        node_norm=Normalize(0, 1), node_size=5, edge_vals=vals, edge_cmap=DIVERGING,
                        edge_norm=norm, edge_lw=2.3, base_lw=0.5, inop=inop, ys=HALF_YS)
        else:
            vals = {}
            for q in xy:
                old, new = getattr(rep[a], f)[q], getattr(rep[b], f)[q]
                if q not in inop['qubits'] and np.isfinite(old) and np.isfinite(new) and old > 0 and new > 0:
                    vals[q] = float(worsening(f, old, new))
            draw_device(ax, xy, edges, node_vals=vals, node_cmap=DIVERGING, node_norm=norm, node_size=22,
                        base_lw=0.55, inop=inop, ys=HALF_YS)
        unit = 'antes/depois' if f in ('t1', 't2') else 'depois/antes'
        panel_header(ax, f"({'abcd'[i]}) Δ {desc}: {a} → {b}",
                     [f"{a} = {st_label[a]} ({short_date(rep[a])}) → {b} = {st_label[b]} ({short_date(rep[b])} BRT)",
                      f"{r.alterados}/{r.elementos} alterados · {r.pioraram} pioraram, {r.melhoraram} melhoraram",
                      f"mediana |Δ relativa| {fmt_num(100 * r.mediana_abs_variacao_relativa, 1)}% · fator = {unit}"])
    unchanged = sdf[sdf.alterados == 0]
    txt = '; '.join(f"{r.descricao} {r.transicao.replace('->', '→')}" for r in unchanged.itertuples())
    figure_header(fig, H, f'Variação entre os estados de calibração distintos do {BACKEND} [HW, metadados]',
                  'Estados obtidos ao deduplicar os 5 snapshots pelos valores (T1, T2, leitura, sx, CZ, RZZ): '
                  + '; '.join(f"{st['name']} = {st_label[st['name']]}" for st in states)
                  + '. Os snapshots foram salvos na SUBMISSÃO de cada job e não necessariamente descrevem a '
                    'calibração vigente na execução. Elementos inoperantes excluídos.')
    cb = colorbar_inches(fig, H, 0.25, 0.52, 2.7, DIVERGING, norm, 'log₂ do fator de piora (>0 piorou, <0 melhorou)',
                         [-2, -1, 0, 1, 2])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {-2: '−2 (÷4)', -1: '−1 (÷2)', 0: '0',
                                                                  1: '+1 (×2)', 2: '+2 (×4)'}.get(int(round(v)), '')))
    fig.text(3.35 / FIGURE_WIDTH, 0.80 / H, wrap('Sem nenhuma alteração (valores idênticos): ' + txt + '.', 64),
             fontsize=6.0, color=INK2, va='top', linespacing=1.25)
    fig.legend(handles=[inop_legend_handles(MAIN_SNAPSHOT)[0]], loc='lower left', frameon=False, fontsize=6.0,
               bbox_to_anchor=(3.3 / FIGURE_WIDTH, 0.0), borderaxespad=0.2)
    save_figure(fig, out, 'fig_G_variabilidade_mapas', dpi, written)

    # --- distribuições (ECDF) por estado
    fig, axes = plt.subplots(1, 4, figsize=(FIGURE_WIDTH, 2.25))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.33, top=0.76, wspace=0.40)
    styles = ['-', (0, (4, 2)), (0, (1, 1.6))]
    comma = FuncFormatter(lambda v, _: fmt_num(round(v, 6)))
    for ax, (f, desc, logx, unit) in zip(axes, [('readout', 'Erro de leitura', True, 'probabilidade (log)'),
                                               ('cz', 'Erro CZ (utilizáveis)', True, 'probabilidade (log)'),
                                               ('t1', 'T1', False, 'µs'), ('t2', 'T2', False, 'µs')]):
        for j, n in enumerate(names):
            if f == 'cz':
                v = np.array([val for e, val in rep[n].cz.items() if e not in inop['cz'] and e not in inop['incident']])
            else:
                v = np.asarray(getattr(rep[n], f), float)
                v = v[[q for q in range(156) if q not in inop['qubits']]]
            v = np.sort(v[np.isfinite(v)])
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=CAT[j], lw=1.6 if j else 2.0,
                    ls=styles[j], label=f"{n} = {st_label[n]} ({short_date(rep[n])} BRT)")
        if logx:
            ax.set_xscale('log')
        ax.xaxis.set_major_formatter(comma)
        ax.yaxis.set_major_formatter(comma)
        ax.set_title(desc, fontsize=7.4, loc='left', pad=3)
        ax.set_xlabel(unit, fontsize=6.6, color=INK2)
        ax.grid(color=GRID, lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=6.2, length=2)
        ident = [f"{a}={b}" for a, b in transitions
                 if sdf[(sdf.metrica == f) & (sdf.transicao == f'{a}->{b}')].alterados.iloc[0] == 0]
        if ident:
            ax.text(0.97, 0.06, 'idênticos:\n' + ', '.join(ident), transform=ax.transAxes, ha='right',
                    va='bottom', fontsize=5.9, color=INK2)
    axes[0].set_ylabel('Fração acumulada', fontsize=7)
    fig.text(0.0, 0.99, f'Distribuição por estado de calibração do {BACKEND} (ECDF; exclui elementos inoperantes) '
             f'[HW, metadados]', fontsize=8, fontweight='bold', va='top')
    fig.text(0.0, 0.905, 'Linhas sobrepostas = distribuições quase idênticas; estilos de linha distintos permitem ver '
             'as três curvas mesmo quando coincidem.', fontsize=6.3, color=INK2, va='top')
    hnd, lab = axes[0].get_legend_handles_labels()
    fig.legend(hnd, lab, loc='lower center', ncol=3, frameon=False, fontsize=6.4, bbox_to_anchor=(0.5, 0.0),
               handlelength=3.2, columnspacing=1.2)
    save_figure(fig, out, 'fig_G_variabilidade_distribuicoes', dpi, written)
    write_csv(qdf, out, 'data_G_qubits_por_estado.csv', written)
    write_csv(edf, out, 'data_G_acopladores_por_estado.csv', written)
    write_csv(sdf, out, 'data_G_resumo_variacao.csv', written)
    ctx['G_summary'] = sdf.to_dict('records')


# ---------------------------------------------------------------------------------------
# Figura H: linha do tempo dos jobs
# ---------------------------------------------------------------------------------------
def figure_H(cals, out, dpi, written, ctx, jobs, states, of_state):
    windows = execution_windows(jobs)
    fig = plt.figure(figsize=(FIGURE_WIDTH, 3.75))
    ax = fig.add_axes([0.235, 0.19, 0.555, 0.60])
    n = len(jobs)
    t0 = datetime(2026, 11, 7, 23, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)
    for k, w in enumerate(windows):
        mid = w['inicio'] + (w['fim'] - w['inicio']) / 2
        half = max((w['fim'] - w['inicio']) / 2, (t1 - t0) * 0.006)
        ax.axvspan(mid - half, mid + half, color=CAT[0], alpha=0.12, lw=0, zorder=0)
        b, e = brt(w['inicio']), brt(w['fim'])
        span = b.strftime('%H:%M') + ('' if e.strftime('%H:%M') == b.strftime('%H:%M') else f"–{e.strftime('%H:%M')}")
        ha = 'right' if k == 0 else 'left'
        dx = -(t1 - t0) * 0.008 if k == 0 else (t1 - t0) * 0.008
        ax.text(mid + dx, -0.75, f"{w['nome']}: {b.strftime('%d/%m')}\n{span} BRT", ha=ha, va='bottom',
                fontsize=6.1, color=INK)
    for i, r in enumerate(jobs.itertuples()):
        c, s, f = utc(r.criado_utc), utc(r.execucao_inicio_utc), utc(r.execucao_fim_utc)
        lu = utc(r.calibracao_last_update_utc)
        ax.plot([lu, c], [i, i], color=CAT[1], lw=0.9, ls=(0, (1, 1.5)), zorder=2)
        ax.plot([c, s], [i, i], color=INK2, lw=1.2, zorder=2, solid_capstyle='butt')
        ax.plot([lu], [i], marker='^', ms=6.2, color=CAT[1], mec='white', mew=0.8, ls='none', zorder=4)
        ax.plot([c], [i], marker='o', ms=5.2, mfc='white', mec=INK, mew=1.0, ls='none', zorder=4)
        ax.plot([s], [i], marker='D', ms=5.6, color=CAT[0], mec='white', mew=0.8, ls='none', zorder=5)
        ax.text(lu - (t1 - t0) * 0.006, i, r.snapshot, ha='right', va='center', fontsize=6.0, color=INK2)
        ax.text(1.012, i, f'fila {fmt_num(r.fila_h, 2)} h\ndefas. cal. {fmt_num(r.defasagem_calibracao_h, 1)} h',
                transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=5.8, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f'{r.experimento} {r.rotulo}\n{r.job_id} · {r.qpu_s} s QPU' for r in jobs.itertuples()],
                       fontsize=6.2, color=INK)
    ax.set_ylim(n + 0.35, -1.2)
    ax.set_xlim(t0, t1)
    ticks = [datetime(2026, 11, d, h, tzinfo=timezone.utc) for d, h in ((8, 0), (8, 12), (9, 0), (9, 12))]
    minor = [datetime(2026, 11, d, h, tzinfo=timezone.utc) for d, h in ((8, 6), (8, 18), (9, 6))]
    ax.set_xticks(ticks)
    ax.set_xticks(minor, minor=True)
    ax.set_xticklabels([f"{t.strftime('%d/%m %Hh')} UTC\n({brt(t).strftime('%d/%m %Hh')} BRT)" for t in ticks],
                       fontsize=6.2)
    ax.grid(axis='x', which='both', color=GRID, lw=0.5)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', length=2, color=AXIS)
    first_sub = min(utc(x) for x in jobs.criado_utc)
    first_run = min(utc(x) for x in jobs.execucao_inicio_utc)
    last_fin = max(utc(x) for x in jobs.execucao_fim_utc)
    span_run = (last_fin - first_run).total_seconds() / 3600
    span_all = (last_fin - first_sub).total_seconds() / 3600
    ax.annotate('', xy=(first_run, n - 0.45), xytext=(last_fin, n - 0.45),
                arrowprops=dict(arrowstyle='<->', color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(first_run + (last_fin - first_run) / 2, n - 0.33,
            f'todas as execuções: {fmt_num(span_run, 1)} h (1ª execução → último término); '
            f'{fmt_num(span_all, 1)} h desde a 1ª submissão', ha='center', va='top', fontsize=6.2, color=INK)
    fig.text(0.0, 0.995, f'Linha do tempo dos 7 jobs IBM no {BACKEND}: submissão, fila, execução e calibração '
             f'reportada', fontsize=8.2, fontweight='bold', va='top')
    fig.text(0.0, 0.945, wrap(f'{len(windows)} janelas de execução (J1–J{len(windows)}); no máximo 3 ciclos de '
             f'calibração com dados físicos. O snapshot salvo em cada job (▲, last_update_date) foi capturado '
             f'na submissão e precede a execução em até {fmt_num(jobs.defasagem_calibracao_h.max(), 1)} h; '
             f'nenhum snapshot descreve a janela J3. Horários em UTC; BRT = UTC−3.', 132), fontsize=6.4, color=INK2,
             va='top')
    hs = [Line2D([], [], marker='^', ls='none', color=CAT[1], ms=6, label='last_update do snapshot salvo'),
          Line2D([], [], marker='o', ls='none', mfc='white', mec=INK, ms=5, label='submissão (criação do job)'),
          Line2D([], [], color=INK2, lw=1.2, label='fila'),
          Line2D([], [], marker='D', ls='none', color=CAT[0], ms=5.5, label='execução na QPU'),
          Patch(facecolor=CAT[0], alpha=0.12, label='janela de execução')]
    fig.legend(handles=hs, loc='lower center', ncol=5, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.1)
    save_figure(fig, out, 'fig_H_linha_do_tempo', dpi, written)  # noqa: E501
    write_csv(jobs, out, 'data_H_jobs.csv', written)
    wdf = pd.DataFrame([dict(janela=w['nome'], inicio_utc=w['inicio'].isoformat(), fim_utc=w['fim'].isoformat(),
                             inicio_brt=brt(w['inicio']).isoformat(), fim_brt=brt(w['fim']).isoformat(),
                             duracao_min=w['duracao_min'], jobs=' '.join(w['jobs'])) for w in windows])
    write_csv(wdf, out, 'data_H_janelas_execucao.csv', written)
    cdf = pd.DataFrame([dict(snapshot=k, arquivo=SNAPSHOT_FILES[k], sha256=sha256_file(C.REPO / SNAPSHOT_FILES[k]),
                             last_update_date=cals[k].date,
                             last_update_utc=datetime.fromisoformat(cals[k].date).astimezone(timezone.utc).isoformat(),
                             estado=of_state[k], impressao_digital_valores=calibration_fingerprint(cals[k]),
                             usado_por=C.SNAPSHOTS[k]['used_by']) for k in cals])
    write_csv(cdf, out, 'data_H_snapshots_calibracao.csv', written)
    ctx['H'] = dict(windows=[dict(nome=w['nome'], inicio_utc=w['inicio'].isoformat(), fim_utc=w['fim'].isoformat(),
                                  duracao_min=w['duracao_min'], jobs=w['jobs']) for w in windows],
                    span_executions_h=span_run, span_from_first_submission_h=span_all,
                    max_calibration_lag_h=float(jobs.defasagem_calibracao_h.max()))


# ---------------------------------------------------------------------------------------
# Hipóteses, legendas e manifesto
# ---------------------------------------------------------------------------------------
def evaluate_hypotheses(ctx, cals, states):
    res = []
    if 'E_circuits' in ctx:
        res.append(dict(id='H1', resultado='CONFIRMADA' if ctx.get('E_invalid_circuits') == 0 else 'REFUTADA',
                        valor=f"{ctx.get('E_invalid_circuits')} de {ctx.get('E_circuits')} circuitos ISA inválidos",
                        rotulo='[HW-layout]'))
    groups = [st['members'] for st in states]
    res.append(dict(id='H2', resultado='CONFIRMADA' if groups == [['S1', 'S2'], ['S3'], ['S4', 'S5']] else 'REFUTADA',
                    valor=str(groups), rotulo='[HW, metadados]'))
    chk = ctx.get('F_recompile_check')
    if chk:
        ok = chk['rows'] > 0 and chk['measured_ok'] == chk['cz_ok'] == chk['rzz_ok'] == chk['two_qubit_ok'] == \
            chk['rows'] and chk['max_log_esp_absdiff'] < 1e-9
        res.append(dict(id='H3', resultado='CONFIRMADA' if ok else 'REFUTADA', valor=json.dumps(chk),
                        rotulo='[COMP]'))
        res.append(dict(id='Q4', resultado='REPORTADO', valor=json.dumps(ctx.get('F_invalid')), rotulo='[COMP]'))
    cal = cals[MAIN_SNAPSHOT]
    m8 = float(np.mean(cal.readout[:8]))
    med = float(np.nanmedian(cal.readout))
    res.append(dict(id='H5', resultado='CONFIRMADA' if m8 > med else 'REFUTADA',
                    valor=f'média q0..7 = {m8:.5f}; mediana do dispositivo = {med:.5f}', rotulo='[HW, metadados]'))
    st = [r for r in ctx.get('F_stats', []) if r['unidade'] == 'instancia' and r['metrica'] == 'mean_readout_measured']
    if st:
        ok = all(r['holm_p'] < 0.05 and r['mediana_diferenca'] < 0 for r in st)
        res.append(dict(id='H6', resultado='CONFIRMADA' if ok else 'NAO CONFIRMADA (ver data_F_testes_pareados.csv)',
                        valor='; '.join(f"{r['comparacao']}: mediana {r['mediana_diferenca']:.5f}, Holm p "
                                        f"{r['holm_p']:.2g}, n={r['n']}" for r in st), rotulo='[COMP]'))
    h = ctx.get('H')
    if h:
        w = h['windows']
        ok = len(w) <= 3 and all(x['duracao_min'] < 60 for x in w) and h['span_executions_h'] <= 34
        res.append(dict(id='H7', resultado='CONFIRMADA' if ok else 'REFUTADA',
                        valor=f"{len(w)} janelas; durações {[round(x['duracao_min'], 2) for x in w]} min; "
                              f"execuções em {h['span_executions_h']:.2f} h", rotulo='[HW, metadados]'))
    return res


CAPTIONS = """# Legendas sugeridas (português) — figuras de nisq_analysis/results/maps

Todas as figuras usam somente dados reais salvos no repositório. Backend: ibm_fez (IBM Heron r2, 156 qubits).
Rótulos: [HW] medido/reportado pelo hardware; [COMP] só compilação; [INF] inferência.

- **fig_A_topologia** — Topologia heavy-hex do ibm_fez com os IDs físicos dos 156 qubits. Em vermelho, os
  elementos inoperantes no snapshot S5 (last_update_date 08/11/2026 18:15:03 BRT, salvo na submissão da campanha
  ampliada R1, job dbof02lt7fqc7387p6ag): qubits 72 e 148 (erro sx = 1,0) e acoplador 32–33 (erro CZ = 1,0);
  os acopladores incidentes a 72/148 também são inutilizáveis. [HW, metadado de calibração]
- **fig_B_erro_leitura** — Erro de leitura por qubit (escala log), snapshot S5. [HW, metadado de calibração]
- **fig_C_erro_cz** — Erro de CZ por acoplador (escala log), snapshot S5; losangos marcam acopladores em que o
  RZZ fracionário é inoperante embora o CZ opere. [HW, metadado de calibração]
- **fig_D_t1_t2** — T1 e T2 por qubit na mesma escala linear (µs), snapshot S5. [HW, metadado de calibração]
- **fig_E_layouts_campanhas** — Qubits e acopladores efetivamente usados pelos circuitos ISA submetidos em cada
  campanha IBM: (a) HW-01 piloto (job dbnsec5t7fqc73ak5a4g, snapshot S1); (b,c) HW-02 replicação (jobs
  dbntbaoou4as73b550n0, dbntbbc4148s7391jddg, dbo2gak4148s7391rsg0, dbo2gb0ou4as73b5djcg; snapshots S2/S3),
  separada em 9 circuitos coupled_v2 (SBRC) e 12 circuitos de pares (surrogate IJNM); (d) HW-03 canais pilot4
  (job dbo80n0qtr0c73ae50ig, S4); (e) HW-04 campanha ampliada R1 (job dbof02lt7fqc7387p6ag, S5). Os painéis (a)
  e (c) mostram apenas o layout de material compartilhado com o IJNM; nenhum resultado deles deve ser usado no
  SBRC. [HW-layout]
- **fig_E_layouts_sbrc** — Igual à anterior, só com as campanhas próprias do SBRC (b, d, e).
- **fig_F_estrategias_compilacao** — Layouts escolhidos para os 120 circuitos congelados da ampliada R1: S0 é o
  layout executado (prefixo fixo 0..n−1); S1, S2 e S6 são recompilações offline do estudo v2 contra o snapshot
  S5 (acopladores recuperados por recompilação determinística conferida contra o CSV v2). [COMP]
- **fig_G_variabilidade_mapas / fig_G_variabilidade_distribuicoes** — Variação entre os 3 estados de calibração
  distintos obtidos ao deduplicar os 5 snapshots (K1 = S1≡S2, K2 = S3, K3 = S4≡S5). Os snapshots foram salvos na
  submissão e não necessariamente descrevem a calibração vigente na execução. [HW, metadados]
- **fig_H_linha_do_tempo** — Submissão, fila, execução e last_update_date do snapshot salvo para os 7 jobs (UTC e
  BRT = UTC−3). Todas as execuções cabem em ~33 h, em 3 janelas (J1 07/11 22:25 BRT; J2 08/11 04:32–04:50 BRT;
  J3 09/11 07:36–07:37 BRT); nenhum snapshot descreve J3. [HW, metadados]
"""


def package_versions():
    out = {}
    from importlib.metadata import version, PackageNotFoundError
    for p in ('numpy', 'scipy', 'pandas', 'matplotlib', 'qiskit', 'qiskit-aer', 'qiskit-ibm-runtime'):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def repo_modules_hashes():
    out = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, '__file__', None)
        if not f:
            continue
        try:
            rel = relpath(f)
        except ValueError:
            continue
        if rel.endswith('.py'):
            out[rel] = sha256_file(C.REPO / rel)
    return out


INPUT_FILES = (list(SNAPSHOT_FILES.values()) + list(C.CAMPAIGN_CIRCUITS.values()) +
               [f"{j['folder']}/{n}" for j in JOBS for n in ('job.json', 'runtime_metrics.json')] +
               ['ibm_quantum/runs/replication_coupled/round1_suppressed/backend_properties.json',
                'ibm_quantum/runs/replication_coupled/round2_suppressed/backend_properties.json',
                'ibm_quantum/runs/replication_coupled/plan.json', 'ibm_quantum/runs/pilot/plan.json',
                'uav_channel_reconfiguration/results/ibm_pilot4/plan.json',
                'effectiveness_study/results/hardware/plan.json',
                'effectiveness_study/results/hardware/round1/order.json', V2_CSV])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--smoke', action='store_true', help='execução rápida em results/maps/smoke')
    ap.add_argument('--only', default='', help='lista de figuras, ex.: A,B,H')
    ap.add_argument('--out', default=None)
    ap.add_argument('--dpi', type=int, default=None)
    ap.add_argument('--include-v3', action='store_true', help='acrescenta estratégias de results/v3/ em F')
    ap.add_argument('--prereg', action='store_true', help='grava preregistration.json e sai')
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else (OUT_DEFAULT / 'smoke' if args.smoke else OUT_DEFAULT)
    out.mkdir(parents=True, exist_ok=True)
    if args.prereg:
        p = OUT_DEFAULT / 'preregistration.json'
        if p.exists():
            print('preregistration.json já existe; não sobrescrevo:', p)
            return 0
        OUT_DEFAULT.mkdir(parents=True, exist_ok=True)
        body = dict(PREREG, written_utc=datetime.now(timezone.utc).isoformat(),
                    script_sha256=sha256_file(Path(__file__)))
        p.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding='utf-8')
        print('gravado', p)
        return 0
    full = not args.smoke and not args.only
    prereg_path = OUT_DEFAULT / 'preregistration.json'
    if full and not prereg_path.exists():
        print('ERRO: execute "maps.py --prereg" antes da execução completa.')
        return 2
    dpi = args.dpi or (150 if args.smoke else 300)
    only = {x.strip().upper() for x in args.only.split(',') if x.strip()} or set('ABCDEFGH')
    if args.smoke and not args.only:
        only = set('ABCDEFGH')
    plt.rcParams.update(RC)
    started = datetime.now(timezone.utc)
    t_start = time.time()
    written, ctx = [], {}

    def log(msg):
        print(msg, flush=True)
    cals = load_snapshots()
    states, of_state = calibration_states(cals)
    jobs = load_jobs(cals, of_state)
    log(f'estados de calibração: {[(s["name"], s["members"]) for s in states]}')
    steps = [('A', lambda: figure_A(cals, out, dpi, written, ctx)),
             ('B', lambda: figure_B(cals, out, dpi, written, ctx)),
             ('C', lambda: figure_C(cals, out, dpi, written, ctx)),
             ('D', lambda: figure_D(cals, out, dpi, written, ctx)),
             ('E', lambda: figure_E(cals, out, dpi, written, ctx, jobs)),
             ('F', lambda: figure_F(cals, out, dpi, written, ctx, args.smoke, args.include_v3, log)),
             ('G', lambda: figure_G(cals, out, dpi, written, ctx, states, of_state)),
             ('H', lambda: figure_H(cals, out, dpi, written, ctx, jobs, states, of_state))]
    for key, fn in steps:
        if key in only:
            t = time.time()
            fn()
            log(f'figura {key}: {time.time() - t:.1f} s')
    hyp = evaluate_hypotheses(ctx, cals, states)
    for h in hyp:
        log(f"  {h['id']}: {h['resultado']} — {h['valor'][:160]}")
    if full or args.smoke:
        (out / 'hypotheses_results.json').write_text(json.dumps(hyp, ensure_ascii=False, indent=2), encoding='utf-8')
        written.append(out / 'hypotheses_results.json')
        (out / 'CAPTIONS_pt.md').write_text(CAPTIONS, encoding='utf-8')
        written.append(out / 'CAPTIONS_pt.md')
        ctx_path = out / 'summary.json'
        ctx_path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        written.append(ctx_path)
    ended = datetime.now(timezone.utc)
    manifest = dict(
        script='nisq_analysis/maps.py', script_sha256=sha256_file(Path(__file__)),
        imported_repo_modules_sha256=repo_modules_hashes(), args=vars(args),
        seeds=dict(bootstrap=BOOT_SEED, recompile_seed_transpiler='9600000 (+0..7 em S2), como em transpilation_study.py'),
        package_versions=package_versions(), python=sys.version, platform=platform.platform(),
        host_cpu_count=os.cpu_count(), workers=1, start_utc=started.isoformat(), end_utc=ended.isoformat(),
        wall_seconds=time.time() - t_start, dpi=dpi, figures_requested=sorted(only),
        preregistration_sha256=sha256_file(prereg_path) if prereg_path.exists() else None,
        calibration_states=[dict(name=s['name'], members=s['members'], fingerprint=s['fingerprint']) for s in states],
        inputs_sha256={f: sha256_file(C.REPO / f) for f in sorted(set(INPUT_FILES))},
        outputs_sha256={relpath(p): sha256_file(p) for p in sorted(set(written)) if Path(p).exists()},
        notes='SVG/PDF sem data (metadata Date/CreationDate=None) e svg.hashsalt fixo: saídas determinísticas.')
    mname = 'manifest.json' if (full or args.smoke) else f"manifest_only_{''.join(sorted(only))}.json"
    (out / mname).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    log(f'manifesto: {out / mname} ({len(written)} arquivos; {time.time() - t_start:.0f} s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
