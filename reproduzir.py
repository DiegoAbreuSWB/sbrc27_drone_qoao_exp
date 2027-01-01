"""Ponto de entrada único do artefato. Não acessa a IBM nem a rede.

    python reproduzir.py teste-minimo   # núcleo do QAOA + conferência dos números do artigo
    python reproduzir.py testes         # todas as suítes de teste
    python reproduzir.py analises       # refaz as análises a partir dos dados brutos versionados
    python reproduzir.py figuras        # refaz as quatro figuras do artigo
    python reproduzir.py verificar      # compara os resultados em disco com os números do artigo
    python reproduzir.py tudo           # testes, analises, figuras e verificar

Opção: --jobs N (processos simultâneos; padrão 4). A saída de cada etapa fica em logs/reproducao/.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'logs' / 'reproducao'

# nome: (pasta de trabalho, argumentos do Python)
TESTES = {
    'qaoa_core': ('.', ['-m', 'unittest', 'tests/test_qaoa_core.py']),
    'representacao': ('.', ['-m', 'unittest', 'tests/test_representation.py']),
    'benchmark_classico': ('.', ['-m', 'unittest', 'tests/test_classical_benchmark.py']),
    'rede_de_swap': ('.', ['-m', 'unittest', 'tests/test_swapnet.py']),
    'exp01': ('.', ['exp01_temporal/test_exp01.py']),
    'exp03': ('.', ['exp03_offloading/tests/test_exp03.py']),
    'canais': ('uav_channel_reconfiguration', ['-m', 'unittest', 'test_model']),
    'efetividade': ('effectiveness_study', ['-m', 'unittest', 'test_effectiveness']),
    'complexidade': ('complexity_study', ['-m', 'unittest', 'test_models']),
    'anytime': ('complexity_study', ['-m', 'unittest', 'test_anytime']),
    'ibm_campanha': ('ibm_quantum', ['-m', 'unittest', 'test_campaign']),
    'ibm_local': ('ibm_quantum', ['-m', 'unittest', 'test_local']),
}
ANALISES = {
    'C1_representacao': ('representation_study', ['analyze_representation.py']),
    'C1_exp03': ('.', ['exp03_offloading/run_local.py', '--profile', 'standard', '--analyze-only']),
    'C3_hardware_D1': ('.', ['exp02_ibm/analyze.py', '--tag', 'D1']),
    'C3_simulacao': ('nisq_analysis', ['analyze_c3.py']),
    'referencias_classicas': ('classical_benchmark', ['analyze.py', '--mode', 'full']),
    'baselines_quanticos': ('.', ['experiments/quantum_baselines/run_baselines.py', '--full', '--analyze-only']),
}
FIGURAS = {'figuras': ('.', ['figuras_artigo/make_figures.py', 'c2_exp01', 'escala', 'mapa', 'c3_hw'])}


def executar(etapas, jobs):
    """Executa as etapas em paralelo; devolve True se todas terminarem com código 0."""
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8='1')
    # Uma thread por processo: a compilação do Qiskit só é reprodutível assim (logs/rayon_determinism.txt).
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        env[k] = '1'

    def uma(item):
        nome, (pasta, args) = item
        t = time.time()
        log = LOGS / f'{nome}.log'
        with open(log, 'w', encoding='utf-8') as f:
            rc = subprocess.run([sys.executable, *args], cwd=ROOT / pasta, env=env, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        print(f'[{"OK" if rc == 0 else "FALHA"}] {nome} ({time.time() - t:.0f} s)'
              + ('' if rc == 0 else f' -> veja {log}'), flush=True)
        return rc == 0

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return all(list(pool.map(uma, etapas.items())))


def linha(caminho, **filtro):
    """Primeira linha do CSV em que todas as colunas do filtro têm o valor pedido."""
    with open(ROOT / caminho, encoding='utf-8', errors='replace', newline='') as f:
        for r in csv.DictReader(f):
            if all(r[k] == v for k, v in filtro.items()):
                return r
    raise KeyError(f'{caminho}: {filtro}')


def verificar():
    """Compara cada número com o valor impresso no artigo, com tolerância de arredondamento."""
    rep = 'representation_study/results/full/analysis/h1_h2_tests.csv'
    exp01 = 'exp01_temporal/results/standard/analysis/statistics/noninferiority.csv'
    d1 = 'exp02_ibm/runs/D1/analysis/tests.csv'
    c3 = 'nisq_analysis/results/v3/c3_selector_summary.csv'
    escala = 'nisq_analysis/results/v3/resource_scaling_v3.csv'
    classico = 'classical_benchmark/results/full/analysis/offloading_global_summary.csv'
    gaps = json.loads((ROOT / 'exp03_offloading/results/standard/analysis/statistics/summary.json')
                      .read_text(encoding='utf-8'))['key_gaps']
    h1 = linha(rep, test='H1')
    itens = [  # (reivindicação, descrição, obtido, artigo, tolerância)
        ('#1', 'gap (%) LP k=3', h1['mean_a'], 0.84, 0.005),
        ('#1', 'gap (%) guloso ciente de prioridade', h1['mean_b'], 34.4, 0.05),
        ('#1', 'gap (%) LNS base, oráculo exato', gaps['all-ext:exact_base']['mean'], 12.7, 0.05),
        ('#1', 'gap (%) LNS sobreposto, oráculo exato', gaps['all-ext:exact_d']['mean'], 10.8, 0.05),
        ('#1', 'gap (%) TA-QAOA', gaps['all-ext:pipeline']['mean'], 10.6, 0.05),
        ('#1', 'gap (%) SA', gaps['all-ext:SA']['mean'], 7.1, 0.05),
    ]
    for hip, a, b, alvo in [('H_A', 'C_esp_cz', 'A_S0', 0.25), ('H_B', 'C_esp_cz', 'B_default_cz', 0.047),
                            ('H_C', 'Bf_default_frac', 'B_default_cz', 0.036)]:
        r = linha(d1, hypothesis=hip, metric='F', mitigation='raw')
        tol = 0.005 if hip == 'H_A' else 0.0005
        itens.append(('#3', f'ganho de F: {a} - {b}', r['mean_diff'], alvo, tol))
        if hip == 'H_A':
            itens += [('#3', 'F do layout reutilizado', r['mean_b'], 0.62, 0.005),
                      ('#3', 'F do seletor ESP (CZ)', r['mean_a'], 0.87, 0.005)]
    for sel, alvo in [('S0_executed', 0.151), ('qiskit_default_o3', 0.075), ('sel_esp', 0.062)]:
        r = linha(c3, world='unfitted', selector=sel, window='S5', split='test')
        itens.append(('#3', f'TV simulada: {sel}', r['tv'], alvo, 0.0005))
    for est, portas, esp in [('R5_swapnet_cz', 6047, -10.9), ('R2b_noise_aware_v3', 10428, -17.0)]:
        r = linha(escala, links='64', depth_p='1', strategy=est)
        itens += [('#4', f'portas 2q, 64 enlaces, p=1: {est}', r['two_qubit'], portas, 0),
                  ('#4', f'log10 ESP, 64 enlaces, p=1: {est}', r['log10_esp_lambda_1.0'], esp, 0.05)]
    for met, alvo in [('Full MILP (HiGHS)', 0.0), ('Restricted oracle (MILP, 2 alternatives)', 74.0),
                      ('SA 2000x3 from best_greedy', 23.0)]:
        itens.append(('#5', f'gap (%) {met}', linha(classico, method=met)['mean_gap_full_pct'], alvo, 0.05))

    ok = True
    for prob in ('channels', 'offloading'):
        for ans in ('standard', 'warm'):
            r = linha(exp01, problem=prob, ansatz=ans, set='confirmatory_pooled', treatment='ta_qaoa')
            red, pior = 100 * float(r['evals_reduction']), 100 * float(r['ci95_low']) / float(r['mean_control'])
            bom = r['noninferior'] == 'True' and 91.5 <= red <= 95.5 and pior > -10
            ok &= bom
            print(f'[{"OK" if bom else "DIVERGE"}] #2 TA-QAOA {prob}/{ans}: {red:.1f}% menos avaliações '
                  f'(artigo: 92-95%); pior limite do IC {pior:.1f}% (margem: -10%)')
    for reiv, desc, obtido, artigo, tol in itens:
        bom = abs(float(obtido) - artigo) <= tol + 1e-9
        ok &= bom
        print(f'[{"OK" if bom else "DIVERGE"}] {reiv} {desc}: {float(obtido):.4g} (artigo: {artigo:g})')
    print('Todos os números conferem com o artigo.' if ok else 'Há números que divergem do artigo.')
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('etapa', choices=['teste-minimo', 'testes', 'analises', 'figuras', 'verificar', 'tudo'])
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ok = True
    if a.etapa == 'teste-minimo':
        ok &= executar({k: TESTES[k] for k in ('qaoa_core', 'canais')}, a.jobs)
    if a.etapa in ('testes', 'tudo'):
        ok &= executar(TESTES, a.jobs)
    if a.etapa in ('analises', 'tudo'):
        ok &= executar(ANALISES, a.jobs)
    if a.etapa in ('figuras', 'tudo'):
        ok &= executar(FIGURAS, a.jobs)
    if a.etapa in ('teste-minimo', 'verificar', 'tudo'):
        ok &= verificar()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
