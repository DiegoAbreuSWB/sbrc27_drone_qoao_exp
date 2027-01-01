"""Summarize a collected job offline; no IBM requests."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path(__file__).resolve().parent/'runs/pilot')
    folder=p.parse_args().run
    with (folder/'results.csv').open() as f:rows=list(csv.DictReader(f))
    info=json.loads((folder/'job.json').read_text())
    metrics=json.loads((folder/'runtime_metrics.json').read_text())
    stamps=metrics['timestamps']
    def dt(k):return datetime.fromisoformat(stamps[k].replace('Z','+00:00'))
    queue=(dt('running')-dt('created')).total_seconds()
    wall=(dt('finished')-dt('running')).total_seconds()
    qpu=metrics.get('usage',{}).get('quantum_seconds')
    lines=['# Piloto em hardware IBM Quantum','',
       f'Dispositivo fisico: **{info["backend"]}**. Job: `{info["job_id"]}`.',
       f'Circuitos: {len(rows)}; shots totais: {sum(int(r["shots"]) for r in rows)}.',
       f'Uso de QPU informado pela IBM: **{qpu} segundos**.',
       f'Tempo entre inicio e termino do job: {wall:.2f} s. Espera antes do inicio: {queue/60:.2f} min.',
       'Essas medidas sao distintas e nao incluem o treinamento local dos angulos.','',
       '| Qubits | p | Sucesso hardware | IC 95% por shots | Ideal | Uniforme |',
       '|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        pct=lambda k:100*float(r[k])
        lines.append(f'| {r["qubits"]} | {r["depth"]} | {pct("p_optimal"):.2f}% | '
                     f'[{pct("p_optimal_ci95_low"):.2f}%, {pct("p_optimal_ci95_high"):.2f}%] | '
                     f'{pct("ideal_p_optimal"):.2f}% | {pct("uniform_p_optimal"):.2f}% |')
    lines+=['','## Interpretacao','',
       'Uma instancia por tamanho e uma repeticao por circuito. Os intervalos Wilson',
       'medem incerteza binomial dos shots; nao variabilidade entre dias, instancias',
       'ou dispositivos. Angulos foram otimizados idealmente e congelados antes do envio.',
       'A tabela permite comparar profundidades nesta amostra; nao isola causas de',
       'diferencas entre hardware e ideal nem estabelece significancia em populacoes.',
       'Os conflitos compactos deste piloto sao pares independentes. A solucao exata',
       'classica e simples. Resultado melhor que uniforme nao demonstra vantagem',
       'quantica sobre um solver classico especializado. Nenhum novo job e enviado',
       'por este programa. Contagens, circuitos QPY, propriedades do backend, layouts',
       'e metricas permanecem na pasta do job para reproducao.','']
    (folder/'RELATORIO_HARDWARE.md').write_text('\n'.join(lines),encoding='utf-8')
    print(folder/'RELATORIO_HARDWARE.md')


if __name__=='__main__':main()
