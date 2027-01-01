"""Analyze measured traces and physical-QPU results without extrapolated speedups."""
from pathlib import Path
import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import ROOT
from run_study import write_csv


def read(path):
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))


def metric(rows,key):return [float(r[key]) for r in rows if r.get(key) not in ['',None]]


def analyze(allow_partial=False):
    out=ROOT/'results/extended';hardware=ROOT.parent/'ibm_quantum/runs/replication_coupled'
    summary=read(out/'solver_summary.csv');curves=read(out/'anytime_curves.csv')
    jobs=list(hardware.glob('round*_*/*results.csv'))
    if not allow_partial and (len(summary)!=48 or len(jobs)!=4 or not (out/'hardware_instance_classical.csv').exists()):
        raise ValueError('Campaign incomplete. Use --allow-partial only for draft analysis.')
    figures=out/'figures';figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.bbox':'tight','figure.dpi':150})
    colors={'HiGHS':'#1565c0','CP-SAT':'#d55e00','Density-GRASP':'#008060'}
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for solver,color in colors.items():
        x=[];med=[];reached=[]
        for budget in [.1,1,5,30,60]:
            g=[r for r in curves if r['solver']==solver and abs(float(r['budget_s'])-budget)<1e-8]
            gaps=metric(g,'certified_gap_pct')
            if not g:continue
            x.append(budget);med.append(max(statistics.median(gaps),1e-3) if gaps else np.nan)
            reached.append(100*sum(v<=1+1e-7 for v in gaps)/len(g))
        axes[0].plot(x,med,'o-',color=color,label=solver)
        axes[1].plot(x,reached,'o-',color=color,label=solver)
    for ax in axes:
        ax.set_xscale('log');ax.set_xlabel('End-to-end budget (s)');ax.grid(alpha=.2)
    axes[0].set_yscale('log');axes[0].set_ylabel('Median certified gap (%) [floor 0.001]')
    axes[0].axhline(1,color='gray',ls='--',lw=1);axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Instances certified within 1% (%)');axes[1].set_ylim(-2,102)
    fig.savefig(figures/'classical_anytime.png');fig.savefig(figures/'classical_anytime.svg');plt.close(fig)
    hardware_rows=[];job_metrics=[];timings=[]
    for path in sorted(jobs):
        rows=read(path)
        if any(r['kind']=='coupled_v2' and 'p_feasible_within_1pct' not in r for r in rows):
            # Derived quality metric from frozen plans and archived raw counts;
            # never alters selection, circuits, angles, or the original counts.
            sys.path.insert(0,str(ROOT.parent/'ibm_quantum'))
            from campaign import measure
            plan=json.loads((hardware/'plan.json').read_text())
            for i,r in enumerate(rows):
                if r['kind']!='coupled_v2':continue
                counts=json.loads((path.parent/f'counts_{i:03d}.json').read_text())
                total=sum(counts.values())
                derived=measure(plan[i],{k:v/total for k,v in counts.items()})
                r['p_feasible_within_1pct']=derived['p_feasible_within_1pct']
        hardware_rows.extend(rows)
        p=path.parent/'runtime_metrics.json'
        if p.exists():
            metadata=json.loads(p.read_text());job_metrics.append(metadata)
            timestamps=metadata.get('timestamps',{})
            if timestamps.get('running') and timestamps.get('finished'):
                started=datetime.fromisoformat(timestamps['running'].replace('Z','+00:00'))
                finished=datetime.fromisoformat(timestamps['finished'].replace('Z','+00:00'))
                timings.append({'job':path.parent.name,'started':started,'finished':finished,
                                'qpu_s':float(metadata.get('usage',{}).get('quantum_seconds',0))})
    if hardware_rows:
        write_csv(out/'hardware_all_results.csv',hardware_rows)
        fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
        for ax,kind in zip(axes,['independent_pairs','coupled_v2']):
            for profile,color,marker in [('basic','#1565c0','o'),('suppressed','#d55e00','s')]:
                for round_id in ['1','2']:
                    g=[r for r in hardware_rows if r['kind']==kind and r['profile']==profile and r['round']==round_id]
                    if kind=='independent_pairs':g=[r for r in g if int(r['qubits'])==8]
                    if not g:continue
                    x=[];y=[]
                    for depth in [1,2,3]:
                        vals=metric([r for r in g if int(r['depth'])==depth],'p_optimal')
                        if vals:x.append(depth);y.append(100*statistics.mean(vals))
                    ax.plot(x,y,marker=marker,color=color,ls='-' if round_id=='1' else '--',
                            label=f'{profile}, round {round_id}')
            ax.set_xlabel('QAOA depth');ax.set_ylabel('Optimal-sample probability (%)');ax.set_xticks([1,2,3])
            ax.set_title('8 qubits: '+('independent pairs' if kind=='independent_pairs' else 'coupled models (mean of 3)'))
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=7)
        fig.savefig(figures/'hardware_replications.png');fig.savefig(figures/'hardware_replications.svg');plt.close(fig)
    pairs=[]
    for r in hardware_rows:
        if r['profile']!='basic':continue
        other=next((s for s in hardware_rows if s['profile']=='suppressed' and
                    all(s[k]==r[k] for k in ['id','kind','depth','round'])),None)
        if other:
            pairs.append({k:r[k] for k in ['id','kind','qubits','depth','round']}|
                         {'basic_success':float(r['p_optimal']),'suppressed_success':float(other['p_optimal']),
                          'suppressed_minus_basic_pp':100*(float(other['p_optimal'])-float(r['p_optimal'])),
                          'basic_feasible':float(r['full_schedule_feasible_probability']),
                          'suppressed_feasible':float(other['full_schedule_feasible_probability'])})
    if pairs:write_csv(out/'hardware_profile_differences.csv',pairs)
    lines=['# Campanha ampliada: resultados e limites','',
           ('**RASCUNHO: campanha ainda incompleta.**' if allow_partial else '**Campanha concluida.**'),'',
           '## Comparacao classica por tempo','',
           '16 instancias sinteticas predefinidas: oito de empacotamento (32/128/256/512',
           'tarefas, duas sementes) e oito temporais (32/128 tarefas, duracoes ou duracoes',
           'e demandas heterogeneas, dois niveis de contencao). Uma thread por solver.',
           'As curvas sao extraidas de uma unica execucao de ate 60 s, incluindo warm start,',
           'construcao do modelo e callbacks. Imports e geracao da entrada ficam fora.',
           'O computador nao teve isolamento formal de carga. A heuristica termina em',
           '100 reinicios ou 60 s e conserva sua melhor solucao nos pontos posteriores.','',
           '| Metodo | Instancias | Certificou <=1% em 1 s | Certificou <=1% em 60 s | Otimo certificado ao terminar |',
           '|---|---:|---:|---:|---:|']
    for solver in colors:
        g=[r for r in summary if r['solver']==solver]
        one=sum(r['first_certified_1pct_within_1s']=='True' for r in g)
        final=sum(r['first_certified_1pct_s'] not in ['',None] and float(r['first_certified_1pct_s'])<=60 for r in g)
        optimum=sum(abs(float(r['final_cost'])-float(r['final_bound']))<1e-5 for r in g)
        lines.append(f'| {solver} | {len(g)} | {one}/{len(g)} | {final}/{len(g)} | {optimum}/{len(g)} |')
    lines+=['','O gap certificado e (incumbente - limite inferior)/|incumbente|.',
            'Nao utiliza um otimo futuro para atribuir certificacao a um instante passado.',
            'O campo separado `gap_to_shared_final_bound_pct` usa conhecimento posterior',
            'e nao deve ser confundido com certificacao disponivel online.','',
            'Qualidade das solucoes disponiveis, avaliada retrospectivamente com o',
            'melhor limite inferior certificado ao fim da campanha:','',
            '| Metodo | Qualidade <=1% em 1 s | Qualidade <=1% em 60 s |',
            '|---|---:|---:|']
    for solver in colors:
        counts=[]
        for b in [1,60]:
            g=[r for r in curves if r['solver']==solver and abs(float(r['budget_s'])-b)<1e-7]
            good=sum(r.get('gap_to_shared_final_bound_pct') not in ['',None] and
                     float(r['gap_to_shared_final_bound_pct'])<=1.+1e-7 for r in g)
            counts.append(f'{good}/{len(g)}')
        lines.append(f'| {solver} | {counts[0]} | {counts[1]} |')
    lines+=['','Essa segunda tabela usa informacao obtida depois; nao atribui certificacao',
            'retroativamente ao solver. Permite distinguir qualidade da solucao de',
            'tempo para comprovar essa qualidade.','',
            f'![Curvas classicas](<{(figures/"classical_anytime.png").as_posix()}>)','',
            '## Hardware fisico: repeticao e controle de ruido','',
            f'Jobs coletados: {len(jobs)}/4. Cada job: 21 circuitos e 2048 shots por circuito.',
            'Incluem os 12 circuitos originais e nove circuitos acoplados (tres instancias',
            'de oito qubits em p=1/2/3). Parametros e compilacao ISA sao os mesmos nos',
            'perfis. Basic: DD/twirling desligados. Suppressed: DD e gate twirling ligados,',
            '32 randomizacoes x 64 shots. A ordem dos perfis e invertida na segunda rodada.',
            'As submisssoes da segunda rodada so ocorrem pelo menos dez minutos depois',
            'do termino dos dois jobs da primeira. A separacao real aparece nos timestamps.','',
            '| Modelo | p | Basico: sucesso medio | Com controle: sucesso medio | Diferenca media (pp) |',
            '|---|---:|---:|---:|---:|']
    for kind in ['independent_pairs','coupled_v2']:
        for depth in [1,2,3]:
            g=[r for r in pairs if r['kind']==kind and int(r['depth'])==depth and int(r['qubits'])==8]
            if not g:continue
            lines.append(f'| {kind}, 8 qubits | {depth} | {100*statistics.mean(r["basic_success"] for r in g):.3f}% | '
                         f'{100*statistics.mean(r["suppressed_success"] for r in g):.3f}% | '
                         f'{statistics.mean(r["suppressed_minus_basic_pp"] for r in g):+.3f} |')
    qpu=sum(float(m.get('usage',{}).get('quantum_seconds',0)) for m in job_metrics)
    coupled=[r for r in hardware_rows if r['kind']=='coupled_v2']
    if coupled:
        lines+=['','Qualidade e viabilidade nos modelos acoplados (medias descritivas):','',
                '| Perfil | p | Viabilidade | Solucao viavel a <=1% do otimo conhecido |',
                '|---|---:|---:|---:|']
        for profile in ['basic','suppressed']:
            for depth in [1,2,3]:
                g=[r for r in coupled if r['profile']==profile and int(r['depth'])==depth]
                if g:
                    near=metric(g,'p_feasible_within_1pct')
                    text=f'{100*statistics.mean(near):.3f}%' if near else 'not recorded'
                    lines.append(f'| {profile} | {depth} | {100*statistics.mean(metric(g,"full_schedule_feasible_probability")):.3f}% | {text} |')
        lines+=['','A qualidade de 1% usa o otimo classico previamente conhecido deste',
                'subproblema; nao e uma certificacao autonoma produzida pela QPU.',
                'Ela distingue qualidade de amostra de prova de otimalidade.','']
    lines+=['',f'Uso acumulado de QPU informado pela IBM nos jobs coletados: {qpu:.3f} segundos.',
            'Diferencas de perfil sao descritivas. Dois jobs/rodadas nao isolam deriva',
            'temporal nem permitem atribuir uma diferenca exclusivamente a DD ou twirling.',
            'Como ambos sao ativados juntos, este desenho estima o efeito do pacote de',
            'controle, nao de cada tecnica isoladamente. Wilson por shots nao captura',
            'correlacoes entre randomizacoes ou variacao entre dias.','']
    if timings:
        lines+=['Horarios reais em America/Sao_Paulo:','',
                '| Job | Inicio | Fim | Uso QPU (s) |','|---|---|---|---:|']
        for r in timings:
            start=r['started'].astimezone(ZoneInfo('America/Sao_Paulo')).strftime('%Y-%m-%d %H:%M:%S')
            finish=r['finished'].astimezone(ZoneInfo('America/Sao_Paulo')).strftime('%Y-%m-%d %H:%M:%S')
            lines.append(f'| {r["job"]} | {start} | {finish} | {r["qpu_s"]:.3f} |')
        first=[r['finished'] for r in timings if r['job'].startswith('round1')]
        second=[r['started'] for r in timings if r['job'].startswith('round2')]
        if len(first)==2 and len(second)==2:
            separation=(min(second)-max(first)).total_seconds()
            if separation<599:raise AssertionError('Round separation violated.')
            lines+=['',f'Separacao observada entre rodadas: {separation/60:.2f} minutos.','']
    if hardware_rows:lines+=[f'![Repeticoes no hardware](<{(figures/"hardware_replications.png").as_posix()}>)','']
    if (out/'hardware_instance_classical.csv').exists():
        small=read(out/'hardware_instance_classical.csv')
        lines+=['## Mesmas instancias acopladas: baseline classico','',
                '| Instancia | Solver | Custo | Tempo total (s) |', '|---|---|---:|---:|']
        for r in small:lines.append(f'| {r["instance"]} | {r["solver"]} | {float(r["cost"]):.3f} | {float(r["runtime_s"]):.5f} |')
    lines+=['','## Interpretacao e limites','',
            'Estas instancias pequenas permitem otimizacao classica exata. Obter sucesso',
            'acima de amostragem uniforme na QPU nao estabelece vantagem sobre esses',
            'baselines. Os tempos QPU sao fornecidos por job, nao por circuito: nao foram',
            'divididos artificialmente pelo numero de circuitos para alegar speedup.',
            'O treinamento local medido dos modelos acoplados permanece nos resultados',
            'ideais; a preparacao ideal usa enumeracao e nao escala para modelos grandes.',
            'Alguns tempos de preparacao do piloto original nao foram medidos. Portanto,',
            'nao existe aqui um benchmark quantico completo de ponta a ponta para declarar',
            'vantagem. A comparacao operacional deve incluir todos esses custos.','',
            'Nao foi ajustado ponto de cruzamento nem numero de qubits para vantagem.',
            'O resultado suportado e validacao fisica, repetibilidade descritiva e',
            'mapeamento empirico da dificuldade de encontrar versus certificar solucoes.','',
            '## Reproducao','',
            '- `extended_campaign.py`: protocolo e traces classicos.',
            '- `anytime_solvers.py`: HiGHS, CP-SAT e GRASP com densidade/trocas.',
            '- `../../..//ibm_quantum/campaign.py`: preparacao, submissao e coleta da QPU.',
            '- `protocol.json` e manifesto da QPU: sementes, versoes e hashes.',
            '- `anytime_curves.csv`: curvas em 0,1/1/5/30/60 s.',
            '- `hardware_all_results.csv`: contagens resumidas, ideal e uniforme.',
            '- Arquivos brutos e propriedades dos backends ficam nas pastas dos jobs.','']
    (out/'RELATORIO_FINAL.md').write_text('\n'.join(lines),encoding='utf-8')
    print(out/'RELATORIO_FINAL.md')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-partial',action='store_true')
    analyze(p.parse_args().allow_partial)
