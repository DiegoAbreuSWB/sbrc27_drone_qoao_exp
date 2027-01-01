"""Reproducible local pilot. Does not submit any IBM jobs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import time
from datetime import datetime,timezone
from pathlib import Path
from models import (base,generate,solve_exact,pressure_metrics,coupled_instance,
                    solve_binary,exhaustive_binary,ROOT)


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def public(result):
    return {k:v for k,v in result.items() if k not in ['assignment','bits','message']}


def article_validation(out,seeds):
    rows=[]
    for i,cfg in enumerate(base.CONFIGS):
        print('Article flow/MILP:',cfg['name'],flush=True)
        for offset in range(seeds):
            seed=50000+i*10000+offset
            tasks=base.generate_instance(cfg,seed)
            feasible,costs=base.build_costs(tasks,cfg)
            flow=solve_exact(tasks,feasible,costs,cfg,'flow')
            mip=solve_exact(tasks,feasible,costs,cfg,'milp')
            agree=flow['status']==mip['status']=='OPTIMAL' and abs(flow['cost']-mip['cost'])<1e-6
            if not agree:raise AssertionError(f'Flow/MILP disagreement: {cfg["name"]} {seed}')
            rows.append({'scenario':cfg['name'],'seed':seed,'tasks':cfg['tasks'],'agree':agree,
                         **{f'flow_{k}':v for k,v in public(flow).items()},
                         **{f'milp_{k}':v for k,v in public(mip).items()}})
        write_csv(out/'article_flow_validation.csv',rows)
    return rows


def benchmark(out,sizes,seeds,timeout):
    rows=[]
    for n in sizes:
        for family in ['unit','duration','demand','joint']:
            for level in ['low','medium','high']:
                print(f'Difficulty: n={n} {family} {level}',flush=True)
                for offset in range(seeds):
                    seed=3000000+n*100+offset
                    tasks,feasible,costs,cfg=generate(n,family,level,seed)
                    identity={'tasks':n,'family':family,'contention':level,'seed':seed,
                              **pressure_metrics(tasks,feasible,costs,cfg)}
                    exact=solve_exact(tasks,feasible,costs,cfg,'milp',timeout)
                    rows.append(dict(identity,method='MILP',**public(exact)))
                    if family=='unit':
                        flow=solve_exact(tasks,feasible,costs,cfg,'flow',timeout)
                        if exact['status']=='OPTIMAL' and abs(flow['cost']-exact['cost'])>1e-6:
                            raise AssertionError('Pilot flow/MILP disagreement')
                        rows.append(dict(identity,method='Flow LP',**public(flow)))
                    greedy={}
                    for fn in [base.greedy_arrival,base.greedy_cost,base.edf,base.priority_aware]:
                        t=time.perf_counter();assignment,result=fn(tasks,feasible,costs,cfg)
                        greedy[result['method']]=(assignment,result)
                        rows.append(heuristic_row(identity,result,time.perf_counter()-t,exact))
                    initial=min(greedy.values(),key=lambda v:v[1]['total_cost'])[0]
                    t=time.perf_counter()
                    _,result=base.local_search(tasks,feasible,costs,cfg,initial)
                    rows.append(heuristic_row(identity,result,time.perf_counter()-t,exact))
                    for name,fn,offset_seed in [('SA',base.neighbor,20000),
                                                ('Feasible annealing',base.feasible_biased_neighbor,10000)]:
                        t=time.perf_counter()
                        _,result=base.simulated_annealing(tasks,feasible,costs,cfg,initial,seed+offset_seed,
                            cfg['iterations'],cfg['restarts'],name,neighbor_fn=fn)
                        rows.append(heuristic_row(identity,result,time.perf_counter()-t,exact,
                                                  cfg['iterations']*cfg['restarts']))
                write_csv(out/'difficulty_details.csv',rows)
    return rows


def heuristic_row(identity,result,elapsed,exact,evaluations=None):
    feasible=result['local_overflow']==result['edge_overflow']==0
    certified=(100*(result['total_cost']-exact['cost'])/max(abs(exact['cost']),1e-12)
               if feasible and exact['status']=='OPTIMAL' else None)
    return dict(identity,method=result['method'],status='FEASIBLE' if feasible else 'INFEASIBLE',
                cost=result['total_cost'],runtime_s=elapsed,feasible=feasible,
                gap_to_optimum_pct=certified,deadline_success=result['deadline_success_rate'],
                evaluations=evaluations)


def coupled(out,seeds,timeout):
    folder=out/'coupled_models';folder.mkdir()
    rows=[]
    for n in [8,12,16,24,32,64]:
        print('Coupled binary models:',n,flush=True)
        for offset in range(seeds):
            payload,ctx=coupled_instance(n,4000000+n*100+offset)
            exact=solve_binary(payload,ctx,timeout)
            enumeration=None
            if n<=16:
                enumeration,_=exhaustive_binary(payload)
                if exact['status']!='OPTIMAL' or abs(enumeration-exact['cost'])>1e-6:
                    raise AssertionError('Direct QUBO enumeration differs from restricted MILP')
            payload['exact']=public(exact)
            save(folder/f'{payload["name"]}.json',payload)
            baseline_cost=sum(ctx[2][(i,*opts[0])]['objective'] for i,opts in enumerate(payload['options']))
            rows.append({'qubits':n,'seed':payload['seed'],'model_version':payload['model_version'],
                         'baseline_cost':baseline_cost,
                         'improvement_vs_baseline_pct':100*(baseline_cost-exact['cost'])/max(abs(baseline_cost),1e-12)
                         if exact['cost'] is not None else None,
                         'interaction_edges':payload['interaction_edges'],
                         'largest_component':payload['largest_component'],
                         'component_sizes':json.dumps(payload['component_sizes']),
                         'enumeration_cost':enumeration,**public(exact)})
        write_csv(out/'coupled_details.csv',rows)
    return rows


def scaling(out,seeds):
    rows=[]
    for n in [100,500,1000]:
        print('Unit flow scaling:',n,flush=True)
        for offset in range(seeds):
            seed=5000000+n*100+offset
            tasks,f,c,cfg=generate(n,'unit','high',seed)
            result=solve_exact(tasks,f,c,cfg,'flow',30.)
            rows.append(dict(tasks=n,seed=seed,**public(result)))
        write_csv(out/'flow_scaling.csv',rows)
    return rows


def report(out,article,details,binary,scale,timeout):
    mip=[r for r in details if r['method']=='MILP']
    groups={}
    for r in mip:groups.setdefault((r['family'],r['tasks']),[]).append(r)
    table=[]
    for (family,n),g in groups.items():
        table.append(f'| {family} | {n} | {sum(r["status"]=="OPTIMAL" for r in g)}/{len(g)} | '
                     f'{statistics.median(r["runtime_s"] for r in g):.4f} | {max(r["runtime_s"] for r in g):.4f} |')
    graph=[]
    for n in sorted(set(r['qubits'] for r in binary)):
        g=[r for r in binary if r['qubits']==n]
        graph.append(f'| {n} | '+', '.join(str(r['largest_component']) for r in g)+
                     f' | {max(r["runtime_s"] for r in g):.4f} |')
    text=f'''# Estudo inicial de complexidade e recursos quanticos

## Resultado verificado

Fluxo de custo minimo e MILP concordaram em **{sum(r['agree'] for r in article)}/{len(article)}**
instancias da bateria principal. O fluxo foi resolvido como LP de rede esparso, com
verificacao explicita de integralidade e viabilidade, sem arredondar uma relaxacao geral.
Isso vale para demanda e duracao unitarias, capacidades inteiras e custos aditivos.
Nao implica que as versoes heterogeneas tenham a mesma estrutura.

## Campanha de dificuldade

Foram resolvidas {len(mip)} instancias distintas. Limite por MILP: {timeout} segundos;
gap solicitado: zero. Tempo inclui construcao esparsa e otimizacao. Sao tempos locais,
na mesma maquina, sem isolamento de carga: nao comparar diretamente a tempos antigos.

| Familia | Tarefas | Otimos certificados | Mediana (s) | Maximo (s) |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

`unit`: demanda/duracao 1; `duration`: duracoes 1-3; `demand`: demandas 1-2;
`joint`: ambas. Em cada tamanho e semente a identidade das tarefas e compartilhada
entre niveis de contencao; capacidades por celula 8/4/2. Horizonte: 8 slots;
2 edges. Nuvem sem limite garante uma alternativa de capacidade viavel. Prazos sao
penalidades, nao restricoes duras. Sao geradores sinteticos novos, nao traces reais.

As heuristicas usam os mesmos movimentos do artigo e, nos dois recozimentos,
250 iteracoes x 2 reinicios. Tempos incluem a verificacao de capacidade; o mesmo
numero de iteracoes nao e igualdade de tempo. A inicializacao usa a melhor de quatro
gulosas; o custo dessa selecao esta nas linhas das gulosas, nao nos tempos dos recozimentos.
Nao somar esses tempos como se fossem execucoes independentes de ponta a ponta.

## Modelos binarios com interacoes reais

Uma variavel por tarefa escolhe entre duas alternativas reais de destino/inicio.
Contam-se todos os slots ocupados, com capacidade e demanda unitarias. A penalidade
por cada par simultaneo em uma celula e expandida exatamente em termos lineares e
quadraticos. Nao foram adicionados acoplamentos aleatorios. A penalidade supera a
variacao total dos custos e o baseline viavel esta no espaco de busca: o minimo global
do QUBO e viavel. Para cargas maiores que dois, esta penalidade por pares difere
numericamente da penalidade de overflow quadratico do artigo, embora preserve os
otimos viaveis sob o limite escolhido. E um novo modelo restrito, nao o QUBO completo.

Os modelos ate 16 bits foram conferidos por enumeracao direta contra MILP.
Os demais possuem apenas a certificacao do MILP quando `status=OPTIMAL`.

| Qubits de decisao | Maior componente por semente | Maximo MILP (s) |
|---:|---|---:|
{chr(10).join(graph)}

Componentes pequenos permitem decomposicao. Conectividade e densidade nao provam
dificuldade classica. Mesmo modelos conectados precisam enfrentar baselines fortes.
Os JSON em `coupled_models/` preservam coeficientes, alternativas, sementes e otimos.

## Escala da familia facil

{len(scale)} instancias adicionais, com 100/500/1000 tarefas, foram executadas por fluxo.
Otimos certificados: {sum(r['status']=='OPTIMAL' for r in scale)}/{len(scale)}.
Maior tempo total observado: {max(r['runtime_s'] for r in scale):.4f} segundos.

## O que se pode concluir

Otimos MILP certificados no piloto: {sum(r['status']=='OPTIMAL' for r in mip)}/{len(mip)}.
Nao encontrar dificuldade neste recorte nao prova facilidade para toda a familia;
um timeout tambem nao prova intratabilidade para todos os algoritmos classicos.
Nao foi estimado um numero de qubits para vantagem quantica e nao foi extrapolado
um ponto de cruzamento sem dados. A contagem de qubits abaixo e um recurso da
codificacao, nao uma previsao de vantagem.

Proxima campanha: ampliar tamanhos, pressionar janelas temporais e recursos,
incluir CP-SAT/solvers especializados, medir curvas de qualidade versus tempo e
usar os modelos acoplados em simulacao e depois em QPU. Nao selecionar instancias
com base em bom desempenho QAOA. Separar encontrar boa solucao de provar otimalidade.

Nenhum novo job IBM foi enviado por este estudo.
'''
    (out/'RELATORIO.md').write_text(text,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results'/'pilot')
    p.add_argument('--article-seeds',type=int,default=50)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--sizes',type=int,nargs='+',default=[8,24,64])
    p.add_argument('--time-limit',type=float,default=5.)
    a=p.parse_args()
    if min(a.sizes)<2 or a.seeds<1 or not 1<=a.article_seeds<=50 or a.time_limit<=0:
        p.error('Invalid sizes, seeds or time limit.')
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/'manifest.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'arguments':vars(a),'platform':platform.platform(),'processor':platform.processor(),
        'versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy']},
        'source_sha256':{str(f.relative_to(ROOT.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in [ROOT/'models.py',Path(__file__),ROOT.parent/'ibm_quantum/article_model/run_article_extended_experiments.py']}})
    article=article_validation(a.out,a.article_seeds)
    details=benchmark(a.out,a.sizes,a.seeds,a.time_limit)
    binary=coupled(a.out,a.seeds,a.time_limit)
    scale=scaling(a.out,a.seeds)
    report(a.out,article,details,binary,scale,a.time_limit)
    print('Finished:',a.out/'RELATORIO.md',flush=True)


if __name__=='__main__':main()
