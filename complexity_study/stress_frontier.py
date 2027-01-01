"""Demand-driven multiple-knapsack subfamily of the same destination assignment model.

One slot isolates heterogeneous computational demand from temporal complexity.
The instances are synthetic; this is not a physical workload calibration.
"""
import argparse
import json
import time
import statistics
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from models import ROOT,base,solve_exact,matrix_model
from run_study import save,write_csv


def generate_packing(n,seed,ratio,edges=4):
    rng=np.random.default_rng(seed)
    demands=rng.integers(10,101,n)
    cap=max(100,int(np.floor(demands.sum()*ratio/edges)))
    cfg={'name':'packing','slots':1,'edge_count':edges,'edge_capacity':cap,
         'local_capacity':1,'capacity_penalty_scale':100.}
    tasks=[];f={};costs={}
    for i,w in enumerate(demands):
        task=base.Task(i,str(i),i,0,1,1.,'normal',0,i%edges)
        tasks.append(task);f[i]=[]
        cloud=200.
        for e in range(edges):
            # Shared weights, destination-specific benefit; local is dominated.
            saving=float(w*.6+rng.integers(1,50))
            o=(f'edge_{e}',0);f[i].append(o)
            costs[(i,*o)]={'objective':cloud-saving,'duration':1,'compute_demand':int(w),
                           'deadline_ok':True,'completion_slot':1}
        o=('cloud',0);f[i].append(o)
        costs[(i,*o)]={'objective':cloud,'duration':1,'compute_demand':int(w),
                      'deadline_ok':True,'completion_slot':1}
    return tasks,f,costs,cfg


def run(out,sizes,seeds,timeout):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for n in sizes:
        for ratio in [.35,.65]:
            for offset in range(seeds):
                seed=6000000+n*100+offset
                t,f,c,cfg=generate_packing(n,seed,ratio)
                matrix=matrix_model(t,f,c,cfg)
                start=time.perf_counter()
                relaxation=linprog(matrix.objective,A_ub=matrix.resource,b_ub=matrix.capacities,
                    A_eq=matrix.equality,b_eq=np.ones(n),bounds=(0,1),method='highs',
                    options={'time_limit':timeout})
                lp_time=time.perf_counter()-start
                exact=solve_exact(t,f,c,cfg,'milp',timeout)
                start=time.perf_counter()
                _,greedy=base.greedy_cost(t,f,c,cfg)
                greedy_time=time.perf_counter()-start
                row={k:v for k,v in exact.items() if k not in ['assignment','message']}
                row.update(tasks=n,seed=seed,capacity_fraction=ratio,edge_capacity=cfg['edge_capacity'],
                           lp_status=int(relaxation.status),lp_bound=float(relaxation.fun) if relaxation.fun is not None else None,
                           lp_solve_s=lp_time,greedy_cost=greedy['total_cost'],greedy_s=greedy_time,
                           greedy_feasible=greedy['edge_overflow']==greedy['local_overflow']==0)
                rows.append(row);write_csv(out/'packing_details.csv',rows)
                print('Packing',n,ratio,offset,exact['status'],'gap=',exact['gap'],flush=True)
    save(out/'manifest.json',{'sizes':sizes,'seeds':seeds,'milp_time_limit':timeout,
         'edges':4,'slots':1,'demand_range':[10,100], 'capacity_fractions':[.35,.65],
         'note':'Fixed-time certification benchmark, not time to first good solution; scipy HiGHS, no quantum jobs.'})
    lines=['# Fronteira com demandas inteiras maiores','',
           'Subfamilia de um slot, quatro servidores, demandas 10-100 e nuvem sem limite.',
           'Custos sinteticos com beneficios dependentes do destino. Mantem a atribuicao',
           'destino/slot, isolando a dificuldade de empacotar demandas heterogeneas.',
           'Nao representa os custos/demandas originais do artigo nem uma medicao de campo.','',
           '| Tarefas | Otimos certificados | Limites atingidos | Maior gap final (%) |',
           '|---:|---:|---:|---:|']
    for n in sizes:
        g=[r for r in rows if r['tasks']==n]
        gaps=[100*r['gap'] for r in g if r['gap'] is not None]
        lines.append(f'| {n} | {sum(r["status"]=="OPTIMAL" for r in g)}/{len(g)} | '
                     f'{sum(r["status"]=="LIMIT" for r in g)} | {max(gaps,default=0):.5f} |')
    lines+=['',f'Limite configurado: {timeout} segundos por MILP (nao inclui construcao).',
            'O gap final usa o limite dual do MILP e o incumbente. Uma solucao com gap',
            'pequeno ja pode ser boa para operacao mesmo sem prova de otimalidade.',
            'Timeout evidencia dificuldade deste solver/orcamento para certificar o otimo,',
            'nao intratabilidade universal nem vantagem quantica. LP_bound e uma relaxacao',
            'fracionaria, nunca apresentada como atribuicao executavel.','']
    (out/'RELATORIO.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/packing_frontier')
    p.add_argument('--sizes',type=int,nargs='+',default=[32,64,128,256])
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--time-limit',type=float,default=5.)
    a=p.parse_args()
    if min(a.sizes)<4 or a.seeds<1 or a.time_limit<=0:p.error('Invalid budget.')
    run(a.out,a.sizes,a.seeds,a.time_limit)
