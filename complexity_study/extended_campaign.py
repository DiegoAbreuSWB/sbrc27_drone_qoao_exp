"""Trace-based anytime benchmark; no restart at each reporting budget."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import math
from models import ROOT,generate,coupled_instance
from stress_frontier import generate_packing
from anytime_solvers import solve_highs,solve_cp,solve_density,snapshots
from run_study import save,write_csv


BUDGETS=[.1,1.,5.,30.,60.]


def cases():
    items=[]
    for n in [32,128,256,512]:
        for offset in range(2):
            seed=7000000+n*100+offset
            items.append({'id':f'packing_{n}_{seed}','family':'packing','n':n,'seed':seed,'ratio':.65})
    for n in [32,128]:
        for family in ['duration','joint']:
            for level in ['medium','high']:
                seed=7100000+n*100
                items.append({'id':f'{family}_{level}_{n}_{seed}','family':family,'n':n,'seed':seed,'level':level})
    return items


def context(case):
    if case['family']=='packing':return generate_packing(case['n'],case['seed'],case['ratio'])
    return generate(case['n'],case['family'],case['level'],case['seed'])


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    schedule=cases()
    save(out/'protocol.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'cases':schedule,
        'budgets_s':BUDGETS,'solve_limit_s':60.,'threads':1,'target_certified_gap_pct':1.,
        'solvers':['HiGHS','CP-SAT','Density-GRASP'],
        'heuristic':'100 randomized constructions max, feasible improving moves and single-occupant evictions; LP bound; time capped at 60 s.',
        'timing':'End-to-end from independent lower bound + warm start through model building, callbacks and solve. Input generation and library imports excluded. All methods run sequentially; no formal OS isolation.',
        'curves':'Conservative last-known incumbent and certified bound at each time. Bounds learned after a budget never backfilled.',
        'versions':{k:importlib.metadata.version(k) for k in ['numpy','scipy','ortools','highspy']},
        'platform':platform.platform(),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__),ROOT/'anytime_solvers.py',ROOT/'models.py',ROOT/'stress_frontier.py']}})
    rows=[];summary=[]
    solvers={'HiGHS':solve_highs,'CP-SAT':solve_cp,'Density-GRASP':solve_density}
    for index,case in enumerate(schedule):
        ctx=context(case);traces={}
        order=list(solvers);random.Random(case['seed']).shuffle(order)
        for name in order:
            print(index+1,'/',len(schedule),case['id'],name,flush=True)
            trace,meta=solvers[name](*ctx,60.,case['seed']%1000000)
            save(out/f'{case["id"]}_{name}.json',{'case':case,'solver':name,'metadata':meta,
                 'events':trace.events,'best_assignment':trace.assignment})
            traces[name]=(trace,meta)
        best_bound=max(t.bound for t,m in traces.values())
        best_cost=min(t.best for t,m in traces.values())
        exact_known=abs(best_cost-best_bound)<1e-5
        for name,(trace,meta) in traces.items():
            for row in snapshots(trace,BUDGETS):
                if row['cost'] is not None:
                    row['gap_to_shared_final_bound_pct']=100*(row['cost']-best_bound)/max(abs(row['cost']),1e-12)
                    row['gap_to_optimum_pct']=(100*(row['cost']-best_cost)/max(abs(best_cost),1e-12)) if exact_known else None
                rows.append(dict(case,solver=name,**row))
            certified=[e['time_s'] for e in trace.events if e['cost'] is not None and e['bound'] is not None
                       and 100*(e['cost']-e['bound'])/max(abs(e['cost']),1e-12)<=1.+1e-7]
            first_feasible=[e['time_s'] for e in trace.events if e['cost'] is not None]
            summary.append(dict(case,solver=name,final_cost=trace.best,final_bound=trace.bound,
                 shared_final_bound=best_bound,shared_best_cost=best_cost,shared_optimum_certified=exact_known,
                 first_feasible_s=min(first_feasible,default=None),first_certified_1pct_s=min(certified,default=None),
                 first_certified_1pct_within_1s=bool(certified and min(certified)<=1),**meta))
        write_csv(out/'anytime_curves.csv',rows);write_csv(out/'solver_summary.csv',summary)
    # Same restricted instances and costs as the 8-bit hardware campaign.
    small=[]
    for offset in range(3):
        payload,(t,_,c,cfg)=coupled_instance(8,4000800+offset)
        f={i:[tuple(o) for o in opts] for i,opts in enumerate(payload['options'])}
        for name,fn in [('HiGHS',solve_highs),('CP-SAT',solve_cp)]:
            trace,meta=fn(t,f,c,cfg,5.,100+offset)
            small.append({'instance':payload['name'],'solver':name,'cost':trace.best,
                          'bound':trace.bound,'certified_gap_pct':100*(trace.best-trace.bound)/max(abs(trace.best),1e-12),**meta})
    write_csv(out/'hardware_instance_classical.csv',small)
    print('Completed extended classical campaign:',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/extended')
    args=parser.parse_args();run(args.out)
