"""Preregistered hardware replication + resource-coupled QAOA campaign.

Prepare offline, submit round 1, collect, then submit round 2 >=10 min after
round 1 finishes. All settings and angle selection are fixed before any new result.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from qiskit import qpy
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
import run_ibm as original

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'complexity_study'))
from models import binary_cost, coupled_instance
from simulate_coupled import feasibility_mask
from run_study import write_csv


def now():return datetime.now(timezone.utc).isoformat()
def save(path,obj):original.save(path,obj)
def load(path):return original.load(path)


def as_model(payload):
    return SimpleNamespace(qubits=payload['qubits'],linear=np.array(payload['linear']),
                           quadratic={(i,j):v for i,j,v in payload['quadratic']})


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    plan=[]
    pilot=load(ROOT/'runs/pilot/plan.json')
    for row in pilot:
        if row['repetition']!=0:continue
        *_,model=original.reconstruct(row)
        row=dict(row,kind='independent_pairs',payload=None)
        row['linear']=model.linear.tolist()
        row['quadratic']=[[i,j,v] for (i,j),v in sorted(model.quadratic.items())]
        plan.append(row)
    source=ROOT.parent/'complexity_study/results/pilot'
    with (source/'coupled_qaoa/ideal_results.csv').open() as f:quantum=list(csv.DictReader(f))
    for r in quantum:
        if int(r['qubits'])!=8:continue
        payload=load(source/'coupled_models'/f'{r["instance"]}.json')
        plan.append({'id':r['instance'],'kind':'coupled_v2','scenario':'restricted_coupled',
                     'seed':int(payload['seed']),'qubits':8,'depth':int(r['depth']),
                     'repetition':0,'gammas':json.loads(r['gammas']),'betas':json.loads(r['betas']),
                     'linear':payload['linear'],'quadratic':payload['quadratic'],
                     'payload':payload,'local_training_s':float(r['local_training_s']),
                     'optimizer_evaluations':int(r['optimizer_evaluations'])})
    # Lock one reproducible ordering; both profiles use exactly the same ISA circuits.
    order=np.random.default_rng(20261108).permutation(len(plan))
    plan=[plan[int(i)] for i in order]
    for r in plan:
        model=as_model(r['payload'] or r)
        probs=Statevector.from_instruction(original.circuit(model,r['gammas'],r['betas'])).probabilities_dict()
        r['ideal']=measure(r,probs)
        r['uniform']=measure(r,{format(i,f'0{r["qubits"]}b'):1/2**r['qubits'] for i in range(2**r['qubits'])})
    save(out/'plan.json',plan)
    cfg=load(ROOT/'config.json')
    cfg.update(backend='ibm_fez',shots=2048,max_execution_time=120,
               dynamical_decoupling=False,gate_twirling=False)
    save(out/'manifest.json',{'created_utc':now(),'config':cfg,'rounds':2,
        'profiles':{'basic':{'dd':False,'twirling':False},'suppressed':{'dd':True,'twirling':True}},
        'minimum_round_gap_seconds':600,'circuits_per_job':len(plan),'jobs':4,
        'planned_shots':4*len(plan)*2048,
        'plan_sha256':hashlib.sha256((out/'plan.json').read_bytes()).hexdigest(),
        'versions':{k:importlib.metadata.version(k) for k in ['qiskit','qiskit-ibm-runtime','numpy']},
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),ROOT/'run_ibm.py',ROOT.parent/'complexity_study/models.py']},
        'selection':'All original 12 circuits plus all 3 exported 8-bit coupled v2 instances at p=1/2/3. No selection by QAOA performance.',
        'ordering':'Same shuffled circuit list in every job; profile order basic/suppressed in round 1, reversed in round 2.',
        'scope':'Frozen simulator-trained angles; no optimization on QPU; same backend, layout, shots and angles across profiles.'})
    print('Prepared:',len(plan),'circuits/job; 4 jobs;',4*len(plan)*2048,'shots total')


def check(out):
    m=load(out/'manifest.json')
    if hashlib.sha256((out/'plan.json').read_bytes()).hexdigest()!=m['plan_sha256']:
        raise ValueError('Plan changed after preregistration.')
    return m


def measure(row,probs):
    if row['kind']=='independent_pairs':return original.metrics(row,probs)
    payload=row['payload'];n=payload['qubits']
    values=np.array([binary_cost(payload,[(i>>j)&1 for j in range(n)]) for i in range(1<<n)])
    valid=feasibility_mask(payload)
    distribution=np.zeros(len(values))
    for k,v in probs.items():distribution[int(k.replace(' ',''),2)]+=v
    optimum=float(values.min());worst=float(values.max())
    p_opt=float(distribution[np.isclose(values,optimum,rtol=0,atol=1e-7)].sum())
    feasible=float(distribution[valid].sum())
    quality=valid & (values<=optimum+.01*abs(optimum)+1e-7)
    # Within the feasible region, QUBO cost equals the full raw schedule cost.
    conditional=float(distribution[valid]@values[valid]/feasible) if feasible>0 else None
    return {'expected_compact_cost':float(distribution@values),'p_optimal':p_opt,
            'normalized_gap':float((distribution@values-optimum)/max(worst-optimum,1e-12)),
            'compact_feasible_probability':feasible,'full_schedule_feasible_probability':feasible,
            'p_feasible_within_1pct':float(distribution[quality].sum()),
            'conditional_feasible_cost':conditional,'optimum_compact_cost':optimum}


def compile_all(out,svc,cfg):
    target=out/'circuits.qpy'
    if target.exists():
        with target.open('rb') as f:return qpy.load(f)
    backend=svc.backend(cfg['backend'],use_fractional_gates=False)
    pm=generate_preset_pass_manager(backend=backend,optimization_level=3,seed_transpiler=cfg['seed'])
    circuits=[];details=[]
    for r in load(out/'plan.json'):
        model=as_model(r['payload'] or r)
        isa=pm.run(original.circuit(model,r['gammas'],r['betas'],measured=True))
        circuits.append(isa)
        details.append({'id':r['id'],'kind':r['kind'],'p':r['depth'],'depth':isa.depth(),
                        'two_qubit_gates':sum(len(x.qubits)==2 and not getattr(x.operation,'_directive',False) for x in isa.data),
                        'operations':dict(isa.count_ops()),'layout':str(isa.layout)})
    with target.open('wb') as f:qpy.dump(circuits,f)
    save(out/'compiled.json',details)
    return circuits


def submit_round(out,round_id,svc=None):
    from qiskit_ibm_runtime import SamplerV2
    m=check(out);cfg=m['config']
    if round_id==2:
        previous=[out/f'round1_{p}'/'runtime_metrics.json' for p in ['basic','suppressed']]
        if not all(p.exists() for p in previous):raise ValueError('Collect both round-1 jobs first.')
        finished=[datetime.fromisoformat(load(p)['timestamps']['finished'].replace('Z','+00:00')) for p in previous]
        elapsed=(datetime.now(timezone.utc)-max(finished)).total_seconds()
        if elapsed<m['minimum_round_gap_seconds']:
            print('Round 2 not submitted. Minimum separation remaining:',math.ceil(m['minimum_round_gap_seconds']-elapsed),'s')
            return
    svc=svc or original.service(cfg)
    circuits=compile_all(out,svc,cfg)
    backend=svc.backend(cfg['backend'],use_fractional_gates=False)
    profiles=['basic','suppressed'] if round_id==1 else ['suppressed','basic']
    for profile in profiles:
        folder=out/f'round{round_id}_{profile}';folder.mkdir(exist_ok=True)
        if (folder/'job.json').exists():
            print('Already submitted:',folder.name);continue
        options={'max_execution_time':cfg['max_execution_time'],
                 'dynamical_decoupling':{'enable':profile=='suppressed'},
                 'twirling':{'enable_gates':profile=='suppressed','enable_measure':False}}
        if profile=='suppressed':options['twirling'].update(num_randomizations=32,shots_per_randomization=64)
        props=backend.properties()
        if props is not None:save(folder/'backend_properties.json',props.to_dict())
        with (folder/'submission_started.json').open('x') as f:json.dump({'started_utc':now()},f)
        job=SamplerV2(mode=backend,options=options).run(circuits,shots=cfg['shots'])
        save(folder/'job.json',{'job_id':job.job_id(),'backend':backend.name,'profile':profile,
                               'round':round_id,'submitted_utc':now(),'options':options})
        print(folder.name,job.job_id(),flush=True)


def collect(out,svc=None):
    m=check(out);svc=svc or original.service(m['config']);all_done=True
    plan=load(out/'plan.json')
    for folder in sorted(out.glob('round*_*')):
        if not (folder/'job.json').exists():continue
        if (folder/'results.csv').exists():continue
        info=load(folder/'job.json');job=svc.job(info['job_id']);status=str(job.status()).split('.')[-1]
        save(folder/'status.json',{'status':status,'checked_utc':now()})
        print(folder.name,status,flush=True)
        if status not in ['DONE','COMPLETED']:
            all_done=False
            if status in ['ERROR','CANCELLED']:raise RuntimeError(f'{folder.name}: {status}')
            continue
        result=job.result()
        if len(result)!=len(plan):raise ValueError('Result count differs from preregistered plan.')
        rows=[]
        for i,(r,pub) in enumerate(zip(plan,result)):
            counts=pub.data.meas.get_counts();save(folder/f'counts_{i:03d}.json',counts)
            shots=sum(counts.values());observed=measure(r,{k:v/shots for k,v in counts.items()})
            p=observed['p_optimal'];z=1.95996398454
            center=(p+z*z/(2*shots))/(1+z*z/shots)
            half=z*math.sqrt(p*(1-p)/shots+z*z/(4*shots*shots))/(1+z*z/shots)
            row={k:r[k] for k in ['id','kind','qubits','seed','depth']}
            row.update(round=info['round'],profile=info['profile'],job_id=info['job_id'],
                       shots=shots,p_optimal_ci_low=center-half,p_optimal_ci_high=center+half,**observed)
            for name in ['ideal','uniform']:
                row.update({f'{name}_{k}':v for k,v in r[name].items()})
            rows.append(row)
        write_csv(folder/'results.csv',rows);save(folder/'runtime_metrics.json',job.metrics())
    return all_done


def watch(out):
    m=check(out);svc=original.service(m['config'])
    while True:
        collect(out,svc)
        if all((out/f'round{r}_{p}'/'results.csv').exists() for r in [1,2] for p in ['basic','suppressed']):
            print('All four hardware jobs collected.',flush=True);return
        first=[out/f'round1_{p}'/'runtime_metrics.json' for p in ['basic','suppressed']]
        if all(p.exists() for p in first) and not (out/'round2_basic/job.json').exists():
            submit_round(out,2,svc)
        time.sleep(30)


def archive_details(out):
    m=check(out);svc=original.service(m['config'])
    for folder in sorted(out.glob('round*_*')):
        if not (folder/'results.csv').exists():continue
        if (folder/'runtime_details.json').exists():continue
        info=load(folder/'job.json');job=svc.job(info['job_id'])
        result=job.result()
        inputs=job.inputs
        save(folder/'runtime_details.json',{'job_id':info['job_id'],
            'effective_submitted_options':inputs.get('options',{}) if isinstance(inputs,dict) else {},
            'primitive_metadata':getattr(result,'metadata',{}),
            'pub_metadata':[getattr(pub,'metadata',{}) for pub in result]})
        print('Archived runtime details:',folder.name,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','submit','collect','watch','status','archive'])
    parser.add_argument('--out',type=Path,default=ROOT/'runs/replication_coupled')
    parser.add_argument('--round',type=int,choices=[1,2],default=1)
    a=parser.parse_args()
    if a.command=='prepare':prepare(a.out)
    elif a.command=='submit':submit_round(a.out,a.round)
    elif a.command=='watch':watch(a.out)
    elif a.command=='archive':archive_details(a.out)
    elif a.command=='status':
        m=check(a.out);svc=original.service(m['config'])
        status=svc.backend(m['config']['backend']).status().to_dict()
        save(a.out/'device_status.json',dict(checked_utc=now(),**status))
        print(status)
        available=[b.status().to_dict() for b in svc.backends(operational=True,simulator=False)]
        save(a.out/'available_devices.json',{'checked_utc':now(),'devices':available})
        print('Accessible devices:',available)
    else:collect(a.out)


if __name__=='__main__':main()
