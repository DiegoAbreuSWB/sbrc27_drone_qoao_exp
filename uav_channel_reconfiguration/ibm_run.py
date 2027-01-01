"""Prepare frozen UAV-channel circuits offline. Submit only on explicit command."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import sys
import math
import os
import numpy as np
from qiskit import qpy,qasm2
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez
from model import *
from algorithms import circuit,state,optimize
from noise_study import restricted_target,parametric_noise
from run_study import probability_metrics


def service(config):
    from qiskit_ibm_runtime import QiskitRuntimeService
    token=os.environ.get('IBM_QUANTUM_API_KEY')
    instance=os.environ.get('IBM_QUANTUM_INSTANCE') or config.get('instance')
    if not token:
        credentials=load(Path(config['api_key_file']).expanduser())
        if isinstance(credentials,str):token=credentials
        elif isinstance(credentials,dict):
            token=next((credentials.get(k) for k in ['apikey','api_key','apiKey','token']
                        if isinstance(credentials.get(k),str) and credentials[k].strip()),None)
            instance=instance or credentials.get('instance') or credentials.get('crn')
    if not token or not token.strip():raise ValueError('No recognized API-key field.')
    kwargs={'channel':'ibm_quantum_platform','token':token.strip()}
    if instance:kwargs['instance']=instance
    return QiskitRuntimeService(**kwargs)


def prepare(source,out,pilot_four=False):
    out.mkdir(parents=True,exist_ok=False)
    selected=[r for r in load(source/'frozen_circuits.json') if r['family']=='spread' and r['links']==6
              and r['seed_offset']==0 and r['snapshot']==1]
    if len(selected)!=6:raise AssertionError('Expected six predeclared circuits.')
    if pilot_four:
        # Additional resource-validation case, not part of the statistical battery.
        # Selection is fixed by geometry/size/seed and is not a search for good QAOA output.
        data=scenario('spread',4,8000400);initial=np.arange(4)%2
        train=build_model(data,0,initial);previous,_=local_search(train,initial)
        target_model=build_model(data,1,previous);selected=[]
        for ansatz in ['standard','warm']:
            start0=None if ansatz=='standard' else initial
            trained=optimize(train,1,8000401,start0,starts=3,maxiter=100)
            selected.append({'id':f'spread_4_8000400_t1_{ansatz}_p1_resource_pilot',
                'family':'spread','links':4,'seed':8000400,'seed_offset':0,'snapshot':1,
                'mobility':'smooth','ansatz':ansatz,'depth':1,'model':target_model.serialize(),
                'start':None if ansatz=='standard' else previous.tolist(),
                'gammas':trained['gammas'],'betas':trained['betas'],
                'initial_training_s':trained['training_s'],'initial_training_evaluations':trained['evaluations'],
                'data':data})
    save(out/'plan.json',selected)
    n=selected[0]['links'];fake=FakeFez();target=restricted_target(fake,n)
    circuits=[];compiled=[];logical=[]
    for i,row in enumerate(selected):
        m=ChannelModel.deserialize(row['model'])
        qc=circuit(m,row['gammas'],row['betas'],row['start'],measure=True);logical.append(qc)
        isa=generate_preset_pass_manager(target=target,initial_layout=list(range(n)),
              optimization_level=3,seed_transpiler=8000000).run(qc)
        circuits.append(isa)
        compiled.append({'id':row['id'],'ansatz':row['ansatz'],'depth_p':row['depth'],
                         'compiled_depth':isa.depth(),'operations':dict(isa.count_ops()),
                         'two_qubit_gates':sum(len(x.qubits)==2 and not getattr(x.operation,'_directive',False) for x in isa.data),
                         'meaning':f'Snapshot FakeFez physical qubits 0..{n-1}; recompile to live target at submission.'})
        qasm2.dump(qc,str(out/f'logical_{i}.qasm'))
    with (out/'logical_circuits.qpy').open('wb') as f:qpy.dump(logical,f)
    with (out/'fake_isa_preview.qpy').open('wb') as f:qpy.dump(circuits,f)
    save(out/'compiled_preview.json',compiled)
    existing=ROOT.parent/'ibm_quantum/config.json'
    config=load(existing if existing.exists() else ROOT/'config.example.json')
    config.update(backend='ibm_fez',shots=2048,max_execution_time=120,
                  dynamical_decoupling=False,gate_twirling=False)
    save(out/'config.json',config)
    save(out/'manifest.json',{'prepared_utc':datetime.now(timezone.utc).isoformat(),
         'plan_sha256':hashlib.sha256((out/'plan.json').read_bytes()).hexdigest(),
         'circuits':len(selected),'qubits':n,'shots':2048*len(selected),'physical_prefix':list(range(n)),
         'selection':('Extra first spread/4-link seed, smooth snapshot, both ansatzes p=1; resource sanity case, excluded from statistical conclusions.' if pilot_four else
                      'First spread/6-link seed, smooth snapshot, both ansatzes p=1/2/3, fixed before noise results.'),
         'note':'No circuits submitted by prepare. Snapshot ISA is a preview; submit compiles against current backend target.'})
    print('Ready for IBM:',out,';',len(selected),'circuits of',n,'qubits /',len(selected)*2048,'shots. No jobs submitted.')


def check(out):
    manifest=load(out/'manifest.json')
    if hashlib.sha256((out/'plan.json').read_bytes()).hexdigest()!=manifest['plan_sha256']:
        raise ValueError('Frozen plan changed.')
    return manifest


def validate(out):
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    check(out);fake=FakeFez();rows=[]
    with (out/'fake_isa_preview.qpy').open('rb') as f:circuits=qpy.load(f)
    profiles={'ideal_shots':None,'FakeFez_snapshot':NoiseModel.from_backend(fake),
              'parametric_low':parametric_noise(.0005,.005,.01),
              'parametric_high':parametric_noise(.002,.02,.03)}
    for i,(r,qc) in enumerate(zip(load(out/'plan.json'),circuits)):
        model=ChannelModel.deserialize(r['model']);energies=all_energies(model)
        for name,noise in profiles.items():
            counts=AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1).run(
                qc,shots=2048,seed_simulator=8000400+i).result().get_counts()
            save(out/f'validation_counts_{i}_{name}.json',counts)
            probs=np.zeros(1<<model.qubits)
            for key,v in counts.items():probs[int(key.replace(' ',''),2)]=v/sum(counts.values())
            rows.append({'id':r['id'],'profile':name,'ansatz':r['ansatz'],
                **probability_metrics(model,energies,probs,local_refinement_map(energies,model.qubits),
                                      physical_arrays(r['data'],r['snapshot'],model),r['seed'])})
    write_csv(out/'local_validation.csv',rows)
    print('Local validation complete. No QPU usage:',out)


def submit(out):
    from qiskit_ibm_runtime import SamplerV2
    manifest=check(out)
    if (out/'job.json').exists():raise ValueError('Already submitted; collect instead.')
    cfg=load(out/'config.json');svc=service(cfg)
    backend=svc.backend(cfg['backend'],use_fractional_gates=False)
    n=manifest['qubits'];target=restricted_target(backend,n);circuits=[]
    for r in load(out/'plan.json'):
        m=ChannelModel.deserialize(r['model'])
        qc=circuit(m,r['gammas'],r['betas'],r['start'],measure=True)
        circuits.append(generate_preset_pass_manager(target=target,initial_layout=list(range(n)),
                        optimization_level=3,seed_transpiler=8000000).run(qc))
    with (out/'live_isa.qpy').open('wb') as f:qpy.dump(circuits,f)
    if backend.properties() is not None:save(out/'live_properties.json',backend.properties().to_dict())
    # Exclusive marker prevents repeated consumption after uncertain network replies.
    with (out/'submission_started.json').open('x') as f:f.write(datetime.now(timezone.utc).isoformat())
    job=SamplerV2(mode=backend,options={'max_execution_time':cfg['max_execution_time']}).run(circuits,shots=cfg['shots'])
    save(out/'job.json',{'job_id':job.job_id(),'backend':backend.name,'submitted_utc':datetime.now(timezone.utc).isoformat()})
    print('Submitted:',job.job_id())


def collect(out):
    check(out);cfg=load(out/'config.json');job=service(cfg).job(load(out/'job.json')['job_id'])
    status=str(job.status()).split('.')[-1];save(out/'status.json',{'status':status})
    print('IBM status:',status)
    if status in ['ERROR','CANCELLED']:raise RuntimeError('IBM job failed or was cancelled; inspect the saved job ID.')
    if status not in ['DONE','COMPLETED']:return
    result=job.result();plan=load(out/'plan.json');rows=[]
    if len(result)!=len(plan):raise ValueError('Different result count.')
    for i,(row,pub) in enumerate(zip(plan,result)):
        counts=pub.data.meas.get_counts();save(out/f'counts_{i}.json',counts)
        m=ChannelModel.deserialize(row['model']);energies=all_energies(m);p=np.zeros(1<<m.qubits)
        for k,v in counts.items():p[int(k.replace(' ',''),2)]=v/sum(counts.values())
        metrics=probability_metrics(m,energies,p,local_refinement_map(energies,m.qubits),
                                    physical_arrays(row['data'],row['snapshot'],m),row['seed'])
        total=sum(counts.values());z=1.95996398454;s=metrics['p_optimal']
        center=(s+z*z/(2*total))/(1+z*z/total)
        half=z*np.sqrt(s*(1-s)/total+z*z/(4*total*total))/(1+z*z/total)
        metrics.update(p_optimal_ci95_low=float(center-half),p_optimal_ci95_high=float(center+half))
        rows.append({'id':row['id'],'ansatz':row['ansatz'],'depth':row['depth'],'shots':sum(counts.values()),**metrics})
    write_csv(out/'hardware_results.csv',rows);save(out/'runtime_metrics.json',job.metrics())
    print('Saved hardware results.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','validate','submit','collect'])
    parser.add_argument('--source',type=Path,default=ROOT/'results/main')
    parser.add_argument('--out',type=Path,default=ROOT/'results/ibm_ready')
    parser.add_argument('--pilot-four',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':prepare(args.source,args.out,args.pilot_four)
    elif args.command=='validate':validate(args.out)
    elif args.command=='submit':submit(args.out)
    else:collect(args.out)
