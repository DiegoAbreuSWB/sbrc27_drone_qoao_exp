"""Two predeclared IBM rounds. Explicit submit; exclusive markers prevent duplicates."""
from campaign import *
from qiskit import qpy
from qiskit.quantum_info import Statevector
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime.fake_provider import FakeFez
from backend_utils import restricted_target,parametric_noise,service
H=OUT/'hardware'
def decode(row):return Qubo.deserialize(row['model']) if row['problem']=='offloading' else ch.ChannelModel.deserialize(row['model'])
def prepare():
    H.mkdir(exist_ok=False);plan=[];cases=[]
    for i in range(20):
        if i<10:
            seed=9600800+i;payload,ctx=off.coupled_instance(8,seed);m=payload_model(payload);valid=feasibility_mask(payload);data=None
            identity=dict(instance=f'offloading_8_{seed}',problem='offloading',qubits=8,seed=seed,payload=payload)
        else:
            j=i-10;family=['spread','clustered'][j//5];seed=9600600+(j//5)*1000+j%5;data=ch.scenario(family,6,seed)
            train=ch.build_model(data,0,np.arange(6)%2);previous,_=ch.local_search(train,np.arange(6)%2);m=ch.build_model(data,1,previous);valid=np.ones(64,bool)
            identity=dict(instance=f'channels_{family}_6_{seed}',problem='channels',qubits=6,seed=seed,data=data,family=family)
        e=ch.all_energies(m);physical=ch.physical_arrays(data,1,m) if data is not None else None
        cases.append(dict(identity,model=m.serialize(),optimum=float(e[valid].min())))
        for ansatz in ['standard','warm']:
            start=m.previous if ansatz=='warm' else None;previous_angles=None
            for p in [0,1,2]:
                if p:
                    training_model=train if data is not None else m
                    training_start=(np.arange(6)%2 if data is not None else start) if ansatz=='warm' else None
                    a=qa.optimize(training_model,p,seed+p,training_start,starts=2,maxiter=80,previous_angles=previous_angles);previous_angles=(a['gammas'],a['betas'])
                else:a=dict(gammas=[],betas=[],training_s=0.,evaluations=0)
                row=dict(identity,id=f"{identity['instance']}_{ansatz}_p{p}",ansatz=ansatz,depth=p,model=m.serialize(),start=None if start is None else start.tolist(),gammas=a['gammas'],betas=a['betas'],training_s=a['training_s'],training_evaluations=a['evaluations'])
                qc=qa.circuit(m,a['gammas'],a['betas'],start,measure=False);sv=Statevector.from_instruction(qc).data;dense=qa.state(m,a['gammas'],a['betas'],energies=e,start=start)
                fidelity=float(abs(np.vdot(sv,dense))**2)
                if fidelity<1-1e-9:raise AssertionError('Independent simulators disagree: '+row['id'])
                row['statevector_fidelity']=fidelity;plan.append(row)
        print('Prepared case',i+1,'/20',flush=True)
    save(H/'plan.json',plan);save(H/'cases.json',cases)
    cfg=load(PROJECT/'uav_channel_reconfiguration/results/ibm_pilot4/config.json');cfg.update(shots=1024,backend='ibm_fez',max_execution_time=180);save(H/'config.json',cfg)
    save(H/'manifest.json',dict(created_utc=now(),plan_sha256=hashlib.sha256((H/'plan.json').read_bytes()).hexdigest(),cases=20,circuits_per_round=120,rounds=2,planned_shots=245760,minimum_round_gap_s=600,
        selection='First ten new seeds offloading/8 bits and first five seeds in each of spread/clustered channels/6 links; no selection by algorithm success.',
        profile='DD and both gate/measurement twirling explicitly disabled; randomized circuit ordering independently per round.',
        channel_training='Train on t0, frozen angles transferred to t1; new quantum-trained controls matched to same warm state.',
        repetitions='Two temporal rounds. Calibration change is measured by property snapshots, never assumed.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print('Hardware protocol frozen: 120 circuits x 1024 shots x 2 rounds',flush=True)
def check():
    manifest=load(H/'manifest.json');assert hashlib.sha256((H/'plan.json').read_bytes()).hexdigest()==manifest['plan_sha256'];return manifest
def validate():
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    check();fake=FakeFez();folder=H/'local_noise';folder.mkdir(exist_ok=True);results=[]
    noise=NoiseModel.from_backend(fake)
    for i,row in enumerate(load(H/'plan.json')):
        m=decode(row);qc=qa.circuit(m,row['gammas'],row['betas'],row['start'],measure=True)
        isa=generate_preset_pass_manager(target=restricted_target(fake,m.qubits),initial_layout=list(range(m.qubits)),optimization_level=3,seed_transpiler=9600000).run(qc)
        e=ch.all_energies(m);valid=feasibility_mask(row['payload']) if row['problem']=='offloading' else np.ones(len(e),bool);ref=ch.local_refinement_map(e,m.qubits)
        profiles={'FakeFez':noise}
        if row['depth']==2:profiles['parametric_low']=parametric_noise(.0005,.005,.01)
        for name,model in profiles.items():
            pth=folder/f'counts_{i:03d}_{name}.json'
            if pth.exists():counts=load(pth)
            else:
                counts=AerSimulator(method='density_matrix',noise_model=model,max_parallel_threads=1).run(isa,shots=1024,seed_simulator=seed_for(i)).result().get_counts();save(pth,counts)
            probs,total=bitprobs(counts,m.qubits);physical=ch.physical_arrays(row['data'],1,m) if row['problem']=='channels' else None
            for label,rf in [('raw',None),('local',ref)]:
                results+= [r for r in budget_metrics(e,valid,probs,float(e[valid].min()),dict(id=row['id'],instance=row['instance'],problem=row['problem'],ansatz=row['ansatz'],depth=row['depth'],profile=name,refinement=label,compiled_depth=isa.depth(),two_qubit_gates=sum(len(x.qubits)==2 and not getattr(x.operation,'_directive',False) for x in isa.data)),rf,total,physical) if r['gap_pct']==5]
        write_csv(folder/'results.csv',results);print('Hardware local noise',i+1,'/120',flush=True)
    save(folder/'COMPLETE.json',dict(circuits=120,executions=160,simulated_shots=163840,completed_utc=now()))
def seed_for(i):return 9600000+i
def submit(roundid):
    from qiskit_ibm_runtime import SamplerV2
    check();folder=H/f'round{roundid}';folder.mkdir(exist_ok=True)
    if (folder/'job.json').exists():print('Already submitted round',roundid);return True
    if (folder/'submission_started.json').exists():raise RuntimeError('Ambiguous prior submission; inspect IBM before repeating.')
    if roundid==2:
        previous=H/'round1/runtime_metrics.json'
        if not previous.exists():print('Collect round 1 before submitting round 2.');return False
        finished=datetime.fromisoformat(load(previous)['timestamps']['finished'].replace('Z','+00:00'))
        if (datetime.now(timezone.utc)-finished).total_seconds()<600:print('Waiting for preregistered 10-minute temporal separation.');return False
    cfg=load(H/'config.json');svc=service(cfg);backend=svc.backend(cfg['backend'],use_fractional_gates=False);circuits=[];resources=[];plan=load(H/'plan.json');order=np.random.default_rng(9600000+roundid).permutation(len(plan)).tolist()
    targets={n:restricted_target(backend,n) for n in [6,8]}
    for i in order:
        r=plan[i];m=decode(r);qc=qa.circuit(m,r['gammas'],r['betas'],r['start'],measure=True)
        isa=generate_preset_pass_manager(target=targets[m.qubits],initial_layout=list(range(m.qubits)),optimization_level=3,seed_transpiler=9600000).run(qc);circuits.append(isa)
        resources.append(dict(id=r['id'],plan_index=i,compiled_depth=isa.depth(),two_qubit_gates=sum(len(x.qubits)==2 and not getattr(x.operation,'_directive',False) for x in isa.data),operations=dict(isa.count_ops())))
    save(folder/'order.json',order);save(folder/'resources.json',resources);save(folder/'backend_properties.json',backend.properties().to_dict())
    with (folder/'circuits.qpy').open('wb') as f:qpy.dump(circuits,f)
    with (folder/'submission_started.json').open('x') as f:f.write(now())
    options={'max_execution_time':cfg['max_execution_time'],'dynamical_decoupling':{'enable':False},'twirling':{'enable_gates':False,'enable_measure':False}}
    job=SamplerV2(mode=backend,options=options).run(circuits,shots=cfg['shots'])
    save(folder/'job.json',dict(job_id=job.job_id(),backend=backend.name,submitted_utc=now(),shots_per_circuit=cfg['shots'],circuits=len(circuits),options=options));print('Submitted round',roundid,job.job_id(),flush=True);return True
def collect(roundid):
    folder=H/f'round{roundid}'
    if (folder/'COMPLETE.json').exists():return 'DONE'
    if not (folder/'job.json').exists():return 'NOT_SUBMITTED'
    job=service(load(H/'config.json')).job(load(folder/'job.json')['job_id']);status=str(job.status()).split('.')[-1];save(folder/'status.json',dict(status=status,checked_utc=now()));print('Round',roundid,status,flush=True)
    if status in ['ERROR','CANCELLED']:raise RuntimeError('IBM job failed: '+str(job.error_message()))
    if status not in ['DONE','COMPLETED']:return status
    result=job.result();order=load(folder/'order.json');plan=load(H/'plan.json');rows=[];empirical=[]
    assert len(result)==len(order)==120
    for i,(pub,index) in enumerate(zip(result,order)):
        r=plan[index];counts=pub.data.meas.get_counts();ordered=pub.data.meas.get_bitstrings();assert sum(counts.values())==len(ordered)==1024
        save(folder/f'counts_{i:03d}.json',counts);save(folder/f'shots_{i:03d}.json',ordered);m=decode(r);e=ch.all_energies(m);valid=feasibility_mask(r['payload']) if r['problem']=='offloading' else np.ones(len(e),bool);reference=float(e[valid].min());ref=ch.local_refinement_map(e,m.qubits);p,total=bitprobs(counts,m.qubits)
        identity=dict(instance=r['instance'],problem=r['problem'],ansatz=r['ansatz'],depth=r['depth'],round=roundid,id=r['id'],source='IBM physical ordered shots')
        for label,rf in [('raw',None),('local',ref)]:
            physical=ch.physical_arrays(r['data'],1,m) if r['problem']=='channels' else None
            rows+=budget_metrics(e,valid,p,reference,dict(identity,refinement=label),rf,total,physical)
            seq=np.array([int(s.replace(' ',''),2) for s in ordered]);seq=seq if rf is None else rf[seq]
            for k in PROTOCOL['budgets']:
                block=[]
                for start in range(0,len(seq)-k+1,k):
                    b=seq[start:start+k];legal=b[valid[b]];best=float(e[legal].min()) if len(legal) else None
                    block.append(best is not None and best<=reference*1.05+1e-7)
                lo,hi=wilson(float(np.mean(block)),len(block));empirical.append(dict(identity,refinement=label,budget=k,blocks=len(block),successful_blocks=sum(block),success_fraction=float(np.mean(block)),ci95_low=lo,ci95_high=hi,note='Actual contiguous shot blocks; blocks within a job may remain correlated.'))
    write_csv(folder/'budgets.csv',rows);write_csv(folder/'empirical_blocks.csv',empirical);save(folder/'runtime_metrics.json',job.metrics());save(folder/'COMPLETE.json',dict(circuits=120,physical_shots=122880,completed_utc=now()));return 'DONE'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','validate','submit','collect','watch']);p.add_argument('--round',type=int,choices=[1,2],default=1);args=p.parse_args();freeze()
    if args.command=='prepare':prepare()
    elif args.command=='validate':validate()
    elif args.command=='submit':submit(args.round)
    elif args.command=='collect':collect(args.round)
    else:
        from qiskit_ibm_runtime.api.exceptions import RequestsApiError
        while True:
            try:
                if collect(1)=='DONE':
                    submit(2)
                    if collect(2)=='DONE':break
            except (RequestsApiError,ConnectionError,TimeoutError) as ex:print(type(ex).__name__,'; retrying existing jobs',flush=True)
            time.sleep(60)
