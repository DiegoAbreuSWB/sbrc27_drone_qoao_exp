"""Preregistered effectiveness experiments. No automatic IBM submission here."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import sys,json,csv,time,hashlib,argparse,math,statistics
from pathlib import Path
from datetime import datetime,timezone
from dataclasses import dataclass
import numpy as np
from scipy.stats import hypergeom
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'uav_channel_reconfiguration'))
sys.path.insert(0,str(PROJECT/'complexity_study'))
import model as ch
import algorithms as qa
import models as off
from simulate_coupled import feasibility_mask
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
save=ch.save;load=ch.load;write_csv=ch.write_csv
def now():return datetime.now(timezone.utc).isoformat()
PROTOCOL={'version':1,'primary_gap_pct':5.,'primary_shots':256,'target_success_probability':.95,
 'budgets':[16,32,64,128,256],'secondary_gaps_pct':[0,1,5],
 'service_diagnostic':{'deadline_success':.95,'critical_deadline_success':.95,'domain_validated':False},
 'classical_channel_sizes':[8,12,16,24,32,48,64],'new_seeds_per_geometry':3,
 'temporal':{'links':8,'geometries':ch.FAMILIES,'seeds_each':5,'snapshots':20,'step_seconds':2.,'disruption_snapshots':[7,14]},
 'integration':{'tasks':[16,32],'seeds_each':10,'block_qubits':8,'steps':4,'shots_per_step':256,'depth':2},
 'training':{'starts':2,'maxiter':80,'depths':[1,2]},
 'sparsification_retained_weight':[1.,.99,.95,.90],
 'hardware':{'offloading_instances':10,'channel_instances':10,'shots':1024,'rounds':2,
 'depths':[0,1,2],'ansatzes':['standard','warm'],'backend':'ibm_fez','max_execution_time_s':180,'minimum_round_gap_s':600},
 'interpretation':'Acceptance is descriptive on a predefined synthetic cohort, not a population guarantee. Report CIs. 20 instances cannot establish a 95% population pass rate at 95% confidence, even with no failures.',
 'references':'Optimal costs only when certified; otherwise report bounds separately. Frozen angles are trained offline by exhaustive small-state simulation, not a scalable training claim.',
 'selection':'New increasing seeds, independent of outcomes. No replacement of failed instances. All baselines receive the same refinement and original objective.'}
def freeze():
    p=ROOT/'protocol.json'
    if p.exists():
        previous=load(p)
        assert {k:v for k,v in previous.items() if k not in ['created_utc','source_sha256']}==PROTOCOL
    else:save(p,dict(PROTOCOL,created_utc=now(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
def csvrows(p):return ch.read_csv(p)
@dataclass
class Qubo:
    linear:np.ndarray
    quadratic:dict
    constant:float
    previous:np.ndarray
    @property
    def qubits(self):return len(self.linear)
    @property
    def scale(self):return max(1e-12,float(np.max(abs(self.linear))),max((abs(v) for v in self.quadratic.values()),default=0))
    def cost(self,x):return float(self.constant+self.linear@x+sum(v*x[i]*x[j] for (i,j),v in self.quadratic.items()))
    def serialize(self):return {'linear':self.linear.tolist(),'quadratic':[[i,j,v] for (i,j),v in self.quadratic.items()],'constant':self.constant,'previous':self.previous.tolist(),'qubits':self.qubits,'scale':self.scale}
    @classmethod
    def deserialize(cls,d):return cls(np.array(d['linear']),{(i,j):v for i,j,v in d['quadratic']},float(d['constant']),np.array(d['previous']))
def payload_model(p):return Qubo(np.array(p['linear']),{(i,j):v for i,j,v in p['quadratic']},float(p['constant']),np.zeros(p['qubits'],int))
def restrict(p,current,active):
    pos={v:i for i,v in enumerate(active)};a=np.array(p['linear'])[active].copy();c=float(p['constant']);q={}
    for i,v in enumerate(p['linear']):
        if i not in pos:c+=v*current[i]
    for i,j,v in p['quadratic']:
        if i in pos and j in pos:q[(pos[i],pos[j])]=v
        elif i in pos:a[pos[i]]+=v*current[j]
        elif j in pos:a[pos[j]]+=v*current[i]
        else:c+=v*current[i]*current[j]
    return Qubo(a,q,c,np.array(current)[active])
def bitprobs(counts,n):
    p=np.zeros(1<<n);total=sum(counts.values())
    for b,c in counts.items():p[int(b.replace(' ',''),2)]+=c/total
    return p,total
def wilson(p,n):
    z=1.95996398454;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0.,c-h),min(1.,c+h)
def budget_metrics(energies,valid,probs,reference,identity,refine=None,shots=None,service=None):
    """CDF order statistics, conditional best feasible cost, no fictitious shots."""
    probs=np.maximum(np.array(probs,float),0);probs/=probs.sum();idx=np.arange(len(probs)) if refine is None else refine
    e=energies[idx];v=valid[idx];rows=[]
    for k in PROTOCOL['budgets']:
        pv=float(probs[v].sum());pf=1-(1-pv)**k
        order=np.argsort(e[v]);ev=e[v][order];pp=probs[v][order];unique,first=np.unique(ev,return_index=True);mass=np.add.reduceat(pp,first);cum=np.cumsum(mass)
        jumps=np.r_[0,1-(1-np.minimum(cum,1))**k];win=np.diff(jumps)
        expected=float(unique@win/pf) if pf>1e-15 else None
        for gap in PROTOCOL['secondary_gaps_pct']:
            good=v&(e<=reference+(gap/100)*max(abs(reference),1e-12)+1e-7);pg=float(probs[good].sum());success=1-(1-pg)**k
            r=dict(identity,budget=k,gap_pct=gap,p_single_quality=pg,p_at_least_one_quality=success,p_any_feasible=pf,
                expected_best_feasible_cost=expected,reference_cost=float(reference),prediction='IID plug-in distribution; not an independent hardware replication',
                meets_probability_target=success>=PROTOCOL['target_success_probability'])
            if shots:
                low,high=wilson(pg,shots);r.update(shots_observed=shots,p_batch_ci95_low=1-(1-low)**k,p_batch_ci95_high=1-(1-high)**k,
                    finite_population_success=float(hypergeom.sf(0,shots,int(round(pg*shots)),min(k,shots))))
            if service is not None:
                joint=good&(service['deadline_success'][idx]>=.95-1e-9)&(service['critical_deadline_success'][idx]>=.95-1e-9)
                r['p_at_least_one_quality_and_service']=1-(1-float(probs[joint].sum()))**k
            rows.append(r)
    return rows
def retrospective():
    folder=OUT/'retrospective';folder.mkdir(exist_ok=True);rows=[]
    source=PROJECT/'ibm_quantum/runs/replication_coupled';plan=load(source/'plan.json')
    for i,r in enumerate(plan):
        if r['kind']!='coupled_v2':continue
        m=payload_model(r['payload']);e=ch.all_energies(m);valid=feasibility_mask(r['payload']);ref=ch.local_refinement_map(e,m.qubits)
        for roundid in [1,2]:
            for profile in ['basic','suppressed']:
                counts=load(source/f'round{roundid}_{profile}'/f'counts_{i:03d}.json');p,total=bitprobs(counts,m.qubits)
                identity=dict(problem='offloading',instance=r['id'],qubits=m.qubits,depth=r['depth'],round=roundid,profile=profile,source='IBM physical counts')
                for method,probs in [('QAOA',p),('Uniform',np.full(len(e),1/len(e)))]:
                    for refinement,rf in [('raw',None),('local',ref)]:
                        rows+=budget_metrics(e,valid,probs,float(e.min()),dict(identity,method=method,refinement=refinement),rf,total if method=='QAOA' else None)
    write_csv(folder/'offloading_hardware_budgets.csv',rows);print('Retrospective offloading',len(rows),flush=True)
    channel=[];cache={}
    main=PROJECT/'uav_channel_reconfiguration/results/main';frozen=load(main/'frozen_circuits.json')
    for r in frozen:
        if r['snapshot']==0:continue
        m=ch.ChannelModel.deserialize(r['model']);key=(r['family'],r['links'],r['seed'],r['snapshot'])
        if key not in cache:
            e=ch.all_energies(m);cache[key]=(e,ch.local_refinement_map(e,m.qubits),ch.physical_arrays(r['data'],r['snapshot'],m))
        e,ref,physical=cache[key];identity={k:r[k] for k in ['id','family','links','seed','snapshot','ansatz','depth']}
        p=abs(qa.state(m,r['gammas'],r['betas'],energies=e,start=r['start']))**2
        for method,probs in [('QAOA',p),('P0 control',abs(qa.initial_state(m.qubits,r['start']))**2)]:
            for refinement,rf in [('raw',None),('local',ref)]:
                channel+=budget_metrics(e,np.ones(len(e),bool),probs,float(e.min()),dict(identity,problem='channels',source='ideal simulation',method=method,refinement=refinement),rf,service=physical)
    write_csv(folder/'channel_ideal_budgets.csv',channel)
    noisy=[]
    for controls in [False,True]:
        sub=main/('noise_controls' if controls else 'noise')
        selected=[r for r in frozen if r['seed_offset']==0 and r['links'] in [6,8] and r['snapshot']==1 and (not controls or r['depth']==1)]
        for i,r in enumerate(selected):
            m=ch.ChannelModel.deserialize(r['model']);key=(r['family'],r['links'],r['seed'],1);e,ref,physical=cache[key]
            for profile in ['ideal_shots','parametric_low','parametric_high','FakeFez_snapshot','FakeJakarta_snapshot']:
                file=sub/f'counts_{i:03d}_{profile}.json'
                if not file.exists():continue
                p,total=bitprobs(load(file),m.qubits);identity={k:r[k] for k in ['id','family','links','seed','snapshot','ansatz']}
                for refinement,rf in [('raw',None),('local',ref)]:
                    noisy+=budget_metrics(e,np.ones(len(e),bool),p,float(e.min()),dict(identity,depth=0 if controls else r['depth'],profile=profile,problem='channels',source='Aer simulated counts',method='P0 control' if controls else 'QAOA',refinement=refinement),rf,total,physical)
    write_csv(folder/'channel_noise_budgets.csv',noisy)
    save(folder/'COMPLETE.json',dict(completed_utc=now(),offloading_rows=len(rows),channel_ideal_rows=len(channel),channel_noise_rows=len(noisy)))
    print('Retrospective completed',flush=True)
def integrate():
    folder=OUT/'offloading_integration';folder.mkdir(exist_ok=True);rows=[];traces=[]
    methods=['Uniform','Warm P0','QAOA standard','QAOA warm','Uniform + local','Warm P0 + local','QAOA standard + local','QAOA warm + local','Exact block','Local block']
    for n in PROTOCOL['integration']['tasks']:
        for offset in range(10):
            seed=9100000+n*100+offset;payload,ctx=off.coupled_instance(n,seed);tasks,feasible,costs,cfg=ctx
            exact=off.solve_exact(tasks,feasible,costs,cfg,'milp',10.);restricted=off.solve_binary(payload,ctx,10.)
            baseline=float(sum(costs[(i,*opts[0])]['objective'] for i,opts in enumerate(payload['options'])))
            rng=np.random.default_rng(seed);blocks=[]
            while len(blocks)<4:
                perm=rng.permutation(n)
                blocks.extend([sorted(perm[i:i+8].tolist()) for i in range(0,n,8)])
            blocks=blocks[:4];trained={};states={name:np.zeros(n,int) for name in methods};times={name:0. for name in methods};fail={name:0 for name in methods}
            for step,active in enumerate(blocks):
                for name in methods:
                    started=time.perf_counter();current=states[name];m=restrict(payload,current,active);bits=ch.bits_table(len(active));e=ch.all_energies(m)
                    full=np.tile(current,(len(bits),1));full[:,active]=bits
                    valid=np.array([feasibility_mask_for_bits(payload,x,ctx) for x in full]);ref=ch.local_refinement_map(e,m.qubits)
                    before=off.binary_cost(payload,current);training=0.;evaluations=0
                    if name=='Exact block':chosen=int(np.argmin(np.where(valid,e,np.inf)))
                    elif name=='Local block':chosen=int(ref[sum(int(b)<<i for i,b in enumerate(current[active]))])
                    else:
                        warm='warm' in name.lower();start=m.previous if warm else None
                        if name.startswith('QAOA'):
                            key=hashlib.sha256(np.r_[m.linear,m.constant,[v for v in m.quadratic.values()],m.previous if warm else np.zeros(m.qubits)].tobytes()+str(warm).encode()).hexdigest()
                            if key not in trained:trained[key]=qa.optimize(m,2,seed+step,start,starts=2,maxiter=80)
                            a=trained[key];training=a['training_s'];evaluations=a['evaluations'];p=abs(qa.state(m,a['gammas'],a['betas'],energies=e,start=start))**2
                        else:p=abs(qa.initial_state(m.qubits,start))**2
                        sampled=np.random.default_rng(seed+step*100+methods.index(name)).choice(len(e),256,p=p/p.sum())
                        if name.endswith('+ local'):sampled=ref[sampled]
                        legal=sampled[valid[sampled]]
                        if not len(legal):fail[name]+=1;chosen=None
                        else:chosen=int(legal[np.argmin(e[legal])])
                    accepted=chosen is not None and valid[chosen] and e[chosen]<before-1e-7
                    if accepted:states[name]=full[chosen].copy()
                    elapsed=time.perf_counter()-started;times[name]+=elapsed
                    traces.append(dict(tasks=n,seed=seed,method=name,step=step,active=active,cost_before=before,cost_after=off.binary_cost(payload,states[name]),accepted=bool(accepted),batch_no_feasible_candidate=chosen is None,training_s=training,training_evaluations=evaluations,elapsed_s=elapsed))
            for name in methods:
                assignment=off.binary_assignment(payload,states[name]);result=off.base.evaluate_assignment(name,assignment,tasks,costs,cfg);feas=result['local_overflow']==result['edge_overflow']==0
                assert feas,'Incumbent retention must preserve full-schedule feasibility'
                cost=float(sum(costs[(i,*opt)]['objective'] for i,opt in assignment.items()))
                assert np.isclose(cost,off.binary_cost(payload,states[name]),atol=1e-6)
                rows.append(dict(tasks=n,seed=seed,method=name,initial_cost=baseline,final_cost=cost,improvement_pct=100*(baseline-cost)/abs(baseline),full_reference=exact['cost'],full_reference_status=exact['status'],restricted_reference=restricted['cost'],restricted_reference_status=restricted['status'],gap_full_pct=100*(cost-exact['cost'])/abs(exact['cost']) if exact['status']=='OPTIMAL' else None,gap_restricted_pct=100*(cost-restricted['cost'])/abs(restricted['cost']) if restricted['status']=='OPTIMAL' else None,full_schedule_feasible=feas,deadline_success=result['deadline_success_rate'],runtime_s=times[name],sampling_failed_batches=fail[name],note='Feasibility includes incumbent retention; report rejected/failed batches separately. Quantum distributions simulated ideally, offline exhaustive training.'))
            write_csv(folder/'results.csv',rows);write_csv(folder/'traces.csv',traces);print('Integrated offloading',n,offset+1,flush=True)
    save(folder/'COMPLETE.json',dict(cases=20,rows=len(rows),steps=len(traces),completed_utc=now()))
def feasibility_mask_for_bits(p,x,context):
    load_by_cell={};cfg=p['config']
    for tid,opts in enumerate(p['options']):
        destination,start=opts[int(x[tid])]
        if destination=='cloud':continue
        # Regenerated context contains the authoritative duration and demand.
        entry=context[2][(tid,destination,start)]
        task=context[0][tid]
        for cell in off.cells(task,(destination,start),entry):
            load_by_cell[cell]=load_by_cell.get(cell,0)+entry.get('compute_demand',1)
            if load_by_cell[cell]>off.capacity(cell,cfg)+1e-9:return False
    return True

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['freeze','retrospective','integration']);args=parser.parse_args();freeze()
    if args.command=='retrospective':retrospective()
    elif args.command=='integration':integrate()
