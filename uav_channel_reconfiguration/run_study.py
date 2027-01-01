"""Predefined UAV geometry campaign: classical, training, transfer and ablations."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import importlib.metadata
import hashlib
import time
import numpy as np
from model import *
from algorithms import *


PROTOCOL={'families':FAMILIES,'sizes':[6,8,12],'seeds_per_classical_family_size':50,
          'quantum_seed_offsets':[0,1,2],'snapshots':['initial','smooth','abrupt'],
          'depths':[1,2,3],'optimizer_starts':3,'optimizer_maxiter':100,
          'warm_epsilon':.1,'sample_budget':256,
          'selection':'First three increasing seeds per family and size, independent of every algorithm result.',
          'transfer':'Train only snapshot 0; use identical angles on smooth/abrupt snapshots, but rebuild physical cost layers. Warm initial state uses common deployed policy.',
          'deployment_policy':'Alternating initial channels; deploy deterministic steepest descent each snapshot, shared by all algorithms. No exact-solver deployment oracle.',
          'reoptimization':'Only seed offset 0, n=6/8, p=2 standard QAOA, target snapshots 1 and 2; separately labeled and charged training.',
          'SDP':'First three seed offsets, all snapshots; opposite channel anchors, CLARABEL + 256 seeded hyperplane roundings. No numeric SDP value claimed certified.',
          'noise_selection':'All four families, n=6/8, seed offset 0, smooth snapshot, both ansatzes, p=1/2/3.',
          'hardware_selection':'First spread n=6 seed offset 0, smooth snapshot, standard/warm p=1/2/3, fixed before noise results. Six circuits, no automatic submission.'}


def probability_metrics(model,energies,probs,refine,physical,seed):
    probs=np.maximum(np.asarray(probs,dtype=float),0);probs/=probs.sum()
    optimum=float(energies.min());worst=float(energies.max())
    optimal=np.isclose(energies,optimum,atol=1e-8,rtol=1e-10)
    success=float(probs[optimal].sum())
    rng=np.random.default_rng(seed)
    samples=rng.choice(len(probs),PROTOCOL['sample_budget'],p=probs)
    result={'expected_cost':float(probs@energies),'optimum':optimum,
            'relative_gap_pct':100*float(probs@energies-optimum)/max(abs(optimum),1e-12),
            'normalized_gap':float(probs@energies-optimum)/max(worst-optimum,1e-12),
            'p_optimal':success,'p_within_1pct':float(probs[energies<=optimum+.01*abs(optimum)+1e-10].sum()),
            'p_optimal_refined':float(probs[np.isclose(energies[refine],optimum,atol=1e-8,rtol=1e-10)].sum()),
            'expected_refined_cost':float(probs@energies[refine]),
            'sampled_best_cost':float(energies[samples].min()),
            'sampled_best_refined_cost':float(energies[refine[samples]].min()),
            'sample_budget':PROTOCOL['sample_budget'],'assignment_feasible_probability':1.}
    result.update({f'expected_{k}':float(probs@v) for k,v in physical.items()})
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    save(out/'protocol.json',dict(PROTOCOL,created_utc=datetime.now(timezone.utc).isoformat(),
         versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','qiskit','qiskit-aer','qiskit-ibm-runtime','cvxpy']},
         source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}))
    class_rows=[];quantum_rows=[];sdp_rows=[];validation=[];frozen=[]
    trajectory_count=0
    for family_i,family in enumerate(FAMILIES):
        for n in PROTOCOL['sizes']:
            print('Scenario:',family,'links=',n,flush=True)
            for offset in range(PROTOCOL['seeds_per_classical_family_size']):
                seed=8000000+family_i*100000+n*100+offset
                data=scenario(family,n,seed);previous=np.arange(n)%2
                angles={};model_snapshots=[]
                for snapshot in range(3):
                    model=build_model(data,snapshot,previous)
                    energies=all_energies(model);optimum=float(energies.min())
                    identity={'family':family,'links':n,'seed':seed,'seed_offset':offset,
                              'snapshot':snapshot,'mobility':data['snapshot_names'][snapshot]}
                    methods={}
                    t=time.perf_counter();methods['Reuse previous']=(previous.copy(),1,time.perf_counter()-t)
                    t=time.perf_counter();x,ev=local_search(model,previous)
                    methods['Update previous + local']=(x,ev,time.perf_counter()-t)
                    deployed=x.copy()
                    t=time.perf_counter();x,ev=multistart_local(model,seed+snapshot)
                    methods['Multistart local']=(x,ev,time.perf_counter()-t)
                    t=time.perf_counter();x,ev=simulated_annealing(model,previous,seed+snapshot)
                    methods['SA']=(x,ev,time.perf_counter()-t)
                    exact_bits=bits_table(n)[int(energies.argmin())]
                    methods['Exact enumeration']=(exact_bits,len(energies),None)
                    for name,(bits,ev,elapsed) in methods.items():
                        row=dict(identity,method=name,evaluations=ev,runtime_s=elapsed,optimum=optimum,
                                 gap_pct=100*(model.cost(bits)-optimum)/max(abs(optimum),1e-12),
                                 **physical_metrics(data,snapshot,model,bits))
                        class_rows.append(row)
                    if offset in PROTOCOL['quantum_seed_offsets']:
                        refinemap=local_refinement_map(energies,n)
                        physical=physical_arrays(data,snapshot,model)
                        answer=exact_milp(model)
                        if answer['status']!='OPTIMAL' or not np.isclose(answer['cost'],optimum,atol=1e-6,rtol=1e-8):
                            raise AssertionError('Enumeration and independent MILP disagree.')
                        validation.append(dict(identity,status=answer['status'],enumeration=optimum,
                                               milp=answer['cost'],runtime_s=answer['runtime_s']))
                        t=time.perf_counter();bits,sdpmeta=sdp_rounding(model,seed+snapshot)
                        sdp_rows.append(dict(identity,method='SDP rounding',**physical_metrics(data,snapshot,model,bits),
                                             gap_pct=100*(model.cost(bits)-optimum)/max(abs(optimum),1e-12),**sdpmeta))
                        for ansatz in ['standard','warm']:
                            start=None if ansatz=='standard' else previous.copy()
                            control_probs=abs(initial_state(n,start))**2
                            quantum_rows.append(dict(identity,ansatz=ansatz,depth=0,mode='sampling_control',
                                training_s=0.,evaluations=0,**probability_metrics(model,energies,control_probs,refinemap,physical,seed+snapshot)))
                            preceding=None
                            for depth in PROTOCOL['depths']:
                                if snapshot==0:
                                    opt=optimize(model,depth,seed+depth,start,PROTOCOL['optimizer_starts'],
                                                 PROTOCOL['optimizer_maxiter'],preceding)
                                    angles[(ansatz,depth)]=opt;preceding=(opt['gammas'],opt['betas'])
                                    training=opt['training_s'];ev=opt['evaluations'];mode='trained_initial'
                                else:
                                    opt=angles[(ansatz,depth)];training=0.;ev=0;mode='frozen_transfer'
                                probs=abs(state(model,opt['gammas'],opt['betas'],energies,start))**2
                                quantum_rows.append(dict(identity,ansatz=ansatz,depth=depth,mode=mode,
                                    training_s=training,evaluations=ev,gammas=str(opt['gammas']),betas=str(opt['betas']),
                                    **probability_metrics(model,energies,probs,refinemap,physical,seed+snapshot+depth)))
                                frozen.append({'id':f'{family}_{n}_{seed}_t{snapshot}_{ansatz}_p{depth}',
                                    **identity,'ansatz':ansatz,'depth':depth,'model':model.serialize(),
                                    'start':None if start is None else start.tolist(),'gammas':opt['gammas'],'betas':opt['betas'],
                                    'initial_training_s':opt['training_s'],'initial_training_evaluations':opt['evaluations'],
                                    'data':data})
                                if snapshot>0 and offset==0 and n in [6,8] and ansatz=='standard' and depth==2:
                                    cold=optimize(model,depth,seed+snapshot+991,start,PROTOCOL['optimizer_starts'],PROTOCOL['optimizer_maxiter'])
                                    p=abs(state(model,cold['gammas'],cold['betas'],energies,start))**2
                                    quantum_rows.append(dict(identity,ansatz=ansatz,depth=depth,mode='reoptimized_target',
                                        training_s=cold['training_s'],evaluations=cold['evaluations'],
                                        **probability_metrics(model,energies,p,refinemap,physical,seed+snapshot+depth+991)))
                        model_snapshots.append(model.serialize())
                    previous=deployed
                trajectory_count+=1
                if offset in PROTOCOL['quantum_seed_offsets']:
                    save(out/'scenarios'/f'{family}_{n}_{seed}.json',dict(data=data,models=model_snapshots))
                if offset%10==0:
                    print(f'  seed {offset+1}/50, trajectories {trajectory_count}',flush=True)
                    write_csv(out/'classical_results.csv',class_rows);write_csv(out/'quantum_ideal.csv',quantum_rows)
            for name,rows in [('classical_results',class_rows),('quantum_ideal',quantum_rows),
                              ('sdp_results',sdp_rows),('exact_validation',validation)]:write_csv(out/f'{name}.csv',rows)
            save(out/'frozen_circuits.json',frozen)
    save(out/'COMPLETE.json',{'trajectories':trajectory_count,'snapshots':trajectory_count*3,
         'classical_rows':len(class_rows),'quantum_rows':len(quantum_rows),
         'exact_cross_checks':len(validation),'frozen_circuits':len(frozen)})
    print('Finished local ideal/classical campaign:',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'results/main')
    run(p.parse_args().out)
