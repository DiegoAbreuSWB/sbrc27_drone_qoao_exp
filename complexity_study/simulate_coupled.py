"""Small connected-model QAOA tests, entirely offline. No IBM submission."""
import argparse
import json
import sys
import time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector
from models import ROOT,binary_cost,coupled_instance,cells
from run_study import save,write_csv
sys.path.insert(0,str(ROOT.parent/'ibm_quantum'))
from run_ibm import circuit


def feasibility_mask(payload):
    regenerated,(tasks,_,costs,_)=coupled_instance(payload['qubits'],payload['seed'],payload.get('model_version',1))
    if (not np.allclose(regenerated['linear'],payload['linear'],atol=1e-9,rtol=0) or
        {(i,j):v for i,j,v in regenerated['quadratic']} != {(i,j):v for i,j,v in payload['quadratic']}):
        raise ValueError('Exported coefficients differ from regenerated model.')
    indices=np.arange(1<<payload['qubits'],dtype=np.uint64)
    bitarrays=[((indices>>i)&1).astype(float) for i in range(payload['qubits'])]
    loads={}
    for task,opts in zip(tasks,payload['options']):
        occupied=[set(cells(task,tuple(o),costs[(task.id,*o)])) for o in opts]
        for cell in occupied[0]|occupied[1]:
            b=int(cell in occupied[0]);d=int(cell in occupied[1])-b
            if cell not in loads:loads[cell]=np.zeros(len(indices))
            loads[cell]+=b+d*bitarrays[task.id]
    valid=np.ones(len(indices),dtype=bool)
    for load in loads.values():valid &= load<=1
    return valid


def run(source,max_qubits,starts,maxiter):
    output=source/'coupled_qaoa'
    output.mkdir(exist_ok=False)
    rows=[]
    for path in sorted((source/'coupled_models').glob('*.json')):
        payload=json.loads(path.read_text())
        n=payload['qubits']
        if n>max_qubits:continue
        if payload['exact']['status']!='OPTIMAL':continue
        model=SimpleNamespace(qubits=n,linear=np.array(payload['linear']),
                              quadratic={(i,j):v for i,j,v in payload['quadratic']})
        energies=np.array([binary_cost(payload,[(i>>q)&1 for q in range(n)]) for i in range(1<<n)])
        optimum=float(energies.min());worst=float(energies.max())
        uniform=float(np.mean(np.isclose(energies,optimum,atol=1e-7,rtol=0)))
        valid=feasibility_mask(payload)
        rng=np.random.default_rng(payload['seed'])
        seed_angles=None
        for depth in [1,2,3]:
            started=time.perf_counter();calls=[0]
            def objective(x):
                calls[0]+=1
                probs=Statevector.from_instruction(circuit(model,x[:depth],x[depth:])).probabilities()
                return float(probs@energies)
            initial=np.zeros(2*depth)  # Includes uniform distribution as an incumbent.
            best_x=initial.copy();best=objective(best_x)
            initial_starts=[initial]
            if seed_angles is not None:
                g,b=seed_angles
                initial_starts[0]=np.r_[list(g)+[0.],list(b)+[0.]]
            for _ in range(starts-1):
                initial_starts.append(np.r_[rng.uniform(0,2*np.pi,depth),rng.uniform(0,np.pi/2,depth)])
            for x in initial_starts:
                result=minimize(objective,x,method='COBYLA',options={'maxiter':maxiter,'rhobeg':.5})
                if result.fun<best:best=float(result.fun);best_x=result.x
            seed_angles=(list(best_x[:depth]),list(best_x[depth:]))
            probs=Statevector.from_instruction(circuit(model,*seed_angles)).probabilities()
            success=float(probs[np.isclose(energies,optimum,atol=1e-7,rtol=0)].sum())
            def shots99(p):
                if p<=0:return None
                if p>=1:return 1
                return int(np.ceil(np.log(.01)/np.log1p(-p)))
            row={'instance':payload['name'],'qubits':n,'depth':depth,
                 'largest_component':payload['largest_component'],'interaction_edges':payload['interaction_edges'],
                 'ideal_success':success,'uniform_success':uniform,
                 'ideal_feasible_probability':float(probs[valid].sum()),
                 'uniform_feasible_probability':float(valid.mean()),
                 'feasible_states':int(valid.sum()),
                 'optimal_states':int(np.sum(np.isclose(energies,optimum,atol=1e-7,rtol=0))),
                 'ideal_shots99':shots99(success),'uniform_shots99':shots99(uniform),
                 'normalized_gap':(best-optimum)/max(worst-optimum,1e-12),
                 'optimizer_evaluations':calls[0],'local_training_s':time.perf_counter()-started,
                 'optimizer_starts':starts,'optimizer_maxiter':maxiter,
                 'gammas':json.dumps(seed_angles[0]),'betas':json.dumps(seed_angles[1]),
                 'dense_statevector_bytes':16*(1<<n)}
            rows.append(row);write_csv(output/'ideal_results.csv',rows)
            print(payload['name'],'p=',depth,'success=',round(success,5),flush=True)
    save(output/'manifest.json',{'mode':'exact ideal simulation, no hardware/no noise',
        'max_qubits':max_qubits,'starts':starts,'maxiter':maxiter,
        'selection':'all exported models up to max_qubits; no success-based selection',
        'note':'shots99 is an independent-shot estimate at frozen angles, excludes training; not a speedup claim'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'results/pilot')
    parser.add_argument('--max-qubits',type=int,default=12)
    parser.add_argument('--starts',type=int,default=3)
    parser.add_argument('--maxiter',type=int,default=100)
    args=parser.parse_args()
    if not 2<=args.max_qubits<=20 or args.starts<1 or args.maxiter<1:
        parser.error('Use 2-20 qubits and positive optimizer budgets.')
    run(args.source,args.max_qubits,args.starts,args.maxiter)
