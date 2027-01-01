"""Exploratory strong-initialization ablation on ALL 48 large channel cases.

No incumbent is injected into candidate batches. The candidate-only probability
is reported separately from classical incumbent retention.
"""
from campaign import *
import pandas as pd
def run():
    out=OUT/'warm_extension';out.mkdir(exist_ok=True)
    save(out/'protocol.json',dict(created_utc=now(),selection='All 24/32/48/64-link cases already generated, no replacement.',
        rationale='Supplementary ablation after observing poor one-pass weak-start block results. Explicit exploratory sensitivity test, not part of the original preregistered confirmatory comparisons.',
        initialization='16-start classical local search; no exact-solver initialization.',block_size=8,blocks_per_case=1,depth=2,
        candidate_selection='No baseline injection. Evaluate full original cost of sampled/refined subproblem candidates, then report incumbent retention separately.',
        reference='Best known classical solution, not an optimum unless separately certified.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    refs=pd.read_csv(OUT/'scale_relative_to_classical.csv').drop_duplicates(['links','family','seed']).set_index(['links','family','seed']).best_known_classical_cost
    rows=[]
    for file in sorted((OUT/'channel_scale/models').glob('*.json')):
        item=load(file);m=ch.ChannelModel.deserialize(item['model']);n=m.qubits;data=item['data'];seed=data['seed']
        if n<24:continue
        initial,_=qa.multistart_local(m,seed);initial_cost=m.cost(initial);reference=float(refs.loc[(n,data['family'],seed)])
        active=sorted(np.random.default_rng(seed+17).choice(n,8,replace=False).tolist());payload={'linear':m.linear.tolist(),'quadratic':[[i,j,v] for (i,j),v in m.quadratic.items()],'constant':m.constant}
        bm=restrict(payload,initial,active);e=ch.all_energies(bm);ref=ch.local_refinement_map(e,8);bits=ch.bits_table(8)
        # Independent full-model equality check for every local assignment.
        for idx,b in enumerate(bits):
            full=initial.copy();full[active]=b;assert np.isclose(m.cost(full),e[idx],atol=1e-7)
        for ansatz in ['standard','warm']:
            start=bm.previous if ansatz=='warm' else None;a=qa.optimize(bm,2,seed,start,starts=2,maxiter=80)
            for method,p in [('QAOA',abs(qa.state(bm,a['gammas'],a['betas'],energies=e,start=start))**2),('P0',abs(qa.initial_state(8,start))**2)]:
                for label,rf in [('raw',None),('local',ref)]:
                    ident=dict(instance=file.stem,links=n,family=data['family'],seed=seed,ansatz=ansatz,method=method,refinement=label,initial_cost=initial_cost,best_known_classical_reference=reference,initial_gap_best_known_pct=100*(initial_cost-reference)/reference,quantum_block_qubits=8,training_s=a['training_s'] if method=='QAOA' else 0.)
                    rr=next(x for x in budget_metrics(e,np.ones(len(e),bool),p,reference,ident,rf) if x['gap_pct']==5 and x['budget']==256)
                    ix=np.arange(len(e)) if rf is None else rf
                    rr['p_candidate_better_than_initial']=1-(1-float(p[e[ix]<initial_cost-1e-7].sum()))**256
                    rr['retained_incumbent_already_within5pct']=bool(initial_cost<=reference*1.05+1e-7)
                    rows.append(rr)
        write_csv(out/'results.csv',rows);print('Strong-start block',file.stem,flush=True)
    save(out/'COMPLETE.json',dict(instances=48,rows=len(rows),completed_utc=now()))
if __name__=='__main__':run()
