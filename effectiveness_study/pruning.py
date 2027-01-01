"""Matched pruning/noise ablation and exact perturbation checks for channels only."""
from campaign import *
from channels import sparse_model
from backend_utils import restricted_target
from qiskit_ibm_runtime.fake_provider import FakeFez
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
def run():
    out=OUT/'pruning_noise';out.mkdir(exist_ok=True)
    save(out/'protocol.json',dict(created_utc=now(),selection='All ten new channel hardware instances, both ansatzes p=2; preserve frozen full-model angles.',
        retains=[.99,.95,.90],noise='FakeFez snapshot',shots=1024,refinement='Original FULL objective, identical to unpruned control',
        offloading_excluded='Dropping signed capacity penalties could change feasibility; no pruning of offloading constraints.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    fake=FakeFez();noise=NoiseModel.from_backend(fake);rows=[]
    selected=[r for r in load(OUT/'hardware/plan.json') if r['problem']=='channels' and r['depth']==2]
    for i,r in enumerate(selected):
        m=ch.ChannelModel.deserialize(r['model']);e=ch.all_energies(m);ref=ch.local_refinement_map(e,m.qubits);physical=ch.physical_arrays(r['data'],1,m)
        for retain in [.99,.95,.90]:
            sm,omitted=sparse_model(m,retain);qc=qa.circuit(sm,r['gammas'],r['betas'],r['start'],measure=True)
            isa=generate_preset_pass_manager(target=restricted_target(fake,m.qubits),initial_layout=list(range(m.qubits)),optimization_level=3,seed_transpiler=9600000).run(qc)
            file=out/f'counts_{i:03d}_{retain}.json'
            if file.exists():counts=load(file)
            else:counts=AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1).run(isa,shots=1024,seed_simulator=9700000+i).result().get_counts();save(file,counts)
            p,n=bitprobs(counts,m.qubits)
            for label,rf in [('raw',None),('local',ref)]:
                identity=dict(id=r['id'],instance=r['instance'],ansatz=r['ansatz'],retained_weight=retain,omitted_weight=omitted,refinement=label,compiled_depth=isa.depth(),two_qubit_gates=sum(len(x.qubits)==2 and not getattr(x.operation,'_directive',False) for x in isa.data))
                rows.extend(x for x in budget_metrics(e,np.ones(len(e),bool),p,float(e.min()),identity,rf,n,physical) if x['gap_pct']==5 and x['budget']==256)
        write_csv(out/'results.csv',rows);print('Pruning noise',i+1,'/20',flush=True)
    bounds=[]
    for file in (OUT/'channel_scale/models').glob('*.json'):
        item=load(file);m=ch.ChannelModel.deserialize(item['model'])
        if m.qubits>16 or item['data']['seed']%100!=0:continue
        e=ch.all_energies(m)
        for retain in [1.,.99,.95,.90]:
            sm,d=sparse_model(m,retain);se=ch.all_energies(sm);winner=int(se.argmin());regret=float(e[winner]-e.min());assert regret<=d+1e-7
            bounds.append(dict(id=file.stem,links=m.qubits,retained_weight=retain,omitted_weight=d,original_regret_at_sparse_optimum=regret,bound_verified=True))
    write_csv(out/'exact_transfer_bounds.csv',bounds)
    resources=[]
    for n in PROTOCOL['classical_channel_sizes']:
        m=ch.build_model(ch.scenario('spread',n,9400000+n),1,np.arange(n)%2)
        for retained in [1.,.99,.95,.90]:
            sm,d=sparse_model(m,retained)
            for p in [1,2]:
                qc=qa.circuit(sm,[.7]*p,[.3]*p,measure=True)
                isa=generate_preset_pass_manager(target=restricted_target(fake,n),optimization_level=1,initial_layout=list(range(n)),seed_transpiler=9400000).run(qc)
                resources.append(dict(links=n,depth_p=p,retained_weight=retained,omitted_weight=d,logical_pair_interactions=len(sm.quadratic)*p,compiled_depth=isa.depth(),two_qubit_gates=sum(len(x.qubits)==2 and not getattr(x.operation,'_directive',False) for x in isa.data)))
        write_csv(out/'resources.csv',resources)
    save(out/'COMPLETE.json',dict(noisy_circuits=60,simulated_shots=61440,exact_bound_checks=len(bounds),resource_compilations=len(resources),completed_utc=now()))
if __name__=='__main__':run()
