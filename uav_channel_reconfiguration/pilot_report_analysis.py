"""Recompute analytical controls and resource data without a new IBM submission."""
from pathlib import Path
import time,json,numpy as np
from qiskit import qpy
from model import ChannelModel,all_energies,local_refinement_map,physical_arrays,load,save,write_csv
from algorithms import state
from run_study import probability_metrics

out=Path(__file__).parent/'results/ibm_pilot4'; plan=load(out/'plan.json'); rows=[];resources=[]
for r in plan:
    m=ChannelModel.deserialize(r['model']);energies=all_energies(m)
    for name,g,b in [('analytic_ideal_p1',r['gammas'],r['betas']),('analytic_control_p0',[],[])]:
        probs=abs(state(m,g,b,energies=energies,start=r['start']))**2
        rows.append(dict(ansatz=r['ansatz'],profile=name,**probability_metrics(m,energies,probs,
            local_refinement_map(energies,m.qubits),physical_arrays(r['data'],r['snapshot'],m),r['seed'])))
with (out/'live_isa.qpy').open('rb') as f: circs=qpy.load(f)
for r,c in zip(plan,circs):
    resources.append(dict(ansatz=r['ansatz'],compiled_depth=c.depth(),two_qubit_gates=sum(len(i.qubits)==2 and not getattr(i.operation,'_directive',False) for i in c.data),operations=dict(c.count_ops())))
timings=[]
for _ in range(100):
    t=time.perf_counter();e=all_energies(m);int(np.argmin(e));timings.append(time.perf_counter()-t)
write_csv(out/'analytical_controls.csv',rows)
save(out/'report_analysis.json',dict(live_circuits=resources,exact_enumeration_median_ms=1000*float(np.median(timings)),timing_note='100 local repetitions, four bits, excludes model creation and input generation, no OS isolation',optimum=float(energies.min()),minimizers=np.flatnonzero(abs(energies-energies.min())<1e-9).tolist()))
print('Saved analytical controls and live resources. No IBM access.')
