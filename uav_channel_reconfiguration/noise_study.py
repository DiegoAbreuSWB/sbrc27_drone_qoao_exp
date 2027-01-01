"""Shot-based ideal, parametric noise and calibrated fake-backend simulations."""
from pathlib import Path
import argparse
import time
import numpy as np
from qiskit.transpiler import Target,generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error,ReadoutError
from qiskit_ibm_runtime.fake_provider import FakeFez,FakeJakartaV2
from model import *
from algorithms import circuit
from run_study import probability_metrics


def restricted_target(backend,n):
    """Keep native calibrations and original physical IDs 0..n-1; no remapping."""
    source=backend.target
    qp=source.qubit_properties[:n] if source.qubit_properties else None
    target=Target(num_qubits=n,dt=source.dt,qubit_properties=qp)
    names=['rz','sx','x','id','measure','reset']
    names.append('cz' if 'cz' in source.operation_names else 'cx')
    for name in names:
        if name not in source.operation_names:continue
        props={q:p for q,p in source[name].items() if q is not None and all(i<n for i in q)}
        if props:target.add_instruction(source.operation_from_name(name),props,name=name)
    if target.build_coupling_map() is not None and not target.build_coupling_map().is_connected():
        raise ValueError('Predeclared physical prefix is disconnected.')
    return target


def parametric_noise(one,two,readout):
    noise=NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(one,1),['sx','x'])
    noise.add_all_qubit_quantum_error(depolarizing_error(two,2),['cx','cz'])
    noise.add_all_qubit_readout_error(ReadoutError([[1-readout,readout],[readout,1-readout]]))
    return noise


def run(source,controls=False):
    out=source/('noise_controls' if controls else 'noise');out.mkdir(exist_ok=False)
    fake_fez=FakeFez();fake_jakarta=FakeJakartaV2()
    profiles={'ideal_shots':None,
              'parametric_low':parametric_noise(.0005,.005,.01),
              'parametric_high':parametric_noise(.002,.02,.03),
              'FakeFez_snapshot':NoiseModel.from_backend(fake_fez),
              'FakeJakarta_snapshot':NoiseModel.from_backend(fake_jakarta)}
    save(out/'protocol.json',{'shots':2048,'families':FAMILIES,'sizes':[6,8],'seed_offsets':[0],
         'snapshot':1,'ansatzes':['standard','warm'],'depths':[1,2,3],
         'routing':'Physical prefix 0..n-1, calibrated native subtarget for fake profiles; same subtarget for parametric/ideal (FakeFez).',
         'fake_skip':'FakeJakarta has 7 qubits: 8-qubit rows are explicitly skipped.',
         'parametric':{'low':{'1q':.0005,'2q':.005,'readout':.01},
                       'high':{'1q':.002,'2q':.02,'readout':.03}},
         'sampling_controls':controls,
         'note':'Local Aer density-matrix simulation; fake snapshots are not current hardware and do not model every physical error.'})
    save(out/'FakeFez_properties.json',fake_fez.properties().to_dict())
    save(out/'FakeJakarta_properties.json',fake_jakarta.properties().to_dict())
    selected=[r for r in load(source/'frozen_circuits.json') if r['seed_offset']==0
              and r['links'] in [6,8] and r['snapshot']==1]
    if controls:
        selected=[dict(r,depth=0,gammas=[],betas=[],id=r['id']+'_sampling_control')
                  for r in selected if r['depth']==1]
    rows=[]
    for index,row in enumerate(selected):
        model=ChannelModel.deserialize(row['model']);n=model.qubits;data=row['data']
        energies=all_energies(model);refine=local_refinement_map(energies,n)
        physical=physical_arrays(data,1,model)
        qc=circuit(model,row['gammas'],row['betas'],row['start'],measure=True)
        for name,noise in profiles.items():
            identity={k:row[k] for k in ['id','family','links','seed','snapshot','ansatz','depth']}
            if name=='FakeJakarta_snapshot' and n>fake_jakarta.num_qubits:
                rows.append(dict(identity,profile=name,status='SKIPPED_INSUFFICIENT_QUBITS'))
                continue
            backend=fake_jakarta if name=='FakeJakarta_snapshot' else fake_fez
            target=restricted_target(backend,n)
            isa=generate_preset_pass_manager(target=target,optimization_level=3,
                                            initial_layout=list(range(n)),seed_transpiler=8000000).run(qc)
            simulator=AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1)
            started=time.perf_counter()
            counts=simulator.run(isa,shots=2048,seed_simulator=9000000+index).result().get_counts()
            total=sum(counts.values());probs=np.zeros(1<<n)
            for key,count in counts.items():probs[int(key.replace(' ',''),2)]=count/total
            metrics=probability_metrics(model,energies,probs,refine,physical,9000000+index)
            rows.append(dict(identity,profile=name,status='EXECUTED',shots=total,
                simulation_s=time.perf_counter()-started,compiled_depth=isa.depth(),
                two_qubit_gates=sum(len(x.qubits)==2 and not getattr(x.operation,'_directive',False) for x in isa.data),
                **metrics))
            save(out/f'counts_{index:03d}_{name}.json',counts)
        write_csv(out/'results.csv',rows)
        print('Noise',index+1,'/',len(selected),row['id'],flush=True)
    save(out/'COMPLETE.json',{'selected_circuits':len(selected),'executed':sum(r['status']=='EXECUTED' for r in rows),
         'skipped':sum(r['status']!='EXECUTED' for r in rows)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=ROOT/'results/main')
    p.add_argument('--controls',action='store_true')
    args=p.parse_args();run(args.source,args.controls)
