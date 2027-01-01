"""Backend helpers independent of identically named legacy study modules."""
import os,json
from pathlib import Path
from qiskit.transpiler import Target
def restricted_target(backend,n):
    source=backend.target;qp=source.qubit_properties[:n] if source.qubit_properties else None
    target=Target(num_qubits=n,dt=source.dt,qubit_properties=qp)
    for name in ['rz','sx','x','id','measure','reset','cz' if 'cz' in source.operation_names else 'cx']:
        if name not in source.operation_names:continue
        props={q:p for q,p in source[name].items() if q is not None and all(i<n for i in q)}
        if props:target.add_instruction(source.operation_from_name(name),props,name=name)
    if target.build_coupling_map() is not None and not target.build_coupling_map().is_connected():raise ValueError('Physical prefix disconnected')
    return target
def parametric_noise(one,two,readout):
    from qiskit_aer.noise import NoiseModel,depolarizing_error,ReadoutError
    n=NoiseModel();n.add_all_qubit_quantum_error(depolarizing_error(one,1),['sx','x']);n.add_all_qubit_quantum_error(depolarizing_error(two,2),['cx','cz']);n.add_all_qubit_readout_error(ReadoutError([[1-readout,readout],[readout,1-readout]]));return n
def service(config):
    from qiskit_ibm_runtime import QiskitRuntimeService
    token=os.environ.get('IBM_QUANTUM_API_KEY');instance=os.environ.get('IBM_QUANTUM_INSTANCE') or config.get('instance')
    if not token:
        credentials=json.loads(Path(config['api_key_file']).read_text(encoding='utf-8-sig'))
        if isinstance(credentials,str):token=credentials
        else:
            token=next((credentials.get(k) for k in ['apikey','api_key','apiKey','token'] if isinstance(credentials.get(k),str) and credentials[k].strip()),None)
            instance=instance or credentials.get('instance') or credentials.get('crn')
    if not token:raise ValueError('External IBM credential missing')
    args=dict(channel='ibm_quantum_platform',token=token.strip())
    if instance:args['instance']=instance
    return QiskitRuntimeService(**args)
