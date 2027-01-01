"""Qiskit circuits for encoded blocks, compilation on the S5 ibm_fez target, noisy simulation.

* The S5 calibration snapshot is loaded through nisq_analysis/common.py (read-only import).
* `operable_target` rebuilds the FakeFez target with the S5 properties and REMOVES every
  instruction that touches an inoperable element of S5 (qubits 72 and 148: sx error 1.0;
  coupler 32-33: CZ error 1.0), i.e. the F2 fix.  Any compiled circuit is additionally checked
  with `uses_inoperable` and rejected if it touches one of them.
* Noise: NoiseModel.from_backend of that target (depolarising + thermal relaxation per gate,
  as in nisq_analysis/transpilation_study.py), exact density-matrix probabilities, then the
  asymmetric per-qubit readout confusion of S5 applied analytically.  Idle-time decoherence
  is not modelled.
"""
from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np

from instances import REPO

if str(REPO / 'nisq_analysis') not in sys.path:
    sys.path.insert(0, str(REPO / 'nisq_analysis'))

BAD_QUBITS = {72, 148}
BAD_EDGES = {(32, 33)}


def qaoa_circuit(eb, gammas, betas, scale, measure=False):
    from qiskit import QuantumCircuit
    nq = eb.nq
    qc = QuantumCircuit(nq, nq) if measure else QuantumCircuit(nq)
    qc.h(range(nq))
    terms = sorted(((tuple(sorted(k)), v) for k, v in eb.ising().items() if k), key=lambda t: (len(t[0]), t[0]))
    for g, b in zip(gammas, betas):
        for qs_, h in terms:
            theta = 2.0 * float(g) * h / scale
            if len(qs_) == 1:
                qc.rz(theta, qs_[0])
            elif len(qs_) == 2:
                qc.rzz(theta, qs_[0], qs_[1])
            else:
                chain = list(zip(qs_[:-1], qs_[1:]))
                for a, c in chain:
                    qc.cx(a, c)
                qc.rz(theta, qs_[-1])
                for a, c in reversed(chain):
                    qc.cx(a, c)
        qc.rx(2.0 * float(b), range(nq))
    if measure:
        qc.measure(range(nq), range(nq))
    return qc


def _ok(qargs):
    if any(q in BAD_QUBITS for q in qargs):
        return False
    return not (len(qargs) == 2 and tuple(sorted(qargs)) in BAD_EDGES)


@lru_cache(maxsize=1)
def calibration():
    import common as C  # nisq_analysis/common.py
    return C.load_snapshot('S5')


@lru_cache(maxsize=1)
def operable_target():
    from qiskit.transpiler import Target
    from qiskit_ibm_runtime.fake_provider import FakeFez
    cal = calibration()
    fake = FakeFez()
    fake._props_dict = cal.props
    fake._target = None
    full = fake.target
    t = Target(description='ibm_fez S5 operable subset', num_qubits=full.num_qubits, dt=full.dt,
               qubit_properties=full.qubit_properties)
    for name in full.operation_names:
        if name in ('for_loop', 'if_else', 'switch_case'):
            continue
        props = {q: p for q, p in full[name].items() if q is not None and _ok(q)}
        t.add_instruction(full.operation_from_name(name), props, name=name)
    return t


def uses_inoperable(isa) -> bool:
    for inst in isa.data:
        if inst.operation.name == 'barrier':
            continue
        qargs = tuple(isa.find_bit(q).index for q in inst.qubits)
        if not _ok(qargs):
            return True
    return False


def compile_isa(qc, seed=9800000):
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=3, target=operable_target(), seed_transpiler=seed)
    isa = pm.run(qc)
    if uses_inoperable(isa):
        raise AssertionError('compiled circuit touches an inoperable S5 element')
    return isa


def measured_physical(isa):
    out = {}
    for inst in isa.data:
        if inst.operation.name == 'measure':
            out[isa.find_bit(inst.clbits[0]).index] = isa.find_bit(inst.qubits[0]).index
    return [out[i] for i in sorted(out)]


def two_qubit_stats(isa):
    names = [i.operation.name for i in isa.data if len(i.qubits) == 2 and i.operation.name != 'barrier']
    return dict(cz=names.count('cz'), two_qubit=len(names),
                depth=isa.depth(lambda x: x.operation.name != 'barrier'),
                depth_2q=isa.depth(lambda x: len(x.qubits) == 2 and x.operation.name != 'barrier'))


def _strip(isa):
    from qiskit import QuantumCircuit
    qc = isa.remove_final_measurements(inplace=False)
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == 'global_phase':
            out.global_phase += inst.operation.params[0]
        else:
            out.append(inst)
    return out


def ideal_probs_isa(isa, phys):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    qc = _strip(isa)
    active = sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits} | set(phys))
    small = QuantumCircuit(len(active))
    remap = {p: i for i, p in enumerate(active)}
    for inst in qc.data:
        if inst.operation.name == 'barrier':
            continue
        small.append(inst.operation, [remap[qc.find_bit(q).index] for q in inst.qubits])
    return Statevector(small).probabilities([remap[p] for p in phys])


@lru_cache(maxsize=1)
def noise_setup():
    from qiskit.providers import BackendV2, Options
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    target = operable_target()

    class _TB(BackendV2):
        def __init__(self, tg):
            super().__init__(name='ibm_fez_S5_operable')
            self._t = tg

        @property
        def target(self):
            return self._t

        @property
        def max_circuits(self):
            return None

        @classmethod
        def _default_options(cls):
            return Options()

        def run(self, *a, **k):
            raise NotImplementedError('offline only')

    noise = NoiseModel.from_backend(_TB(target))
    sim = AerSimulator(method='density_matrix', max_parallel_threads=1)
    return noise, sim


def readout_forward(p, phys, cal):
    n = len(phys)
    t = p.reshape((2,) * n)
    for k, q in enumerate(phys):
        a = np.array([[1 - cal.p01[q], cal.p10[q]], [cal.p01[q], 1 - cal.p10[q]]])
        t = np.moveaxis(np.tensordot(a, t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    return t.reshape(-1)


def noisy_probs(isa):
    from qiskit_aer.library import SaveProbabilities
    noise, sim = noise_setup()
    phys = measured_physical(isa)
    qc = _strip(isa)
    qc.append(SaveProbabilities(len(phys)), [qc.qubits[p] for p in phys])
    p = np.asarray(sim.run(qc, noise_model=noise, shots=1).result().data()['probabilities'], float)
    p = np.maximum(p, 0)
    p = p / p.sum()
    return readout_forward(p, phys, calibration()), phys
