"""Shared helpers for track TA7 (NISQ noise, suppression and mitigation).

Nothing here contacts IBM. Calibration data come from the frozen snapshots read by
nisq_analysis/common.py; problem instances come from the SBRC hardware plan
(effectiveness_study/results/hardware/plan.json: offloading coupled_v2 n=8 and channels
n=6 spread/clustered) or from SBRC generators with new seeds. Existing study code is
imported, never modified.

Label convention for every number produced by this track:
  [HW] hardware measured, [SIM-ID] ideal simulation, [SIM-R] noisy simulation,
  [COMP] compile-only, [PROJ] projection, [HIP] hypothesis.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

NM = Path(__file__).resolve().parent
REPO = NM.parent
RESULTS = NM / 'results'
sys.path.insert(0, str(REPO / 'nisq_analysis'))
sys.path.insert(0, str(REPO / 'effectiveness_study'))

import common as C  # noqa: E402  (nisq_analysis/common.py, read-only)
from hardware import H, bitprobs, ch, decode, feasibility_mask, load, qa  # noqa: E402,F401
import campaign as _campaign  # noqa: E402  (already imported by hardware)

off = _campaign.off
payload_model = _campaign.payload_model

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Delay  # noqa: E402
from qiskit.circuit.library import RZZGate, XGate, YGate  # noqa: E402
from qiskit.quantum_info import Statevector, average_gate_fidelity  # noqa: E402
from qiskit.transpiler import InstructionProperties, PassManager, Target, generate_preset_pass_manager  # noqa: E402
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay, PadDynamicalDecoupling  # noqa: E402

INOPERABLE_THRESHOLD = 0.5
FORBIDDEN_NAME_PREFIXES = ('tiny_exact', 'small_medium', 'medium_high', 'larger_high')


# ----------------------------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------------------------
def now_utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_versions():
    import importlib.metadata as md
    out = {'python': sys.version.split()[0], 'platform': platform.platform()}
    for name in ['qiskit', 'qiskit-aer', 'qiskit-ibm-runtime', 'numpy', 'scipy', 'pandas', 'matplotlib']:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


INPUT_FILES = {
    'snapshot_S5': 'effectiveness_study/results/hardware/round1/backend_properties.json',
    'snapshot_S3': 'ibm_quantum/runs/replication_coupled/round2_basic/backend_properties.json',
    'hardware_plan': 'effectiveness_study/results/hardware/plan.json',
    'round1_order': 'effectiveness_study/results/hardware/round1/order.json',
    'round1_circuits': 'effectiveness_study/results/hardware/round1/circuits.qpy',
    'replication_plan': 'ibm_quantum/runs/replication_coupled/plan.json',
    'replication_circuits': 'ibm_quantum/runs/replication_coupled/circuits.qpy',
    'nisq_common': 'nisq_analysis/common.py',
    'hardware_py': 'effectiveness_study/hardware.py',
    'algorithms_py': 'uav_channel_reconfiguration/algorithms.py',
    'model_py': 'uav_channel_reconfiguration/model.py',
}


class Manifest:
    """Manifest JSON with script hash, args, seeds, versions, UTC start/end and CPU count."""

    def __init__(self, script, args, seeds, outdir, extra_inputs=()):
        self.path = Path(outdir) / 'manifest.json'
        self.data = dict(script=str(Path(script).relative_to(REPO)).replace('\\', '/'),
                         script_sha256=sha256_file(script),
                         core_sha256=sha256_file(NM / 'nm_core.py'),
                         args=args, seeds=seeds, packages=package_versions(),
                         host_cpu_count=os.cpu_count(), started_utc=now_utc(), finished_utc=None,
                         inputs={k: dict(path=v, sha256=sha256_file(REPO / v)) for k, v in INPUT_FILES.items()
                                 if (REPO / v).exists()},
                         note='Offline study; no IBM contact; no job submission.')
        for rel in extra_inputs:
            self.data['inputs'][rel] = dict(path=rel, sha256=sha256_file(REPO / rel))
        Path(outdir).mkdir(parents=True, exist_ok=True)
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.data, indent=2, default=str), encoding='utf-8')

    def finish(self, **summary):
        self.data['finished_utc'] = now_utc()
        self.data['summary'] = summary
        self.write()


def assert_sbrc_name(name):
    if any(str(name).startswith(p) for p in FORBIDDEN_NAME_PREFIXES):
        raise ValueError(f'IJNM instance name refused by originality rule: {name}')


# ----------------------------------------------------------------------------------------
# Device / calibration
# ----------------------------------------------------------------------------------------
class Device:
    """ibm_fez Target built from one calibration snapshot, with inoperable elements removed.

    Inoperable = qubit with sx/x/readout error >= 0.5, or CZ coupler with error >= 0.5
    (S5: qubits 72, 148 and coupler 32-33). They are removed from every instruction of the
    Target, so no compiled circuit can place a gate there; check_operable() re-verifies.
    """

    def __init__(self, snapshot='S5'):
        from qiskit_ibm_runtime.fake_provider import FakeFez
        from qiskit_ibm_runtime.models import BackendProperties
        from qiskit_ibm_runtime.utils.backend_converter import convert_to_target
        self.snapshot = snapshot
        self.cal = C.load_snapshot(snapshot)
        full = convert_to_target(FakeFez().configuration(), BackendProperties.from_dict(self.cal.props),
                                 include_control_flow=False, include_fractional_gates=False)
        self.full_target = full
        self.bad_qubits = {int(q) for q in range(self.cal.n)
                           if (self.cal.sx[q] >= INOPERABLE_THRESHOLD or self.cal.readout[q] >= INOPERABLE_THRESHOLD
                               or (full['x'].get((q,)) is not None and full['x'][(q,)].error >= INOPERABLE_THRESHOLD))}
        self.bad_edges = {tuple(sorted(e)) for e, v in self.cal.cz.items() if v >= INOPERABLE_THRESHOLD}
        self.target = self._filtered(full, add_y=False)
        self.target_dd = self._filtered(full, add_y=True)
        self.dt = full.dt
        # Coherence (seconds); T2 clipped to the physical bound 2*T1 (as Aer does).
        self.t1 = self.cal.t1 * 1e-6
        self.t2 = np.minimum(self.cal.t2 * 1e-6, 2 * self.t1)
        self.p01 = self.cal.p01.copy()
        self.p10 = self.cal.p10.copy()
        self.edges = sorted({tuple(sorted(q)) for q in self.target['cz'] if q is not None})

    def _filtered(self, t, add_y):
        nt = Target(num_qubits=t.num_qubits, dt=t.dt, qubit_properties=t.qubit_properties,
                    granularity=t.granularity, min_length=t.min_length, pulse_alignment=t.pulse_alignment,
                    acquire_alignment=t.acquire_alignment)
        for name in t.operation_names:
            props = {}
            for qargs, p in t[name].items():
                if qargs is not None:
                    if set(qargs) & self.bad_qubits:
                        continue
                    if len(qargs) == 2 and tuple(sorted(qargs)) in self.bad_edges:
                        continue
                props[qargs] = p
            nt.add_instruction(t.operation_from_name(name), props, name=name)
        if add_y:
            nt.add_instruction(YGate(), {q: InstructionProperties(duration=p.duration, error=p.error)
                                         for q, p in nt['x'].items()}, name='y')
        return nt

    def gate(self, name, qargs):
        """(error, duration_s) of a native instruction on physical qargs."""
        key = 'x' if name == 'y' else name
        p = self.full_target[key].get(tuple(qargs))
        if p is None and len(qargs) == 2:
            p = self.full_target[key].get(tuple(reversed(qargs)))
        if p is None:
            raise KeyError(f'{name} not defined on {qargs}')
        return float(p.error or 0.0), float(p.duration or 0.0)

    def check_operable(self, circuit):
        """Raise if any instruction touches an inoperable qubit or coupler."""
        for inst in circuit.data:
            if inst.operation.name in ('barrier',):
                continue
            qs = [circuit.find_bit(q).index for q in inst.qubits]
            if inst.operation.name == 'delay':
                continue
            if set(qs) & self.bad_qubits:
                raise AssertionError(f'gate {inst.operation.name} on inoperable qubit {qs}')
            if len(qs) == 2 and tuple(sorted(qs)) in self.bad_edges:
                raise AssertionError(f'gate {inst.operation.name} on inoperable coupler {qs}')
        return True

    def log_esp(self, isa, phys, lam=1.0):
        """Gate + readout estimated success probability (log), errors scaled by lam [COMP/PROJ]."""
        total = 0.0
        for inst in isa.data:
            name = inst.operation.name
            if name in ('barrier', 'measure', 'delay', 'rz'):
                continue
            qargs = [isa.find_bit(q).index for q in inst.qubits]
            err, _ = self.gate(name, qargs)
            total += np.log1p(-min(lam * err, 0.999999))
        for q in phys:
            total += np.log1p(-min(lam * self.cal.readout[q], 0.999999))
        return float(total)


# ----------------------------------------------------------------------------------------
# Instances (SBRC hardware plan only)
# ----------------------------------------------------------------------------------------
@dataclass
class Instance:
    name: str
    problem: str
    family: str
    model: object
    energies: np.ndarray
    valid: np.ndarray
    reference: float
    payload: dict | None = None

    @property
    def n(self):
        return self.model.qubits

    @property
    def uniform_energy(self):
        return float(self.energies.mean())

    def good_mask(self, gap=0.05):
        return self.valid & (self.energies <= self.reference + gap * max(abs(self.reference), 1e-12) + 1e-7)

    def optimal_mask(self):
        return self.valid & (np.abs(self.energies - self.reference) < 1e-7)


def instance_from_case(case):
    assert_sbrc_name(case['instance'])
    if case['problem'] == 'offloading':
        m = payload_model(case['payload'])
        e = ch.all_energies(m)
        valid = feasibility_mask(case['payload'])
        fam = 'offloading'
    else:
        m = ch.ChannelModel.deserialize(case['model'])
        e = ch.all_energies(m)
        valid = np.ones(len(e), bool)
        fam = case['family']
    ref = float(e[valid].min())
    if 'optimum' in case:
        assert abs(ref - case['optimum']) < 1e-6 * max(1, abs(ref)), 'optimum mismatch'
    return Instance(case['instance'], case['problem'], fam, m, e, valid, ref, case.get('payload'))


def hardware_plan_instances():
    """The 20 SBRC hardware-plan instances (10 offloading n=8, 5 spread + 5 clustered channels n=6)."""
    cases = load(H / 'cases.json')
    return [instance_from_case(c) for c in cases]


def heldout_instances():
    """New-seed instances from the same SBRC generators, used ONLY to set LR-QAOA ramp slopes."""
    out = []
    for fam, base in [('spread', 9700600), ('clustered', 9701600)]:
        for k in range(2):
            seed = base + k
            data = ch.scenario(fam, 6, seed)
            train = ch.build_model(data, 0, np.arange(6) % 2)
            previous, _ = ch.local_search(train, np.arange(6) % 2)
            m = ch.build_model(data, 1, previous)
            e = ch.all_energies(m)
            out.append(Instance(f'heldout_channels_{fam}_6_{seed}', 'channels', fam, m, e,
                                np.ones(len(e), bool), float(e.min())))
    for k in range(3):
        seed = 9700800 + k
        payload, _ = off.coupled_instance(8, seed)
        m = payload_model(payload)
        e = ch.all_energies(m)
        valid = feasibility_mask(payload)
        out.append(Instance(f'heldout_offloading_8_{seed}', 'offloading', 'offloading', m, e, valid,
                            float(e[valid].min()), payload))
    return out


# ----------------------------------------------------------------------------------------
# Angles
# ----------------------------------------------------------------------------------------
def lr_angles(p, dgamma, dbeta):
    """Linear-ramp schedule (training-free), after montanezbarrera2025lrqaoa.

    gamma_k = (k/p) * dgamma, beta_k = -(1 - (k-1)/p) * dbeta, k = 1..p.  The minus sign maps
    the adiabatic convention onto this code's mixer exp(-i beta X) (the (gamma, beta) ->
    (-gamma, -beta) symmetry makes the overall sign choice immaterial for probabilities).
    """
    k = np.arange(1, p + 1)
    return (k / p * dgamma).tolist(), (-(1 - (k - 1) / p) * dbeta).tolist()


def ideal_probs_logical(inst, gammas, betas, start=None):
    return np.abs(qa.state(inst.model, gammas, betas, energies=inst.energies, start=start)) ** 2


# ----------------------------------------------------------------------------------------
# Compilation, scheduling, compaction
# ----------------------------------------------------------------------------------------
def compile_noise_aware(logical, device, seeds=(9700000, 9700001, 9700002)):
    """Preset opt. 3 on the filtered S5 Target; keep the seed with max gate+readout ESP."""
    best, best_score = None, -np.inf
    for s in seeds:
        isa = generate_preset_pass_manager(target=device.target, optimization_level=3, seed_transpiler=s).run(logical)
        device.check_operable(isa)
        score = device.log_esp(isa, C.measured_physical_qubits(isa))
        if score > best_score:
            best, best_score = isa, score
    return best


def schedule(isa, device, dd=None):
    """ALAP schedule with explicit delays; dd in {None, 'XX', 'XY4'} inserts DD on idle windows."""
    if dd is None:
        pm = PassManager([ALAPScheduleAnalysis(target=device.target), PadDelay(target=device.target)])
    else:
        seq = {'XX': [XGate(), XGate()], 'XY4': [XGate(), YGate(), XGate(), YGate()]}[dd]
        pm = PassManager([ALAPScheduleAnalysis(target=device.target_dd),
                          PadDynamicalDecoupling(target=device.target_dd, dd_sequence=seq)])
    return pm.run(isa)


@dataclass
class Compact:
    """Measurement-free circuit on the active physical qubits only."""
    circuit: QuantumCircuit
    phys: list            # small index -> physical qubit
    measured: list        # small indices measured into clbit 0..n-1
    starts: list | None = None   # start time (dt) per instruction when scheduled
    durations: list | None = None
    total_dt: int | None = None


def compact(circ, device=None, scheduled=False):
    measured_phys = C.measured_physical_qubits(circ)
    active = set(measured_phys)
    for inst in circ.data:
        if inst.operation.name not in ('delay', 'barrier', 'measure'):
            active |= {circ.find_bit(q).index for q in inst.qubits}
    phys = sorted(active)
    remap = {p: i for i, p in enumerate(phys)}
    small = QuantumCircuit(len(phys))
    starts = [] if scheduled else None
    durs = [] if scheduled else None
    st = circ.op_start_times if scheduled else None
    total = 0
    for k, inst in enumerate(circ.data):
        name = inst.operation.name
        if name in ('barrier', 'measure'):
            continue
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if not set(qs) <= active:
            continue
        small.append(inst.operation, [remap[q] for q in qs])
        if scheduled:
            if name == 'delay':
                d = int(inst.operation.duration)
            elif name == 'rz':
                d = 0
            else:
                d = int(round(device.gate(name, qs)[1] / device.dt))
            starts.append(int(st[k]))
            durs.append(d)
            total = max(total, int(st[k]) + d)
    return Compact(small, phys, [remap[p] for p in measured_phys], starts, durs, total if scheduled else None)


def ideal_probs_compact(cp):
    qc = QuantumCircuit(cp.circuit.num_qubits)
    for inst in cp.circuit.data:
        if inst.operation.name != 'delay':
            qc.append(inst.operation, inst.qubits)
    return Statevector(qc).probabilities(cp.measured)


def duration_ns(cp, device):
    return float(cp.total_dt * device.dt * 1e9)


def two_qubit_count(circ):
    return sum(1 for i in circ.data if len(i.qubits) == 2 and i.operation.name not in ('barrier',))


# ----------------------------------------------------------------------------------------
# Noise models
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NoiseSpec:
    """One noise configuration, all magnitudes taken from the device snapshot.

    dep2q/dep1q: 'none' | 'complement' (depolarizing part so that gate infidelity equals the
                 reported error after relaxation, as Aer's from_backend) | 'full' (whole
                 reported error as depolarizing).
    gate_relax / idle_relax: 'none' | 'thermal' (T1,T2) | 'ad' (T1 only) | 'pd' (pure dephasing).
    lam scales gate and readout errors by lam and decoherence rates by lam (T -> T/lam).
    """
    name: str
    dep2q: str = 'none'
    dep1q: str = 'none'
    gate_relax: str = 'none'
    idle_relax: str = 'none'
    readout: bool = False
    lam: float = 1.0
    label: str = '[SIM-R]'


def _full(name, lam=1.0, label='[SIM-R]'):
    return NoiseSpec(name, 'complement', 'complement', 'thermal', 'thermal', True, lam, label)


NOISE_SPECS = {
    'ideal': NoiseSpec('ideal', label='[SIM-ID]'),
    'S5_full': _full('S5_full'),
    'S5_gate_only': NoiseSpec('S5_gate_only', 'complement', 'complement', 'thermal', 'none', True),
    'lam0.5': _full('lam0.5', 0.5, '[PROJ]'),
    'lam0.2': _full('lam0.2', 0.2, '[PROJ]'),
    'lam0.1': _full('lam0.1', 0.1, '[PROJ]'),
    'dep2q_only': NoiseSpec('dep2q_only', dep2q='full'),
    'dep1q_only': NoiseSpec('dep1q_only', dep1q='full'),
    'amp_damp_only': NoiseSpec('amp_damp_only', gate_relax='ad', idle_relax='ad'),
    'phase_damp_only': NoiseSpec('phase_damp_only', gate_relax='pd', idle_relax='pd'),
    'relax_idle_only': NoiseSpec('relax_idle_only', gate_relax='thermal', idle_relax='thermal'),
    'readout_only': NoiseSpec('readout_only', readout=True),
}


def _t1t2(device, q, mode, lam):
    t1, t2 = device.t1[q] / lam, device.t2[q] / lam
    if mode == 'thermal':
        return t1, t2
    if mode == 'ad':
        return t1, 2 * t1
    if mode == 'pd':
        inv_phi = max(1.0 / t2 - 1.0 / (2 * t1), 0.0)
        return np.inf, (1.0 / inv_phi if inv_phi > 0 else np.inf)
    raise ValueError(mode)


class NoiseBuilder:
    """Builds (and caches) Aer noise models for compact circuits."""

    def __init__(self, device):
        self.device = device
        self._cache = {}

    def _relax(self, q, tau, mode, lam):
        from qiskit_aer.noise import thermal_relaxation_error
        t1, t2 = _t1t2(self.device, q, mode, lam)
        if not np.isfinite(t2) and not np.isfinite(t1):
            return None
        if not np.isfinite(t2):
            t2 = 2 * t1
        return thermal_relaxation_error(t1, t2, tau)

    def gate_error(self, spec, name, phys_qargs):
        key = (spec, name, tuple(phys_qargs))
        if key in self._cache:
            return self._cache[key]
        from qiskit_aer.noise import depolarizing_error
        err, tau = self.device.gate(name, phys_qargs)
        err = min(spec.lam * err, 2 / 3 if len(phys_qargs) == 1 else 0.8)  # max average infidelity d/(d+1)
        relax = None
        if spec.gate_relax != 'none':
            parts = [self._relax(q, tau, spec.gate_relax, spec.lam) for q in phys_qargs]
            if all(p is not None for p in parts):
                relax = parts[0]
                for p in parts[1:]:
                    relax = relax.expand(p)
        mode = spec.dep2q if len(phys_qargs) == 2 else spec.dep1q
        dep = None
        d = 2 ** len(phys_qargs)
        if mode == 'full':
            dep = depolarizing_error(d * err / (d - 1), len(phys_qargs)) if err > 0 else None
        elif mode == 'complement':
            r_fid = average_gate_fidelity(relax) if relax is not None else 1.0
            if err > 1 - r_fid:
                dep = depolarizing_error(d * (err - (1 - r_fid)) / (d * r_fid - 1), len(phys_qargs))
        out = None
        for e in (dep, relax):
            if e is not None:
                out = e if out is None else out.compose(e)
        self._cache[key] = out
        return out

    def noise_model(self, spec, cp):
        from qiskit_aer.noise import NoiseModel
        nm = NoiseModel(basis_gates=['cz', 'sx', 'x', 'y', 'rz', 'rzz', 'id', 'delay', 'unitary'])
        seen = set()
        for inst in cp.circuit.data:
            name = inst.operation.name
            if name not in ('cz', 'sx', 'x', 'y'):
                continue
            qs = tuple(cp.circuit.find_bit(q).index for q in inst.qubits)
            if (name, qs) in seen:
                continue
            seen.add((name, qs))
            e = self.gate_error(spec, name, [cp.phys[i] for i in qs])
            if e is not None:
                nm.add_quantum_error(e, name, list(qs))
        return nm

    def with_idle(self, spec, cp, circuit=None):
        """Insert idle relaxation after each delay (RelaxationNoisePass) when spec asks for it."""
        circuit = cp.circuit if circuit is None else circuit
        if spec.idle_relax == 'none':
            return circuit
        from qiskit_aer.noise import RelaxationNoisePass
        t1s, t2s = [], []
        for p in cp.phys:
            t1, t2 = _t1t2(self.device, p, spec.idle_relax, spec.lam)
            if not np.isfinite(t1) and not np.isfinite(t2):
                t1, t2 = 1e9, 2e9
            elif not np.isfinite(t2):
                t2 = 2 * t1
            if not np.isfinite(t1):
                t1 = 1e9  # effectively no amplitude damping
                t2 = min(t2, 2 * t1)
            t1s.append(t1)
            t2s.append(t2)
        return PassManager([RelaxationNoisePass(t1s, t2s, dt=self.device.dt, op_types=[Delay])]).run(circuit)

    def readout_forward(self, p, cp, spec):
        if not spec.readout:
            return p
        n = len(cp.measured)
        t = p.reshape((2,) * n)
        for k, small in enumerate(cp.measured):
            q = cp.phys[small]
            a01, a10 = min(spec.lam * self.device.p01[q], 0.5), min(spec.lam * self.device.p10[q], 0.5)
            a = np.array([[1 - a01, a10], [a01, 1 - a10]])
            t = np.moveaxis(np.tensordot(a, t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
        return t.reshape(-1)


_SIM = {}


def simulator():
    if 'dm' not in _SIM:
        from qiskit_aer import AerSimulator
        _SIM['dm'] = AerSimulator(method='density_matrix', max_parallel_threads=1)
        _SIM['sv'] = AerSimulator(method='statevector', max_parallel_threads=1)
    return _SIM['dm']


def simulate(cp, spec, builder, circuit=None):
    """Exact output distribution over the measured clbits (readout applied analytically)."""
    from qiskit_aer.library import SaveProbabilities
    circuit = cp.circuit if circuit is None else circuit
    if spec.name == 'ideal' or (spec.dep2q == spec.dep1q == spec.gate_relax == spec.idle_relax == 'none'):
        qc = QuantumCircuit(circuit.num_qubits)
        for inst in circuit.data:
            if inst.operation.name != 'delay':
                qc.append(inst.operation, inst.qubits)
        p = Statevector(qc).probabilities(cp.measured) if not any(
            i.operation.name not in ('rz', 'sx', 'x', 'y', 'cz', 'rzz', 'h', 'ry', 'rx', 'unitary')
            for i in qc.data) else None
        if p is None:
            raise ValueError('unexpected instruction in ideal path')
        return builder.readout_forward(np.asarray(p, float), cp, spec)
    qc = builder.with_idle(spec, cp, circuit)
    qc = qc.copy()
    qc.append(SaveProbabilities(len(cp.measured)), [qc.qubits[i] for i in cp.measured])
    nm = builder.noise_model(spec, Compact(circuit, cp.phys, cp.measured))
    res = simulator().run(qc, noise_model=nm, shots=1).result()
    p = np.asarray(res.data()['probabilities'], float)
    p = np.maximum(p, 0)
    p /= p.sum()
    return builder.readout_forward(p, cp, spec)


# ----------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------
def quality_metrics(p, inst, ideal=None):
    """Per-distribution metrics; p may be a quasi-probability vector (then labelled as such)."""
    e = inst.energies
    good = inst.good_mask(0.05)
    out = dict(p_quality5=float(p[good].sum()), p_optimal=float(p[inst.optimal_mask()].sum()),
               p_feasible=float(p[inst.valid].sum()), energy=float(p @ e))
    span = inst.uniform_energy - inst.reference
    out['energy_quality'] = float((inst.uniform_energy - out['energy']) / span) if span > 0 else float('nan')
    if ideal is not None:
        out['tv_to_ideal'] = float(0.5 * np.abs(p - ideal).sum())
    return out


# ----------------------------------------------------------------------------------------
# Statistics (instance is the unit)
# ----------------------------------------------------------------------------------------
def wilcoxon_paired(diff):
    from scipy.stats import wilcoxon
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    nz = diff[np.abs(diff) > 1e-12]
    out = dict(n=int(len(diff)), n_nonzero=int(len(nz)), mean=float(diff.mean()) if len(diff) else float('nan'),
               median=float(np.median(diff)) if len(diff) else float('nan'),
               positive=int((diff > 1e-12).sum()), negative=int((diff < -1e-12).sum()))
    if len(nz) == 0:
        out.update(p=1.0, rank_biserial=0.0, dz=0.0)
        return out
    res = wilcoxon(nz)
    ranks = np.argsort(np.argsort(np.abs(nz))) + 1.0
    # average ranks for ties
    from scipy.stats import rankdata
    ranks = rankdata(np.abs(nz))
    wp, wn = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    sd = diff.std(ddof=1) if len(diff) > 1 else float('nan')
    out.update(p=float(res.pvalue), rank_biserial=float((wp - wn) / (wp + wn)),
               dz=float(diff.mean() / sd) if sd and sd > 0 else float('nan'))
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def bootstrap_ci(x, stat=np.mean, B=5000, seed=20261213, alpha=0.05):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    vals = np.apply_along_axis(stat, 1, x[idx]) if stat is not np.mean else x[idx].mean(axis=1)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def cluster_bootstrap_ci(values, clusters, B=5000, seed=20261213, alpha=0.05):
    values = np.asarray(values, float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    groups = [values[clusters == c] for c in uniq]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        stats.append(np.concatenate([groups[i] for i in pick]).mean())
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def json_dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray)
                                     else (float(x) if isinstance(x, (np.floating,)) else
                                           (int(x) if isinstance(x, np.integer) else str(x)))),
                          encoding='utf-8')


# Pessimistic sensitivity models (A7/F3: the S5 model is optimistic versus hardware).
NOISE_SPECS['lam2'] = _full('lam2', 2.0, '[SIM-R-sens]')
NOISE_SPECS['lam4'] = _full('lam4', 4.0, '[SIM-R-sens]')
