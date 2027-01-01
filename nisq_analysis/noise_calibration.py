"""T09: calibrate and validate the snapshot noise model against round-1 hardware data [HW].

Model family (all labelled [SIM-R]): the ibm_fez snapshot Target (v3, without inoperable elements) turned into an
Aer NoiseModel by ``NoiseModel.from_backend`` (depolarizing + thermal relaxation per gate), the asymmetric readout
confusion applied analytically (as v2), and five simple knobs:
    s2    multiplies every two-qubit gate error (cz, rzz)
    s1    multiplies every single-qubit gate error (sx, x, id)
    sro   multiplies the readout assignment probabilities P(1|0), P(0|1)
    sT    divides T1 and T2 (sT > 1 = faster decoherence, during gates and idle)
    idle  0/1: insert the ALAP-scheduled idle periods as Delay instructions. NoiseModel.from_backend attaches
          qiskit_aer.noise.RelaxationNoisePass to Delay, so idle qubits relax with the (scaled) T1/T2.
The unfitted v2 model is s2=s1=sro=sT=1, idle=0.

Fit: maximum likelihood of the measured counts of the executed S0 circuits (round 1, 1024 shots) on a TRAINING half
of the instances (split by instance, stratified by problem/family, seed SPLIT_SEED); evaluation out of sample on the
TEST half: bias of p_quality5 (sim - HW) with instance-bootstrap CIs, Spearman by circuit (instance-cluster
bootstrap) and by instance, TV sim-vs-HW against the shot-noise floor, NLL per shot; compared with the unfitted S5
model, the unfitted model + idle relaxation and the ideal distribution. Hardware data are read-only.

Run:  python noise_calibration.py --smoke            (tiny, writes results/v3/smoke/)
      python noise_calibration.py --workers 4        (full; writes results/v3/noise_fit.json, noise_validation_*.csv)
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.circuit import Delay
from qiskit.transpiler import InstructionProperties, Target
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveProbabilities
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.models.backend_properties import BackendProperties  # noqa: F401  (version recorded)
from scipy import stats

import common as C
import swapnet as SN

sys.path.insert(0, str(C.REPO / 'effectiveness_study'))
from hardware import H, bitprobs, ch, decode, feasibility_mask, load, qa  # noqa: E402

V3 = C.OUT / 'v3'
SPLIT_SEED = 20261214
DEFAULT = dict(s2=1.0, s1=1.0, sro=1.0, sT=1.0, idle=0)
BOUNDS = (0.25, 8.0)
TWO_Q = ('cz', 'rzz')
ONE_Q = ('sx', 'x', 'id')


# --------------------------------------------------------------------------------------------
# Instance split (shared with calibration_aware: DEV = TRAIN, TEST = TEST)
# --------------------------------------------------------------------------------------------
def instance_split(instances, seed=SPLIT_SEED):
    """Stratified half split by instance id: offloading 5/5, channels spread 3/2, clustered 2/3 (dev/test)."""
    rng = np.random.default_rng(seed)
    groups = {'offloading': sorted(i for i in instances if i.startswith('offloading')),
              'spread': sorted(i for i in instances if '_spread_' in i),
              'clustered': sorted(i for i in instances if '_clustered_' in i)}
    take = {'offloading': len(groups['offloading']) // 2, 'spread': (len(groups['spread']) + 1) // 2,
            'clustered': len(groups['clustered']) // 2}
    dev = []
    for g in ('offloading', 'spread', 'clustered'):
        perm = rng.permutation(len(groups[g]))
        dev += [groups[g][i] for i in sorted(perm[:take[g]])]
    test = sorted(set(instances) - set(dev))
    return sorted(dev), test


# --------------------------------------------------------------------------------------------
# Scheduling (ALAP, target durations) -- shared with calibration_aware
# --------------------------------------------------------------------------------------------
def op_duration(target, name, qargs):
    if name in ('barrier', 'rz', 'global_phase') or name not in target.operation_names:
        return 0.0
    p = target[name].get(tuple(qargs))
    if p is None or p.duration is None:
        return 0.0
    return float(p.duration)


def alap_schedule(qc, target):
    """ALAP schedule of a circuit whose qubit indices match ``target``. Barriers synchronise their qubits.

    Returns dict(start, end per instruction index (None for barriers), total duration, per-qubit busy/idle time,
    gaps: list of (instruction index, qubit, idle seconds before it on that qubit)). Idle time of a qubit is counted
    from its first operation to its last one (for measured qubits the last one is the measurement); the leading
    idle period of ALAP (qubit still in |0>) is not counted."""
    data = [(inst.operation.name, tuple(qc.find_bit(q).index for q in inst.qubits)) for inst in qc.data]
    rev_ready = {}
    rev = [None] * len(data)
    for idx in range(len(data) - 1, -1, -1):
        name, qs = data[idx]
        if name == 'barrier':
            m = max((rev_ready.get(q, 0.0) for q in qs), default=0.0)
            for q in qs:
                rev_ready[q] = m
            continue
        d = op_duration(target, name, qs)
        s = max((rev_ready.get(q, 0.0) for q in qs), default=0.0)
        rev[idx] = (s, s + d)
        for q in qs:
            rev_ready[q] = s + d
    total = max(rev_ready.values(), default=0.0)
    start = [None if r is None else total - r[1] for r in rev]
    end = [None if r is None else total - r[0] for r in rev]
    last_end = {}
    busy, idle, gaps = {}, {}, []
    for idx, (name, qs) in enumerate(data):
        if start[idx] is None:
            continue
        d = end[idx] - start[idx]
        for q in qs:
            if q in last_end:
                g = start[idx] - last_end[q]
                if g > 1e-12:
                    gaps.append((idx, q, g))
                    idle[q] = idle.get(q, 0.0) + g
            busy[q] = busy.get(q, 0.0) + d
            last_end[q] = end[idx]
    return dict(start=start, end=end, total=total, busy=busy, idle=idle, gaps=gaps)


# --------------------------------------------------------------------------------------------
# Compact circuits, restricted / scaled targets and noise models
# --------------------------------------------------------------------------------------------
def compact_circuit(isa, phys):
    """Copy of a compiled circuit restricted to its active qubits (and measured ones), global phases absorbed,
    measurements kept (clbit k <- measured physical qubit phys[k]) for scheduling."""
    active = sorted({isa.find_bit(q).index for inst in isa.data if inst.operation.name != 'barrier'
                     for q in inst.qubits} | set(phys))
    remap = {p: i for i, p in enumerate(active)}
    small = QuantumCircuit(len(active), len(phys))
    for inst in isa.data:
        name = inst.operation.name
        if name == 'global_phase':
            small.global_phase += inst.operation.params[0]
            continue
        qs = [remap[isa.find_bit(q).index] for q in inst.qubits]
        if name == 'barrier':
            small.barrier(qs)
        elif name == 'measure':
            small.measure(qs[0], isa.find_bit(inst.clbits[0]).index)
        else:
            small.append(inst.operation, qs)
    small.global_phase += isa.global_phase
    return small, active, [remap[p] for p in phys]


def restrict_target(target, active, params=None):
    """Target on ``active`` physical qubits (re-indexed 0..k-1), errors scaled by params (see module docstring)."""
    params = dict(DEFAULT, **(params or {}))
    remap = {p: i for i, p in enumerate(active)}
    qps = []
    for p in active:
        qp = target.qubit_properties[p]
        t1, t2 = qp.t1 / params['sT'], qp.t2 / params['sT']
        qps.append(type(qp)(t1=t1, t2=min(t2, 2 * t1), frequency=qp.frequency))
    small = Target(num_qubits=len(active), dt=target.dt, qubit_properties=qps)
    for name in target.operation_names:
        items = target[name]
        if None in items or name in ('delay', 'reset'):
            continue
        op = target.operation_from_name(name)
        props = {}
        for qargs, pr in items.items():
            if all(q in remap for q in qargs):
                err = None if pr is None else pr.error
                if err is not None:
                    if name in TWO_Q:
                        err = min(err * params['s2'], 0.75)
                    elif name in ONE_Q:
                        err = min(err * params['s1'], 0.5)
                props[tuple(remap[q] for q in qargs)] = InstructionProperties(
                    duration=None if pr is None else pr.duration, error=err)
        if props:
            small.add_instruction(op, props, name=name)
    delay_op = target.operation_from_name('delay') if 'delay' in target.operation_names else Delay(0)
    small.add_instruction(delay_op, {(i,): None for i in range(len(active))}, name='delay')
    return small


_NOISE_CACHE = {}


def noise_model(target, active, params, key=None):
    """Aer NoiseModel for the restricted/scaled target (cached per process by key)."""
    params = dict(DEFAULT, **(params or {}))
    ck = (key, tuple(active), tuple(sorted((k, float(v)) for k, v in params.items())))
    if ck in _NOISE_CACHE:
        return _NOISE_CACHE[ck]
    small = restrict_target(target, active, params)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nm = NoiseModel.from_backend(SN.TargetBackend(small))
    if len(_NOISE_CACHE) > 256:
        _NOISE_CACHE.clear()
    _NOISE_CACHE[ck] = (nm, small)
    return nm, small


_SIM = {}


def simulator():
    if 'dm' not in _SIM:
        _SIM['dm'] = AerSimulator(method='density_matrix', max_parallel_threads=1)
    return _SIM['dm']


def readout_apply(p, p01, p10):
    """Analytic asymmetric readout: p01[k] = P(read 1 | 0) and p10[k] = P(read 0 | 1) of clbit k (little-endian)."""
    n = len(p01)
    t = p.reshape((2,) * n)
    for k in range(n):
        a = np.array([[1 - p01[k], p10[k]], [p01[k], 1 - p10[k]]])
        t = np.moveaxis(np.tensordot(a, t, axes=([1], [n - 1 - k])), 0, n - 1 - k)
    return t.reshape(-1)


def simulate(isa, target, cal, params=None, key=None, return_schedule=False):
    """[SIM-R] output distribution over the measured clbits of a compiled circuit (density matrix, exact)."""
    params = dict(DEFAULT, **(params or {}))
    phys = C.measured_physical_qubits(isa)
    small, active, mphys = compact_circuit(isa, phys)
    nm, st = noise_model(target, active, params, key)
    sched = alap_schedule(small, st) if params['idle'] or return_schedule else None
    gaps = {}
    if params['idle']:
        for idx, q, g in sched['gaps']:
            gaps.setdefault(idx, []).append((q, g))
    run = QuantumCircuit(small.num_qubits)
    run.global_phase = small.global_phase
    for idx, inst in enumerate(small.data):
        name = inst.operation.name
        qs = [small.find_bit(q).index for q in inst.qubits]
        for q, g in gaps.get(idx, ()):
            run.delay(g, q, unit='s')
        if name in ('barrier', 'measure'):
            continue
        run.append(inst.operation, qs)
    run.append(SaveProbabilities(len(mphys)), [run.qubits[i] for i in mphys])
    res = simulator().run(run, noise_model=nm, shots=1).result()
    p = np.maximum(np.asarray(res.data()['probabilities'], float), 0)
    p /= p.sum()
    sro = params['sro']
    p01 = np.clip(np.array([cal.p01[q] for q in phys]) * sro, 0, 1)
    p10 = np.clip(np.array([cal.p10[q] for q in phys]) * sro, 0, 1)
    out = readout_apply(p, p01, p10)
    return (out, sched) if return_schedule else out


# --------------------------------------------------------------------------------------------
# Statistics helpers (instance = statistical unit)
# --------------------------------------------------------------------------------------------
def bootstrap_ci(values, groups=None, stat=np.mean, reps=2000, seed=7, alpha=0.05):
    """Percentile bootstrap CI; if ``groups`` is given, instances (groups) are resampled (cluster bootstrap)."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = [np.array([i]) for i in range(len(values))]
    else:
        groups = np.asarray(groups)
        idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    k = len(idx)
    if k < 2:
        return float('nan'), float('nan')
    boots = []
    for _ in range(reps):
        pick = rng.integers(0, k, k)
        sel = np.concatenate([idx[i] for i in pick])
        boots.append(stat(values[sel]))
    return float(np.nanpercentile(boots, 100 * alpha / 2)), float(np.nanpercentile(boots, 100 * (1 - alpha / 2)))


def spearman_ci(x, y, groups, reps=2000, seed=11):
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    rho = float(stats.spearmanr(x, y).statistic) if len(x) > 2 else float('nan')
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boots = []
    for _ in range(reps):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if len(np.unique(x[sel])) > 1 and len(np.unique(y[sel])) > 1:
            boots.append(stats.spearmanr(x[sel], y[sel]).statistic)
    lo, hi = (np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5)) if boots else (np.nan, np.nan)
    return rho, float(lo), float(hi)


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def wilcoxon_paired(a, b):
    """Two-sided paired Wilcoxon signed-rank (exact when possible) + rank-biserial effect size."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    nz = d[np.abs(d) > 1e-15]
    if len(nz) == 0:
        return dict(n=len(d), p=1.0, statistic=0.0, rank_biserial=0.0, median_diff=float(np.median(d)) if len(d) else 0.0)
    res = stats.wilcoxon(nz, zero_method='wilcox', alternative='two-sided')
    r = stats.rankdata(np.abs(nz))
    rb = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()
    return dict(n=len(d), p=float(res.pvalue), statistic=float(res.statistic), rank_biserial=float(rb),
                median_diff=float(np.median(d)))


# --------------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------------
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_versions():
    import qiskit
    import qiskit_aer
    import qiskit_ibm_runtime
    import scipy
    return dict(python=platform.python_version(), qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__,
                qiskit_ibm_runtime=qiskit_ibm_runtime.__version__, numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__)


def write_manifest(path, script, args, seeds, started, extra=None):
    here = Path(script).resolve().parent
    deps = {p.name: sha256(p) for p in sorted(here.glob('*.py'))}
    manifest = dict(script=Path(script).name, script_sha256=sha256(script), module_sha256=deps, args=args, seeds=seeds,
                    packages=package_versions(), started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                    host_cpu_count=os.cpu_count(), platform=platform.platform(), **(extra or {}))
    Path(path).write_text(json.dumps(manifest, indent=2, default=str), encoding='utf-8')


def now():
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------------------------
# Round-1 data
# --------------------------------------------------------------------------------------------
STATE = {}


def setup(snapshot='S5'):
    import warnings
    warnings.filterwarnings('ignore')
    target, frac, cal, dead = SN.build_targets(snapshot)
    plan, order = load(H / 'plan.json'), load(H / 'round1/order.json')
    executed = C.load_campaign_circuits('expanded_round1')
    STATE.update(target=target, cal=cal, plan=plan, order=order, executed=executed, snapshot=snapshot, cache={})


def circuit_data(pub):
    S = STATE
    if pub in S['cache']:
        return S['cache'][pub]
    r = S['plan'][S['order'][pub]]
    m = decode(r)
    n = m.qubits
    e = ch.all_energies(m)
    valid = feasibility_mask(r['payload']) if r['problem'] == 'offloading' else np.ones(len(e), bool)
    reference = float(e[valid].min())
    good = valid & (e <= reference * 1.05 + 1e-7)
    ideal = np.abs(qa.state(m, r['gammas'], r['betas'], energies=e, start=r['start'])) ** 2
    counts = load(H / f'round1/counts_{pub:03d}.json')
    hw, total = bitprobs(counts, n)
    out = dict(pub=pub, id=r['id'], instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'], depth=r['depth'],
               n=n, good=good, ideal=ideal, hw=np.asarray(hw, float), shots=int(total))
    S['cache'][pub] = out
    return out


def sim_job(args):
    pub, params = args
    S = STATE
    q = simulate(S['executed'][pub], S['target'], S['cal'], params, key=S['snapshot'])
    return pub, q


def nll(q, hw, shots):
    return float(-(hw * shots * np.log(np.maximum(q, 1e-12))).sum() / shots)


def floor_tv(q, shots, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(shots, q / q.sum(), size=reps) / shots
    return float(0.5 * np.abs(draws - q).sum(axis=1).mean())


class Objective:
    def __init__(self, pool, pubs, data, log):
        self.pool, self.pubs, self.data, self.log = pool, pubs, data, log
        self.evals = 0
        self.history = []

    def __call__(self, params):
        t = time.time()
        res = dict(self.pool.map(sim_job, [(p, params) for p in self.pubs], chunksize=max(1, len(self.pubs) // 16)))
        value = float(np.mean([nll(res[p], self.data[p]['hw'], self.data[p]['shots']) for p in self.pubs]))
        self.evals += 1
        self.history.append(dict(params, nll=value, seconds=time.time() - t))
        print(f'  eval {self.evals}: {json.dumps({k: round(float(v), 4) for k, v in params.items()})} '
              f'nll={value:.5f} ({time.time() - t:.1f}s)', file=self.log, flush=True)
        return value


def fit(obj, idle, grid_s2, grid_sro, maxfev):
    from scipy.optimize import minimize
    best = None
    for s2 in grid_s2:
        for sro in grid_sro:
            params = dict(DEFAULT, s2=s2, sro=sro, idle=idle)
            v = obj(params)
            if best is None or v < best[0]:
                best = (v, params)
    lo, hi = np.log(BOUNDS[0]), np.log(BOUNDS[1])

    def f(x):
        x = np.clip(x, lo, hi)
        return obj(dict(s2=float(np.exp(x[0])), s1=float(np.exp(x[1])), sro=float(np.exp(x[2])),
                        sT=float(np.exp(x[3])), idle=idle))
    x0 = np.log([best[1]['s2'], best[1]['s1'], best[1]['sro'], best[1]['sT']])
    if maxfev > 0:
        res = minimize(f, x0, method='Nelder-Mead', options=dict(maxfev=maxfev, xatol=0.02, fatol=1e-4,
                                                                  initial_simplex=np.array([x0] + [x0 + 0.3 * np.eye(4)[i]
                                                                                                   for i in range(4)])))
        x = np.clip(res.x, lo, hi)
        cand = (float(res.fun), dict(s2=float(np.exp(x[0])), s1=float(np.exp(x[1])), sro=float(np.exp(x[2])),
                                     sT=float(np.exp(x[3])), idle=idle))
        if cand[0] < best[0]:
            best = cand
    return best


def evaluate(pool, pubs, data, models):
    rows = []
    for label, params in models.items():
        if params is None:
            res = {p: data[p]['ideal'] for p in pubs}
        else:
            res = dict(pool.map(sim_job, [(p, params) for p in pubs], chunksize=max(1, len(pubs) // 16)))
        for p in pubs:
            d, q = data[p], res[p]
            rows.append(dict(model=label, pub=p, id=d['id'], instance=d['instance'], problem=d['problem'],
                             ansatz=d['ansatz'], depth=d['depth'], hw_p_quality5=float(d['hw'][d['good']].sum()),
                             sim_p_quality5=float(q[d['good']].sum()), tv_sim_hw=float(0.5 * np.abs(q - d['hw']).sum()),
                             tv_floor=floor_tv(q, d['shots'], seed=p), nll_per_shot=nll(q, d['hw'], d['shots']),
                             tv_sim_ideal=float(0.5 * np.abs(q - d['ideal']).sum())))
    return pd.DataFrame(rows)


def summarize(df, split):
    out = []
    for model, g in df.groupby('model'):
        for scope, h in [('all', g), ('p>0', g[g.depth > 0])] + [(f'{pr}, p>0', g[(g.depth > 0) & (g.problem == pr)])
                                                                for pr in ('channels', 'offloading')]:
            if len(h) == 0:
                continue
            diff = h.sim_p_quality5 - h.hw_p_quality5
            inst = h.groupby('instance').agg(sim=('sim_p_quality5', 'mean'), hw=('hw_p_quality5', 'mean'))
            lo, hi = bootstrap_ci(diff.values, h.instance.values)
            rho, rlo, rhi = spearman_ci(h.sim_p_quality5, h.hw_p_quality5, h.instance.values)
            rho_inst = float(stats.spearmanr(inst.sim, inst.hw).statistic) if len(inst) > 2 else float('nan')
            out.append(dict(split=split, model=model, scope=scope, circuits=len(h), instances=h.instance.nunique(),
                            bias_mean=float(diff.mean()), bias_ci_low=lo, bias_ci_high=hi,
                            mae=float(diff.abs().mean()), sim_gt_hw=int((diff > 0).sum()),
                            spearman_circuit=rho, spearman_ci_low=rlo, spearman_ci_high=rhi,
                            spearman_instance=rho_inst, tv_sim_hw_mean=float(h.tv_sim_hw.mean()),
                            tv_floor_mean=float(h.tv_floor.mean()), nll_per_shot_mean=float(h.nll_per_shot.mean())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--maxfev', type=int, default=30)
    args = ap.parse_args()
    started = now()
    out = V3 / 'smoke' if args.smoke else V3
    out.mkdir(parents=True, exist_ok=True)
    log = sys.stdout
    setup('S5')
    plan, order = STATE['plan'], STATE['order']
    instances = sorted({plan[order[p]]['instance'] for p in range(len(order))})
    dev, test = instance_split(instances)
    if args.smoke:
        dev, test = dev[:2], test[:2]
    pubs_train = [p for p in range(len(order)) if plan[order[p]]['instance'] in dev]
    pubs_test = [p for p in range(len(order)) if plan[order[p]]['instance'] in test]
    data = {p: circuit_data(p) for p in pubs_train + pubs_test}
    print(f'train instances {dev} ({len(pubs_train)} circuits); test {test} ({len(pubs_test)} circuits)', flush=True)
    grid_s2 = [1.0, 2.0] if args.smoke else [0.75, 1.0, 1.5, 2.0, 3.0]
    grid_sro = [1.0] if args.smoke else [1.0, 1.5]
    maxfev = 2 if args.smoke else args.maxfev
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup, initargs=('S5',)) as pool:
        obj = Objective(pool, pubs_train, data, log)
        fits = {}
        for idle in (0, 1):
            t = time.time()
            fits[idle] = fit(obj, idle, grid_s2, grid_sro, maxfev)
            print(f'idle={idle}: best training NLL {fits[idle][0]:.5f} params {fits[idle][1]} ({time.time() - t:.0f}s)',
                  flush=True)
        chosen_idle = min(fits, key=lambda k: fits[k][0])
        fitted = fits[chosen_idle][1]
        models = {'ideal': None, 'S5_unfitted': dict(DEFAULT), 'S5_unfitted_idle': dict(DEFAULT, idle=1),
                  'fitted_noidle': fits[0][1], 'fitted_idle': fits[1][1]}
        train_df = evaluate(pool, pubs_train, data, models)
        test_df = evaluate(pool, pubs_test, data, models)
    train_df['split'] = 'train'
    test_df['split'] = 'test'
    per = pd.concat([train_df, test_df], ignore_index=True)
    per.to_csv(out / 'noise_validation_per_circuit.csv', index=False)
    summ = pd.concat([summarize(train_df, 'train'), summarize(test_df, 'test')], ignore_index=True)
    summ.to_csv(out / 'noise_validation_summary.csv', index=False)
    # paired tests on TEST instances: |sim - hw| of p_quality5 (instance means), fitted vs unfitted / ideal
    tests = []
    t2 = test_df[test_df.depth > 0].assign(abs_err=lambda d: (d.sim_p_quality5 - d.hw_p_quality5).abs())
    inst = t2.pivot_table(index='instance', columns='model', values='abs_err', aggfunc='mean')
    inst_nll = test_df.pivot_table(index='instance', columns='model', values='nll_per_shot', aggfunc='mean')
    chosen_label = 'fitted_idle' if chosen_idle else 'fitted_noidle'
    for metric, tab in [('abs_err_p_quality5(p>0)', inst), ('nll_per_shot(all)', inst_nll)]:
        for ref in ['S5_unfitted', 'S5_unfitted_idle', 'ideal']:
            if ref in tab and chosen_label in tab:
                w = wilcoxon_paired(tab[chosen_label], tab[ref])
                tests.append(dict(metric=metric, model=chosen_label, reference=ref, instances=len(tab),
                                  mean_model=float(tab[chosen_label].mean()), mean_reference=float(tab[ref].mean()), **w))
    tests = pd.DataFrame(tests)
    if len(tests):
        tests['holm_p'] = holm(tests.p.values)
    tests.to_csv(out / 'noise_validation_tests.csv', index=False)
    s_test = summ[(summ.split == 'test')].set_index(['model', 'scope'])

    def g(model, scope, col):
        try:
            return float(s_test.loc[(model, scope), col])
        except KeyError:
            return float('nan')
    acceptance = {}
    for scope in ('channels, p>0', 'offloading, p>0', 'p>0'):
        acceptance[scope] = dict(
            bias=g(chosen_label, scope, 'bias_mean'), bias_ci=[g(chosen_label, scope, 'bias_ci_low'), g(chosen_label, scope, 'bias_ci_high')],
            bias_ci_contains_0=bool(g(chosen_label, scope, 'bias_ci_low') <= 0 <= g(chosen_label, scope, 'bias_ci_high')),
            unfitted_bias=g('S5_unfitted', scope, 'bias_mean'),
            spearman_fitted=g(chosen_label, scope, 'spearman_circuit'), spearman_unfitted=g('S5_unfitted', scope, 'spearman_circuit'),
            spearman_ideal=g('ideal', scope, 'spearman_circuit'),
            spearman_gt_ideal=bool(g(chosen_label, scope, 'spearman_circuit') > g('ideal', scope, 'spearman_circuit')),
            mae_fitted=g(chosen_label, scope, 'mae'), mae_unfitted=g('S5_unfitted', scope, 'mae'))
    passed = all(v['bias_ci_contains_0'] and v['spearman_gt_ideal'] for k, v in acceptance.items() if k != 'p>0')
    fit_json = dict(
        label='[SIM-R] noise model fitted on round-1 hardware [HW] (S0 executed circuits), snapshot S5',
        snapshot='S5', parameters=fitted, chosen_variant=chosen_label,
        parameter_meaning=dict(s2='x two-qubit gate error (cz, rzz)', s1='x single-qubit gate error (sx, x, id)',
                               sro='x readout assignment probabilities P(1|0), P(0|1)', sT='T1 and T2 divided by sT',
                               idle='1 = ALAP idle periods inserted as Delay; NoiseModel.from_backend relaxes them with RelaxationNoisePass'),
        how_to_apply='noise_calibration.simulate(isa, target, cal, params=noise_fit["parameters"])',
        fits={('idle' if k else 'noidle'): dict(train_nll_per_shot=v[0], parameters=v[1]) for k, v in fits.items()},
        split=dict(seed=SPLIT_SEED, train_instances=dev, test_instances=test, train_circuits=len(pubs_train),
                   test_circuits=len(pubs_test)),
        objective='mean over training circuits of the negative log-likelihood per shot of the 1024 measured counts',
        optimizer=dict(grid_s2=grid_s2, grid_sro=grid_sro, nelder_mead_maxfev=maxfev, bounds=BOUNDS,
                       evaluations=obj.evals),
        acceptance_T09=dict(rule='out-of-sample bias CI contains 0 AND Spearman(sim,HW) > Spearman(ideal,HW), per problem (p>0)',
                            per_scope=acceptance, passed=passed),
        smoke=args.smoke)
    (out / 'noise_fit.json').write_text(json.dumps(fit_json, indent=2), encoding='utf-8')
    pd.DataFrame(obj.history).to_csv(out / 'noise_fit_history.csv', index=False)
    write_manifest(out / 'manifest_noise_calibration.json', __file__, vars(args), dict(split_seed=SPLIT_SEED, floor_tv_seed='pub'),
                   started, dict(hardware_inputs=['effectiveness_study/results/hardware/round1/counts_###.json',
                                                  'effectiveness_study/results/hardware/round1/circuits.qpy'],
                                 plan_sha256=sha256(H / 'plan.json')))
    print(summ[summ.split == 'test'].to_string(), flush=True)
    print('acceptance passed:', passed, flush=True)


if __name__ == '__main__':
    main()
