"""EXP-03 instance generator: task offloading with more representative constraints.

One *instance* is a single decision window of H slots (slot = 0.25 s, H = 16 -> 4 s, the
re-decision period assumed in the SBRC article).  Every task i chooses exactly one option
o = (destination, start slot); every option occupies a set of integer-capacity *cells*
(resource x slot, or a per-UAV battery) with an integer demand, and has a scalar cost.
Feasibility = for every cell, total demand <= capacity.  This single structure covers:

  level 'c1'     control: the C1 / SBRC offloading instances (complexity_study.models
                 .coupled_instance, unit demand, capacity one, no drop option), adapted
                 without modification of costs or cells;
  level 'het'    heterogeneous workloads w_i, parallel demands q_i (cores), heterogeneous
                 edge servers (cores C_m, per-core speed f_m), task classes with distinct
                 deadlines (critical / normal / background) and a drop option;
  level 'comm'   + input data volumes s_i and communication-capacity limits: an upload of
                 tau slots precedes execution and occupies one channel of the UAV->edge link
                 (or of the shared cellular uplink for the cloud) per slot;
  level 'energy' + per-UAV battery budget for local computation and transmission;
  level 'full'   + time-varying edge cores and link channels (background tenants, mobility).

Contention rho = nominal (edge compute and link) demand volume / capacity volume; capacities
are scaled to hit rho (integer rounding makes the realised value differ at small n; the
realised ratios are stored in `meta`).

Determinism: everything derives from numpy.random.default_rng(seed) (no Python hash()).
Costs are rounded to 0.01 so that x100 integer scaling (CP-SAT) is exact.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
_REP = REPO / 'representation_study'
if str(_REP) not in sys.path:
    sys.path.insert(0, str(_REP))

# ----------------------------------------------------------------------------- constants
SLOT_S = 0.25            # slot length [s]
H = 16                   # horizon [slots] -> 4 s window
GRACE = 2                # soft deadline: options may finish up to GRACE slots late
LATE_W = 20.0            # lateness weight per slot (x priority)
LAMBDA_E = 2.0           # cost units per Joule of UAV energy
PRIORITY = {'critical': 9.0, 'normal': 3.0, 'background': 1.0}
CLASS_P = (0.25, 0.50, 0.25)
SLACK = {'critical': (0, 1), 'normal': (1, 4), 'background': (4, 8)}   # inclusive ranges [slots]
F_UAV = 1.0              # GHz, single companion-computer core
F_EDGE = (2.0, 3.0)      # GHz per core, uniform
F_CLOUD = 4.0            # GHz per core
WAN = 1                  # slots of WAN latency added to cloud completion
KAPPA_J_PER_GC = 1.0     # local energy [J / Gcycle] (kappa f^2 with kappa = 1e-27, f = 1 GHz)
P_TX_W = 0.8             # UAV transmit power [W]
CELL_RATE = 5.0          # Mbit/s per cellular channel (UAV uplink to the macro cell)
BW_MHZ = 2.0             # bandwidth per edge-link channel [MHz]
SNR0 = 1000.0            # SNR at 100 m (30 dB)
ALT_M = 100.0            # UAV altitude [m]
AREA_M = 1000.0          # side of the square area [m]
BATTERY_FRACTION = 0.5   # battery budget = fraction of the energy of running all own tasks locally
CELL_SHARE = 0.25        # cellular uplink sized for this share of the upload volume at rho = 1
TVAR_AMPL = 0.35         # relative amplitude of the time variation of capacities
EDGE_FEE = 0.5           # cost per core-slot at the edge
CLOUD_FEE = (2.0, 0.25)  # fixed + per core-slot in the cloud

LEVELS = ('c1', 'het', 'comm', 'energy', 'full')
FEATURES = {
    'het': dict(comm=False, energy=False, tvar=False),
    'comm': dict(comm=True, energy=False, tvar=False),
    'energy': dict(comm=True, energy=True, tvar=False),
    'full': dict(comm=True, energy=True, tvar=True),
}
DROP = ('drop', -1)


class ExtInstance:
    """Generic option/cell model shared by every level (C1 control included).

    Attributes
      n, name, level, rho, seed
      tasks[i]       dict with id, uav, release, deadline, priority, cls, w, s, q
      options[i]     list of option tuples (dest, start); ('drop', -1) = task not served
      cost[(i,o)]    objective contribution
      use[(i,o)]     tuple of (cell id, demand) with integer demand
      cells[(i,o)]   frozenset of cell ids (interface used by representation_study.lns.partition)
      cap            int array, capacity per cell id;  cell_keys[c] = descriptive key
      info[(i,o)]    dict: completion, latency_slots, late, served, kind, energy_J
    """

    def __init__(self, name, level, rho, seed, tasks, options, cost, use, cap, cell_keys, info, meta):
        self.name, self.level, self.rho, self.seed = name, level, rho, seed
        self.tasks, self.options, self.cost, self.use = tasks, options, cost, use
        self.cap = np.asarray(cap, dtype=np.int64)
        self.cell_keys = list(cell_keys)
        self.info = info
        self.meta = meta
        self.n = len(tasks)
        self.ncells = len(self.cap)
        self.cells = {key: frozenset(c for c, _ in u) for key, u in use.items()}
        for (i, o), u in use.items():
            for c, d in u:
                if d > self.cap[c]:
                    raise ValueError(f'option {(i, o)} exceeds the capacity of cell {self.cell_keys[c]}')

    # ----------------------------------------------------------------- schedules
    def schedule_cost(self, a: dict) -> float:
        return float(sum(self.cost[(i, a[i])] for i in range(self.n)))

    def load(self, a: dict) -> np.ndarray:
        L = np.zeros(self.ncells, dtype=np.int64)
        for i in range(self.n):
            for c, d in self.use[(i, a[i])]:
                L[c] += d
        return L

    def overflow(self, a: dict) -> int:
        return int(np.maximum(0, self.load(a) - self.cap).sum())

    def is_feasible(self, a: dict) -> bool:
        return self.overflow(a) == 0

    def option_count(self) -> float:
        return float(np.mean([len(self.options[i]) for i in range(self.n)]))


# ============================================================================= C1 control
def c1_instance(n: int, seed: int) -> ExtInstance:
    """Adapter of representation_study.instances.Instance (C1): same options, costs, cells."""
    import instances as C1I  # representation_study/instances.py (read-only import)
    ci = C1I.Instance(n, seed)
    cell_id = {}
    use = {}
    cost = {}
    info = {}
    options = {}
    tasks = []
    for t in ci.tasks:
        tasks.append(dict(id=t.id, uav=t.drone_id, release=t.release_slot, deadline=t.deadline_slot,
                          priority=float(t.priority), cls=t.kind, w=None, s=None, q=1))
        options[t.id] = list(ci.options[t.id])
        for o in options[t.id]:
            cs = sorted(ci.cells[(t.id, o)])
            use[(t.id, o)] = tuple((cell_id.setdefault(c, len(cell_id)), 1) for c in cs)
            cost[(t.id, o)] = ci.cost[(t.id, o)]
            entry = ci.costs[(t.id, *o)]
            comp = int(entry['completion_slot'])
            info[(t.id, o)] = dict(completion=comp, latency_slots=comp - t.release_slot,
                                   late=max(0, comp - t.deadline_slot), served=True,
                                   kind='local' if o[0] == 'local' else ('cloud' if o[0] == 'cloud' else 'edge'),
                                   energy_J=None)
    keys = list(cell_id)
    cap = [1] * len(keys)
    meta = dict(source='representation_study.instances.Instance', c1_name=ci.name, uavs=len({t['uav'] for t in tasks}),
                edges=int(ci.cfg['edge_count']), slots=int(ci.cfg['slots']), drop_option=False)
    inst = ExtInstance(f'c1_{n}_{seed}', 'c1', None, seed, tasks, options, cost, use, cap, keys, info, meta)
    inst.c1 = ci
    return inst


# ============================================================================= extended model
def _link_rate(d_h):
    """Mbit/s per edge-link channel at horizontal distance d_h (log-distance SNR, exponent 2.5)."""
    d3 = math.hypot(d_h, ALT_M)
    snr = SNR0 * (100.0 / d3) ** 2.5
    return BW_MHZ * math.log2(1.0 + snr)


def _tvar_profile(rng, base, slots, ampl, floor):
    """Integer capacity per slot: base * (1 + ampl * sin(2 pi t / slots + phi)) + small noise."""
    phi = rng.uniform(0, 2 * np.pi)
    t = np.arange(slots)
    prof = base * (1.0 + ampl * np.sin(2 * np.pi * t / slots + phi)) + rng.normal(0, 0.25, slots)
    return np.maximum(floor, np.rint(prof)).astype(int)


def ext_instance(n: int, level: str, rho: float, seed: int) -> ExtInstance:
    feats = FEATURES[level]
    rng = np.random.default_rng(seed)
    U = max(1, math.ceil(n / 8))                 # 8 tasks per UAV per 4 s window
    M = max(1, math.ceil(n / 16))                # one edge server per 2 UAVs
    edge_xy = rng.uniform(0, AREA_M, (M, 2))
    uav_xy = rng.uniform(0, AREA_M, (U, 2))
    dist = np.linalg.norm(uav_xy[:, None, :] - edge_xy[None, :, :], axis=2)
    reach = [list(np.argsort(dist[u], kind='stable')[:min(2, M)]) for u in range(U)]
    f_edge = rng.uniform(*F_EDGE, M)
    omega = rng.uniform(0.7, 1.3, M)
    classes = ('critical', 'normal', 'background')
    tasks = []
    for i in range(n):
        cls = classes[int(rng.choice(3, p=CLASS_P))]
        w = float(np.clip(rng.lognormal(math.log(0.8), 0.5), 0.2, 3.0))     # Gcycles
        s = float(np.clip(rng.lognormal(math.log(2.0), 0.6), 0.25, 10.0))   # Mbit
        q = 1 if w < 0.7 else (2 if w < 1.5 else 3)
        r = int(rng.integers(0, H - 8 + 1))
        tasks.append(dict(id=i, uav=i % U, release=r, cls=cls, priority=PRIORITY[cls], w=round(w, 4), s=round(s, 4), q=q,
                          slack=int(rng.integers(SLACK[cls][0], SLACK[cls][1] + 1))))

    def durations(t, cores=None):
        """(upload slots tau, processing slots p, wan slots, cores used) per destination.

        At an edge server with C cores a job uses q_eff = min(q, C) cores (malleable job:
        fewer cores -> longer processing); `cores=None` gives the nominal q (used only for
        deadlines and the nominal demand volume)."""
        out = {}
        out['local'] = (0, math.ceil(t['w'] / (F_UAV * SLOT_S) - 1e-9), 0, 1)
        for mm in reach[t['uav']]:
            tau = math.ceil(t['s'] / (_link_rate(dist[t['uav'], mm]) * SLOT_S) - 1e-9) if feats['comm'] else 0
            qe = t['q'] if cores is None else max(1, min(t['q'], int(cores[mm])))
            out[f'edge_{mm}'] = (tau, math.ceil(t['w'] / (qe * f_edge[mm] * SLOT_S) - 1e-9), 0, qe)
        tau_c = math.ceil(t['s'] / (CELL_RATE * SLOT_S) - 1e-9) if feats['comm'] else 0
        out['cloud'] = (tau_c, math.ceil(t['w'] / (t['q'] * F_CLOUD * SLOT_S) - 1e-9), WAN, t['q'])
        return out

    for t in tasks:
        dur = durations(t)
        t['dur'] = dur
        best = min(tau + p + wan for tau, p, wan, _ in dur.values())
        t['deadline'] = t['release'] + best + t.pop('slack')

    # ---- capacities scaled to the contention target rho
    edge_demand = np.zeros(M)
    link_demand = np.zeros(M)
    cell_demand = 0.0
    for t in tasks:
        es = [k for k in t['dur'] if k.startswith('edge_')]
        for k in es:
            m = int(k.split('_')[1])
            tau, p, _, _ = t['dur'][k]
            edge_demand[m] += t['q'] * p / len(es)
            link_demand[m] += tau / len(es)
        cell_demand += t['dur']['cloud'][0]
    edge_base = edge_demand / (rho * H) * omega
    cores = np.maximum(1, np.rint(edge_base)).astype(int)
    edge_cap = np.tile(cores[:, None], (1, H))
    link_cap = np.zeros((M, H), dtype=int)
    cell_cap = np.zeros(H, dtype=int)
    if feats['comm']:
        link_base = np.maximum(1.0, link_demand / (rho * H))
        chans = np.maximum(1, np.rint(link_base)).astype(int)
        link_cap = np.tile(chans[:, None], (1, H))
        cell_base = max(1.0, CELL_SHARE * cell_demand / (rho * H))
        cell_cap = np.full(H, max(1, int(round(cell_base))))
    if feats['tvar']:
        for m in range(M):
            edge_cap[m] = _tvar_profile(rng, max(1.0, edge_base[m]), H, TVAR_AMPL, 0)
            if feats['comm']:
                link_cap[m] = _tvar_profile(rng, max(1.0, link_demand[m] / (rho * H)), H, TVAR_AMPL, 0)
        if feats['comm']:
            cell_cap = _tvar_profile(rng, max(1.0, CELL_SHARE * cell_demand / (rho * H)), H, TVAR_AMPL, 0)

    # ---- cells
    keys, cap = [], []
    cid = {}

    def cell(key, c):
        if key not in cid:
            cid[key] = len(keys)
            keys.append(key)
            cap.append(int(c))
        return cid[key]

    battery = {}
    e_local_all = np.zeros(U)
    for t in tasks:
        e_local_all[t['uav']] += KAPPA_J_PER_GC * t['w']
    if feats['energy']:
        for u in range(U):
            battery[u] = int(math.floor(BATTERY_FRACTION * e_local_all[u] * 100))   # centi-Joules
    # ---- options (actual durations with the malleable core count q_eff = min(q, C_m))
    options, cost, use, info = {}, {}, {}, {}
    for t in tasks:
        i, r, D, pi = t['id'], t['release'], t['deadline'], t['priority']
        opts = []
        t['dur_actual'] = durations(t, cores)
        for dest, (tau, p, wan, qe) in t['dur_actual'].items():
            for st in range(r + tau, H - p + 1):
                comp = st + p + wan
                if comp > D + GRACE:
                    break
                u = []
                ok = True
                if dest == 'local':
                    for tt in range(st, st + p):
                        u.append((cell(('local', t['uav'], tt), 1), 1))
                    eJ = KAPPA_J_PER_GC * t['w']
                    fee = 0.0
                    kind = 'local'
                elif dest.startswith('edge_'):
                    m = int(dest.split('_')[1])
                    for tt in range(st, st + p):
                        if edge_cap[m, tt] < qe:
                            ok = False
                            break
                        u.append((cell(('edge', m, tt), edge_cap[m, tt]), qe))
                    for tt in range(st - tau, st):
                        if link_cap[m, tt] < 1:
                            ok = False
                            break
                        u.append((cell(('link', m, tt), link_cap[m, tt]), 1))
                    eJ = P_TX_W * tau * SLOT_S
                    fee = EDGE_FEE * qe * p
                    kind = 'edge'
                else:
                    for tt in range(st - tau, st):
                        if cell_cap[tt] < 1:
                            ok = False
                            break
                        u.append((cell(('cell', tt), cell_cap[tt]), 1))
                    eJ = P_TX_W * tau * SLOT_S
                    fee = CLOUD_FEE[0] + CLOUD_FEE[1] * qe * p
                    kind = 'cloud'
                if not ok:
                    continue
                e_cJ = int(round(eJ * 100))
                if feats['energy'] and e_cJ > 0:
                    if e_cJ > battery[t['uav']]:
                        continue
                    u.append((cell(('bat', t['uav']), battery[t['uav']]), e_cJ))
                late = max(0, comp - D)
                c = pi * (comp - r) + LATE_W * pi * late + LAMBDA_E * eJ + fee
                o = (dest, st)
                opts.append(o)
                cost[(i, o)] = round(c, 2)
                use[(i, o)] = tuple(u)
                info[(i, o)] = dict(completion=comp, latency_slots=comp - r, late=late, served=True, kind=kind,
                                    energy_J=eJ)
        drop_c = pi * (H + GRACE + LATE_W * (GRACE + 1))
        opts.append(DROP)
        cost[(i, DROP)] = round(drop_c, 2)
        use[(i, DROP)] = ()
        info[(i, DROP)] = dict(completion=None, latency_slots=None, late=None, served=False, kind='drop', energy_J=0.0)
        options[i] = opts
    for t in tasks:
        t['dur'] = {k: list(v) for k, v in t['dur'].items()}
        t['dur_actual'] = {k: list(v) for k, v in t['dur_actual'].items()}
    # realised contention (nominal volumes / capacity volumes)
    meta = dict(uavs=U, edges=M, slots=H, slot_s=SLOT_S, features=feats, reach=[list(map(int, r)) for r in reach],
                f_edge=f_edge.round(4).tolist(), edge_cores=edge_cap.tolist(), link_channels=link_cap.tolist(),
                cell_channels=cell_cap.tolist(), battery_cJ={str(k): v for k, v in battery.items()},
                edge_demand_coreslots=float(edge_demand.sum()), edge_capacity_coreslots=int(edge_cap.sum()),
                realised_rho_edge=float(edge_demand.sum() / max(1, edge_cap.sum())),
                realised_rho_link=(float(link_demand.sum() / max(1, link_cap.sum())) if feats['comm'] else None),
                drop_option=True)
    name = f'{level}_{n}_r{int(round(rho * 100)):03d}_{seed}'
    return ExtInstance(name, level, rho, seed, tasks, options, cost, use, cap, keys, info, meta)


def make_instance(spec: dict) -> ExtInstance:
    """spec = {'level', 'n', 'rho', 'seed'} (rho ignored for 'c1')."""
    if spec['level'] == 'c1':
        return c1_instance(int(spec['n']), int(spec['seed']))
    return ext_instance(int(spec['n']), spec['level'], float(spec['rho']), int(spec['seed']))
