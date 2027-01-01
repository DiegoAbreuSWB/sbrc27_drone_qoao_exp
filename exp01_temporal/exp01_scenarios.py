"""EXP-01 scenario generators: temporal trajectories of <= 8-variable QUBOs for (a) channel
reconfiguration and (b) temporal task offloading, under the operational dynamics S0-S7.

Every window is 2 s (DT_S), a trajectory has 20 windows (40 s), events at windows 7 and 14
(the event windows of the original temporal study).

Channels (8 links, 8 qubits)
  geometry/radio : uav_channel_reconfiguration/model.py::scenario (4 families, unchanged)
  S0             : bit-identical replica of effectiveness_study/channels.py::long_trajectory
                   (checked by test_exp01.py); S1/S2 change only the kinematic bounds; S3-S7 are S0
                   plus one event type drawn from a SEPARATE random stream (the kinematic/shadowing
                   stream is untouched, so S3-S7 differ from S0 only by the event).
  QUBO           : model.build_model (priority-weighted interference + switching cost w.r.t. the
                   operating assignment), unchanged; unavailable links (S4) have their couplings
                   removed (no transmission, no QoS requirement); S7 builds the model on the active set.
Offloading (8 tasks, 8 qubits)
  instance       : complexity_study/models.py::coupled_instance(8, seed) (SBRC coupled_v2 generator,
                   2 drones, 2 edge servers, 8 slots, capacity one, two alternatives per task).
  temporal model : option costs are recomputed each window with the project cost function
                   base.assignment_cost (lateness/deadline penalty included) times the task's
                   computational-demand multiplier (same convention as models.generate 'demand'),
                   plus an uplink-latency term from a drone->edge Shannon-rate model driven by the
                   same kinematics, plus a migration cost w.r.t. the operating assignment. Processing
                   time = nominal duration x demand / capacity factor (ceil), so S5/S6 change the
                   occupied capacity cells (structural change). Link unavailability (S4) re-routes
                   the affected edge option to the cloud (fallback). The QUBO uses exactly the exact
                   capacity-one pairwise penalty algebra of coupled_instance (P = sum|linear cost| + 1).
                   With no comm/migration term and nominal factors the builder reproduces
                   coupled_instance's payload (checked by test_exp01.py).
"""
from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (REPO, REPO / 'uav_channel_reconfiguration', REPO / 'complexity_study'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import model as ch            # noqa: E402  uav_channel_reconfiguration/model.py (read-only)
import models as off          # noqa: E402  complexity_study/models.py (read-only; imports the shared cost model)
from qaoa_core import Problem  # noqa: E402
from qaoa_core.problem import bits_table, index_of_bits  # noqa: E402

base = off.base
WINDOWS = 20
DT_S = 2.0
N = 8
EVENTS = (7, 14)
FAMILIES = list(ch.FAMILIES)          # spread, clustered, corridor, crossing

# ----------------------------------------------------------------------------------------------
# Scenario definitions (physical units). Frozen in the preregistration.
# ----------------------------------------------------------------------------------------------
KIN_S0 = {'sigma_a_mps2': 0.2, 'a_max_mps2': 0.5, 'v_max_mps': 10.0}
KIN_S1 = {'sigma_a_mps2': 0.8, 'a_max_mps2': 2.0, 'v_max_mps': 20.0}
KIN_S2 = {'sigma_a_mps2': 2.0, 'a_max_mps2': 5.0, 'v_max_mps': 30.0}

SCENARIOS = {
    'S0': dict(label='original, smooth mobility', kinematics=KIN_S0, shadow_event_db=3.0,
               justification='Original temporal study (effectiveness_study/channels.long_trajectory): bounded random '
                             'acceleration (per-axis sigma 0.2 m/s^2, |a| <= 0.5 m/s^2), |v| <= 10 m/s, 2 s windows; '
                             'shadowing re-draws of sigma 3 dB at windows 7 and 14. Kept bit-identical as the reference.'),
    'S1': dict(label='moderate mobility', kinematics=KIN_S1, shadow_event_db=3.0,
               justification='Typical multirotor survey/cruise flight: |v| <= 20 m/s (commercial multirotors reach '
                             '~17-23 m/s), |a| <= 2 m/s^2 (gentle manoeuvres). Same kinematic model and events as S0; '
                             'only the bounds change.'),
    'S2': dict(label='intense mobility', kinematics=KIN_S2, shadow_event_db=3.0,
               justification='Fast fixed-wing-class or aggressive multirotor flight: |v| <= 30 m/s, |a| <= 5 m/s^2 '
                             '(~0.5 g). Up to 60 m of displacement per 2 s window, i.e. large changes of path loss '
                             'relative to 50-300 m link distances.'),
    'S3': dict(label='abrupt interference change', kinematics=KIN_S0, shadow_event_db=8.0,
               interference_rise_db=15.0, interference_schedule=[[7, 14, 'A'], [14, 20, 'B']],
               justification='Channels: the S0 propagation events re-drawn with sigma 8 dB (3GPP TR 38.901 NLOS '
                             'shadow-fading std 6-8 dB; an abrupt LOS->NLOS/urban-canyon transition) instead of 3 dB. '
                             'Offloading: a co-channel interferer raises the noise-plus-interference floor of one edge '
                             'base station by 15 dB during windows 7-13, then of the other one from window 14 (an '
                             'inter-cell interference rise of this order is common in loaded cells).'),
    'S4': dict(label='temporary link unavailability', kinematics=KIN_S0, shadow_event_db=3.0,
               outages=[[7, 3], [14, 3]],
               justification='Two blockage/handover outages of 3 windows (6 s ~ a 60 m obstacle crossed at 10 m/s), '
                             'starting at windows 7 and 14, on different links. Channels: the link is not scheduled '
                             '(no transmission, no interference, no QoS requirement). Offloading: one drone->edge '
                             'uplink is down; edge options over it fall back to the cloud (via the other base station).'),
    'S5': dict(label='significant change in demand', kinematics=KIN_S0, shadow_event_db=3.0,
               demand={'factor': 2.0, 'count': 3, 'start': 7, 'end': 14},
               justification='Offloading: computational demand x2 for 3 tasks during windows 7-13 (e.g. 720p->1080p '
                             'analytics = 2.25x pixels, or 15->30 fps); processing time and execution cost double. '
                             'Channels (traffic analogue): 3 normal links become mission-critical (priority 1->8, '
                             'deadline 150->60 ms) with payload x2 during windows 7-13 (incident-triggered video uplink).'),
    'S6': dict(label='processing-capacity reduction then increase', kinematics=KIN_S0, shadow_event_db=3.0,
               capacity={'schedule': [[7, 0.5], [14, 2.0]], 'count_drones': 3},
               justification='Offloading: one edge server runs at 0.5x its nominal processing rate during windows 7-13 '
                             '(co-located tenant / thermal throttling) and at 2x from window 14 (autoscaling); processing '
                             'times scale by 1/factor. Channels (radio-capacity analogue): the transmit-power budget of '
                             '3 drones is x0.5 (-3 dB, battery saving) in windows 7-13 and x2 (+3 dB) from window 14.'),
    'S7': dict(label='EXPLORATORY: links/tasks entering and leaving (dimension change)', kinematics=KIN_S0,
               shadow_event_db=3.0, exploratory=True,
               membership={'initial_inactive': [6, 7], 'events': [[7, 'join', 6], [10, 'join', 7], [14, 'leave', 0]]},
               justification='Two links/tasks absent at start join at windows 7 and 10, one leaves at window 14 '
                             '(6 -> 7 -> 8 -> 7 variables). The QUBO dimension changes, so this scenario is analysed '
                             'separately and never used for calibration.'),
}
SCENARIO_INDEX = {'S0': 0, 'S1': 1, 'S2': 2, 'S3': 3, 'S4': 4, 'S5': 5, 'S6': 6, 'S7': 7,
                  # extended-profile intensity variants (HPC)
                  'S1h': 11, 'S2x': 12, 'S3x': 13, 'S4x': 14, 'S5x': 15, 'S6x': 16}
VARIANTS = {
    'S1h': ('S1', dict(label='moderate-high mobility', kinematics={'sigma_a_mps2': 1.4, 'a_max_mps2': 3.5, 'v_max_mps': 25.0})),
    'S2x': ('S2', dict(label='extreme mobility', kinematics={'sigma_a_mps2': 4.0, 'a_max_mps2': 8.0, 'v_max_mps': 40.0})),
    'S3x': ('S3', dict(label='strong abrupt interference', shadow_event_db=12.0, interference_rise_db=25.0)),
    'S4x': ('S4', dict(label='long outages', outages=[[7, 5], [14, 5]])),
    'S5x': ('S5', dict(label='strong demand change', demand={'factor': 3.0, 'count': 5, 'start': 7, 'end': 14})),
    'S6x': ('S6', dict(label='strong capacity change', capacity={'schedule': [[7, 0.25], [14, 4.0]], 'count_drones': 5})),
}


def scenario_params(name: str) -> dict:
    if name in SCENARIOS:
        return copy.deepcopy(SCENARIOS[name])
    parent, override = VARIANTS[name]
    p = copy.deepcopy(SCENARIOS[parent])
    p.update(copy.deepcopy(override))
    p['parent'] = parent
    p['justification'] = p['justification'] + ' [intensity variant of ' + parent + ' for the extended profile]'
    return p


# Offloading radio / cost constants (fixed; frozen in the preregistration).
OFF = dict(edge_xy=[[-250.0, 0.0], [250.0, 0.0]], edge_height_m=25.0, drone_area_half_m=400.0,
           drone_height_m=[60.0, 100.0], ptx_dbm=[18.0, 23.0], bandwidth_hz=1e6, noise_figure_db=7.0,
           carrier_hz=2.4e9, path_loss_exponent=2.2, shadow_sigma_db=2.0, payload_mbit=[2.0, 8.0],
           slot_s=0.25, comm_weight_per_slot=5.0, migration_cost=5.0, outage_db=30.0,
           note='2.4 GHz, 2.2 path-loss exponent, 7 dB NF, 18-23 dBm as the channel model; 1 MHz uplink share per drone; '
                'payloads 2-8 Mbit (image batch / 1-4 s of video); 8 slots of 0.25 s = one 2 s window; latency weight '
                '5 cost units per slot of transmission time (= the cloud start-delay weight of assignment_cost); '
                'migration cost 5 units per changed placement (= one slot of start delay).')


def _kin_step(rng, position, velocity, kin, n):
    acceleration = rng.normal(0, kin['sigma_a_mps2'], (n, 2))
    norm = np.linalg.norm(acceleration, axis=1)
    acceleration *= np.minimum(1, kin['a_max_mps2'] / np.maximum(norm, 1e-12))[:, None]
    velocity += DT_S * acceleration
    norm = np.linalg.norm(velocity, axis=1)
    velocity *= np.minimum(1, kin['v_max_mps'] / np.maximum(norm, 1e-12))[:, None]
    position = position.copy()
    position[:, :2] += DT_S * velocity
    return position, velocity


def _membership(sp, n, t):
    active = np.ones(n, bool)
    mb = sp.get('membership')
    if not mb:
        return active
    active[mb['initial_inactive']] = False
    for tt, kind, i in mb['events']:
        if t >= tt:
            active[i] = kind == 'join'
    return active


def _piecewise(schedule, t, default=1.0):
    v = default
    for tt, f in schedule:
        if t >= tt:
            v = f
    return v


# ----------------------------------------------------------------------------------------------
# Window container
# ----------------------------------------------------------------------------------------------
@dataclass
class Window:
    t: int
    active: np.ndarray            # bool[N]
    problem: Problem              # QUBO on the active variables (little-endian; bit q = active[q])
    energies: np.ndarray
    valid: np.ndarray
    refine: np.ndarray            # common 1-flip steepest-descent refinement map
    e_opt: float
    feasible_exists: bool
    q8: np.ndarray                # 8x8 symmetric QUBO matrix embedded on the full index set
    op: np.ndarray                # operational state vector (dB / log units)
    ops: dict                     # operational arrays over the 2^n states
    previous: np.ndarray          # operating assignment entering the window (full N)
    adopted: np.ndarray           # incumbent + local search adopted in the window (full N)
    info: dict = field(default_factory=dict)
    qmask: np.ndarray = None      # quality-reference set: feasible states, or (if none exists) minimum-overflow states

    @property
    def n(self):
        return self.problem.n

    @property
    def scale(self):
        return self.problem.scale

    def index_of(self, x_full):
        return index_of_bits(np.asarray(x_full, int)[self.active])


def qmatrix_full(prob: Problem, active: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(active)
    q = np.zeros((N, N))
    for u, i in enumerate(idx):
        q[i, i] = prob.linear[u]
    for (u, v), val in prob.quadratic.items():
        i, j = idx[u], idx[v]
        q[i, j] += val / 2
        q[j, i] += val / 2
    return q


def ls_index(e, n, start):
    """1-flip steepest descent on an energy table (ties -> lowest qubit), as model.local_search."""
    x = int(start)
    v = e[x]
    flips = 1 << np.arange(n)
    for _ in range(10 * n):
        nb = x ^ flips
        j = int(np.argmin(e[nb]))
        if e[nb[j]] >= v - 1e-10:
            break
        x, v = int(nb[j]), e[nb[j]]
    return x


def _finish_window(t, active, prob, valid, ops, op, previous, adopted_active_bits, info, qmask=None):
    """qmask = states against which quality is measured: the feasible states, or - when the window has no
    capacity-feasible state (possible in S5/S6 offloading: longer processing creates unavoidable overlaps) -
    the minimum-overflow states (fewest conflicting pairs). Strict feasibility stays in `valid`."""
    e = prob.energies()
    n = prob.n
    has = bool(valid.any())
    qm = valid if has else (np.ones(len(e), bool) if qmask is None else qmask)
    e_opt = float(e[qm].min())
    adopted = previous.copy()
    adopted[np.flatnonzero(active)] = adopted_active_bits
    return Window(t=t, active=active.copy(), problem=prob, energies=e, valid=valid, refine=ch.local_refinement_map(e, n),
                  e_opt=e_opt, feasible_exists=has, q8=qmatrix_full(prob, active), op=op, ops=ops,
                  previous=previous.copy(), adopted=adopted, info=info, qmask=qm)


# ----------------------------------------------------------------------------------------------
# Channels
# ----------------------------------------------------------------------------------------------
def channel_states(family, seed, sp, windows=WINDOWS):
    """Per-window physical state. Kinematics + shadowing use the long_trajectory stream
    (default_rng(seed + 99)); scenario events use an independent stream."""
    data = ch.scenario(family, N, seed)
    rng = np.random.default_rng(seed + 99)
    evr = np.random.default_rng([seed, 2027, 1])
    position = np.array(data['transmitter_snapshots'][0], float)
    velocity = np.zeros((N, 2))
    shadow = np.array(data['shadow_db'], float)
    kin = sp['kinematics']
    # events (drawn up-front so they do not depend on the number of windows)
    outage_links = evr.choice(N, size=len(sp.get('outages', [])), replace=False) if sp.get('outages') else []
    prio0 = np.array(data['priority'], float)
    normal = np.flatnonzero(prio0 <= 1)
    dem = sp.get('demand')
    demand_links = evr.choice(normal, size=min(dem['count'], len(normal)), replace=False) if dem else []
    cap = sp.get('capacity')
    cap_drones = evr.choice(N, size=cap['count_drones'], replace=False) if cap else []
    states = []
    for t in range(windows):
        if t:
            position, velocity = _kin_step(rng, position, velocity, kin, N)
        if t in EVENTS:
            shadow = shadow + rng.normal(0, sp.get('shadow_event_db', 3.0), shadow.shape)
        available = np.ones(N, bool)
        for (start, length), link in zip(sp.get('outages', []), outage_links):
            if start <= t < start + length:
                available[link] = False
        priority = prio0.copy()
        payload_factor = np.ones(N)
        if dem and dem['start'] <= t < dem['end']:
            priority[demand_links] = 8.0
            payload_factor[demand_links] = dem['factor']
        power_factor = np.ones(N)
        if cap:
            power_factor[cap_drones] = _piecewise(cap['schedule'], t)
        states.append(dict(t=t, position=position.copy(), shadow=shadow.copy(), available=available,
                           priority=priority, payload_factor=payload_factor, power_factor=power_factor,
                           active=_membership(sp, N, t)))
    events = dict(outage_links=[int(x) for x in outage_links], demand_links=[int(x) for x in demand_links],
                  capacity_drones=[int(x) for x in cap_drones])
    return data, states, events


def _channel_data_at(data, st):
    pw = np.array(data['power_w']) * st['power_factor']
    prio = st['priority']
    return dict(data, transmitter_snapshots=[st['position'].tolist()], shadow_db=st['shadow'].tolist(),
                power_w=pw.tolist(), priority=prio.tolist(),
                payload_bits=(np.array(data['payload_bits']) * st['payload_factor']).tolist(),
                deadline_s=np.where(prio > 1, .06, .15).tolist())


def _subset(d, act):
    a = np.asarray(act)
    out = dict(d, n=len(a))
    for k in ('receiver_xyz', 'power_w', 'priority', 'payload_bits', 'deadline_s'):
        out[k] = np.asarray(d[k])[a].tolist()
    out['transmitter_snapshots'] = [np.asarray(d['transmitter_snapshots'][0])[a].tolist()]
    out['shadow_db'] = np.asarray(d['shadow_db'])[np.ix_(a, a)].tolist()
    return out


def _noise_w(d):
    return 10 ** ((-174 + 10 * np.log10(d['bandwidth_hz']) + d['noise_figure_db'] - 30) / 10)


def channel_ops(d, m, avail):
    """Operational arrays over all 2^n assignments (model.physical_arrays + availability mask)."""
    n = m.qubits
    bits = bits_table(n)
    r = ch.received_powers(d, 0).copy()
    r[~avail, :] = 0.0
    desired = np.diag(r)
    same = bits[:, :, None] == bits[:, None, :]
    interference = (r[None, :, :] * same).sum(axis=1) - desired
    with np.errstate(divide='ignore', invalid='ignore'):
        sinr = desired / (_noise_w(d) + np.maximum(interference, 0))
        rate = d['bandwidth_hz'] * np.log2(1 + sinr)
        delays = np.array(d['payload_bits']) / rate + d['processing_delay_s'] + d['switching_delay_s'] * (bits != m.previous)
    hit = delays <= np.array(d['deadline_s'])
    crit = (np.array(d['priority']) > 1) & avail
    return {'deadline_success': hit[:, avail].mean(axis=1) if avail.any() else np.full(len(bits), np.nan),
            'critical_success': hit[:, crit].mean(axis=1) if crit.any() else np.full(len(bits), np.nan),
            'sum_rate_mbps': np.where(avail[None, :], rate, 0).sum(axis=1) / 1e6}


def channel_op_vector(data, st):
    d = _channel_data_at(data, st)
    r = ch.received_powers(d, 0)
    rdb = 10 * np.log10(np.maximum(r, 1e-300))
    off_tx = (~st['available']) | (~st['active'])
    rdb[off_tx, :] -= 30.0
    rdb[:, ~st['active']] -= 30.0
    return np.r_[rdb.ravel(), 10 * np.log10(st['priority']), 10 * np.log10(st['payload_factor'])]


def channel_window(data, st, previous):
    d_full = _channel_data_at(data, st)
    act = np.flatnonzero(st['active'])
    d = _subset(d_full, act) if len(act) < N else d_full
    prev = previous[act]
    m = ch.build_model(d, 0, prev)
    avail = st['available'][act]
    if not avail.all():
        w = m.weights.copy()
        w[~avail, :] = 0.0
        w[:, ~avail] = 0.0
        desired = np.diag(ch.received_powers(d, 0))
        prio = np.array(d['priority'])
        noise_const = float(np.sum((prio * _noise_w(d) / desired)[avail]))
        m = ch.ChannelModel(w, m.switching.copy(), m.previous.copy(), noise_const)
    prob = Problem.from_model(m, name=f't{st["t"]}')
    e = prob.energies()
    assert np.allclose(e, ch.all_energies(m), atol=1e-9), 'bit-order mismatch'
    adopted_bits, _ = ch.local_search(m, prev)
    ops = channel_ops(d, m, avail)
    info = dict(n_active=len(act), n_available=int(avail.sum()))
    return _finish_window(st['t'], st['active'], prob, np.ones(len(e), bool), ops, channel_op_vector(data, st),
                          previous, np.asarray(adopted_bits, int), info)


def channel_trajectory(family, seed, sp, windows=WINDOWS):
    data, states, events = channel_states(family, seed, sp, windows)
    previous = np.arange(N) % 2
    out = []
    for st in states:
        w = channel_window(data, st, previous)
        out.append(w)
        previous = w.adopted.copy()
    return out, dict(events=events, family=family, seed=seed)


# ----------------------------------------------------------------------------------------------
# Offloading
# ----------------------------------------------------------------------------------------------
class OffloadingInstance:
    def __init__(self, seed):
        payload, (tasks, feasible, costs, cfg) = off.coupled_instance(N, seed)
        self.seed = seed
        self.payload = payload
        self.tasks, self.costs, self.cfg = tasks, costs, cfg
        self.options = [[tuple(o) for o in opts] for opts in payload['options']]
        self.dur0 = {}
        for (tid, dest, _s), entry in costs.items():
            self.dur0[(tid, dest)] = int(entry['duration'])
        self.drone = np.array([t.drone_id for t in tasks])
        self.n_drones = int(self.drone.max()) + 1
        self.n_edges = int(cfg['edge_count'])
        g = np.random.default_rng([seed, 2027, 2])
        a = OFF['drone_area_half_m']
        self.drone_xyz0 = np.c_[g.uniform(-a, a, (self.n_drones, 2)), g.uniform(*OFF['drone_height_m'], self.n_drones)]
        self.ptx_dbm = g.uniform(*OFF['ptx_dbm'], self.n_drones)
        self.shadow_db = g.normal(0, OFF['shadow_sigma_db'], (self.n_drones, self.n_edges))
        self.payload_bits = g.uniform(*OFF['payload_mbit'], N) * 1e6
        self.edge_xyz = np.c_[np.array(OFF['edge_xy']), np.full(self.n_edges, OFF['edge_height_m'])]


def offloading_states(inst, sp, windows=WINDOWS):
    kr = np.random.default_rng([inst.seed, 2027, 3])
    evr = np.random.default_rng([inst.seed, 2027, 4])
    kin = sp['kinematics']
    position = inst.drone_xyz0.copy()
    velocity = np.zeros((inst.n_drones, 2))
    first_edge = int(evr.integers(inst.n_edges))
    outage_links = []
    if sp.get('outages'):
        pairs = [(d, e) for d in range(inst.n_drones) for e in range(inst.n_edges)]
        pick = evr.choice(len(pairs), size=len(sp['outages']), replace=False)
        outage_links = [pairs[int(k)] for k in pick]
    dem = sp.get('demand')
    demand_tasks = evr.choice(N, size=min(dem['count'], N), replace=False) if dem else []
    cap = sp.get('capacity')
    cap_edge = int(evr.integers(inst.n_edges)) if cap else None
    states = []
    for t in range(windows):
        if t:
            position, velocity = _kin_step(kr, position, velocity, kin, inst.n_drones)
        rise = np.zeros(inst.n_edges)
        if sp.get('interference_schedule'):
            for start, end, which in sp['interference_schedule']:
                if start <= t < end:
                    e = first_edge if which == 'A' else 1 - first_edge
                    rise[e] = sp['interference_rise_db']
        outage = np.zeros((inst.n_drones, inst.n_edges), bool)
        for (start, length), (d, e) in zip(sp.get('outages', []), outage_links):
            if start <= t < start + length:
                outage[d, e] = True
        demand = np.ones(N)
        if dem and dem['start'] <= t < dem['end']:
            demand[demand_tasks] = dem['factor']
        kappa = np.ones(inst.n_edges)
        if cap:
            kappa[cap_edge] = _piecewise(cap['schedule'], t)
        states.append(dict(t=t, position=position.copy(), rise=rise, outage=outage, demand=demand, kappa=kappa,
                           active=_membership(sp, N, t)))
    events = dict(first_interfered_edge=first_edge, outage_links=[list(map(int, x)) for x in outage_links],
                  demand_tasks=[int(x) for x in demand_tasks], capacity_edge=cap_edge)
    return states, events


def uplink_snr_db(inst, st):
    dist = np.linalg.norm(st['position'][:, None, :] - inst.edge_xyz[None, :, :], axis=2)
    lam = 299792458 / OFF['carrier_hz']
    pl_db = -10 * np.log10((lam / (4 * np.pi)) ** 2 * np.maximum(dist, 1.0) ** (-OFF['path_loss_exponent']))
    noise_dbm = -174 + 10 * np.log10(OFF['bandwidth_hz']) + OFF['noise_figure_db']
    return inst.ptx_dbm[:, None] - pl_db + inst.shadow_db - (noise_dbm + st['rise'][None, :])


def offloading_op_vector(inst, st):
    snr = uplink_snr_db(inst, st) - OFF['outage_db'] * st['outage']
    dem = 10 * np.log10(st['demand']) - OFF['outage_db'] * (~st['active'])
    return np.r_[snr.ravel(), dem, 10 * np.log10(st['kappa'])]


def option_realization(inst, st, i, option, ttx_slots):
    """Destination actually used, duration, cost and occupied cells of option (dest, slot) of task i."""
    task = inst.tasks[i]
    dest, s = option
    d = int(inst.drone[i])
    fallback = False
    if dest.startswith('edge_') and st['outage'][d, int(dest.split('_')[1])]:
        dest, fallback = 'cloud', True
    kappa = st['kappa'][int(dest.split('_')[1])] if dest.startswith('edge_') else 1.0
    dur = max(1, int(math.ceil(inst.dur0[(i, dest)] * st['demand'][i] / kappa - 1e-9)))
    entry = base.assignment_cost(task, dest, s, 'high', dur)
    cost = st['demand'][i] * float(entry['objective'])
    if dest.startswith('edge_'):
        comm = ttx_slots[i, int(dest.split('_')[1])]
    elif dest == 'cloud':
        up = [ttx_slots[i, e] for e in range(inst.n_edges) if not st['outage'][d, e]]
        comm = min(up) if up else max(ttx_slots[i])
    else:
        comm = 0.0
    cost += OFF['comm_weight_per_slot'] * comm
    cells = set(off.cells(task, (dest, s), {'duration': dur}))
    return dict(dest=dest, slot=s, duration=dur, cost=cost, cells=cells, deadline_ok=bool(s + dur <= task.deadline_slot),
                edge=dest.startswith('edge_'), fallback=fallback)


def offloading_qubo(inst, st, previous, comm=True, migration=True):
    act = np.flatnonzero(st['active'])
    n = len(act)
    rate = OFF['bandwidth_hz'] * np.log2(1 + 10 ** (uplink_snr_db(inst, st) / 10))       # [drone, edge]
    ttx_slots = inst.payload_bits[:, None] / rate[inst.drone, :] / OFF['slot_s'] if comm else np.zeros((N, inst.n_edges))
    real = [[option_realization(inst, st, i, o, ttx_slots) for o in inst.options[i]] for i in act]
    c0 = np.array([r[0]['cost'] for r in real])
    c1 = np.array([r[1]['cost'] for r in real])
    prev = np.asarray(previous)[act]
    cm = OFF['migration_cost'] if migration else 0.0
    lin_cost = (c1 - c0) + cm * (1 - 2 * prev)
    const = float(c0.sum() + cm * prev.sum())
    cost_const = const                     # constant of the schedule cost (before penalty terms)
    penalty = float(np.sum(np.abs(lin_cost)) + 1.0)
    linear = lin_cost.copy()
    quadratic = {}
    occ = {}
    for u, r in enumerate(real):
        s0, s1 = r[0]['cells'], r[1]['cells']
        for cell in sorted(s0 | s1):
            b = int(cell in s0)
            dd = int(cell in s1) - b
            occ.setdefault(cell, []).append((u, b, dd))
    for occupants in occ.values():
        for a_ in range(len(occupants)):
            for b_ in range(a_ + 1, len(occupants)):
                (i, bi, di), (j, bj, dj) = occupants[a_], occupants[b_]
                const += penalty * bi * bj
                linear[i] += penalty * di * bj
                linear[j] += penalty * dj * bi
                key = (min(i, j), max(i, j))
                quadratic[key] = quadratic.get(key, 0.) + penalty * di * dj
    quadratic = {k: float(v) for k, v in quadratic.items() if abs(v) > 1e-9}
    bits = bits_table(n).astype(float)
    valid = np.ones(1 << n, bool)
    for occupants in occ.values():
        load = np.zeros(1 << n)
        for (u, b, dd) in occupants:
            load += b + dd * bits[:, u]
        valid &= load <= 1 + 1e-9
    true_cost = cost_const + bits @ lin_cost
    dl = np.array([[r[0]['deadline_ok'], r[1]['deadline_ok']] for r in real], float)
    ed = np.array([[r[0]['edge'], r[1]['edge']] for r in real], float)
    ops = {'deadline_rate': (dl[:, 0][None, :] * (1 - bits) + dl[:, 1][None, :] * bits).mean(axis=1),
           'edge_fraction': (ed[:, 0][None, :] * (1 - bits) + ed[:, 1][None, :] * bits).mean(axis=1),
           'true_cost': true_cost, 'feasible': valid.astype(float)}
    prob = Problem(linear, quadratic, const, name=f't{st["t"]}', previous=prev, valid=valid)
    meta = dict(penalty=penalty, n_active=n, fallbacks=int(sum(r[0]['fallback'] + r[1]['fallback'] for r in real)),
                interaction_edges=len(quadratic), feasible_states=int(valid.sum()))
    return prob, valid, ops, meta


def offloading_window(inst, st, previous):
    prob, valid, ops, meta = offloading_qubo(inst, st, previous)
    e = prob.energies()
    if valid.any():
        assert np.allclose(e[valid], ops['true_cost'][valid], atol=1e-6), 'penalty not zero on feasible states'
    viol = np.rint((e - ops['true_cost']) / meta['penalty']).astype(int)      # conflicting pairs per state
    meta['min_conflict_pairs'] = int(viol.min())
    start = index_of_bits(np.asarray(previous)[st['active']])
    adopted_idx = ls_index(e, prob.n, start)
    adopted_bits = ((adopted_idx >> np.arange(prob.n)) & 1).astype(int)
    return _finish_window(st['t'], st['active'], prob, valid, ops, offloading_op_vector(inst, st), np.asarray(previous, int),
                          adopted_bits, meta, qmask=viol == viol.min())


def offloading_trajectory(seed, sp, windows=WINDOWS):
    inst = OffloadingInstance(seed)
    states, events = offloading_states(inst, sp, windows)
    previous = np.zeros(N, int)            # greedy-arrival anchor (option 0 of every task)
    out = []
    for st in states:
        w = offloading_window(inst, st, previous)
        out.append(w)
        previous = w.adopted.copy()
    return out, dict(events=events, seed=seed)


def build_trajectory(problem, scenario, seed, family=None, windows=WINDOWS):
    sp = scenario_params(scenario)
    if problem == 'channels':
        return channel_trajectory(family, seed, sp, windows)
    if problem == 'offloading':
        return offloading_trajectory(seed, sp, windows)
    raise ValueError(problem)
