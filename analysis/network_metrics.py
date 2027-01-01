"""Operational network metrics for the SBRC UAV study (task T08, track TA4).

Translates the quality of a QUBO decision into network quantities. Every definition
below either reuses the existing models verbatim or is a documented addition.

CHANNELS (two orthogonal channels, one prescheduled uplink per receiver; model of
``uav_channel_reconfiguration/model.py``)
  Existing definitions (identical to ``model.physical_metrics`` / ``physical_arrays``):
    SINR_i   = S_i / (N + sum_{j != i} R_ji 1[x_j = x_i])     (R from ``received_powers``)
    rate_i   = B log2(1 + SINR_i)                              (Shannon, B = 10 MHz)
    delay_i  = payload_i / rate_i + processing + switching_delay * 1[x_i != prev_i]
    deadline success = mean_i 1[delay_i <= deadline_i]; critical = links with priority > 1
    switches = sum_i 1[x_i != prev_i];  tx energy = sum_i P_i payload_i / rate_i
  ADDED here (documented, not present in the original code):
    min_sinr_db  = 10 log10(min_i SINR_i)                 (worst-link SINR)
    p95_latency_ms = 95th percentile of the per-link delays (numpy linear interpolation;
                     with 6-12 links it is close to the maximum delay)
    min_rate_mbps = min_i rate_i
    Interference budget  I_i^max(s) = S_i / theta_i(s) - N, with
      theta_i(s) = 2^{r_i(s)/B} - 1,  r_i(s) = payload_i / (deadline_i - processing - switching_delay*s)
    Link i meets its deadline  <=>  sum_j R_ji 1[x_j = x_i] <= I_i^max(s_i). If the
    denominator is <= 0 or I_i^max <= 0 the link cannot meet its deadline in this window.
    SERVICE-AWARE REPRESENTATION ("threshold-weighted proxy", QUBO-compatible): the proxy
      sum_i q_i I_i / S_i is replaced by sum_i q_i I_i / I_i^max(0), i.e. each link's terms
      (interference received, noise and switching field) are multiplied by f_i = S_i / I_i^max(0);
      links that cannot meet the deadline even without interference get f_i = 0 (their
      interference onto other links is still counted through the other links' terms).
      It remains a weighted Max-Cut with local fields (same qubits, same graph).
    Non-QUBO service references, computed by exhaustive enumeration (n <= 16):
      service_lex   lexicographic: max #critical links on time, then max #links on time,
                    then min proxy cost;
      service_constrained  min proxy cost s.t. overall >= 95% and critical >= 95% on time
                    (the diagnostic of effectiveness_study/channels.py::temporal).

OFFLOADING (model of ``complexity_study/models.py`` + the shared cost model)
  All quantities are in SLOTS: the SBRC offloading model has no physical slot length.
  served_tasks            tasks whose occupied cells are all within capacity (= all tasks
                          for a capacity-feasible schedule; the cloud has no capacity limit)
  on_time / deadline_violations   cost entry ``deadline_ok`` (completion_slot <= deadline_slot)
  critical_deadline_violations    same, restricted to tasks of kind 'critical'
  response time           completion_slot - release_slot (mean, p95, max), waiting = start - release
  edge_utilization        occupied edge cell-units / (edge_count * slots * edge_capacity)
  local_utilization       occupied local cell-units / (#drones * slots * local_capacity)
  cloud_share             fraction of tasks sent to the cloud
  The SBRC offloading model has NO energy term; no energy number is reported for it.
"""
from __future__ import annotations

import numpy as np

import model as ch  # uav_channel_reconfiguration/model.py (path set by the caller / cb_common)

CHUNK = 8192


# --------------------------------------------------------------------------------------
# Channels
# --------------------------------------------------------------------------------------
def noise_power(data):
    return 10 ** ((-174 + 10 * np.log10(data['bandwidth_hz']) + data['noise_figure_db'] - 30) / 10)


def link_quantities(data, snapshot, previous, bits):
    """Per-link SINR, rate, delay, success for one assignment (identical formulas to model.py)."""
    x = np.asarray(bits, dtype=int)
    r = ch.received_powers(data, snapshot)
    desired = np.diag(r)
    same = x[:, None] == x[None, :]
    interference = (r * same).sum(axis=0) - desired
    sinr = desired / (noise_power(data) + np.maximum(interference, 0))
    rate = data['bandwidth_hz'] * np.log2(1 + sinr)
    switched = x != np.asarray(previous, dtype=int)
    delay = np.array(data['payload_bits']) / rate + data['processing_delay_s'] + data['switching_delay_s'] * switched
    success = delay <= np.array(data['deadline_s'])
    critical = np.array(data['priority']) > 1
    return dict(sinr=sinr, rate=rate, delay=delay, success=success, critical=critical, switched=switched,
                interference=interference, desired=desired)


def channel_metrics(data, snapshot, model, bits):
    """Network metrics of one channel assignment (superset of model.physical_metrics)."""
    q = link_quantities(data, snapshot, model.previous, bits)
    power = np.array(data['power_w'])
    payload = np.array(data['payload_bits'])
    delay_ms = q['delay'] * 1000
    return {
        'objective': model.cost(bits),
        'weighted_inverse_sinr': float(np.array(data['priority']) @ (1 / q['sinr'])),
        'sum_rate_mbps': float(q['rate'].sum() / 1e6),
        'min_rate_mbps': float(q['rate'].min() / 1e6),
        'deadline_success': float(q['success'].mean()),
        'critical_deadline_success': float(q['success'][q['critical']].mean()) if q['critical'].any() else float('nan'),
        'links_on_time': int(q['success'].sum()),
        'critical_links_on_time': int(q['success'][q['critical']].sum()),
        'min_sinr_db': float(10 * np.log10(q['sinr'].min())),
        'mean_sinr_db': float(np.mean(10 * np.log10(q['sinr']))),
        'mean_latency_ms': float(delay_ms.mean()),
        'p95_latency_ms': float(np.percentile(delay_ms, 95)),
        'max_latency_ms': float(delay_ms.max()),
        'switches': int(q['switched'].sum()),
        'tx_energy_j': float(power @ (payload / q['rate'])),
    }


def interference_budget(data, snapshot, switched=False):
    """I_i^max: largest co-channel interference that still lets link i meet its deadline."""
    r = ch.received_powers(data, snapshot)
    desired = np.diag(r)
    slack = np.array(data['deadline_s']) - data['processing_delay_s'] - data['switching_delay_s'] * float(switched)
    payload = np.array(data['payload_bits'])
    with np.errstate(divide='ignore', invalid='ignore'):
        rate_min = np.where(slack > 0, payload / np.where(slack > 0, slack, 1.0), np.inf)
        theta = np.where(np.isfinite(rate_min), np.exp2(rate_min / data['bandwidth_hz']) - 1, np.inf)
        budget = np.where(np.isfinite(theta), desired / theta - noise_power(data), -np.inf)
    return budget, theta


def threshold_weighted_model(data, snapshot, previous):
    """QUBO-compatible service-aware representation (see module docstring)."""
    r = ch.received_powers(data, snapshot)
    desired = np.diag(r)
    priority = np.array(data['priority'])
    budget, _ = interference_budget(data, snapshot, switched=False)
    reachable = budget > 0
    factor = np.where(reachable, desired / np.where(reachable, budget, 1.0), 0.0)
    directed = r * (priority * factor / desired)[None, :]
    np.fill_diagonal(directed, 0.0)
    w = directed + directed.T
    noise = noise_power(data)
    model = ch.ChannelModel(w, data['switching_coefficient'] * priority * factor, np.asarray(previous, dtype=int),
                            float(np.sum(priority * factor * noise / desired)))
    return model, factor, reachable


def state_arrays(data, snapshot, model, chunk=CHUNK):
    """Metrics of ALL 2^n assignments (n <= 16), chunked to bound memory.

    Keys shared with model.physical_arrays are computed with the same formulas
    (checked in tests); 'min_sinr_db', 'p95_latency_ms', 'tx_energy_j', counts are additions.
    """
    n = model.qubits
    if n > 16:
        raise ValueError('state_arrays limited to 16 links')
    bits = ch.bits_table(n)
    r = ch.received_powers(data, snapshot)
    desired = np.diag(r)
    noise = noise_power(data)
    payload = np.array(data['payload_bits'])
    deadline = np.array(data['deadline_s'])
    power = np.array(data['power_w'])
    critical = np.array(data['priority']) > 1
    out = {k: np.empty(len(bits)) for k in ['sum_rate_mbps', 'deadline_success', 'critical_deadline_success',
                                              'mean_latency_ms', 'switches', 'min_sinr_db', 'p95_latency_ms',
                                              'tx_energy_j', 'links_on_time', 'critical_links_on_time',
                                              'min_rate_mbps']}
    for start in range(0, len(bits), chunk):
        b = bits[start:start + chunk]
        same = b[:, :, None] == b[:, None, :]
        interference = (r[None, :, :] * same).sum(axis=1) - desired
        sinr = desired / (noise + np.maximum(interference, 0))
        rate = data['bandwidth_hz'] * np.log2(1 + sinr)
        switched = b != model.previous
        delay = payload / rate + data['processing_delay_s'] + data['switching_delay_s'] * switched
        hit = delay <= deadline
        sl = slice(start, start + len(b))
        out['sum_rate_mbps'][sl] = rate.sum(axis=1) / 1e6
        out['min_rate_mbps'][sl] = rate.min(axis=1) / 1e6
        out['deadline_success'][sl] = hit.mean(axis=1)
        out['critical_deadline_success'][sl] = hit[:, critical].mean(axis=1) if critical.any() else np.nan
        out['links_on_time'][sl] = hit.sum(axis=1)
        out['critical_links_on_time'][sl] = hit[:, critical].sum(axis=1)
        out['mean_latency_ms'][sl] = delay.mean(axis=1) * 1000
        out['p95_latency_ms'][sl] = np.percentile(delay * 1000, 95, axis=1)
        out['switches'][sl] = switched.sum(axis=1)
        out['min_sinr_db'][sl] = 10 * np.log10(sinr.min(axis=1))
        out['tx_energy_j'][sl] = (power * payload / rate).sum(axis=1)
    return out


def _lexi_index(primary_keys, energies):
    """Index maximizing primary_keys lexicographically, then minimizing energy."""
    order = np.lexsort((energies,) + tuple(-k for k in reversed(primary_keys)))
    return int(order[0])


def service_alignment(data, snapshot, model, energies=None, arrays=None, tol=1e-9):
    """Proxy-vs-QoS misalignment of one window by exhaustive enumeration (n <= 16)."""
    e = ch.all_energies(model) if energies is None else energies
    a = state_arrays(data, snapshot, model) if arrays is None else arrays
    proxy = int(np.argmin(e))
    tw_model, factor, reachable = threshold_weighted_model(data, snapshot, model.previous)
    e_tw = ch.all_energies(tw_model)
    tw = int(np.argmin(e_tw))
    lex = _lexi_index([a['critical_links_on_time'], a['links_on_time']], e)
    good = (a['deadline_success'] >= .95 - tol) & (a['critical_deadline_success'] >= .95 - tol)
    constrained = int(np.flatnonzero(good)[np.argmin(e[good])]) if good.any() else None
    best_minsinr = float(a['min_sinr_db'].max())
    row = dict(n=model.qubits, proxy_optimum=float(e[proxy]),
               max_deadline_success=float(a['deadline_success'].max()),
               max_critical_success=float(np.nanmax(a['critical_deadline_success'])),
               max_min_sinr_db=best_minsinr, service_feasible_95=bool(good.any()),
               service_feasible_states=int(good.sum()), links_unreachable_alone=int((~reachable).sum()))
    variants = {'proxy': proxy, 'threshold_weighted': tw, 'service_lex': lex}
    if constrained is not None:
        variants['service_constrained'] = constrained
    for name, idx in variants.items():
        row[f'{name}_proxy_cost'] = float(e[idx])
        row[f'{name}_proxy_gap_pct'] = 100 * float(e[idx] - e[proxy]) / abs(float(e[proxy]))
        for key in ['deadline_success', 'critical_deadline_success', 'min_sinr_db', 'sum_rate_mbps',
                    'mean_latency_ms', 'p95_latency_ms', 'switches', 'tx_energy_j']:
            row[f'{name}_{key}'] = float(a[key][idx])
        row[f'{name}_deadline_shortfall_pp'] = 100 * (row['max_deadline_success'] - float(a['deadline_success'][idx]))
        row[f'{name}_critical_shortfall_pp'] = 100 * (row['max_critical_success'] - float(a['critical_deadline_success'][idx]))
        row[f'{name}_min_sinr_shortfall_db'] = best_minsinr - float(a['min_sinr_db'][idx])
        row[f'{name}_misses_reachable_deadline'] = bool(row[f'{name}_deadline_shortfall_pp'] > 100 * tol)
        row[f'{name}_meets_service_95'] = bool(good[idx])
    if constrained is None:
        row['service_constrained_proxy_cost'] = None
    return row


# --------------------------------------------------------------------------------------
# Offloading
# --------------------------------------------------------------------------------------
def offloading_metrics(assignment, tasks, costs, cfg):
    """Network metrics of one complete offloading schedule {task_id: (destination, start)}."""
    load = {}
    task_cells = {}
    for task in tasks:
        dest, start = assignment[task.id]
        entry = costs[(task.id, dest, start)]
        demand = float(entry.get('compute_demand', 1.0))
        duration = int(entry.get('duration', 1))
        if dest == 'cloud':
            cells = []
        elif dest == 'local':
            cells = [('local', task.drone_id, t) for t in range(start, start + duration)]
        else:
            cells = [('edge', int(dest.split('_')[1]), t) for t in range(start, start + duration)]
        task_cells[task.id] = cells
        for c in cells:
            load[c] = load.get(c, 0.0) + demand
    cap_local = float(cfg.get('local_capacity', 1))
    cap_edge = float(cfg['edge_capacity'])

    def cap(c):
        return cap_local if c[0] == 'local' else cap_edge

    overflowed = {c for c, v in load.items() if v > cap(c) + 1e-9}
    on_time = []
    critical_on_time = []
    response = []
    waiting = []
    lateness = []
    dests = {'local': 0, 'edge': 0, 'cloud': 0}
    cost = 0.0
    for task in tasks:
        dest, start = assignment[task.id]
        entry = costs[(task.id, dest, start)]
        cost += float(entry['objective'])
        completion = int(entry['completion_slot'])
        ok = bool(entry['deadline_ok'])
        on_time.append(ok)
        if task.kind == 'critical':
            critical_on_time.append(ok)
        response.append(completion - task.release_slot)
        waiting.append(start - task.release_slot)
        lateness.append(max(0, completion - task.deadline_slot))
        dests['cloud' if dest == 'cloud' else ('local' if dest == 'local' else 'edge')] += 1
    n = len(tasks)
    slots = int(cfg['slots'])
    drones = len({t.drone_id for t in tasks})
    edge_units = sum(v for c, v in load.items() if c[0] == 'edge')
    local_units = sum(v for c, v in load.items() if c[0] == 'local')
    served = sum(1 for t in tasks if not (set(task_cells[t.id]) & overflowed))
    response = np.array(response, float)
    return {
        'tasks': n, 'objective_cost': cost, 'capacity_feasible': not overflowed,
        'overflowed_cells': len(overflowed), 'served_tasks': served,
        'on_time_tasks': int(sum(on_time)), 'deadline_violations': int(n - sum(on_time)),
        'deadline_success': float(np.mean(on_time)),
        'critical_tasks': len(critical_on_time),
        'critical_deadline_violations': int(len(critical_on_time) - sum(critical_on_time)),
        'mean_response_slots': float(response.mean()), 'p95_response_slots': float(np.percentile(response, 95)),
        'max_response_slots': float(response.max()), 'mean_waiting_slots': float(np.mean(waiting)),
        'mean_lateness_slots': float(np.mean(lateness)),
        'local_tasks': dests['local'], 'edge_tasks': dests['edge'], 'cloud_tasks': dests['cloud'],
        'cloud_share': dests['cloud'] / n,
        'edge_utilization': edge_units / (int(cfg['edge_count']) * slots * cap_edge),
        'local_utilization': local_units / (drones * slots * cap_local),
    }
