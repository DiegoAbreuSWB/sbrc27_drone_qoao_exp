"""Offloading network metrics computed with the model's own definitions.

Model facts used (cost model shared by complexity_study/models.py):
  * every task is always assigned to local / edge_e / cloud at a start slot (no rejection),
    so "served" = assigned; we also report tasks served within the deadline;
  * completion_slot = start + duration; deadline_ok = completion_slot <= deadline_slot;
  * latency (response time, in slots) = completion_slot - release_slot; start delay =
    start - release_slot;
  * local/edge capacity one per (resource, slot) cell; the cloud has no capacity limit, so cloud
    "utilisation" is reported as the share of tasks sent to the cloud;
  * edge utilisation = busy edge cells / (edge_count * slots); local utilisation = busy local
    cells / (drones * slots).
"""
from __future__ import annotations

import numpy as np


def network_metrics(inst, assign: dict) -> dict:
    tasks = inst.tasks
    cfg = inst.cfg
    lat, delay, late, viol, crit_viol = [], [], [], 0, 0
    edge_cells, local_cells, cloud = set(), set(), 0
    n_edge = n_local = 0
    for t in tasks:
        d, s = assign[t.id]
        entry = inst.costs[(t.id, d, s)]
        comp = int(entry['completion_slot'])
        lat.append(comp - t.release_slot)
        delay.append(s - t.release_slot)
        late.append(max(0, comp - t.deadline_slot))
        if not entry['deadline_ok']:
            viol += 1
            crit_viol += int(t.kind == 'critical')
        for c in inst.cells[(t.id, (d, s))]:
            (edge_cells if c[0] == 'edge' else local_cells).add(c)
        if d == 'cloud':
            cloud += 1
        elif d == 'local':
            n_local += 1
        else:
            n_edge += 1
    drones = len({t.drone_id for t in tasks})
    n = len(tasks)
    lat = np.array(lat, float)
    check = inst.check_with_model(assign)
    assert check['edge_overflow'] == 0 and check['local_overflow'] == 0
    return dict(cost=inst.schedule_cost(assign), served_tasks=n, served_within_deadline=n - viol,
                deadline_violations=viol, critical_deadline_violations=crit_viol,
                deadline_success_rate=check['deadline_success_rate'],
                latency_mean_slots=float(lat.mean()), latency_p95_slots=float(np.percentile(lat, 95)),
                start_delay_mean_slots=float(np.mean(delay)), total_lateness_slots=int(sum(late)),
                edge_tasks=n_edge, local_tasks=n_local, cloud_tasks=cloud, cloud_share=cloud / n,
                edge_utilization=len(edge_cells) / (cfg['edge_count'] * cfg['slots']),
                local_utilization=len(local_cells) / (drones * cfg['slots']))
