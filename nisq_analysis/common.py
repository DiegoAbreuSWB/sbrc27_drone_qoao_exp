"""Shared helpers for the hardware (NISQ) analyses of the ibm_fez executions.

Everything here reads files already in the repository; nothing contacts IBM.
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'

# Calibration snapshots saved locally at submission time ("last_update_date" is the
# most recent calibration entry reported by IBM, in -03:00). Execution instants come
# from each job's runtime_metrics.json ("running").
SNAPSHOTS = {
    'S1': dict(path='ibm_quantum/runs/pilot/backend_properties.json',
               used_by='pilot_offloading', executed_utc='2026-11-08T01:25:37Z'),
    'S2': dict(path='ibm_quantum/runs/replication_coupled/round1_basic/backend_properties.json',
               used_by='replication_round1', executed_utc='2026-11-08T07:32:33Z'),
    'S3': dict(path='ibm_quantum/runs/replication_coupled/round2_basic/backend_properties.json',
               used_by='replication_round2', executed_utc='2026-11-08T07:49:47Z'),
    'S4': dict(path='uav_channel_reconfiguration/results/ibm_pilot4/live_properties.json',
               used_by='channel_pilot4', executed_utc='2026-11-09T10:36:41Z'),
    'S5': dict(path='effectiveness_study/results/hardware/round1/backend_properties.json',
               used_by='expanded_round1', executed_utc='2026-11-09T10:36:56Z'),
}

# ISA circuits exactly as submitted.
CAMPAIGN_CIRCUITS = {
    'pilot_offloading': 'ibm_quantum/runs/pilot/circuits.qpy',
    'replication': 'ibm_quantum/runs/replication_coupled/circuits.qpy',
    'channel_pilot4': 'uav_channel_reconfiguration/results/ibm_pilot4/live_isa.qpy',
    'expanded_round1': 'effectiveness_study/results/hardware/round1/circuits.qpy',
}


def load_json(rel):
    return json.loads((REPO / rel).read_text(encoding='utf-8-sig'))


def _param(entries, name):
    for e in entries:
        if e['name'] == name:
            return float(e['value'])
    return float('nan')


class Calibration:
    """Per-qubit and per-coupler error data from one IBM properties dictionary."""

    def __init__(self, props):
        self.props = props
        self.date = str(props.get('last_update_date'))
        q = props['qubits']
        self.n = len(q)
        self.t1 = np.array([_param(x, 'T1') for x in q])
        self.t2 = np.array([_param(x, 'T2') for x in q])
        self.readout = np.array([_param(x, 'readout_error') for x in q])
        self.p01 = np.array([_param(x, 'prob_meas1_prep0') for x in q])  # P(read 1 | prepared 0)
        self.p10 = np.array([_param(x, 'prob_meas0_prep1') for x in q])  # P(read 0 | prepared 1)
        self.sx = np.full(self.n, np.nan)
        self.cz = {}
        self.rzz = {}
        self.cz_length_ns = {}
        for g in props['gates']:
            err = _param(g['parameters'], 'gate_error')
            if g['gate'] == 'sx':
                self.sx[g['qubits'][0]] = err
            elif g['gate'] in ('cz', 'rzz'):
                edge = tuple(sorted(g['qubits']))
                table = self.cz if g['gate'] == 'cz' else self.rzz
                # Both directions are listed; keep the worse value if they ever differ.
                table[edge] = max(err, table.get(edge, 0.0))
                if g['gate'] == 'cz':
                    self.cz_length_ns[edge] = _param(g['parameters'], 'gate_length')

    def edge_error(self, a, b, kind='cz'):
        return (self.cz if kind == 'cz' else self.rzz).get(tuple(sorted((a, b))), float('nan'))

    def operational_edges(self, threshold=0.5):
        return [e for e, v in self.cz.items() if v < threshold]


def load_snapshot(key):
    return Calibration(load_json(SNAPSHOTS[key]['path']))


def fez_coordinates():
    """Planar heavy-hex coordinates for ibm_fez (Heron r2, 156 qubits).

    Row k holds qubits 20k..20k+15 (x = column). The four connector qubits
    20k+16..20k+19 sit between rows k and k+1, under their upper neighbour.
    """
    from qiskit_ibm_runtime.fake_provider import FakeFez
    edges = {tuple(sorted(e)) for e in FakeFez().coupling_map.get_edges()}
    xy = {}
    for k in range(8):
        for j in range(16):
            xy[20 * k + j] = (j, -2.0 * k)
    for k in range(7):
        for c in range(20 * k + 16, 20 * k + 20):
            upper = [a for (a, b) in edges if b == c and a < c] + [b for (a, b) in edges if a == c and b < c]
            col = xy[upper[0]][0]
            xy[c] = (col, -2.0 * k - 1.0)
    assert len(xy) == 156
    return xy, sorted(edges)


def measured_physical_qubits(isa_circuit):
    """Physical qubit measured into each classical bit (order of clbits)."""
    out = {}
    for inst in isa_circuit.data:
        if inst.operation.name == 'measure':
            out[isa_circuit.find_bit(inst.clbits[0]).index] = isa_circuit.find_bit(inst.qubits[0]).index
    return [out[i] for i in sorted(out)]


def two_qubit_edges(isa_circuit):
    edges = {}
    for inst in isa_circuit.data:
        if len(inst.qubits) == 2 and inst.operation.name not in ('barrier', 'measure'):
            e = tuple(sorted(isa_circuit.find_bit(q).index for q in inst.qubits))
            edges[e] = edges.get(e, 0) + 1
    return edges


def load_campaign_circuits(name):
    from qiskit import qpy
    with open(REPO / CAMPAIGN_CIRCUITS[name], 'rb') as f:
        return qpy.load(f)
