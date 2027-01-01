"""Tests for nisq_analysis/swapnet.py (T03, audit findings F1/F2).

Run:  python -m unittest tests/test_swapnet.py      (pytest is not installed in the recorded environment)

Checks: two-qubit gate counts equal the theoretical network count, every gate stays on the chosen line,
compiled networks are equivalent to the logical QAOA circuit (noiseless TV), and no target/candidate uses an
inoperable element (CZ 32-33, qubits 72/148, anything with reported error >= 0.5) in any snapshot S1..S5.
"""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nisq_analysis'))
warnings.filterwarnings('ignore')

import common as C  # noqa: E402
import swapnet as SN  # noqa: E402
from hardware import H, ch, decode, load, qa  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator  # noqa: E402

PLAN = load(H / 'plan.json')
ORDER = load(H / 'round1/order.json')


def pick(problem, ansatz, depth, k=0):
    hits = [p for p in range(len(ORDER)) if PLAN[ORDER[p]]['problem'] == problem and PLAN[ORDER[p]]['ansatz'] == ansatz
            and PLAN[ORDER[p]]['depth'] == depth]
    return hits[k]


CASES = [pick('channels', 'standard', 1), pick('channels', 'warm', 2), pick('offloading', 'standard', 2),
         pick('offloading', 'warm', 1), pick('channels', 'warm', 1, 1), pick('offloading', 'standard', 1, 2)]


class Fixture:
    built = None

    @classmethod
    def get(cls):
        if cls.built is None:
            target, frac, cal, dead = SN.build_targets('S5')
            lines = {n: SN.enumerate_lines(target, n) for n in (6, 8)}
            flines = {n: SN.enumerate_lines(frac, n, 'rzz') for n in (6, 8)}
            cls.built = dict(target=target, frac=frac, cal=cal, dead=dead, lines=lines, flines=flines)
        return cls.built


def case(pub):
    r = PLAN[ORDER[pub]]
    m = decode(r)
    e = ch.all_energies(m)
    ideal = np.abs(qa.state(m, r['gammas'], r['betas'], energies=e, start=r['start'])) ** 2
    return r, m, ideal


class TestTargets(unittest.TestCase):
    def test_no_inoperable_elements_any_snapshot(self):
        for key in SN.SNAPSHOT_KEYS:
            target, frac, cal, dead = SN.build_targets(key)
            self.assertIn(72, dead['qubits'])
            self.assertIn(148, dead['qubits'])
            self.assertIn((32, 33), dead['cz'])
            for t in (target, frac):
                self.assertNotIn((32, 33), t['cz'])
                self.assertNotIn((33, 32), t['cz'])
                for name in ('sx', 'x', 'measure', 'rz'):
                    self.assertNotIn((72,), t[name])
                    self.assertNotIn((148,), t[name])
                for name in t.operation_names:
                    for qargs, p in t[name].items():
                        if qargs is None:
                            continue
                        self.assertFalse(set(qargs) & set(dead['qubits']), f'{key} {name}{qargs}')
                        if p is not None and p.error is not None:
                            self.assertLess(p.error, SN.INOPERABLE, f'{key} {name}{qargs}')
            for e in [(95, 99), (99, 115), (72, 73), (32, 33)]:
                self.assertNotIn(e, frac['rzz'])
                self.assertNotIn(tuple(reversed(e)), frac['rzz'])

    def test_fractional_rzz_uses_snapshot_length_and_error(self):
        f = Fixture.get()
        p = f['frac']['rzz'][(0, 1)]
        # the snapshot reports the RZZ gate_length per coupler (68 ns on (0,1), 84 ns elsewhere, e.g. 72-73);
        # the target must carry the snapshot value, not the CZ length
        err, length_ns = SN._gate_table(f['cal'].props, 'rzz')[(0, 1)]
        self.assertAlmostEqual(p.duration, length_ns * 1e-9, places=15)
        self.assertAlmostEqual(p.error, f['cal'].rzz[(0, 1)], places=12)

    def test_inoperable_detector(self):
        f = Fixture.get()
        qc = QuantumCircuit(156)
        qc.cz(32, 33)
        qc.sx(72)
        qc.cz(0, 1)
        self.assertEqual(SN.circuit_uses_inoperable(qc, f['dead']), 2)


class TestNetworkConstruction(unittest.TestCase):
    def test_cx_identity_rzz_then_swap(self):
        for theta in (0.37, -1.2, 1e-5, np.pi / 2):
            a = QuantumCircuit(2)
            a.rzz(theta, 0, 1)
            a.swap(0, 1)
            b = QuantumCircuit(2)
            b.cx(0, 1); b.rz(theta, 1); b.cx(1, 0); b.cx(0, 1)
            self.assertTrue(Operator(a).equiv(Operator(b)))
            c = QuantumCircuit(2)
            c.rzz(theta, 0, 1)
            d = QuantumCircuit(2)
            d.cx(0, 1); d.rz(theta, 1); d.cx(0, 1)
            self.assertTrue(Operator(c).equiv(Operator(d)))

    def test_every_pair_meets_once_per_layer_any_order(self):
        rng = np.random.default_rng(1)
        for n in (5, 6, 8):
            all_pairs = {(i, j): 0.1 for i in range(n) for j in range(i + 1, n)}
            for _ in range(5):
                sub = {k: v for k, v in all_pairs.items() if rng.random() < 0.5} or {(0, 1): 0.1}
                order = [int(x) for x in rng.permutation(n)]
                positions, final, layers = SN.network_positions(sub, n, order)
                met = [p[2] for p in positions if p[2] is not None]
                self.assertEqual(sorted(met), sorted(sub))
                self.assertLessEqual(layers, n)
                self.assertEqual(sorted(final), list(range(n)))

    def test_channels_p1_theory_is_44(self):
        r, m, _ = case(pick('channels', 'standard', 1))
        _, info = SN.swap_network(m, r['gammas'], r['betas'], r['start'], mode='cz')
        self.assertEqual(info['cz_equiv'].sum(), 44)
        self.assertEqual(info['theory']['cz'], 44)


class TestCompiledNetworks(unittest.TestCase):
    def test_counts_line_equivalence_inoperable(self):
        f = Fixture.get()
        for pub in CASES:
            r, m, ideal = case(pub)
            n = m.qubits
            _, info = SN.swap_network(m, r['gammas'], r['betas'], r['start'], mode='cz')
            for mode in ('cz', 'frac_naive', 'frac_merged', 'o3', 'o3_frac'):
                if mode in ('cz', 'o3'):
                    line = SN.rank_lines(f['target'], f['lines'][n], info, 'cz', top=1)[0][1]
                else:
                    line = SN.rank_lines(f['frac'], f['flines'][n], info,
                                         'frac_merged' if mode == 'frac_merged' else 'frac_naive', top=1)[0][1]
                isa, inf = SN.compile_network(m, r['gammas'], r['betas'], r['start'], line, f['target'], f['frac'],
                                              mode=mode)
                got = SN.gate_counts(isa)
                with self.subTest(pub=pub, mode=mode):
                    if mode in ('o3', 'o3_frac'):
                        self.assertLessEqual(got['two_qubit'], inf['theory_two_qubit'])
                    else:
                        self.assertEqual(got['cz'], inf['theory']['cz'])
                        self.assertEqual(got['rzz'], inf['theory']['rzz'])
                    if mode == 'cz':
                        self.assertEqual(got['two_qubit'], int(info['cz_equiv'].sum()))
                    self.assertTrue(SN.check_on_line(isa, line))
                    self.assertTrue(set(SN.active_qubits(isa)) <= set(line))
                    self.assertLessEqual(SN.noiseless_tv(isa, ideal), 1e-5)
                    if mode not in ('o3', 'o3_frac'):
                        self.assertLessEqual(SN.noiseless_tv(isa, ideal), 1e-9)
                    self.assertEqual(SN.circuit_uses_inoperable(isa, f['dead']), 0)

    def test_prefix_and_ordered_networks(self):
        f = Fixture.get()
        for pub in CASES[2:4]:
            r, m, ideal = case(pub)
            n = m.qubits
            order, cost = SN.best_order(m, len(r['gammas']), trials=64)
            isa, inf = SN.compile_network(m, r['gammas'], r['betas'], r['start'], list(range(n)), f['target'],
                                          mode='cz', order=order)
            self.assertEqual(SN.gate_counts(isa)['two_qubit'], cost)
            self.assertLessEqual(SN.noiseless_tv(isa, ideal), 1e-9)
            self.assertTrue(SN.check_on_line(isa, list(range(n))))

    def test_off_line_gate_is_rejected(self):
        qc = QuantumCircuit(156)
        qc.cz(0, 1)
        qc.cz(1, 2)
        with self.assertRaises(AssertionError):
            SN.check_on_line(qc, [0, 1, 3])

    def test_line_through_dead_qubit_cannot_compile(self):
        f = Fixture.get()
        r, m, _ = case(pick('channels', 'standard', 1))
        with self.assertRaises(Exception):
            SN.compile_network(m, r['gammas'], r['betas'], r['start'], [70, 71, 72, 73, 74, 75], f['target'], mode='cz')

    def test_lines_avoid_dead_elements(self):
        f = Fixture.get()
        dq = set(f['dead']['qubits'])
        for n, L in f['lines'].items():
            self.assertGreater(len(L), 0)
            self.assertFalse(set(L.ravel()) & dq)
            for p in L[:200]:
                for k in range(n - 1):
                    self.assertNotEqual(tuple(sorted((p[k], p[k + 1]))), (32, 33))


if __name__ == '__main__':
    unittest.main()
