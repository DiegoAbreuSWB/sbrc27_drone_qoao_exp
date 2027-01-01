"""v3: TRUE QAOA odd-even swap networks on a physical line of ibm_fez, and calibration targets
without inoperable elements (fixes audit findings F1 and F2, docs/audit_parts/A7_nisq_code_review.md).

F1. In Qiskit 2.4 the preset pass managers of level 2/3 run ``ElidePermutations`` in the init
    stage: the explicit SWAPs of a swap network are removed (turned into a virtual permutation)
    and Sabre routes the RZZ gates again. The v2 strategies S3/S4/S5 and R3/R4 were therefore
    not swap networks. Here the network is compiled by a StagedPassManager with a CUSTOM (empty)
    init stage, a fixed layout on the chosen line, NO routing (an assertion checks that every
    two-qubit gate sits on an edge of the line), basis translation and single-qubit
    optimisation only. Every network position is written with an explicit CX identity:
        ZZ + SWAP : CX(a,b) RZ_b(theta) CX(b,a) CX(a,b)       3 CZ
        SWAP      : CX(a,b) CX(b,a) CX(a,b)                   3 CZ
        ZZ only   : CX(a,b) RZ_b(theta) CX(a,b)               2 CZ
    so the compiled two-qubit count equals the theoretical ``cz_equiv`` of v2 exactly (asserted).
    Fractional variants (Heron native RZZ):
        frac_naive  : native RZZ for every ZZ term + SWAP as 3 CZ (the auditor's diagnostic,
                      about 4 two-qubit gates per position)
        frac_merged : ZZ+SWAP positions as 3 CZ (a SWAP-class gate needs 3 entanglers anyway),
                      ZZ-only positions as one native RZZ.
    An optional ``o3`` variant (preset level 3 with ElidePermutations removed and routing
    'none') reproduces the auditor's recipe; it may use FEWER two-qubit gates than the theory
    because UnitarySynthesis drops near-identity RZZ blocks (|theta| ~ 1e-5, which also
    explains the ~1e-6 noiseless TV of v2, finding F10); for it we assert count <= theory.

F2. ``build_targets`` builds the ibm_fez Target of a calibration snapshot through the public
    ``convert_to_target`` (no private FakeFez attributes, F14) and REMOVES every element whose
    reported error is >= 0.5: qubits (sx/x/id/measure/readout), CZ couplers (32-33 in S1..S5) and
    RZZ couplers ((72,73), (95,99), (99,115), (32,33)), plus every instruction that touches a
    dead qubit. The fractional target uses the snapshot RZZ error AND the snapshot RZZ gate
    length (84 ns), not the CZ length used in v2 (F13).

Nothing here contacts IBM.
"""
import itertools
import sys

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import RZZGate
from qiskit.transpiler import (InstructionProperties, PassManager, StagedPassManager, Target,
                               generate_preset_pass_manager)
from qiskit.transpiler.passes import (ApplyLayout, BasisTranslator, ElidePermutations, EnlargeWithAncilla,
                                      FullAncillaAllocation, Optimize1qGatesDecomposition, SetLayout)

import common as C
from transpilation_study import TargetBackend, fold_fractional, zz_terms  # noqa: F401  (v2 helpers reused)

INOPERABLE = 0.5
SNAPSHOT_KEYS = ['S1', 'S2', 'S3', 'S4', 'S5']
# Distinct calibration states (A7 F8; results/calibration_summary.csv): S1==S2 and S4==S5 except T2,
# S3 shares CZ/T1 with S4/S5 and readout with S1/S2.
CALIBRATION_WINDOWS = {'W1': ['S1', 'S2'], 'W2': ['S3'], 'W3': ['S4', 'S5']}


# --------------------------------------------------------------------------------------------
# Calibration targets without inoperable elements (F2)
# --------------------------------------------------------------------------------------------
def _gate_table(props, gate):
    out = {}
    for g in props['gates']:
        if g['gate'] != gate:
            continue
        err = next((float(p['value']) for p in g['parameters'] if p['name'] == 'gate_error'), float('nan'))
        length = next((float(p['value']) for p in g['parameters'] if p['name'] == 'gate_length'), float('nan'))
        out[tuple(g['qubits'])] = (err, length)
    return out


def inoperable_elements(cal, threshold=INOPERABLE):
    """Qubits, CZ couplers and RZZ couplers whose reported error is >= threshold (or that touch a dead qubit)."""
    props = cal.props
    dead_q = set()
    for gate in ('sx', 'x', 'id'):
        for q, (err, _) in _gate_table(props, gate).items():
            if err >= threshold:
                dead_q.add(q[0])
    for q in range(cal.n):
        if cal.readout[q] >= threshold:  # reported readout_error (= measure gate_error)
            dead_q.add(q)
    dead_cz = {e for e, v in cal.cz.items() if v >= threshold or e[0] in dead_q or e[1] in dead_q}
    dead_rzz = {e for e, v in cal.rzz.items() if v >= threshold or e[0] in dead_q or e[1] in dead_q}
    return dict(qubits=sorted(int(q) for q in dead_q), cz=sorted(dead_cz), rzz=sorted(dead_rzz))


def degenerate_readout_qubits(cal, threshold=INOPERABLE):
    """Qubits whose reported readout_error is < threshold but one assignment probability P(1|0) or P(0|1) is
    >= threshold (S5: qubit 90, P(0|1)=0.835). They stay in the Target (literal rule: reported error < 0.5) and
    candidates that MEASURE them are flagged; the analytic readout model of the simulation penalises them."""
    return sorted(int(q) for q in range(cal.n) if cal.readout[q] < threshold
                  and (cal.p01[q] >= threshold or cal.p10[q] >= threshold))


def _base_target(cal):
    from qiskit_ibm_runtime.fake_provider import FakeFez
    from qiskit_ibm_runtime.models import BackendProperties
    from qiskit_ibm_runtime.utils.backend_converter import convert_to_target
    return convert_to_target(FakeFez().configuration(), BackendProperties.from_dict(cal.props))


def build_targets(snapshot, threshold=INOPERABLE):
    """(cz_target, frac_target, calibration, dead) for a snapshot key ('S1'..'S5') or a Calibration.

    Every instruction on a dead qubit, every dead coupler and every element with error >= threshold
    is absent from both targets, so no transpiler pass can place a gate there."""
    cal = C.load_snapshot(snapshot) if isinstance(snapshot, str) else snapshot
    dead = inoperable_elements(cal, threshold)
    dead_q = set(dead['qubits'])
    dead_cz = {tuple(sorted(e)) for e in dead['cz']}
    base = _base_target(cal)
    target = Target(num_qubits=base.num_qubits, dt=base.dt, qubit_properties=base.qubit_properties,
                    description=f'ibm_fez {getattr(cal, "date", "")} without elements with error >= {threshold}')
    for name in base.operation_names:
        op = base.operation_from_name(name)
        items = base[name]
        if None in items:  # globally available (control flow)
            if isinstance(op, type):
                target.add_instruction(op, name=name)
            else:
                target.add_instruction(op, items, name=name)
            continue
        keep = {}
        for qargs, p in items.items():
            if any(q in dead_q for q in qargs):
                continue
            if len(qargs) == 2 and tuple(sorted(qargs)) in dead_cz:
                continue
            if p is not None and p.error is not None and p.error >= threshold:
                continue
            keep[qargs] = p
        if keep:
            target.add_instruction(op, keep, name=name)
    frac = Target(num_qubits=target.num_qubits, dt=target.dt, qubit_properties=target.qubit_properties,
                  description=target.description + ' + native fractional RZZ')
    for name in target.operation_names:
        op = target.operation_from_name(name)
        items = target[name]
        if None in items:
            if isinstance(op, type):
                frac.add_instruction(op, name=name)
            else:
                frac.add_instruction(op, items, name=name)
        else:
            frac.add_instruction(op, dict(items), name=name)
    rzz_table = _gate_table(cal.props, 'rzz')
    dead_rzz = {tuple(sorted(e)) for e in dead['rzz']}
    rzz_props = {}
    for qargs in target['cz']:
        e = tuple(sorted(qargs))
        if e in dead_rzz:
            continue
        rec = rzz_table.get(tuple(qargs)) or rzz_table.get(tuple(reversed(qargs)))
        if rec is None or not np.isfinite(rec[0]) or rec[0] >= threshold:
            continue
        err, length_ns = rec
        duration = length_ns * 1e-9 if np.isfinite(length_ns) else target['cz'][qargs].duration
        rzz_props[qargs] = InstructionProperties(error=err, duration=duration)
    frac.add_instruction(RZZGate(Parameter('theta')), rzz_props)
    check_target_clean(target, dead)
    check_target_clean(frac, dead)
    return target, frac, cal, dead


def check_target_clean(target, dead):
    dq = set(dead['qubits'])
    bad_edges = {tuple(sorted(e)) for e in dead['cz']}
    for name in target.operation_names:
        for qargs, p in target[name].items():
            if qargs is None:
                continue
            assert not any(q in dq for q in qargs), f'{name}{qargs} touches a dead qubit'
            if len(qargs) == 2 and name == 'cz':
                assert tuple(sorted(qargs)) not in bad_edges, f'cz{qargs} is inoperable'
            if p is not None and p.error is not None:
                assert p.error < INOPERABLE, f'{name}{qargs} error {p.error}'


def circuit_uses_inoperable(isa, dead):
    """Number of operations of a compiled circuit on dead qubits/couplers (must be 0 everywhere in v3)."""
    dq = set(dead['qubits'])
    # each two-qubit gate is checked against its own dead list: on S5 couplers 95-99 and 99-115 have a working CZ
    # and an inoperable RZZ, so a CZ there is legal (an earlier version merged both lists and flagged it)
    de = {k: {tuple(sorted(e)) for e in dead[k]} for k in ('cz', 'rzz')}
    bad = 0
    for inst in isa.data:
        if inst.operation.name == 'barrier':
            continue
        qs = tuple(isa.find_bit(q).index for q in inst.qubits)
        if any(q in dq for q in qs):
            bad += 1
        elif len(qs) == 2 and inst.operation.name in de and tuple(sorted(qs)) in de[inst.operation.name]:
            bad += 1
    return bad


def operational_graph(target, kind='cz'):
    adj = {}
    for qargs in target[kind]:
        if qargs is None or len(qargs) != 2:
            continue
        a, b = qargs
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return {k: sorted(v) for k, v in adj.items()}


# --------------------------------------------------------------------------------------------
# Odd-even swap network (adapted from v2 swap_network_circuit)
# --------------------------------------------------------------------------------------------
MODES = ('gates', 'cz', 'frac_naive', 'frac_merged')


def network_positions(pairs, n, order=None):
    """Odd-even transposition schedule for ONE QAOA layer.

    pairs: dict {(i,j): angle} of logical ZZ terms; order: logical qubit at each line position.
    Returns (positions, final_order, sublayers) with positions = [(sublayer, k, logical_pair or None, angle or None,
    swap)]. Stops as soon as every pair has met (as v2)."""
    pos2log = list(range(n)) if order is None else list(order)
    remaining = dict(pairs)
    positions = []
    layer = 0
    while remaining:
        if layer > n:
            raise AssertionError('swap network did not cover all pairs')
        for k in range(layer % 2, n - 1, 2):
            a, b = pos2log[k], pos2log[k + 1]
            key = (min(a, b), max(a, b))
            angle = remaining.pop(key) if key in remaining else None
            swap = bool(remaining)
            if angle is not None or swap:
                positions.append((layer, k, key if angle is not None else None, angle, swap))
            if swap:
                pos2log[k], pos2log[k + 1] = b, a
        layer += 1
    return positions, pos2log, layer


def network_cost(m, depth, order=None):
    """Theoretical counts of the network for a model and depth (no circuit is built)."""
    n = m.qubits
    _, pairs, _ = zz_terms(m, 1.0)
    pos2log = list(range(n)) if order is None else list(order)
    cz_equiv = np.zeros(n - 1)
    zz_swap = swap_only = zz_only = 0
    edge_positions = []
    for _ in range(depth):
        positions, pos2log, _ = network_positions(pairs, n, pos2log)
        for _, k, key, angle, swap in positions:
            edge_positions.append((k, 'zz_swap' if (swap and angle is not None) else
                                   ('swap_only' if swap else 'zz_only')))
            if swap:
                cz_equiv[k] += 3
                zz_swap += int(angle is not None)
                swap_only += int(angle is None)
            else:
                cz_equiv[k] += 2
                zz_only += 1
    return dict(cz_equiv=cz_equiv, zz_swap=zz_swap, swap_only=swap_only, zz_only=zz_only,
                edge_positions=edge_positions)


def theory_counts(info, mode):
    zs, so, zo = info['zz_swap'], info['swap_only'], info['zz_only']
    if mode in ('cz', 'gates'):
        return dict(cz=3 * (zs + so) + 2 * zo, rzz=0)
    if mode == 'frac_naive':
        return dict(cz=3 * (zs + so), rzz=zs + zo)
    if mode == 'frac_merged':
        return dict(cz=3 * (zs + so), rzz=zo)
    raise ValueError(mode)


def swap_network(m, gammas, betas, start=None, order=None, epsilon=0.1, mode='cz'):
    """QAOA circuit on a line (logical i measured into clbit i), with every interacting pair meeting once per layer.

    mode 'gates' emits rzz/swap gates (v2 style, used by the o3 recipe); 'cz', 'frac_naive' and 'frac_merged'
    emit the explicit CX identities described in the module docstring. Returns (circuit, info)."""
    if mode not in MODES:
        raise ValueError(mode)
    n = m.qubits
    qc = QuantumCircuit(n, n)
    pos2log = list(range(n)) if order is None else [int(x) for x in order]
    assert sorted(pos2log) == list(range(n))
    log2pos = [0] * n
    for k, lq in enumerate(pos2log):
        log2pos[lq] = k
    cz_equiv = np.zeros(n - 1)
    counts = dict(zz_swap=0, swap_only=0, zz_only=0, sublayers=[], edge_positions=[])
    theta = None
    if start is None:
        for lq in range(n):
            qc.h(log2pos[lq])
    else:
        theta = 2 * np.arcsin(np.sqrt(np.where(np.asarray(start) == 1, 1 - epsilon, epsilon)))
        for lq in range(n):
            qc.ry(float(theta[lq]), log2pos[lq])
    for gamma, beta in zip(gammas, betas):
        field, pairs, _ = zz_terms(m, float(gamma))
        for lq, f in enumerate(field):
            if abs(f) > 1e-14:
                qc.rz(float(f), log2pos[lq])
        positions, new_order, sublayers = network_positions(pairs, n, pos2log)
        counts['sublayers'].append(sublayers)
        for _, k, key, angle, swap in positions:
            a, b = k, k + 1
            counts['edge_positions'].append((k, 'zz_swap' if (swap and angle is not None) else
                                             ('swap_only' if swap else 'zz_only')))
            if swap and angle is not None:
                counts['zz_swap'] += 1
                cz_equiv[k] += 3
                if mode == 'gates':
                    qc.rzz(float(angle), a, b)
                    qc.swap(a, b)
                elif mode == 'frac_naive':
                    qc.rzz(float(angle), a, b)
                    qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)
                else:  # cz, frac_merged: RZZ(theta) then SWAP == CX(a,b) RZ_b CX(b,a) CX(a,b)
                    qc.cx(a, b); qc.rz(float(angle), b); qc.cx(b, a); qc.cx(a, b)
            elif swap:
                counts['swap_only'] += 1
                cz_equiv[k] += 3
                if mode == 'gates':
                    qc.swap(a, b)
                else:
                    qc.cx(a, b); qc.cx(b, a); qc.cx(a, b)
            else:
                counts['zz_only'] += 1
                cz_equiv[k] += 2
                if mode in ('gates', 'frac_naive', 'frac_merged'):
                    qc.rzz(float(angle), a, b)
                else:
                    qc.cx(a, b); qc.rz(float(angle), b); qc.cx(a, b)
            if swap:
                la, lb = pos2log[a], pos2log[b]
                pos2log[a], pos2log[b] = lb, la
                log2pos[la], log2pos[lb] = b, a
        assert pos2log == new_order
        for lq in range(n):
            q = log2pos[lq]
            if theta is None:
                qc.rx(2 * float(beta), q)
            else:
                qc.ry(-float(theta[lq]), q)
                qc.rz(2 * float(beta), q)
                qc.ry(float(theta[lq]), q)
    qc.barrier()
    for lq in range(n):
        qc.measure(log2pos[lq], lq)
    info = dict(counts, cz_equiv=cz_equiv, final_log2pos=list(log2pos), initial_order=list(order) if order is not None
                else list(range(n)), mode=mode)
    info['theory'] = theory_counts(info, mode)
    return qc, info


def best_order(m, depth, trials=256, seed=20261213):
    """Logical-to-line order that minimises the theoretical CZ count of the network (random search + identity).

    Only useful for sparse QUBOs: with a complete interaction graph every order needs n sublayers."""
    n = m.qubits
    rng = np.random.default_rng(seed)
    best, best_cost = list(range(n)), network_cost(m, depth)['cz_equiv'].sum()
    for _ in range(trials):
        order = [int(x) for x in rng.permutation(n)]
        cost = network_cost(m, depth, order)['cz_equiv'].sum()
        if cost < best_cost - 1e-9:
            best, best_cost = order, cost
    return best, float(best_cost)


# --------------------------------------------------------------------------------------------
# Lines
# --------------------------------------------------------------------------------------------
def enumerate_lines(target, n, kind='cz'):
    """All simple paths with n qubits in the operational coupling graph (each path once, path[0] < path[-1])."""
    adj = operational_graph(target, kind)
    paths = []

    def dfs(path, seen):
        if len(path) == n:
            if path[0] < path[-1]:
                paths.append(tuple(path))
            return
        for nb in adj.get(path[-1], ()):
            if nb not in seen:
                seen.add(nb)
                path.append(nb)
                dfs(path, seen)
                path.pop()
                seen.discard(nb)
    for s in sorted(adj):
        dfs([s], {s})
    return np.array(paths, dtype=int)


def _err(target, name, qargs):
    p = target[name].get(tuple(qargs))
    if p is None:
        p = target[name].get(tuple(reversed(qargs)))
    return p.error


def rank_lines(target, lines, info, mode='cz', top=3):
    """Score every line in both orientations with the network's per-edge gate profile and readout.

    CZ modes: sum_k cz_equiv[k] log(1-e_cz(edge_k)); fractional modes use the RZZ error for the native
    RZZ gates of each edge (F13). Readout and sx errors of the line qubits are added once."""
    if len(lines) == 0:
        return []
    n = lines.shape[1]
    edges = [[(int(p[k]), int(p[k + 1])) for k in range(n - 1)] for p in lines]
    log_cz = np.array([[np.log1p(-_err(target, 'cz', e)) for e in row] for row in edges])
    ro = np.array([[np.log1p(-target['measure'][(int(q),)].error) for q in p] for p in lines]).sum(axis=1)
    sx = np.array([[np.log1p(-target['sx'][(int(q),)].error) for q in p] for p in lines]).sum(axis=1)
    if mode in ('frac_naive', 'frac_merged'):
        log_rzz = np.array([[np.log1p(-_err(target, 'rzz', e)) for e in row] for row in edges])
        cz_w, rzz_w = _frac_edge_profile(info, mode, n)
    else:
        log_rzz, cz_w, rzz_w = None, info['cz_equiv'], np.zeros(n - 1)
    scores = []
    for orient in (1, -1):
        cw, rw = (cz_w, rzz_w) if orient == 1 else (cz_w[::-1], rzz_w[::-1])
        s = log_cz @ cw + ro + sx
        if log_rzz is not None:
            s = s + log_rzz @ rw
        for i, v in enumerate(s):
            line = [int(q) for q in (lines[i] if orient == 1 else lines[i][::-1])]
            scores.append((float(v), line))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return scores[:top]


def _frac_edge_profile(info, mode, n):
    """Per-edge (cz, rzz) counts of a fractional network, from the per-edge positions stored in info."""
    cz_w = np.zeros(n - 1)
    rzz_w = np.zeros(n - 1)
    for k, kind in info['edge_positions']:
        if kind == 'zz_swap':
            cz_w[k] += 3
            rzz_w[k] += 1 if mode == 'frac_naive' else 0
        elif kind == 'swap_only':
            cz_w[k] += 3
        else:
            rzz_w[k] += 1
    return cz_w, rzz_w


# --------------------------------------------------------------------------------------------
# Compilation
# --------------------------------------------------------------------------------------------
def line_pass_manager(target, line):
    """Custom staged pass manager: empty init stage (no ElidePermutations, no 2q resynthesis), fixed layout on
    ``line``, no routing, basis translation and single-qubit optimisation only."""
    return StagedPassManager(
        stages=['init', 'layout', 'routing', 'translation', 'optimization'],
        init=PassManager([]),
        layout=PassManager([SetLayout(list(line)), FullAncillaAllocation(target), EnlargeWithAncilla(), ApplyLayout()]),
        routing=PassManager([]),
        translation=PassManager([BasisTranslator(SessionEquivalenceLibrary, target_basis=list(target.operation_names),
                                                 target=target)]),
        optimization=PassManager([Optimize1qGatesDecomposition(target=target)]))


def o3_noelide_pass_manager(target, line, seed):
    """Auditor's recipe: preset level 3 with ElidePermutations removed from the init stage, routing 'none'."""
    pm = generate_preset_pass_manager(target=target, optimization_level=3, seed_transpiler=seed,
                                      initial_layout=list(line), routing_method='none')
    pm.init = PassManager([t for t in pm.init.to_flow_controller().tasks if not isinstance(t, ElidePermutations)])
    return pm


def physical_2q_edges(isa):
    out = {}
    for inst in isa.data:
        if len(inst.qubits) == 2 and inst.operation.name not in ('barrier', 'measure'):
            e = tuple(sorted(isa.find_bit(q).index for q in inst.qubits))
            out[e] = out.get(e, 0) + 1
    return out


def active_qubits(isa):
    return sorted({isa.find_bit(q).index for inst in isa.data if inst.operation.name != 'barrier'
                   for q in inst.qubits})


def check_on_line(isa, line):
    """Every gate acts on line qubits and every two-qubit gate on an edge of the line."""
    line_edges = {tuple(sorted((line[k], line[k + 1]))) for k in range(len(line) - 1)}
    off_edges = sorted(set(physical_2q_edges(isa)) - line_edges)
    off_qubits = sorted(set(active_qubits(isa)) - set(line))
    assert not off_edges, f'two-qubit gates off the line: {off_edges[:5]}'
    assert not off_qubits, f'qubits off the line: {off_qubits[:5]}'
    return True


def gate_counts(isa):
    names = [inst.operation.name for inst in isa.data if len(inst.qubits) == 2 and inst.operation.name != 'barrier']
    return dict(cz=names.count('cz'), rzz=names.count('rzz'), two_qubit=len(names))


def compile_network(m, gammas, betas, start, line, target, frac_target=None, mode='cz', order=None, seed=9600000):
    """Build and compile a true swap network on ``line``. Returns (isa, info).

    mode: 'cz' | 'frac_naive' | 'frac_merged' (exact, count == theory asserted) or 'o3' / 'o3_frac' (auditor's
    preset-3-without-ElidePermutations recipe, count <= theory asserted)."""
    n = m.qubits
    assert len(line) == n
    if mode in ('o3', 'o3_frac'):
        qc, info = swap_network(m, gammas, betas, start, order=order, mode='gates')
        tgt = target if mode == 'o3' else frac_target
        isa = o3_noelide_pass_manager(tgt, line, seed).run(qc)
        if mode == 'o3_frac':
            isa = fold_fractional(isa, frac_target)
            theory = theory_counts(info, 'frac_naive')
        else:
            theory = theory_counts(info, 'cz')
        got = gate_counts(isa)
        assert got['two_qubit'] <= theory['cz'] + theory['rzz'], f'o3 network above theory: {got} vs {theory}'
    else:
        qc, info = swap_network(m, gammas, betas, start, order=order, mode=mode)
        tgt = target if mode == 'cz' else frac_target
        isa = line_pass_manager(tgt, line).run(qc)
        if mode != 'cz':
            isa = fold_fractional(isa, frac_target)
        theory = info['theory']
        got = gate_counts(isa)
        assert got['cz'] == theory['cz'] and got['rzz'] == theory['rzz'], \
            f'network gate count {got} differs from theory {theory} ({mode})'
    check_on_line(isa, line)
    info = dict(info, line=list(line), compiled=got, theory=theory,
                theory_two_qubit=theory['cz'] + theory['rzz'], network_mode=mode)
    return isa, info


def noiseless_tv(isa, ideal):
    """TV between the noiseless output distribution of a compiled circuit and the ideal logical distribution."""
    from transpilation_study import ideal_probs
    phys = C.measured_physical_qubits(isa)
    return float(0.5 * np.abs(ideal_probs(isa, phys) - ideal).sum())


def good_line(target, n, restarts=400, seed=20261213):
    """Randomised Warnsdorff search for a high-fidelity simple path of n operational qubits (v2 policy, on the
    v3 target, so dead qubits/couplers are excluded by construction)."""
    adj = operational_graph(target, 'cz')
    rng = np.random.default_rng(seed)

    def score(p):
        return (sum(np.log1p(-_err(target, 'cz', (p[k], p[k + 1]))) for k in range(n - 1))
                + sum(np.log1p(-target['measure'][(q,)].error) for q in p)
                + sum(np.log1p(-target['sx'][(q,)].error) for q in p))
    best, best_score = None, -np.inf
    starts = sorted(adj)
    attempt = 0
    while attempt < restarts or (best is None and attempt < 200_000):
        attempt += 1
        path = [int(rng.choice(starts))]
        seen = {path[0]}
        while len(path) < n:
            options = [q for q in adj[path[-1]] if q not in seen]
            if not options:
                break
            onward = [len([x for x in adj[q] if x not in seen]) for q in options]
            low = min(onward)
            pick = int(rng.choice([q for q, o in zip(options, onward) if o == low]))
            path.append(pick)
            seen.add(pick)
        if len(path) == n:
            s = score(path)
            if s > best_score:
                best, best_score = path, s
    if best is None:
        raise RuntimeError(f'no line of {n} operational qubits found')
    return best


if __name__ == '__main__':
    # quick self-check on S1..S5: targets clean, (32,33) absent
    for key in SNAPSHOT_KEYS:
        t, f, cal, dead = build_targets(key)
        print(key, cal.date, 'dead', dead, 'cz', len(t['cz']), 'rzz', len(f['rzz']), file=sys.stderr)
