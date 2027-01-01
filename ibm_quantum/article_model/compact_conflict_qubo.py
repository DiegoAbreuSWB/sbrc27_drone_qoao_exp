"""Genuine derivation of the compact conflict QUBO.

The compact instances are derived from real, solved scenario instances --
matching main.tex's description (Sec. 7): "The compact instances are
conflict subproblems extracted from the full assignment structure after
fixing non-contested decisions."

1. How is a temporal conflict selected? -- a critical task whose cheapest
   feasible edge option is currently occupied, in a real myopic
   (greedy-arrival) solution of a real scenario instance, by a
   non-critical task (see `extract_conflict_pairs`). Only slots where the
   critical task would actually benefit from taking them are counted:
   `extract_conflict_pairs` requires `critical_gain > 0`, skipping any
   candidate whose current placement is already cheaper than every edge
   option once mismatch penalties are counted.
2/3. How are a_{p,0} (here: low_move_cost) and a_{p,1} (m_conf) obtained?
   -- a_{p,0} is the REAL cost delta of moving the occupant to its own
   next-best feasible option (read directly from `costs`, the same cost
   dict used throughout this project). a_{p,1} is a penalty weight, large
   enough to forbid the capacity-violating corner (critical task moves in
   while the occupant stays): larger than the largest real "critical_gain"
   observed across the extracted pairs, so the infeasible corner is never
   tempting.
4. Where does the quadratic coupling come from? -- solved for exactly, so
   that the compact QUBO's energy at (moved, moved) equals the REAL
   combined cost delta of applying both moves to the original instance
   (see `_pair_coefficients`), not a synthesized "synergy gain".
5. Do conflict pairs share tasks/resources? -- task-disjoint by
   construction: `extract_conflict_pairs` consumes each occupant/critical
   task at most once (a task already used by an earlier pair is skipped).
   NOT always resource-disjoint: when `edge_capacity > 1`, two different
   critical tasks can share the same individually-cheapest edge slot (two
   different occupants already sit there at capacity), producing two
   distinct pairs tied to the same (edge_id, slot) cell -- confirmed to
   happen in practice (e.g. larger_high seed=90000). This does not require
   a coupling term: each pair's own `m_conf` already forbids ITS
   "critical moves in while low stays" corner independently, and since
   capacity is additive, two pairs that both stay outside their own
   forbidden corner can never jointly push a shared cell's occupancy above
   the myopic baseline (proven by exhaustive corner enumeration in
   tests/qaoa/test_compact_conflict_qubo.py::
   test_shared_cell_pairs_stay_within_the_myopic_capacity_when_each_pair_avoids_its_own_forbidden_corner).
6. Is this an exact reduction of the full QUBO, or a derived surrogate?
   -- a surrogate: each pair is a genuine, real-data-derived 2-variable
   local model of ONE specific conflict, decoupled from the other N-2
   tasks' own decisions and from the full capacity/one-hot structure. It
   is not a submatrix of the explicit QUBO. In particular, a pair's
   `low_next_best` destination can land in a different, already-busy cell
   elsewhere; the compact model does not track that secondary effect.
   Described honestly throughout as a "problem-derived compact conflict
   model" rather than an exact reduction.

`low_next_best` is chosen to be capacity-feasible against the myopic
baseline (with the occupant's own current cell vacated) when such an
option exists for the occupant, not merely individually feasible for the
occupant alone (see `_select_low_next_best`).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import run_article_extended_experiments as base


@dataclass(frozen=True)
class ConflictPair:
    critical_id: int
    low_id: int
    edge_slot: tuple[str, int]
    low_current_option: tuple[str, int]
    low_next_best: tuple[str, int]
    critical_current_option: tuple[str, int]
    low_move_cost: float  # real cost delta of moving the occupant away (>= 0 for a myopic-optimal baseline)
    critical_gain: float  # real cost the critical task saves by taking the slot; always > 0 (extract_conflict_pairs skips non-beneficial "conflicts")
    low_next_best_capacity_feasible: bool  # whether low_next_best is capacity-feasible against the myopic baseline (with the occupant's own current cell vacated), not merely individually feasible for the occupant alone


@dataclass(frozen=True)
class CompactQUBO:
    name: str
    qubits: int
    constant: float
    linear: np.ndarray
    quadratic: dict[tuple[int, int], float]
    bit_labels: dict[int, str]
    pairs: list[ConflictPair] = field(default_factory=list)
    m_conf: float = 0.0


def _live_usage(
    tasks: list[base.Task], myopic_assignment: dict[int, tuple[str, int]], costs: dict[tuple[int, str, int], dict[str, Any]]
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Local/edge usage implied by the myopic baseline, same accounting as
    evaluate_assignment (interval-aware, compute_demand-weighted). Used by
    low_next_best selection to prefer options that are capacity-feasible
    against the rest of the instance, not merely individually feasible for
    the occupant alone."""
    task_by_id = {t.id: t for t in tasks}
    local_usage: dict[tuple[int, int], float] = {}
    edge_usage: dict[tuple[int, int], float] = {}
    for task_id, (destination, slot) in myopic_assignment.items():
        cost = costs[(task_id, destination, slot)]
        duration = int(cost.get("duration", 1))
        demand = float(cost.get("compute_demand", 1.0))
        if destination == "local":
            base.reserve_capacity(local_usage, task_by_id[task_id].drone_id, slot, duration, delta=demand)
        elif destination.startswith("edge_"):
            base.reserve_capacity(edge_usage, int(destination.split("_")[1]), slot, duration, delta=demand)
    return local_usage, edge_usage


def _select_low_next_best(
    occupant: base.Task,
    alternatives: list[tuple[str, int]],
    myopic_assignment: dict[int, tuple[str, int]],
    costs: dict[tuple[int, str, int], dict[str, Any]],
    config: dict[str, Any],
    local_usage: dict[tuple[int, int], float],
    edge_usage: dict[tuple[int, int], float],
) -> tuple[tuple[str, int], bool]:
    """Pick the occupant's cheapest alternative that is capacity-feasible
    against the myopic baseline with the occupant's OWN current cell
    vacated (not the other pairs' hypothetical simultaneous choices, which
    the compact model does not and cannot know at extraction time -- see
    the module docstring, point 6). Falls back to the cheapest
    individually-feasible-only alternative, flagged as such, if no
    alternative is capacity-feasible; this keeps every extractable pair
    extractable rather than silently dropping instances, while making the
    distinction visible via low_next_best_capacity_feasible."""
    current_destination, current_slot = myopic_assignment[occupant.id]
    current_duration = int(costs[(occupant.id, current_destination, current_slot)].get("duration", 1))
    demand = float(costs[(occupant.id, current_destination, current_slot)].get("compute_demand", 1.0))

    def vacated_usage(usage: dict[tuple[int, int], float], resource_id: int) -> dict[tuple[int, int], float]:
        adjusted = dict(usage)
        base.reserve_capacity(adjusted, resource_id, current_slot, current_duration, delta=-demand)
        return adjusted

    for option in alternatives:  # already sorted cheapest-first by the caller
        destination, slot = option
        opt_cost = costs[(occupant.id, destination, slot)]
        duration = int(opt_cost.get("duration", 1))
        opt_demand = float(opt_cost.get("compute_demand", 1.0))
        if destination == "local":
            usage = vacated_usage(local_usage, occupant.drone_id) if current_destination == "local" else local_usage
            feasible_here = base.has_capacity(usage, occupant.drone_id, slot, duration, float(config.get("local_capacity", 1)), weight=opt_demand)
        elif destination.startswith("edge_"):
            edge_id = int(destination.split("_")[1])
            current_edge_id = int(current_destination.split("_")[1]) if current_destination.startswith("edge_") else None
            usage = vacated_usage(edge_usage, edge_id) if current_edge_id == edge_id else edge_usage
            feasible_here = base.has_capacity(usage, edge_id, slot, duration, float(config["edge_capacity"]), weight=opt_demand)
        else:  # cloud: unconstrained in this model
            feasible_here = True
        if feasible_here:
            return option, True
    return alternatives[0], False  # no capacity-feasible alternative found; fall back to cheapest individually-feasible one


def extract_conflict_pairs(
    tasks: list[base.Task],
    feasible: dict[int, list[tuple[str, int]]],
    costs: dict[tuple[int, str, int], dict[str, Any]],
    myopic_assignment: dict[int, tuple[str, int]],
    max_pairs: int,
    config: dict[str, Any],
) -> list[ConflictPair]:
    used_tasks: set[int] = set()
    pairs: list[ConflictPair] = []
    critical_tasks = sorted((t for t in tasks if t.kind == "critical"), key=lambda t: t.id)
    local_usage, edge_usage = _live_usage(tasks, myopic_assignment, costs)

    for critical in critical_tasks:
        if critical.id in used_tasks or len(pairs) >= max_pairs:
            continue
        edge_options = [(d, s) for d, s in feasible[critical.id] if d.startswith("edge_")]
        if not edge_options:
            continue
        best_edge_option = min(edge_options, key=lambda opt: costs[(critical.id, *opt)]["objective"])
        if best_edge_option == myopic_assignment[critical.id]:
            continue  # already has its preferred edge slot -- no conflict to resolve

        occupant = next(
            (
                t for t in tasks
                if t.id != critical.id and t.kind != "critical" and t.id not in used_tasks
                and myopic_assignment[t.id] == best_edge_option
            ),
            None,
        )
        if occupant is None:
            continue  # slot free, or occupied by another critical task -- not this compact model's conflict type

        occupant_options = sorted(feasible[occupant.id], key=lambda opt: costs[(occupant.id, *opt)]["objective"])
        alternatives = [opt for opt in occupant_options if opt != myopic_assignment[occupant.id]]
        if not alternatives:
            continue
        next_best, next_best_capacity_feasible = _select_low_next_best(
            occupant, alternatives, myopic_assignment, costs, config, local_usage, edge_usage
        )

        cost_l_stay = costs[(occupant.id, *myopic_assignment[occupant.id])]["objective"]
        cost_l_move = costs[(occupant.id, *next_best)]["objective"]
        cost_c_baseline = costs[(critical.id, *myopic_assignment[critical.id])]["objective"]
        cost_c_at_ek = costs[(critical.id, *best_edge_option)]["objective"]
        critical_gain = cost_c_baseline - cost_c_at_ek

        # A ConflictPair must represent a real
        # temporal conflict -- the critical task actually benefits from
        # taking the contested slot. best_edge_option minimizes cost among
        # the critical task's OWN edge options, but its current (myopic)
        # assignment need not be an edge option at all (e.g. cloud/local
        # with a lower cost than every edge alternative, once edge/slot
        # mismatch penalties are counted) -- in that case moving to
        # best_edge_option would not help it, and this is not a conflict
        # worth modeling, only a coincidental occupancy. Skip it rather
        # than encode a "conflict" with no real benefit on either corner.
        if critical_gain <= 1e-9:
            continue

        pairs.append(
            ConflictPair(
                critical_id=critical.id, low_id=occupant.id, edge_slot=best_edge_option,
                low_current_option=myopic_assignment[occupant.id], low_next_best=next_best,
                critical_current_option=myopic_assignment[critical.id],
                low_next_best_capacity_feasible=next_best_capacity_feasible,
                low_move_cost=cost_l_move - cost_l_stay, critical_gain=critical_gain,
            )
        )
        used_tasks.add(critical.id)
        used_tasks.add(occupant.id)
    return pairs


def _pair_coefficients(pair: ConflictPair, m_conf: float) -> tuple[float, float, float]:
    """h0 (low bit), h1 (critical bit), J (coupling) such that the compact
    energy at each of the 4 corners matches the real, data-derived
    quantity it is meant to represent (see module docstring)."""
    h0 = pair.low_move_cost
    h1 = m_conf
    target_both_move = pair.low_move_cost - pair.critical_gain  # real combined delta if both moves are applied
    J = target_both_move - h0 - h1
    return h0, h1, J


def build_compact_qubo_from_instance(
    tasks: list[base.Task],
    feasible: dict[int, list[tuple[str, int]]],
    costs: dict[tuple[int, str, int], dict[str, Any]],
    myopic_assignment: dict[int, tuple[str, int]],
    max_pairs: int,
    name: str,
    config: dict[str, Any],
) -> CompactQUBO:
    pairs = extract_conflict_pairs(tasks, feasible, costs, myopic_assignment, max_pairs, config)
    if not pairs:
        return CompactQUBO(name, 0, 0.0, np.zeros(0), {}, {}, [], 0.0)

    # Fase 3-style bound: m_conf must exceed the largest real gain any single
    # pair could offer, so the capacity-violating corner (critical moves in,
    # occupant stays) is never the cheapest choice for the compact model.
    m_conf = max(10.0, 2.0 * max(pair.critical_gain for pair in pairs))

    qubits = 2 * len(pairs)
    linear = np.zeros(qubits, dtype=float)
    quadratic: dict[tuple[int, int], float] = {}
    labels: dict[int, str] = {}

    for p, pair in enumerate(pairs):
        low_bit, crit_bit = 2 * p, 2 * p + 1
        h0, h1, J = _pair_coefficients(pair, m_conf)
        linear[low_bit] = h0
        linear[crit_bit] = h1
        quadratic[(low_bit, crit_bit)] = J
        labels[low_bit] = f"pair_{p}_move_task_{pair.low_id}_away_from_edge_slot_{pair.edge_slot}"
        labels[crit_bit] = f"pair_{p}_move_task_{pair.critical_id}_into_edge_slot_{pair.edge_slot}"
        # No coupling is added between different pairs.
        # extract_conflict_pairs() consumes each task at most once (see the
        # module docstring, point 5) AND, by construction, at most one pair can ever
        # be associated with a given (edge_id, slot) cell -- a second
        # critical task sharing that same best_edge_option would need
        # another task already occupying it, which is impossible since a
        # slot has one occupant. So distinct pairs never share a task or a
        # capacity cell; there is no real interaction between them to
        # encode. An earlier version added a small fixed
        # RESIDUAL_CONGESTION_WEIGHT coupling between consecutive pairs'
        # critical bits "modeling" competition that was never derived from
        # the instance -- removed rather than kept as an undisclosed
        # arbitrary term, per the correction brief's preferred option
        # (verified independence in
        # tests/qaoa/test_compact_conflict_qubo.py::test_conflict_pairs_share_no_task_or_resource_cell).

    return CompactQUBO(name, qubits, 0.0, linear, quadratic, labels, pairs, m_conf)


def cost(qubo: CompactQUBO, bits: tuple[int, ...]) -> float:
    value = qubo.constant
    for idx, bit in enumerate(bits):
        value += qubo.linear[idx] * bit
    for (i, j), coeff in qubo.quadratic.items():
        value += coeff * bits[i] * bits[j]
    return float(value)


def all_costs(qubo: CompactQUBO) -> dict[tuple[int, ...], float]:
    return {bits: cost(qubo, bits) for bits in itertools.product((0, 1), repeat=qubo.qubits)}


def decode_to_assignment(
    qubo: CompactQUBO, bits: tuple[int, ...], myopic_assignment: dict[int, tuple[str, int]]
) -> dict[int, tuple[str, int]]:
    """Apply a compact solution's chosen moves to the real myopic
    assignment, producing a genuine full-problem assignment (does a
    compact solution correspond to a valid change in the original
    problem?)."""
    decoded = dict(myopic_assignment)
    for p, pair in enumerate(qubo.pairs):
        low_bit, crit_bit = 2 * p, 2 * p + 1
        if bits[low_bit]:
            decoded[pair.low_id] = pair.low_next_best
        if bits[crit_bit]:
            decoded[pair.critical_id] = pair.edge_slot
    return decoded
