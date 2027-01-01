from __future__ import annotations

import csv
import itertools
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path


OUTPUT_DIR = Path("outputs") / "article_extended_qubo"
FIGURES_DIR = OUTPUT_DIR / "figures"

LOCAL_CAPACITY_PENALTY = 450.0
EDGE_CAPACITY_PENALTY = 900.0


@dataclass(frozen=True)
class Task:
    id: int
    label: str
    drone_id: int
    release_slot: int
    deadline_slot: int
    priority: float
    kind: str
    preferred_edge_slot: int
    preferred_edge: int


CONFIGS = [
    {
        "name": "tiny_exact",
        "tasks": 4,
        "critical": 2,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 700,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "small_medium",
        "tasks": 6,
        "critical": 2,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 900,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "small_high",
        "tasks": 7,
        "critical": 3,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1000,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "medium_high",
        "tasks": 10,
        "critical": 4,
        "slots": 5,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1300,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "larger_high",
        "tasks": 15,
        "critical": 5,
        "slots": 6,
        "edge_count": 1,
        "edge_capacity": 2,
        "pressure": "high",
        "iterations": 1600,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "multi_edge_medium",
        "tasks": 12,
        "critical": 4,
        "slots": 5,
        "edge_count": 2,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1400,
        "restarts": 3,
        "seeds": 50,
    },
    {
        "name": "multi_edge_high",
        "tasks": 18,
        "critical": 6,
        "slots": 6,
        "edge_count": 3,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1800,
        "restarts": 3,
        "seeds": 50,
    },
]


METHOD_ORDER = [
    "Greedy arrival",
    "Greedy cost",
    "EDF",
    "Priority-aware",
    "Local search",
    "Classical SA unrestricted",
    "QUBO feasible annealing",
    "Exact MILP-equivalent",
]


def destinations(edge_count: int) -> tuple[str, ...]:
    return ("local",) + tuple(f"edge_{idx}" for idx in range(edge_count)) + ("cloud",)


def feasible_options(task: Task, slots: int, edge_count: int) -> list[tuple[str, int]]:
    return [
        (destination, slot)
        for destination in destinations(edge_count)
        for slot in range(slots)
        if slot >= task.release_slot
    ]


def destination_kind(destination: str) -> str:
    if destination == "local":
        return "local"
    if destination.startswith("edge_"):
        return "edge"
    return "cloud"


def task_duration(destination: str, config: dict) -> int:
    """Number of consecutive slots a task occupies at `destination`.

    A task assigned to start slot k with duration p occupies the closed
    interval of slots [k, k+p-1] (p slots total); it completes at slot
    k+p. Defaults to 1 for every destination, which reproduces every
    result reported so far (all main-battery scenarios implicitly use
    p_ij=1). A scenario config may set config["durations"], e.g.
    {"local": 2, "edge": 1, "cloud": 3}, to model destination-dependent
    multi-slot processing (see the heterogeneous-duration battery).
    """
    durations = config.get("durations")
    if not durations:
        return 1
    return int(durations.get(destination_kind(destination), 1))


def intervals_overlap(start_a: int, duration_a: int, start_b: int, duration_b: int) -> bool:
    """Whether occupied intervals [a, a+dur_a-1] and [b, b+dur_b-1] share a slot."""
    return start_a < start_b + duration_b and start_b < start_a + duration_a


def has_capacity(
    usage: dict[tuple[int, int], float], resource_id: int, slot: int, duration: int, capacity: float, weight: float = 1.0
) -> bool:
    """Whether adding `weight` (c_i, defaults to 1 -- a plain unit count)
    at every slot in the occupied interval would keep usage <= capacity."""
    return all(usage.get((resource_id, t), 0) + weight <= capacity + 1e-9 for t in range(slot, slot + duration))


def reserve_capacity(usage: dict[tuple[int, int], int], resource_id: int, slot: int, duration: int, delta: int = 1) -> None:
    for t in range(slot, slot + duration):
        key = (resource_id, t)
        usage[key] = usage.get(key, 0) + delta
        if usage[key] == 0:
            del usage[key]


def generate_instance(config: dict, seed: int) -> list[Task]:
    rng = random.Random(seed)
    total_tasks = config["tasks"]
    critical_tasks = config["critical"]
    slots = config["slots"]
    edge_count = config["edge_count"]
    pressure = config["pressure"]

    normal_tasks = max(0, total_tasks - critical_tasks)
    drones = max(3, min(total_tasks, math.ceil(total_tasks / 2)))
    tasks: list[Task] = []
    task_id = 0

    for idx in range(normal_tasks):
        preferred_slot = idx % max(1, slots - 1)
        kind = "low" if idx % 2 == 0 else "normal"
        priority = 1.0 if kind == "low" else 2.0
        deadline = slots if pressure != "high" else max(preferred_slot + 2, slots - 1)
        tasks.append(
            Task(
                id=task_id,
                label=f"{kind}_{idx}",
                drone_id=idx % drones,
                release_slot=0,
                deadline_slot=min(slots, deadline),
                priority=priority,
                kind=kind,
                preferred_edge_slot=preferred_slot,
                preferred_edge=idx % edge_count,
            )
        )
        task_id += 1

    critical_start = max(1, slots // 3)
    for idx in range(critical_tasks):
        preferred_slot = min(slots - 1, critical_start + (idx % max(1, slots - critical_start)))
        release = max(0, preferred_slot - 1)
        tasks.append(
            Task(
                id=task_id,
                label=f"critical_{idx}",
                drone_id=(normal_tasks + idx) % drones,
                release_slot=release,
                deadline_slot=min(slots, preferred_slot + 1),
                priority=8.0 + rng.random() * 3.0,
                kind="critical",
                preferred_edge_slot=preferred_slot,
                preferred_edge=idx % edge_count,
            )
        )
        task_id += 1

    rng.shuffle(tasks)
    return [
        Task(
            id=new_id,
            label=task.label,
            drone_id=task.drone_id,
            release_slot=task.release_slot,
            deadline_slot=task.deadline_slot,
            priority=task.priority,
            kind=task.kind,
            preferred_edge_slot=task.preferred_edge_slot,
            preferred_edge=task.preferred_edge,
        )
        for new_id, task in enumerate(tasks)
    ]


def assignment_cost(task: Task, destination: str, slot: int, pressure: str, duration: int = 1) -> dict:
    completion_slot = slot + duration
    start_delay = slot - task.release_slot
    lateness = max(0, completion_slot - task.deadline_slot)

    if task.kind == "low":
        edge_good = 2.0
        local_base = 18.0
        cloud_base = 55.0
    elif task.kind == "normal":
        edge_good = 4.0
        local_base = 28.0
        cloud_base = 65.0
    else:
        edge_good = 2.0
        local_base = 125.0 if pressure != "high" else 155.0
        cloud_base = 170.0

    if destination.startswith("edge_"):
        edge_id = int(destination.split("_")[1])
        edge_mismatch = 0.0 if edge_id == task.preferred_edge else 8.0 + 4.0 * abs(edge_id - task.preferred_edge)
        slot_penalty = 0.0 if slot == task.preferred_edge_slot else 12.0 + 7.0 * abs(slot - task.preferred_edge_slot)
        base = edge_good + edge_mismatch + slot_penalty
    elif destination == "local":
        base = local_base + 2.5 * start_delay
    elif destination == "cloud":
        base = cloud_base + 5.0 * start_delay
    else:
        raise ValueError(destination)

    deadline_multiplier = 95.0 if task.kind != "critical" else 140.0
    deadline_penalty = task.priority * deadline_multiplier * lateness
    return {
        "task_id": task.id,
        "destination": destination,
        "slot": slot,
        "completion_slot": completion_slot,
        "duration": duration,
        "objective": base + deadline_penalty,
        "deadline_ok": completion_slot <= task.deadline_slot,
    }


def build_costs(tasks: list[Task], config: dict):
    """Build feasible options and costs, enforcing that a task's occupied
    interval [slot, slot+duration-1] never runs past the scheduling horizon
    (config["slots"]). This is a structural constraint:
    a destination/slot combination whose processing would finish beyond the
    horizon is not offered as a feasible option at all, rather than being
    silently under-penalized or left with undefined capacity beyond the
    modeled horizon.
    """
    slots = config["slots"]
    feasible: dict[int, list[tuple[str, int]]] = {}
    costs: dict[tuple[int, str, int], dict] = {}
    for task in tasks:
        options: list[tuple[str, int]] = []
        for destination, slot in feasible_options(task, slots, config["edge_count"]):
            duration = task_duration(destination, config)
            if slot + duration > slots:
                continue
            cost = assignment_cost(task, destination, slot, config["pressure"], duration)
            options.append((destination, slot))
            costs[(task.id, destination, slot)] = cost
        feasible[task.id] = options
    return feasible, costs


def evaluate_assignment(name: str, assignment: dict[int, tuple[str, int]], tasks: list[Task], costs: dict, config: dict) -> dict:
    local_usage: dict[tuple[int, int], int] = {}
    edge_usage: dict[tuple[int, int], int] = {}
    total_cost = 0.0
    deadline_hits = 0
    edge_tasks = 0
    local_tasks = 0
    cloud_tasks = 0

    for task in tasks:
        destination, slot = assignment[task.id]
        cost = costs[(task.id, destination, slot)]
        duration = int(cost.get("duration", 1))
        # Per-task computational demand c_i, matching main.tex's
        # g_loc/g_edge equations (sum of c_i x_i, not a plain count).
        # Defaults to 1.0 everywhere this key is absent (every scenario
        # except the heterogeneous-duration battery), which reduces to a
        # plain count sum(1 * x_i).
        compute_demand = float(cost.get("compute_demand", 1.0))
        total_cost += float(cost["objective"])
        deadline_hits += int(bool(cost["deadline_ok"]))

        if destination == "local":
            local_tasks += 1
            reserve_capacity(local_usage, task.drone_id, slot, duration, delta=compute_demand)
        elif destination.startswith("edge_"):
            edge_tasks += 1
            edge_id = int(destination.split("_")[1])
            reserve_capacity(edge_usage, edge_id, slot, duration, delta=compute_demand)
        else:
            cloud_tasks += 1

    local_capacity = float(config.get("local_capacity", 1))
    # The penalty MUST be M * sum_cell(overflow_cell^2), one square term
    # per (resource, slot) cell -- matching Q_loc/Q_edge in the formal
    # slack-expanded QUBO (qubo_builder.build_qubo), which sums one square
    # per (d,k)/(e,k) cell. Squaring the flat total instead would compute
    # M * (sum_cell overflow_cell)^2, which is NOT the same quadratic form
    # whenever 2+ cells are simultaneously violated: it creates cross
    # terms between independent violations (e.g. two cells each with
    # overflow 1 give (1+1)^2=4 instead of 1^2+1^2=2).
    # `edge_overflow`/`local_overflow` stay as the flat aggregate (every
    # existing caller only ever checks `== 0` for feasibility); the
    # squared-sum fields below are the actual penalty basis.
    edge_overflow_by_cell = [max(0, count - config["edge_capacity"]) for count in edge_usage.values()]
    local_overflow_by_cell = [max(0, count - local_capacity) for count in local_usage.values()]
    edge_overflow = sum(edge_overflow_by_cell)
    local_overflow = sum(local_overflow_by_cell)
    edge_overflow_sq_sum = sum(v**2 for v in edge_overflow_by_cell)
    local_overflow_sq_sum = sum(v**2 for v in local_overflow_by_cell)
    # penalty_scale defaults to 1.0 (preserves every scenario's default
    # behaviour). A scenario config may raise it via
    # config["capacity_penalty_scale"] when the default 450/900 weights are
    # empirically insufficient to keep the search reliably feasible under
    # heavy capacity pressure -- see PENALTY_ANALYSIS.md for the sensitivity
    # sweep that justifies the value used by the Overload battery.
    penalty_scale = float(config.get("capacity_penalty_scale", 1.0))
    total_cost += penalty_scale * EDGE_CAPACITY_PENALTY * edge_overflow_sq_sum
    total_cost += penalty_scale * LOCAL_CAPACITY_PENALTY * local_overflow_sq_sum

    return {
        "method": name,
        "total_cost": total_cost,
        "deadline_success_rate": deadline_hits / len(tasks),
        "edge_tasks": edge_tasks,
        "local_tasks": local_tasks,
        "cloud_tasks": cloud_tasks,
        "edge_overflow": edge_overflow,
        "local_overflow": local_overflow,
        "edge_overflow_sq_sum": edge_overflow_sq_sum,
        "local_overflow_sq_sum": local_overflow_sq_sum,
    }


def schedule_greedy(name: str, tasks, feasible, costs, config, order_key, candidate_key):
    edge_usage: dict[tuple[int, int], int] = {}
    local_usage: dict[tuple[int, int], int] = {}
    assignment: dict[int, tuple[str, int]] = {}
    local_capacity = float(config.get("local_capacity", 1))

    for task in sorted(tasks, key=order_key):
        candidates = sorted(feasible[task.id], key=lambda item: candidate_key(task, item))
        selected = None
        for destination, slot in candidates:
            cost_entry = costs[(task.id, destination, slot)]
            duration = int(cost_entry.get("duration", 1))
            compute_demand = float(cost_entry.get("compute_demand", 1.0))
            if destination.startswith("edge_"):
                edge_id = int(destination.split("_")[1])
                if not has_capacity(edge_usage, edge_id, slot, duration, config["edge_capacity"], weight=compute_demand):
                    continue
            if destination == "local" and not has_capacity(local_usage, task.drone_id, slot, duration, local_capacity, weight=compute_demand):
                continue

            selected = (destination, slot)
            if destination.startswith("edge_"):
                edge_id = int(destination.split("_")[1])
                reserve_capacity(edge_usage, edge_id, slot, duration, delta=compute_demand)
            elif destination == "local":
                reserve_capacity(local_usage, task.drone_id, slot, duration, delta=compute_demand)
            break

        assignment[task.id] = selected or candidates[0]

    return assignment, evaluate_assignment(name, assignment, tasks, costs, config)


def greedy_arrival(tasks, feasible, costs, config):
    return schedule_greedy(
        "Greedy arrival",
        tasks,
        feasible,
        costs,
        config,
        order_key=lambda task: (task.release_slot, task.id),
        candidate_key=lambda task, item: costs[(task.id, item[0], item[1])]["objective"],
    )


def greedy_cost(tasks, feasible, costs, config):
    min_cost = {task.id: min(costs[(task.id, d, s)]["objective"] for d, s in feasible[task.id]) for task in tasks}
    return schedule_greedy(
        "Greedy cost",
        tasks,
        feasible,
        costs,
        config,
        order_key=lambda task: (min_cost[task.id], task.release_slot, task.id),
        candidate_key=lambda task, item: costs[(task.id, item[0], item[1])]["objective"],
    )


def edf(tasks, feasible, costs, config):
    return schedule_greedy(
        "EDF",
        tasks,
        feasible,
        costs,
        config,
        order_key=lambda task: (task.deadline_slot, task.release_slot, task.id),
        candidate_key=lambda task, item: (item[1], costs[(task.id, item[0], item[1])]["objective"]),
    )


def priority_aware(tasks, feasible, costs, config):
    return schedule_greedy(
        "Priority-aware",
        tasks,
        feasible,
        costs,
        config,
        order_key=lambda task: (-task.priority, task.deadline_slot, task.release_slot, task.id),
        candidate_key=lambda task, item: costs[(task.id, item[0], item[1])]["objective"] / max(task.priority, 1e-9),
    )


def random_assignment(tasks, feasible, rng: random.Random):
    return {task.id: rng.choice(feasible[task.id]) for task in tasks}


def neighbor(assignment, tasks, feasible, costs, config, rng: random.Random):
    """Classical SA's move rule: reassign one random task to a uniformly
    random alternative destination-slot pair, ignoring whether that move
    keeps the assignment capacity-feasible (capacity is enforced only
    afterwards, through evaluate_assignment's overflow penalty)."""
    candidate = dict(assignment)
    task = rng.choice(tasks)
    options = [option for option in feasible[task.id] if option != candidate[task.id]]
    candidate[task.id] = rng.choice(options)
    return candidate


def feasible_biased_neighbor(assignment, tasks, feasible, costs, config, rng: random.Random):
    """QUBO feasible annealing's move rule.

    Per main.tex Sec. 6.7, QUBO feasible annealing "keeps the search
    primarily inside the feasible region... moves that violate compute
    capacities are either repaired or assigned a large penalty." This
    computes live local/edge usage from every *other* task's current
    assignment, and restricts the candidate move to options that keep the
    task's own destination-slot choice capacity-feasible given that usage
    (a repair-biased neighborhood) whenever such an option exists; it only
    falls back to the full (possibly capacity-violating) option set -- the
    same pool `neighbor()` always draws from -- when no feasible
    alternative exists for that task. This is the concrete mechanism that
    makes QUBO feasible annealing a different search than classical SA
    while still scoring moves with the same energy (evaluate_assignment);
    before this fix the two methods called the exact same function.
    """
    candidate = dict(assignment)
    task = rng.choice(tasks)
    options = [option for option in feasible[task.id] if option != candidate[task.id]]
    if not options:
        return candidate

    local_usage: dict[tuple[int, int], float] = {}
    edge_usage: dict[tuple[int, int], float] = {}
    for other in tasks:
        if other.id == task.id:
            continue
        destination, slot = assignment[other.id]
        other_cost = costs[(other.id, destination, slot)]
        duration = int(other_cost.get("duration", 1))
        other_demand = float(other_cost.get("compute_demand", 1.0))
        if destination == "local":
            reserve_capacity(local_usage, other.drone_id, slot, duration, delta=other_demand)
        elif destination.startswith("edge_"):
            reserve_capacity(edge_usage, int(destination.split("_")[1]), slot, duration, delta=other_demand)

    local_capacity = float(config.get("local_capacity", 1))

    def is_feasible_option(destination: str, slot: int) -> bool:
        option_cost = costs[(task.id, destination, slot)]
        duration = int(option_cost.get("duration", 1))
        demand = float(option_cost.get("compute_demand", 1.0))
        if destination == "local":
            return has_capacity(local_usage, task.drone_id, slot, duration, local_capacity, weight=demand)
        if destination.startswith("edge_"):
            edge_id = int(destination.split("_")[1])
            return has_capacity(edge_usage, edge_id, slot, duration, config["edge_capacity"], weight=demand)
        return True  # cloud is capacity-unconstrained

    repairing = [option for option in options if is_feasible_option(*option)]
    pool = repairing if repairing else options
    candidate[task.id] = rng.choice(pool)
    return candidate


def local_search(tasks, feasible, costs, config, initial_assignment):
    current = dict(initial_assignment)
    current_score = evaluate_assignment("current", current, tasks, costs, config)["total_cost"]
    improved = True
    passes = 0
    while improved and passes < 4:
        improved = False
        passes += 1
        for task in tasks:
            best_choice = current[task.id]
            best_score = current_score
            for option in feasible[task.id]:
                if option == current[task.id]:
                    continue
                candidate = dict(current)
                candidate[task.id] = option
                score = evaluate_assignment("candidate", candidate, tasks, costs, config)["total_cost"]
                if score + 1e-9 < best_score:
                    best_choice = option
                    best_score = score
            if best_choice != current[task.id]:
                current[task.id] = best_choice
                current_score = best_score
                improved = True
    return current, evaluate_assignment("Local search", current, tasks, costs, config)


def simulated_annealing(
    tasks, feasible, costs, config, initial_assignment, seed, iterations, restarts, method_name, neighbor_fn=neighbor
):
    """Shared annealing loop. `neighbor_fn` is the only axis on which
    "Classical SA unrestricted" (neighbor, the default) and "QUBO feasible
    annealing" (feasible_biased_neighbor) are meant to differ -- same
    temperature schedule, same restart policy, so runtime/iteration budgets
    stay directly comparable between the two.

    Neither search materializes the full slack-expanded QUBO's variables:
    they explore the structured {task_id: (destination, slot)} assignment
    space, not the full u=[x;z] bit vector qubo_builder.build_qubo()
    constructs. The objective they share, evaluate_assignment(), is not
    merely "similar to" that full QUBO's energy -- it is exactly that
    energy already minimized over the slack variables it doesn't
    represent: per capacity
    cell, min_slack M*(load-capacity+slack)^2 is 0 when load<=capacity (at
    slack=capacity-load) and (load-capacity)^2 when load>capacity (at
    slack=0, since slack>=0 can only move further from the minimum once
    load already exceeds capacity) -- exactly evaluate_assignment's
    overflow_sq_sum term, cell by cell (see
    tests/regression/test_capacity_penalty_sum_of_squares.py::
    test_fixed_penalty_equals_full_qubo_energy_minimized_over_slack for the
    brute-force proof). So "same energy" is a precise, provable statement
    about the scalar value being compared at each step, not a claim that
    either search touches the full QUBO's decision variables."""
    rng = random.Random(seed)
    best_assignment = None
    best_score = float("inf")

    for restart in range(restarts):
        current = dict(initial_assignment) if restart == 0 else random_assignment(tasks, feasible, rng)
        current_score = evaluate_assignment("current", current, tasks, costs, config)["total_cost"]
        restart_best = dict(current)
        restart_best_score = current_score

        for step in range(iterations):
            progress = step / max(1, iterations - 1)
            temperature = 30.0 * ((0.03 / 30.0) ** progress)
            candidate = neighbor_fn(current, tasks, feasible, costs, config, rng)
            candidate_score = evaluate_assignment("candidate", candidate, tasks, costs, config)["total_cost"]
            delta = candidate_score - current_score
            if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
                current = candidate
                current_score = candidate_score
                if current_score < restart_best_score:
                    restart_best = dict(candidate)
                    restart_best_score = current_score

        if restart_best_score < best_score:
            best_assignment = dict(restart_best)
            best_score = restart_best_score

    return best_assignment, evaluate_assignment(method_name, best_assignment, tasks, costs, config)


def exact_milp_equivalent(tasks, feasible, costs, config, max_tasks=4):
    if len(tasks) > max_tasks:
        return None, None
    best_assignment = None
    best_result = None
    for combo in itertools.product(*[feasible[task.id] for task in tasks]):
        assignment = {task.id: option for task, option in zip(tasks, combo)}
        result = evaluate_assignment("Exact MILP-equivalent", assignment, tasks, costs, config)
        if best_result is None or result["total_cost"] < best_result["total_cost"]:
            best_assignment = assignment
            best_result = result
    return best_assignment, best_result


def qubo_size(tasks, feasible, costs, config):
    """Estimate assignment-variable and pairwise-conflict-term counts.

    Two distinct decision variables (from different tasks) at the same
    resource conflict -- and thus contribute one quadratic capacity-penalty
    term -- whenever their occupied intervals [slot, slot+duration-1]
    overlap, not only when they share the exact same start slot. Pairs are
    counted once each (not once per overlapping slot), matching how a
    single penalty term would be written in an explicit QUBO. When every
    duration is 1 this reduces exactly to same-slot counting.
    """
    decision_vars = sum(len(feasible[task.id]) for task in tasks)
    one_hot_terms = sum(len(feasible[task.id]) * (len(feasible[task.id]) + 1) // 2 for task in tasks)

    def conflict_terms(options: list[tuple[int, int, int]]) -> int:
        count = 0
        for (a_id, a_slot, a_dur), (b_id, b_slot, b_dur) in itertools.combinations(options, 2):
            if a_id != b_id and intervals_overlap(a_slot, a_dur, b_slot, b_dur):
                count += 1
        return count

    edge_terms = 0
    for edge_id in range(config["edge_count"]):
        edge_name = f"edge_{edge_id}"
        options = [
            (task.id, slot, int(costs[(task.id, edge_name, slot)].get("duration", 1)))
            for task in tasks
            for destination, slot in feasible[task.id]
            if destination == edge_name
        ]
        edge_terms += conflict_terms(options)

    local_terms = 0
    for drone_id in sorted({task.drone_id for task in tasks}):
        options = [
            (task.id, slot, int(costs[(task.id, "local", slot)].get("duration", 1)))
            for task in tasks
            if task.drone_id == drone_id
            for destination, slot in feasible[task.id]
            if destination == "local"
        ]
        local_terms += conflict_terms(options)

    return decision_vars, one_hot_terms + edge_terms + local_terms


def run_instance(config, seed):
    tasks = generate_instance(config, seed)
    feasible, costs = build_costs(tasks, config)
    variables, terms = qubo_size(tasks, feasible, costs, config)

    assignments = {}
    results = {}
    for fn in (greedy_arrival, greedy_cost, edf, priority_aware):
        assignment, result = fn(tasks, feasible, costs, config)
        assignments[result["method"]] = assignment
        results[result["method"]] = result

    best_greedy_method = min(results, key=lambda method: results[method]["total_cost"])
    best_greedy_assignment = assignments[best_greedy_method]

    local_assignment, local_result = local_search(tasks, feasible, costs, config, best_greedy_assignment)
    assignments["Local search"] = local_assignment
    results["Local search"] = local_result

    sa_assignment, sa_result = simulated_annealing(
        tasks,
        feasible,
        costs,
        config,
        initial_assignment=best_greedy_assignment,
        seed=seed + 20_000,
        iterations=config["iterations"],
        restarts=config["restarts"],
        method_name="Classical SA unrestricted",
    )
    assignments["Classical SA unrestricted"] = sa_assignment
    results["Classical SA unrestricted"] = sa_result

    start = time.perf_counter()
    qubo_assignment, qubo_result = simulated_annealing(
        tasks,
        feasible,
        costs,
        config,
        initial_assignment=best_greedy_assignment,
        seed=seed + 10_000,
        iterations=config["iterations"],
        restarts=config["restarts"],
        method_name="QUBO feasible annealing",
        neighbor_fn=feasible_biased_neighbor,
    )
    qubo_runtime = time.perf_counter() - start
    assignments["QUBO feasible annealing"] = qubo_assignment
    results["QUBO feasible annealing"] = qubo_result

    exact_assignment, exact_result = exact_milp_equivalent(tasks, feasible, costs, config)
    if exact_result is not None:
        assignments["Exact MILP-equivalent"] = exact_assignment
        results["Exact MILP-equivalent"] = exact_result

    best_greedy_cost = min(results[method]["total_cost"] for method in ("Greedy arrival", "Greedy cost", "EDF", "Priority-aware"))
    arrival_cost = results["Greedy arrival"]["total_cost"]
    qubo_cost = qubo_result["total_cost"]

    method_rows = []
    for method, result in results.items():
        method_rows.append(
            {
                "config": config["name"],
                "seed": seed,
                "method": method,
                "tasks": config["tasks"],
                "critical": config["critical"],
                "slots": config["slots"],
                "edge_count": config["edge_count"],
                "edge_capacity": config["edge_capacity"],
                "pressure": config["pressure"],
                "qubo_variables": variables,
                "qubo_terms_est": terms,
                "total_cost": result["total_cost"],
                "deadline_success_rate": result["deadline_success_rate"],
                "edge_tasks": result["edge_tasks"],
                "local_tasks": result["local_tasks"],
                "cloud_tasks": result["cloud_tasks"],
                "edge_overflow": result["edge_overflow"],
                "local_overflow": result["local_overflow"],
                "runtime_s": qubo_runtime if method == "QUBO feasible annealing" else "",
                "improvement_vs_arrival_pct": 100.0 * (arrival_cost - result["total_cost"]) / arrival_cost,
                "improvement_vs_best_greedy_pct": 100.0 * (best_greedy_cost - result["total_cost"]) / best_greedy_cost,
                "matches_exact": (
                    abs(result["total_cost"] - exact_result["total_cost"]) < 1e-9
                    if exact_result is not None
                    else ""
                ),
            }
        )

    return method_rows


def mean(values):
    return sum(values) / len(values) if values else 0.0


def std(values):
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def ci95(values):
    return 1.96 * std(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def summarize_methods(rows):
    summaries = []
    keys = sorted({(row["config"], row["method"]) for row in rows}, key=lambda item: (item[0], METHOD_ORDER.index(item[1]) if item[1] in METHOD_ORDER else 99))
    for config, method in keys:
        group = [row for row in rows if row["config"] == config and row["method"] == method]
        costs = [float(row["total_cost"]) for row in group]
        deadlines = [float(row["deadline_success_rate"]) for row in group]
        summaries.append(
            {
                "config": config,
                "method": method,
                "runs": len(group),
                "cost_mean": mean(costs),
                "cost_std": std(costs),
                "cost_ci95": ci95(costs),
                "deadline_mean": mean(deadlines),
                "edge_tasks_mean": mean([float(row["edge_tasks"]) for row in group]),
                "local_tasks_mean": mean([float(row["local_tasks"]) for row in group]),
                "cloud_tasks_mean": mean([float(row["cloud_tasks"]) for row in group]),
                "edge_overflow_mean": mean([float(row["edge_overflow"]) for row in group]),
                "local_overflow_mean": mean([float(row["local_overflow"]) for row in group]),
                "improvement_vs_arrival_mean_pct": mean([float(row["improvement_vs_arrival_pct"]) for row in group]),
                "improvement_vs_best_greedy_mean_pct": mean([float(row["improvement_vs_best_greedy_pct"]) for row in group]),
                "matches_exact_rate": mean([1.0 if row["matches_exact"] else 0.0 for row in group if row["matches_exact"] != ""]) if any(row["matches_exact"] != "" for row in group) else "",
            }
        )
    return summaries


def summarize_configs(rows):
    summaries = []
    for config in CONFIGS:
        group = [row for row in rows if row["config"] == config["name"]]
        qubo = [row for row in group if row["method"] == "QUBO feasible annealing"]
        gain_arrival = [float(row["improvement_vs_arrival_pct"]) for row in qubo]
        gain_best = [float(row["improvement_vs_best_greedy_pct"]) for row in qubo]
        summaries.append(
            {
                "config": config["name"],
                "runs": len(qubo),
                "tasks": config["tasks"],
                "critical": config["critical"],
                "slots": config["slots"],
                "edge_count": config["edge_count"],
                "edge_capacity": config["edge_capacity"],
                "pressure": config["pressure"],
                "qubo_variables_mean": mean([float(row["qubo_variables"]) for row in qubo]),
                "qubo_terms_mean": mean([float(row["qubo_terms_est"]) for row in qubo]),
                "qubo_cost_mean": mean([float(row["total_cost"]) for row in qubo]),
                "qubo_deadline_mean": mean([float(row["deadline_success_rate"]) for row in qubo]),
                "improvement_vs_arrival_mean_pct": mean(gain_arrival),
                "improvement_vs_arrival_ci95_pct": ci95(gain_arrival),
                "improvement_vs_best_greedy_mean_pct": mean(gain_best),
                "improvement_vs_best_greedy_ci95_pct": ci95(gain_best),
                "positive_gain_rate_vs_best_greedy": mean([1.0 if value > 1e-9 else 0.0 for value in gain_best]),
                "runtime_mean_s": mean([float(row["runtime_s"]) for row in qubo if row["runtime_s"] != ""]),
                "edge_tasks_mean": mean([float(row["edge_tasks"]) for row in qubo]),
                "local_tasks_mean": mean([float(row["local_tasks"]) for row in qubo]),
                "cloud_tasks_mean": mean([float(row["cloud_tasks"]) for row in qubo]),
            }
        )
    return summaries


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def svg_grouped_bars(path: Path, title: str, configs: list[str], series: dict[str, list[float]], y_label: str):
    width, height = 1150, 560
    ml, mr, mt, mb = 90, 35, 70, 125
    pw, ph = width - ml - mr, height - mt - mb
    colors = ["#4f46e5", "#0f766e", "#be123c", "#7c2d12", "#9333ea", "#ca8a04", "#0891b2", "#111827"]
    max_value = max([1.0] + [value for values in series.values() for value in values]) * 1.18
    group_w = pw / len(configs)
    bar_w = group_w / (len(series) + 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{title}</text>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height-mb}" stroke="#222"/>',
        f'<line x1="{ml}" y1="{height-mb}" x2="{width-mr}" y2="{height-mb}" stroke="#222"/>',
        f'<text x="26" y="{mt + ph/2}" text-anchor="middle" font-family="Arial" font-size="14" transform="rotate(-90 26 {mt + ph/2})">{y_label}</text>',
    ]
    for tick in range(6):
        value = max_value * tick / 5
        y = mt + ph - value / max_value * ph
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width-mr}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{value:.1f}</text>')
    for s_idx, (name, values) in enumerate(series.items()):
        color = colors[s_idx % len(colors)]
        for c_idx, value in enumerate(values):
            x = ml + c_idx * group_w + s_idx * bar_w + bar_w * 0.5
            h = value / max_value * ph
            y = mt + ph - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.82:.1f}" height="{h:.1f}" fill="{color}" rx="3"/>')
    for c_idx, config in enumerate(configs):
        x = ml + c_idx * group_w + group_w * 0.45
        parts.append(f'<text x="{x:.1f}" y="{height-mb+25}" text-anchor="end" font-family="Arial" font-size="11" transform="rotate(-35 {x:.1f} {height-mb+25})">{config}</text>')
    legend_x, legend_y = ml, height - 48
    for s_idx, name in enumerate(series):
        x = legend_x + (s_idx % 4) * 250
        y = legend_y + (s_idx // 4) * 22
        parts.append(f'<rect x="{x}" y="{y-11}" width="13" height="13" fill="{colors[s_idx % len(colors)]}"/>')
        parts.append(f'<text x="{x+19}" y="{y}" font-family="Arial" font-size="12">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for config_index, config in enumerate(CONFIGS):
        print(f"Running {config['name']} ({config['seeds']} seeds)")
        for offset in range(config["seeds"]):
            seed = 50_000 + config_index * 10_000 + offset
            rows.extend(run_instance(config, seed))

    method_summary = summarize_methods(rows)
    config_summary = summarize_configs(rows)
    write_csv(OUTPUT_DIR / "extended_method_details.csv", rows)
    write_csv(OUTPUT_DIR / "extended_method_summary.csv", method_summary)
    write_csv(OUTPUT_DIR / "extended_config_summary.csv", config_summary)

    configs = [config["name"] for config in CONFIGS]
    method_lookup = {
        (row["config"], row["method"]): row
        for row in method_summary
    }
    selected_methods = [
        "Greedy arrival",
        "Greedy cost",
        "EDF",
        "Priority-aware",
        "Local search",
        "Classical SA unrestricted",
        "QUBO feasible annealing",
    ]
    svg_grouped_bars(
        FIGURES_DIR / "cost_by_method.svg",
        "Mean Total Cost by Method",
        configs,
        {method: [float(method_lookup[(config, method)]["cost_mean"]) for config in configs] for method in selected_methods},
        "Mean cost",
    )
    svg_grouped_bars(
        FIGURES_DIR / "deadline_by_method.svg",
        "Deadline Success Rate by Method",
        configs,
        {method: [100.0 * float(method_lookup[(config, method)]["deadline_mean"]) for config in configs] for method in selected_methods},
        "Deadline success (%)",
    )
    svg_grouped_bars(
        FIGURES_DIR / "resource_usage_qubo.svg",
        "QUBO Resource Usage",
        configs,
        {
            "edge": [float(row["edge_tasks_mean"]) for row in config_summary],
            "local": [float(row["local_tasks_mean"]) for row in config_summary],
            "cloud": [float(row["cloud_tasks_mean"]) for row in config_summary],
        },
        "Mean tasks",
    )
    svg_grouped_bars(
        FIGURES_DIR / "congestion_impact.svg",
        "QUBO Gain vs Best Greedy under Congestion",
        configs,
        {
            "gain vs best greedy": [float(row["improvement_vs_best_greedy_mean_pct"]) for row in config_summary],
            "positive gain rate": [100.0 * float(row["positive_gain_rate_vs_best_greedy"]) for row in config_summary],
        },
        "Percent",
    )
    tiny = [row for row in method_summary if row["config"] == "tiny_exact" and row["method"] in ("QUBO feasible annealing", "Exact MILP-equivalent")]
    svg_grouped_bars(
        FIGURES_DIR / "qubo_vs_exact_tiny.svg",
        "QUBO vs Exact MILP-equivalent on Tiny Instances",
        ["tiny_exact"],
        {row["method"]: [float(row["cost_mean"])] for row in tiny},
        "Mean cost",
    )

    print(f"Saved outputs in {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
