"""Candidate (alternative) generators for the restricted offloading neighbourhood.

Every generator returns cand[i] = [anchor option of task i] + (k-1) alternatives, so the anchor
schedule (a feasible full schedule) is always a point of the restricted space.

Static generators (one candidate set per instance):
  v2        the existing two-alternative rule of complexity_study.models.coupled_instance
            (greedy-arrival option + one sampled contested/cloud alternative), k = 2 only.
  cost_ga   greedy-arrival anchor + the (k-1) cheapest other options (own objective cost).
  lp_ga     greedy-arrival anchor + the (k-1) other options with the largest fractional mass
            in the HiGHS LP relaxation of the full model (ties: cheaper first).
  cost_pa   priority_aware anchor + (k-1) cheapest other options.
  lp_pa     priority_aware anchor + (k-1) largest-LP-mass other options.
Iterated generators (candidate set rebuilt around the current incumbent at every LNS pass):
  iter_<rule>_pa    re-anchored at the current incumbent, same ranking rule every pass.
  expand_<rule>_pa  re-anchored, and the alternatives offered to a task in earlier passes are
                    skipped (adaptive expansion through each task's ranked option list,
                    wrapping around when exhausted).
"""
from __future__ import annotations

STATIC = ('v2', 'cost_ga', 'lp_ga', 'cost_pa', 'lp_pa')
HEURISTIC_STATIC = ('cost_ga', 'lp_ga', 'cost_pa', 'lp_pa')
ITERATED = ('iter_cost_pa', 'iter_lp_pa', 'expand_cost_pa', 'expand_lp_pa')


def anchor(inst, name: str) -> dict:
    if name == 'ga':
        return dict(inst.greedy_arrival)
    if name == 'pa':
        return dict(inst.priority_aware)
    raise ValueError(name)


def ranked(inst, i: int, rule: str, exclude) -> list:
    opts = [o for o in inst.options[i] if o not in exclude]
    if rule == 'cost':
        return sorted(opts, key=lambda o: (inst.cost[(i, o)], o))
    if rule == 'lp':
        mass = inst.lp_relaxation['mass']
        return sorted(opts, key=lambda o: (-round(mass[(i, o)], 9), inst.cost[(i, o)], o))
    raise ValueError(rule)


def parse(gen: str):
    """-> (kind, rule, anchor) with kind in {'v2', 'static', 'iter', 'expand'}."""
    if gen == 'v2':
        return 'v2', None, 'ga'
    parts = gen.split('_')
    if len(parts) == 2:
        return 'static', parts[0], parts[1]
    if len(parts) == 3 and parts[0] in ('iter', 'expand'):
        return parts[0], parts[1], parts[2]
    raise ValueError(gen)


def static_candidates(inst, gen: str, k: int) -> dict:
    kind, rule, anc = parse(gen)
    if kind == 'v2':
        if k != 2:
            raise ValueError('v2 rule defines exactly two alternatives')
        return {i: list(inst.v2_options[i]) for i in range(inst.n)}
    if kind != 'static':
        raise ValueError(gen)
    a = anchor(inst, anc)
    return {i: [a[i]] + ranked(inst, i, rule, {a[i]})[:k - 1] for i in range(inst.n)}


class IteratedGenerator:
    """Stateful generator for iterated / expanding LNS."""

    def __init__(self, inst, gen: str, k: int):
        self.inst, self.gen, self.k = inst, gen, k
        self.kind, self.rule, self.anc = parse(gen)
        if self.kind not in ('iter', 'expand'):
            raise ValueError(gen)
        self.offered = {i: set() for i in range(inst.n)}

    def start(self) -> dict:
        return anchor(self.inst, self.anc)

    def candidates(self, current: dict) -> dict:
        out = {}
        for i in range(self.inst.n):
            order = ranked(self.inst, i, self.rule, {current[i]})
            if self.kind == 'iter':
                alts = order[:self.k - 1]
            else:
                fresh = [o for o in order if o not in self.offered[i]]
                if len(fresh) < self.k - 1:       # wrap around: forget history for this task
                    self.offered[i] = set()
                    fresh = order
                alts = fresh[:self.k - 1]
                self.offered[i].update(alts)
            out[i] = [current[i]] + alts
        return out
