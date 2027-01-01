"""Evaluator (allowed to use the exhaustive table): per-shot and best-of-N metrics of an
exact output distribution, optionally after the common 1-flip refinement map.

Definitions (reference = feasible optimum, minimisation):
  p_opt       per-shot probability of a feasible state with E <= ref + 1e-7
  p_5pct      per-shot probability of a feasible state with E <= ref + 0.05|ref| + 1e-7
              (same tolerance as effectiveness_study/campaign.budget_metrics)
  p_feasible  per-shot probability of a feasible state
  approx_ratio            (E_max - <E>) / (E_max - ref), E over all states (1 = optimal)
  approx_ratio_feasible   same, conditional on feasibility, E_max over feasible states
  best-of-N   P(at least one optimal / 5% / feasible sample among N IID shots) and the
              expected gap (%) of the best feasible sample given >=1 feasible sample
"""
from __future__ import annotations

import numpy as np

BUDGETS = (16, 64, 256)


def evaluate_distribution(probs, energies, valid, reference, refine_map=None, budgets=BUDGETS,
                          gap_pct=5.0, opt_atol=1e-7, prefix=''):
    probs = np.maximum(np.asarray(probs, dtype=float), 0.0)
    probs = probs / probs.sum()
    energies = np.asarray(energies, dtype=float)
    valid = np.ones(len(energies), bool) if valid is None else np.asarray(valid, bool)
    idx = np.arange(len(probs)) if refine_map is None else np.asarray(refine_map)
    e = energies[idx]
    v = valid[idx]
    ref = float(reference)
    tol5 = ref + (gap_pct / 100) * max(abs(ref), 1e-12) + 1e-7
    opt = v & (e <= ref + opt_atol)
    good = v & (e <= tol5)
    p_opt = float(probs[opt].sum())
    p_good = float(probs[good].sum())
    p_feas = float(probs[v].sum())
    e_max_all = float(energies.max())
    e_max_f = float(energies[valid].max())
    mean_all = float(probs @ e)
    out = {
        'p_opt': p_opt, 'p_5pct': p_good, 'p_feasible': p_feas,
        'expected_energy': mean_all,
        'approx_ratio': (e_max_all - mean_all) / (e_max_all - ref) if e_max_all > ref else 1.0,
    }
    if p_feas > 1e-15:
        mean_f = float(probs[v] @ e[v]) / p_feas
        out['approx_ratio_feasible'] = (e_max_f - mean_f) / (e_max_f - ref) if e_max_f > ref else 1.0
        out['expected_gap_feasible_pct'] = 100 * (mean_f - ref) / max(abs(ref), 1e-12)
    else:
        out['approx_ratio_feasible'] = float('nan')
        out['expected_gap_feasible_pct'] = float('nan')
    # order statistics for best-of-N
    ev = e[v]
    pv = probs[v]
    if len(ev):
        order = np.argsort(ev, kind='stable')
        ev = ev[order]
        pv = pv[order]
        uniq, first = np.unique(ev, return_index=True)
        mass = np.add.reduceat(pv, first)
        cum = np.minimum(np.cumsum(mass), 1.0)
    for N in budgets:
        out[f'bestof{N}_p_opt'] = 1 - (1 - p_opt) ** N
        out[f'bestof{N}_p_5pct'] = 1 - (1 - p_good) ** N
        pf = 1 - (1 - p_feas) ** N
        out[f'bestof{N}_p_feasible'] = pf
        if len(ev) and pf > 1e-15:
            jumps = np.r_[0.0, 1 - (1 - cum) ** N]
            best = float(uniq @ np.diff(jumps) / pf)
            out[f'bestof{N}_expected_gap_pct'] = 100 * (best - ref) / max(abs(ref), 1e-12)
        else:
            out[f'bestof{N}_expected_gap_pct'] = float('nan')
    if prefix:
        out = {prefix + k: v for k, v in out.items()}
    return out


def uniform_equal_shot_success(n_states, n_good, total_shots):
    """P(at least one 'good' state among total_shots uniform samples)."""
    return 1 - (1 - n_good / n_states) ** total_shots
