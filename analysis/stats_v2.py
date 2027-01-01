#!/usr/bin/env python
"""stats_v2 -- track TA8 / task T11: statistical re-analysis of EXISTING SBRC results.

No new experiments, no quantum simulation of new circuits, no IBM contact, no credential
access. Every number is recomputed from artefacts that already exist in the repository
(ordered hardware shots, counts, frozen plans, stored CSVs). Ideal distributions of the
frozen hardware circuits are re-evaluated with the project's own dense simulator only to
label [SIM-ID] reference values (same frozen angles, no optimisation).

Statistical conventions (pre-registered in results/stats_v2/preregistration.json):
* unit = instance / trajectory / case / circuit, never individual shots;
* two-sided exact Wilcoxon signed-rank test (conditional null with mid-ranks, zero
  differences dropped), Holm correction inside pre-declared families;
* bootstrap percentile 95% CIs (10 000 resamples of units, SHA-256 derived seeds);
* effect sizes: mean/median paired difference, Hodges-Lehmann, matched-pairs
  rank-biserial correlation, Cohen's d_z; unpaired: exact rank-sum + Cliff's delta.

Usage (Git Bash, from anywhere):
  PY=".../Drones/.venv_qiskit/Scripts/python.exe"
  $PY -B analysis/stats_v2.py test             # unit + data-integrity tests (unittest)
  $PY -B analysis/stats_v2.py prereg           # write preregistration.json (never overwrites)
  $PY -B analysis/stats_v2.py run --smoke      # quick end-to-end run -> results/stats_v2/smoke/
  $PY -B analysis/stats_v2.py run [--resume]   # full run (requires preregistration.json)
"""
import sys
sys.dont_write_bytecode = True  # never write __pycache__ into folders owned by other tracks
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import hashlib
import importlib.util
import json
import math
import platform
import time
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, hypergeom, binomtest

HERE = Path(__file__).resolve().parent            # .../drone_qaoa_exp/analysis
REPO = HERE.parent
OUT_ROOT = HERE / 'results' / 'stats_v2'
sys.path.insert(0, str(REPO / 'uav_channel_reconfiguration'))
import model as ch          # noqa: E402  (SBRC channel model; also bit tables / refinement map)
import algorithms as qa     # noqa: E402  (SBRC dense QAOA simulator, used only for [SIM-ID] references)

ES = REPO / 'effectiveness_study'
HWD = ES / 'results' / 'hardware'
UCR = REPO / 'uav_channel_reconfiguration' / 'results'
REP = REPO / 'ibm_quantum' / 'runs' / 'replication_coupled'

ALPHA = 0.05
B_FULL = 10000
B_SMOKE = 400
BASE_SEED = 20261213
ZERO_TOL = 1e-12
GAP5 = 5.0
# Originality guard: IJNM instances / batteries must never be read or written.
FORBIDDEN = ('tiny_exact', 'small_medium', 'medium_high', 'larger_high', 'article_model',
             'Drones/data', 'Drones\\data', 'independent_pairs', 'multi_edge')
# Credential policy: never open these (not even for hashing).
CREDENTIAL_NAMES = ('apikey.json', 'qiskit-ibm.json', '.env', 'config.json')


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guard(text):
    s = str(text)
    bad = [f for f in FORBIDDEN if f in s]
    if bad:
        raise AssertionError(f'Originality guard: forbidden IJNM token {bad} in {s!r}')
    return text


class Inputs:
    """Registry of every input file read (path -> sha256), for the manifest."""
    def __init__(self):
        self.files = {}

    def path(self, p):
        p = Path(p)
        if p.name.lower() in CREDENTIAL_NAMES:
            raise AssertionError(f'Credential policy: refusing to open {p}')
        rel = p.resolve().relative_to(REPO.resolve()).as_posix()
        guard(rel)
        if rel not in self.files:
            self.files[rel] = sha256_file(p)
        return p

    def json(self, p):
        return json.loads(self.path(p).read_text(encoding='utf-8-sig'))

    def csv(self, p, **kw):
        return pd.read_csv(self.path(p), **kw)


INPUTS = Inputs()

# ----------------------------------------------------------------------------------------
# Statistics core
# ----------------------------------------------------------------------------------------


def wilcoxon_exact(d, tol=ZERO_TOL):
    """Two-sided exact Wilcoxon signed-rank test, conditional on the observed |d| ranks.

    Zero differences are dropped (Wilcoxon's original convention), ties among |d| get
    mid-ranks, and the null distribution of W+ is enumerated exactly by dynamic
    programming over doubled (integer) ranks. Returns n_nonzero, W+, W-, p."""
    d = np.asarray(d, float)
    d = d[np.abs(d) > tol]
    n = len(d)
    if n == 0:
        return dict(n_nonzero=0, w_plus=0.0, w_minus=0.0, p=1.0)
    ranks = rankdata(np.abs(d))
    r2 = np.rint(2 * ranks).astype(np.int64)
    total2 = int(r2.sum())
    dist = np.zeros(total2 + 1)
    dist[0] = 1.0
    for r in r2:
        new = 0.5 * dist
        new[r:] += 0.5 * dist[:total2 + 1 - r]
        dist = new
    wp = float(ranks[d > 0].sum())
    wp2 = int(np.rint(2 * wp))
    centre = total2 / 2.0
    values = np.arange(total2 + 1)
    p = float(dist[np.abs(values - centre) >= abs(wp2 - centre) - 1e-9].sum())
    return dict(n_nonzero=n, w_plus=wp, w_minus=float(ranks.sum()) - wp, p=min(1.0, p))


def ranksum_exact(x, y):
    """Two-sided exact Wilcoxon rank-sum (Mann-Whitney) test with mid-ranks (conditional)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m, N = len(x), len(x) + len(y)
    ranks = rankdata(np.r_[x, y])
    r2 = np.rint(2 * ranks).astype(np.int64)
    S = int(r2.sum())
    dp = np.zeros((m + 1, S + 1))
    dp[0, 0] = 1.0
    for idx, r in enumerate(r2):
        for k in range(min(m, idx + 1), 0, -1):
            dp[k, r:] += dp[k - 1, :S + 1 - r]
    dist = dp[m] / math.comb(N, m)
    t2 = int(r2[:m].sum())
    centre = m * S / N
    values = np.arange(S + 1)
    p = float(dist[np.abs(values - centre) >= abs(t2 - centre) - 1e-9].sum())
    u = float(ranks[:m].sum() - m * (m + 1) / 2)
    return dict(u=u, p=min(1.0, p))


def holm(pvalues):
    p = np.asarray(pvalues, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    m = len(ok)
    running = 0.0
    for rank, j in enumerate(ok[np.argsort(p[ok], kind='mergesort')]):
        running = max(running, min(1.0, (m - rank) * p[j]))
        out[j] = running
    return out


def seed_for(key):
    return int.from_bytes(hashlib.sha256(f'{BASE_SEED}|{key}'.encode()).digest()[:8], 'little')


def boot_ci(d, key, B):
    d = np.asarray(d, float)
    if len(d) == 0:
        return (np.nan, np.nan)
    if np.ptp(d) == 0:
        return (float(d[0]), float(d[0]))
    rng = np.random.default_rng(seed_for(key))
    means = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def boot_ci_unpaired(x, y, key, B):
    rng = np.random.default_rng(seed_for(key))
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mx = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    my = y[rng.integers(0, len(y), size=(B, len(y)))].mean(axis=1)
    diff = mx - my
    return float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


def hodges_lehmann(d):
    d = np.asarray(d, float)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2)) if len(d) else np.nan


def cliffs_delta(x, y):
    x = np.asarray(x, float)[:, None]
    y = np.asarray(y, float)[None, :]
    return float(((x > y).sum() - (x < y).sum()) / (x.size * y.size))


def wording(row):
    """Pre-registered wording rule for the article (see PLAN['decision_rules'])."""
    n = row['n_units']
    if n == 0:
        return 'not estimable'
    sig = row['holm_p'] < ALPHA and (row['ci95_low'] > 0 or row['ci95_high'] < 0)
    if sig:
        return 'significant: A > B' if row['mean_diff'] > 0 else 'significant: A < B'
    if row['wins'] >= 0.8 * n:
        return 'consistent A > B in >=80% of units, not significant after Holm'
    if row['losses'] >= 0.8 * n:
        return 'consistent A < B in >=80% of units, not significant after Holm'
    return 'no significant or consistent difference'


def paired_test(a, b, key, B, probability=True, **meta):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape and a.ndim == 1, (a.shape, b.shape, key)
    d = a - b
    d[np.abs(d) < ZERO_TOL] = 0.0
    n = len(d)
    w = wilcoxon_exact(d)
    lo, hi = boot_ci(d, key, B)
    sd = float(np.std(d, ddof=1)) if n > 1 else np.nan
    rb = (w['w_plus'] - w['w_minus']) / (w['w_plus'] + w['w_minus']) if w['n_nonzero'] else 0.0
    row = dict(meta)
    row.update(test_key=key, n_units=n, mean_a=float(a.mean()), mean_b=float(b.mean()),
               mean_diff=float(d.mean()), ci95_low=lo, ci95_high=hi, median_diff=float(np.median(d)),
               hodges_lehmann=hodges_lehmann(d), rank_biserial=float(rb),
               cohen_dz=float(d.mean() / sd) if sd and sd > 0 else np.nan,
               wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
               n_nonzero=w['n_nonzero'], w_plus=w['w_plus'], w_minus=w['w_minus'], p_value=w['p'],
               test='Wilcoxon signed-rank, exact conditional (mid-ranks, zeros dropped), two-sided',
               min_attainable_p=float(min(1.0, 2.0 ** (1 - n))) if n else 1.0,
               saturated_units=int(((a >= 1 - 1e-12) & (b >= 1 - 1e-12)).sum()) if probability else np.nan)
    return row


def unpaired_test(x, y, key, B, **meta):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r = ranksum_exact(x, y)
    lo, hi = boot_ci_unpaired(x, y, key, B)
    row = dict(meta)
    row.update(test_key=key, n_units=len(x) + len(y), n_a=len(x), n_b=len(y), mean_a=float(x.mean()),
               mean_b=float(y.mean()), mean_diff=float(x.mean() - y.mean()), ci95_low=lo, ci95_high=hi,
               median_diff=float(np.median(x) - np.median(y)), cliffs_delta=cliffs_delta(x, y), u_statistic=r['u'],
               p_value=r['p'], test='Wilcoxon rank-sum (Mann-Whitney), exact conditional, two-sided',
               min_attainable_p=float(2 / math.comb(len(x) + len(y), len(x))),
               wins=int(((x[:, None] > y[None, :]).sum())), ties=int(((x[:, None] == y[None, :]).sum())),
               losses=int(((x[:, None] < y[None, :]).sum())))
    return row


def finalize_tests(rows, label):
    """Holm inside each family; flags and wording. Returns a DataFrame."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df['type_label'] = df.get('type_label', label).fillna(label) if 'type_label' in df else label
    df['holm_p'] = np.nan
    df['family_size'] = 0
    for fam, idx in df.groupby('family').groups.items():
        df.loc[idx, 'holm_p'] = holm(df.loc[idx, 'p_value'].to_numpy())
        df.loc[idx, 'family_size'] = len(idx)
    df['min_attainable_holm'] = np.minimum(1.0, df['family_size'] * df['min_attainable_p'])
    df['powered_for_alpha'] = df['min_attainable_holm'] < ALPHA
    df['significant_holm05'] = df['holm_p'] < ALPHA
    if 'n_nonzero' in df:
        df['claim_wording'] = [wording(r) for r in df.to_dict('records')]
    else:
        df['claim_wording'] = np.where(df['significant_holm05'], 'significant difference (unpaired)',
                                       'no significant difference (unpaired)')
    return df


# ----------------------------------------------------------------------------------------
# Models / energies
# ----------------------------------------------------------------------------------------


class QuboModel:
    """Minimal offloading QUBO container, numerically identical to effectiveness_study Qubo."""
    def __init__(self, linear, quadratic, constant, previous):
        self.linear = np.asarray(linear, float)
        self.quadratic = dict(quadratic)
        self.constant = float(constant)
        self.previous = np.asarray(previous, int)

    @property
    def qubits(self):
        return len(self.linear)

    @property
    def scale(self):
        return max(1e-12, float(np.max(abs(self.linear))),
                   max((abs(v) for v in self.quadratic.values()), default=0))

    @classmethod
    def deserialize(cls, d):
        return cls(d['linear'], {(i, j): v for i, j, v in d['quadratic']}, d['constant'],
                   d.get('previous', [0] * len(d['linear'])))


_OFF_MODULE = None
_FEAS_CACHE = {}


def offloading_generator():
    """SBRC coupled_v2 generator (complexity_study/models.py). It depends on the shared
    offloading cost-model module; only SBRC seeds (9600800-9 and 4000800-2) are regenerated."""
    global _OFF_MODULE
    if _OFF_MODULE is None:
        path = REPO / 'complexity_study' / 'models.py'
        INPUTS.path(path)
        spec = importlib.util.spec_from_file_location('sbrc_offloading_models_v2', path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # required by @dataclass with postponed annotations
        spec.loader.exec_module(mod)
        _OFF_MODULE = mod
    return _OFF_MODULE


def offloading_feasibility(payload):
    """Capacity feasibility of all 2^n bitstrings (same logic as simulate_coupled.feasibility_mask)."""
    guard(payload.get('name', ''))
    key = (int(payload['qubits']), int(payload['seed']), int(payload.get('model_version', 1)))
    if key in _FEAS_CACHE:
        return _FEAS_CACHE[key]
    off = offloading_generator()
    regenerated, (tasks, _, costs, _) = off.coupled_instance(*key)
    if (not np.allclose(regenerated['linear'], payload['linear'], atol=1e-9, rtol=0) or
            {(i, j): v for i, j, v in regenerated['quadratic']} != {(i, j): v for i, j, v in payload['quadratic']}):
        raise ValueError('Exported coefficients differ from regenerated model.')
    n = key[0]
    idx = np.arange(1 << n, dtype=np.uint64)
    bitarrays = [((idx >> np.uint64(i)) & np.uint64(1)).astype(float) for i in range(n)]
    loads = {}
    for task, opts in zip(tasks, payload['options']):
        occupied = [set(off.cells(task, tuple(o), costs[(task.id, *o)])) for o in opts]
        for cell in occupied[0] | occupied[1]:
            b = int(cell in occupied[0])
            dd = int(cell in occupied[1]) - b
            loads.setdefault(cell, np.zeros(len(idx)))
            loads[cell] += b + dd * bitarrays[task.id]
    valid = np.ones(len(idx), dtype=bool)
    for load in loads.values():
        valid &= load <= 1
    _FEAS_CACHE[key] = valid
    return valid


def quality_masks(e, valid, reference, gap=GAP5):
    good = valid & (e <= reference + (gap / 100.0) * max(abs(reference), 1e-12) + 1e-7)
    opt = valid & (np.abs(e - reference) < 1e-7)
    return good, opt


def bits_to_index(bits):
    return int(sum(int(b) << i for i, b in enumerate(bits)))


def block_success(indicator_seq, K):
    nb = len(indicator_seq) // K
    if nb == 0:
        return np.nan
    return float(np.asarray(indicator_seq[:nb * K]).reshape(nb, K).any(axis=1).mean())


def counts_to_probs(counts, n):
    p = np.zeros(1 << n)
    total = sum(counts.values())
    for b, c in counts.items():
        p[int(b.replace(' ', ''), 2)] += c
    return p / total, int(total)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def limit_keys(keys, smoke, k=5):
    keys = sorted(keys)
    return keys[:k] if smoke else keys


# ----------------------------------------------------------------------------------------
# Pre-registered analysis plan (frozen in preregistration.json before the full run)
# ----------------------------------------------------------------------------------------

HW_METRICS_PRIMARY = ['p_q5', 'p_opt']
PLAN = {
    'version': 'stats_v2-1',
    'task': 'T11 statistical re-analysis (TA8_stats_v2); no new experiments',
    'honesty_note': ('This is a re-analysis of data that were already collected and partially analysed '
                     '(descriptive means were known from the 2026-11-09 analysis and the 2026-12-13 audit). '
                     'The plan below fixes endpoints, contrasts, families and decision rules before the full '
                     'inferential run of stats_v2; it is not a blind preregistration of data collection.'),
    'alpha': ALPHA, 'two_sided': True, 'bootstrap_resamples': B_FULL, 'bootstrap_ci': 'percentile 95%',
    'bootstrap_seed': f'SHA-256("{BASE_SEED}|<test_key>")[:8] little-endian (no Python hash())',
    'paired_test': 'Wilcoxon signed-rank, exact conditional null (mid-ranks; zero differences dropped), two-sided',
    'unpaired_test': 'Wilcoxon rank-sum / Mann-Whitney, exact conditional null, two-sided',
    'multiplicity': 'Holm step-down inside each declared family; global Holm over all tests reported as sensitivity',
    'zero_tolerance': ZERO_TOL,
    'quality_definition': 'feasible and cost <= reference + 5% |reference| + 1e-7 (gap 5%); optimal = |cost-reference|<1e-7',
    'effect_sizes': ['mean paired difference + bootstrap CI', 'median difference', 'Hodges-Lehmann',
                     'matched-pairs rank-biserial', "Cohen's d_z", 'wins/ties/losses'],
    'decision_rules': {
        'advantage': 'Holm p < 0.05 AND bootstrap CI excludes 0 (direction given by sign)',
        'consistent_not_significant': '>= 80% of units in one direction but Holm p >= 0.05',
        'otherwise': 'no significant or consistent difference (replaces the absolute "never beats p=0")',
        'saturation': 'units with both arms == 1 are counted (saturated_units); a family with most units saturated cannot support a claim',
        'power': 'min_attainable_holm = family_size * 2^(1-n); families with min_attainable_holm >= 0.05 are descriptive only',
    },
    'primary_endpoint': {
        'name': 'HW1-P',
        'definition': ('Round-1 ibm_fez hardware [HW]: per-shot P(within 5%) and per-shot P(optimal), raw '
                       '(no refinement), aggregated per instance (one circuit per instance x ansatz x depth); '
                       'contrasts QAOA p=1 and p=2 versus the matched p=0 control of the same ansatz, for '
                       'offloading (8 qubits, n=10) and channels (6 qubits, n=10).'),
        'why_non_saturated': 'per-shot probabilities are far from 1 (unlike the 256-shot blocks used before)',
        'family_size': 16,
    },
    'hypotheses': {
        'H1': '[HIP] standard QAOA p=1,2 raises raw per-shot P(q5)/P(opt) above standard p=0 (uniform) on hardware.',
        'H2': '[HIP] warm QAOA p=1,2 differs from the warm p=0 product state on hardware (two-sided, no prior direction).',
        'H3': '[HIP] real contiguous blocks of K=16/32 ordered shots show the same direction as the per-shot metric.',
        'H4': '[HIP] after the common 1-flip refinement, QAOA and p=0 controls do not differ (two-sided).',
        'H5': '[HIP] the classical warm p=0 control has higher raw per-shot quality than standard QAOA p=2.',
        'H6': '[HIP] ideal/noisy channel batteries: QAOA raw > p=0 control; refined QAOA vs p=0 two-sided.',
        'H7': '[HIP] temporal transfer: frozen angles are non-inferior to always-retrain (margin 1 p.p., raw per-shot q5).',
        'H8': '[HIP] sparsification: pruning to 90% weight lowers ideal QAOA quality (two-sided test).',
        'H9': '[HIP] offloading integration: QAOA does not differ from uniform/warm-p0/incumbent controls.',
    },
    'families': {
        # name: (declared size, unit, description)
        'HW1-P': [16, 'instance', 'PRIMARY: {p_q5,p_opt} raw x {off,ch} x {std,warm} x {p1-p0,p2-p0}'],
        'HW1-B': [16, 'instance', 'real ordered-shot blocks {K16,K32} q5 raw x problem x ansatz x {p1-p0,p2-p0}'],
        'HW1-Bopt': [16, 'instance', 'exploratory: blocks {K16,K32} optimal raw, same contrasts'],
        'HW1-D': [8, 'instance', 'depth increment p2-p1, {p_q5,p_opt} raw x problem x ansatz'],
        'HW1-R': [16, 'instance', 'refined per-shot {p_q5,p_opt} x problem x ansatz x {p1-p0,p2-p0}'],
        'HW1-RB': [16, 'instance', 'refined blocks {K16,K32} q5 x problem x ansatz x {p1-p0,p2-p0}'],
        'HW1-A': [12, 'instance', 'warm - standard at same p in {0,1,2}, {p_q5,p_opt} raw x problem'],
        'HW1-C': [10, 'instance', 'controls: std p2 - warm p0 on {q5 raw,opt raw,q5 local} x problem; K16 q5 raw of {std p2,warm p2} - incumbent'],
        'HW1-X': [4, 'instance (unpaired)', 'offloading vs channels: log2 enrichment over exact uniform (std p1, std p2), HW/ideal retention (std p2), log2(warm p2/warm p0)'],
        'REP-C': [9, 'circuit (coupled_v2 only; correlated within instance)', 'suppressed-basic {p_opt,p_q5,p_feas}; R2-R1 per profile {p_opt,p_feas}; basic HW - exact uniform {p_opt,p_feas}'],
        'REP-I': [3, 'instance (n=3, descriptive)', 'suppressed-basic {p_opt,p_q5,p_feas} per instance'],
        'CI-cell-p_opt-raw': [54, 'trajectory', 'ideal channel battery QAOA - p0, per (links,snapshot,ansatz,depth)'],
        'CI-cell-p_opt-refined': [54, 'trajectory', 'same, after common refinement'],
        'CI-cell-p_q5-raw': [36, 'trajectory', 'snapshots 1-2 (frozen transfer), per-shot P(q5)'],
        'CI-cell-p_q5-refined': [36, 'trajectory', 'same, refined'],
        'CI-global': [8, 'trajectory', 'per-trajectory mean over snapshots 1-2 and p=1..3: {p_opt,p_q5} x {raw,refined} x ansatz'],
        'CN-profile-p_opt-raw': [10, 'instance', 'noisy battery per (profile, ansatz), mean over p=1..3'],
        'CN-profile-p_opt-refined': [10, 'instance', 'same refined'],
        'CN-profile-p_q5-raw': [10, 'instance', 'same, P(q5)'],
        'CN-profile-p_q5-refined': [10, 'instance', 'same, P(q5) refined'],
        'CN-global-p_opt': [4, 'instance', 'per-instance mean over profiles and p: {raw,refined} x ansatz'],
        'CN-global-p_q5': [4, 'instance', 'same for P(q5)'],
        'TT-p_q5': [20, 'trajectory', 'temporal: {frozen-P0, always-P0, frozen-always, periodic5-always, drift20pct-always} x ansatz x {raw,refined}'],
        'TT-p_opt': [20, 'trajectory', 'same, per-shot P(optimal)'],
        'TT-P256': [20, 'trajectory', 'same, saturated IID P256 (reference only)'],
        'SP-P0': [16, 'instance', 'sparsified ideal QAOA - p0 control, (ansatz, retention, refinement), n=12 pooled over 8/12/16 links'],
        'SP-RET': [12, 'instance', 'QAOA(retention r) - QAOA(1.0), (ansatz, refinement, r)'],
        'SP-CL': [21, 'instance', 'classical Multistart16 on pruned model, relative original-cost increase vs r=1.0, per (links, r)'],
        'INT-improvement_pct': [10, 'case', 'offloading integration contrasts (QAOA vs uniform/warm-p0/incumbent/exact block)'],
        'INT-gap_restricted_pct': [10, 'case', 'same, gap to restricted oracle'],
    },
    'noninferiority': {'TT frozen-always': 'margin -1 p.p. on raw per-shot P(q5): non-inferior if bootstrap CI lower bound > -0.01'},
    'block_definition': 'contiguous non-overlapping blocks of K ordered physical shots (1024 shots -> 64 blocks of 16, 32 of 32); success = >=1 quality shot',
    'incumbent_control': 'offloading: all-zeros (greedy baseline o^0); channels: m.previous (t0 local-search configuration) evaluated at t1',
    'replication_scope': 'only the 9 coupled_v2 circuits (3 SBRC instances x p=1,2,3) of the 21-circuit replication jobs; the 12 independent-pairs circuits (IJNM surrogate) are excluded and never decoded',
}


# ----------------------------------------------------------------------------------------
# Analysis 1: hardware round 1 (120 circuits)
# ----------------------------------------------------------------------------------------

HW_BLOCKS = [16, 32, 64, 128, 256]


def decode_hw(row):
    if row['problem'] == 'offloading':
        return QuboModel.deserialize(row['model'])
    return ch.ChannelModel.deserialize(row['model'])


def hw_round1_records(smoke=False):
    """Long-format per-circuit metrics recomputed from ordered shots [HW] plus references."""
    manifest = INPUTS.json(HWD / 'manifest.json')
    assert sha256_file(INPUTS.path(HWD / 'plan.json')) == manifest['plan_sha256'], 'plan hash drift'
    plan = INPUTS.json(HWD / 'plan.json')
    order = INPUTS.json(HWD / 'round1' / 'order.json')
    resources = {r['id']: r for r in INPUTS.json(HWD / 'round1' / 'resources.json')}
    assert len(plan) == len(order) == 120 and sorted(order) == list(range(120))
    keep = None
    if smoke:
        inst = sorted({r['instance'] for r in plan if r['problem'] == 'offloading'})[:5] + \
            sorted({r['instance'] for r in plan if r['problem'] == 'channels'})[:5]
        keep = set(inst)
    rows, instinfo = [], {}
    for pub, index in enumerate(order):
        r = plan[index]
        guard(r['instance'])
        if keep is not None and r['instance'] not in keep:
            continue
        shots = INPUTS.json(HWD / 'round1' / f'shots_{pub:03d}.json')
        counts = INPUTS.json(HWD / 'round1' / f'counts_{pub:03d}.json')
        assert Counter(shots) == Counter(counts) and len(shots) == 1024
        m = decode_hw(r)
        e = ch.all_energies(m)
        valid = offloading_feasibility(r['payload']) if r['problem'] == 'offloading' else np.ones(len(e), bool)
        reference = float(e[valid].min())
        ref = ch.local_refinement_map(e, m.qubits)
        good, opt = quality_masks(e, valid, reference)
        s = np.array([int(b.replace(' ', ''), 2) for b in shots])
        pid = np.abs(qa.state(m, r['gammas'], r['betas'], energies=e, start=r['start'])) ** 2
        pid = pid / pid.sum()
        inc = 0 if r['problem'] == 'offloading' else bits_to_index(m.previous)
        if r['problem'] == 'offloading':
            assert not np.any(m.previous), 'offloading incumbent must be the all-zero greedy baseline'
        instinfo[r['instance']] = dict(problem=r['problem'], qubits=m.qubits, reference=reference,
                                       incumbent_index=inc, n_valid=int(valid.sum()), n_good5=int(good.sum()),
                                       n_opt=int(opt.sum()))
        base = dict(instance=r['instance'], problem=r['problem'], ansatz=r['ansatz'], depth=int(r['depth']),
                    circuit_id=r['id'], pub_index=pub, plan_index=index,
                    two_qubit_gates=resources[r['id']]['two_qubit_gates'],
                    compiled_depth=resources[r['id']]['compiled_depth'])
        for refinement, mp in (('raw', np.arange(len(e))), ('local', ref)):
            g, o, v = good[mp], opt[mp], valid[mp]

            def add(source, metric, value, label):
                rows.append(dict(base, refinement=refinement, source=source, metric=metric, value=float(value),
                                 type_label=label))
            gs, os_, vs = g[s], o[s], v[s]
            add('IBM', 'p_q5', gs.mean(), 'HW')
            add('IBM', 'p_opt', os_.mean(), 'HW')
            add('IBM', 'p_feas', vs.mean(), 'HW')
            for K in HW_BLOCKS:
                add('IBM', f'block{K}_q5', block_success(gs, K), 'HW')
                add('IBM', f'block{K}_opt', block_success(os_, K), 'HW')
            pq, po, pv = float(pid @ g), float(pid @ o), float(pid @ v)
            add('Ideal', 'p_q5', pq, 'SIM-ID')
            add('Ideal', 'p_opt', po, 'SIM-ID')
            add('Ideal', 'p_feas', pv, 'SIM-ID')
            for K in HW_BLOCKS:
                add('Ideal', f'block{K}_q5', 1 - (1 - pq) ** K, 'SIM-ID')
                add('Ideal', f'block{K}_opt', 1 - (1 - po) ** K, 'SIM-ID')
            add('UniformExact', 'p_q5', g.mean(), 'SIM-ID')
            add('UniformExact', 'p_opt', o.mean(), 'SIM-ID')
            add('UniformExact', 'p_feas', v.mean(), 'SIM-ID')
            add('Incumbent', 'p_q5', float(g[inc]), 'CLASS')
            add('Incumbent', 'p_opt', float(o[inc]), 'CLASS')
            add('Incumbent', 'p_feas', float(v[inc]), 'CLASS')
            add('IBM', 'tv_to_ideal', 0.5 * np.abs(np.bincount(mp[s], minlength=len(e)) / len(s)
                                                    - np.bincount(mp, weights=pid, minlength=len(e))).sum(), 'HW')
    return pd.DataFrame(rows), instinfo


def hw_wide(rec):
    w = rec.pivot_table(index='instance', columns=['source', 'ansatz', 'depth', 'refinement', 'metric'],
                        values='value', aggfunc='first')
    return w.sort_index()


def hw_round1(ctx):
    B = ctx['B']
    rec, info = hw_round1_records(ctx['smoke'])
    w = hw_wide(rec)
    probs = {i: v['problem'] for i, v in info.items()}
    tests = []

    def vec(problem, source, ansatz, depth, refinement, metric):
        idx = [i for i in w.index if probs[i] == problem]
        return w.loc[idx, (source, ansatz, depth, refinement, metric)].to_numpy(float), idx

    def add_paired(family, problem, a_spec, b_spec, metric, refinement, contrast, label='HW'):
        a, ia = vec(problem, *a_spec[:3], refinement, metric)
        b, ib = vec(problem, *b_spec[:3], refinement, metric)
        assert ia == ib
        key = f'{family}|{problem}|{metric}|{refinement}|{contrast}'
        tests.append(paired_test(a, b, key, B, family=family, analysis='hw_round1', problem=problem,
                                 metric=metric, refinement=refinement, contrast=contrast,
                                 arm_a=f'{a_spec[0]}:{a_spec[1]} p{a_spec[2]}', arm_b=f'{b_spec[0]}:{b_spec[1]} p{b_spec[2]}',
                                 unit='instance', type_label=label))

    problems = ['offloading', 'channels']
    ans = ['standard', 'warm']
    for problem in problems:
        for a in ans:
            for p in (1, 2):
                for metric in HW_METRICS_PRIMARY:
                    add_paired('HW1-P', problem, ('IBM', a, p), ('IBM', a, 0), metric, 'raw', f'{a} p{p}-p0')
                    add_paired('HW1-R', problem, ('IBM', a, p), ('IBM', a, 0), metric, 'local', f'{a} p{p}-p0')
                for K in (16, 32):
                    add_paired('HW1-B', problem, ('IBM', a, p), ('IBM', a, 0), f'block{K}_q5', 'raw', f'{a} p{p}-p0')
                    add_paired('HW1-Bopt', problem, ('IBM', a, p), ('IBM', a, 0), f'block{K}_opt', 'raw', f'{a} p{p}-p0')
                    add_paired('HW1-RB', problem, ('IBM', a, p), ('IBM', a, 0), f'block{K}_q5', 'local', f'{a} p{p}-p0')
            for metric in HW_METRICS_PRIMARY:
                add_paired('HW1-D', problem, ('IBM', a, 2), ('IBM', a, 1), metric, 'raw', f'{a} p2-p1')
        for p in (0, 1, 2):
            for metric in HW_METRICS_PRIMARY:
                add_paired('HW1-A', problem, ('IBM', 'warm', p), ('IBM', 'standard', p), metric, 'raw', f'warm-standard p{p}')
        for metric, refinement in (('p_q5', 'raw'), ('p_opt', 'raw'), ('p_q5', 'local')):
            add_paired('HW1-C', problem, ('IBM', 'standard', 2), ('IBM', 'warm', 0), metric, refinement, 'standard p2 - warm p0 (classical control)')
        for a in ans:
            blk, ia = vec(problem, 'IBM', a, 2, 'raw', 'block16_q5')
            incv, ib = vec(problem, 'Incumbent', 'standard', 0, 'raw', 'p_q5')
            assert ia == ib
            key = f'HW1-C|{problem}|block16_q5 vs incumbent|{a}'
            tests.append(paired_test(blk, incv, key, B, family='HW1-C', analysis='hw_round1', problem=problem,
                                     metric='block16_q5 vs incumbent indicator', refinement='raw',
                                     contrast=f'{a} p2 K16 block success - incumbent-only (A0)',
                                     arm_a=f'IBM:{a} p2', arm_b='Incumbent (classical, deterministic)', unit='instance',
                                     type_label='HW vs CLASS'))
    # Between problems (unpaired)
    xrows = []

    def enrich(problem, depth):
        k, idx = vec(problem, 'IBM', 'standard', depth, 'raw', 'p_q5')
        u, _ = vec(problem, 'UniformExact', 'standard', depth, 'raw', 'p_q5')
        k_corr = (k * 1024 + 0.5) / 1025.0
        return np.log2(k_corr / u)

    def retention(problem):
        h, _ = vec(problem, 'IBM', 'standard', 2, 'raw', 'p_q5')
        i, _ = vec(problem, 'Ideal', 'standard', 2, 'raw', 'p_q5')
        return h / i

    def warm_ratio(problem):
        a2, _ = vec(problem, 'IBM', 'warm', 2, 'raw', 'p_q5')
        a0, _ = vec(problem, 'IBM', 'warm', 0, 'raw', 'p_q5')
        return np.log2((a2 * 1024 + 0.5) / (a0 * 1024 + 0.5))
    for name, fn in (('log2 enrichment over exact uniform, standard p1 (p_q5 raw)', lambda pr: enrich(pr, 1)),
                     ('log2 enrichment over exact uniform, standard p2 (p_q5 raw)', lambda pr: enrich(pr, 2)),
                     ('HW/ideal retention, standard p2 (p_q5 raw)', retention),
                     ('log2(warm p2 / warm p0) (p_q5 raw, +0.5 shot correction)', warm_ratio)):
        x, y = fn('offloading'), fn('channels')
        xrows.append(unpaired_test(x, y, f'HW1-X|{name}', B, family='HW1-X', analysis='hw_round1',
                                   problem='offloading vs channels', metric=name, refinement='raw',
                                   contrast='offloading - channels', arm_a='offloading (8q)', arm_b='channels (6q)',
                                   unit='instance (unpaired)', type_label='HW'))
    tdf = finalize_tests(tests, 'HW')
    xdf = finalize_tests(xrows, 'HW')
    # Summary across instances with bootstrap CIs
    summ = []
    for keys, g in rec.groupby(['problem', 'source', 'ansatz', 'depth', 'refinement', 'metric']):
        vals = g.groupby('instance')['value'].first().to_numpy(float)
        lo, hi = boot_ci(vals, 'HW1-summary|' + '|'.join(map(str, keys)), B)
        summ.append(dict(zip(['problem', 'source', 'ansatz', 'depth', 'refinement', 'metric'], keys),
                         n_instances=len(vals), mean=float(vals.mean()), ci95_low=lo, ci95_high=hi,
                         median=float(np.median(vals)), min=float(vals.min()), max=float(vals.max()),
                         n_at_1=int((vals >= 1 - 1e-12).sum()), type_label=g['type_label'].iloc[0]))
    sdf = pd.DataFrame(summ)
    inc = pd.DataFrame([dict(instance=i, **v) for i, v in sorted(info.items())])
    incq = rec[(rec.source == 'Incumbent') & (rec.ansatz == 'standard') & (rec.depth == 0)].pivot_table(
        index='instance', columns=['refinement', 'metric'], values='value', aggfunc='first')
    incq.columns = [f'incumbent_{m}_{r}' for r, m in incq.columns]
    inc = inc.merge(incq.reset_index(), on='instance')
    inc['type_label'] = 'CLASS'
    return {'hw_round1_per_circuit.csv': rec, 'hw_round1_summary.csv': sdf, 'hw_round1_tests.csv': tdf,
            'hw_round1_between_problems.csv': xdf, 'hw_round1_incumbent_control.csv': inc}


# ----------------------------------------------------------------------------------------
# Analysis 2: replication jobs (coupled_v2 only)
# ----------------------------------------------------------------------------------------


def replication_records():
    plan = json.loads(INPUTS.path(REP / 'plan.json').read_text(encoding='utf-8-sig'))
    kept = [(i, r) for i, r in enumerate(plan) if r.get('kind') == 'coupled_v2']
    excluded = [i for i, r in enumerate(plan) if r.get('kind') != 'coupled_v2']  # never decoded
    assert len(kept) == 9 and len(excluded) == 12
    rows, included = [], []
    for i, r in kept:
        guard(r['id'])
        payload = r['payload']
        m = QuboModel(payload['linear'], {(a, b): v for a, b, v in payload['quadratic']}, payload['constant'],
                      [0] * payload['qubits'])
        e = ch.all_energies(m)
        valid = offloading_feasibility(payload)
        reference = float(e[valid].min())
        assert abs(reference - float(e.min())) < 1e-9
        ref = ch.local_refinement_map(e, m.qubits)
        good, opt = quality_masks(e, valid, reference)
        within1, _ = quality_masks(e, valid, reference, gap=1.0)
        included.append(dict(plan_index=i, circuit_id=f"{r['id']}_p{int(r['depth'])}", instance=r['id'], depth=int(r['depth']),
                             seed=int(r['seed']), qubits=int(r['qubits']), kind=r['kind'],
                             ideal_p_optimal=r['ideal']['p_optimal'],
                             ideal_p_feasible=r['ideal']['compact_feasible_probability'],
                             uniform_p_optimal_exact=float(opt.mean()), uniform_p_q5_exact=float(good.mean()),
                             uniform_p_feasible_exact=float(valid.mean()), incumbent_optimal=bool(opt[0]),
                             incumbent_q5=bool(good[0])))
        for rnd in (1, 2):
            for profile in ('basic', 'suppressed'):
                counts = INPUTS.json(REP / f'round{rnd}_{profile}' / f'counts_{i:03d}.json')
                p, total = counts_to_probs(counts, m.qubits)
                for refinement, mp in (('raw', np.arange(len(e))), ('local', ref)):
                    g, o, v, w1 = good[mp], opt[mp], valid[mp], within1[mp]
                    base = dict(instance=r['id'], depth=int(r['depth']), round=rnd, profile=profile,
                                refinement=refinement, shots=total, plan_index=i)
                    for metric, mask in (('p_opt', o), ('p_q5', g), ('p_feas', v), ('p_within1', w1)):
                        val = float(p @ mask)
                        k = int(round(val * total))
                        lo, hi = wilson(k, total)
                        row = dict(base, metric=metric, value=val, wilson_low=lo, wilson_high=hi, type_label='HW')
                        for K in (16, 32):
                            # exact expectation over random partitions of the observed shots (order not stored)
                            row[f'block{K}_without_replacement'] = float(1 - hypergeom.pmf(0, total, k, K))
                        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(included), excluded


def replication(ctx):
    B = ctx['B']
    rec, inc, excluded = replication_records()
    tests = []
    raw = rec[rec.refinement == 'raw']
    w = raw.pivot_table(index=['instance', 'depth'], columns=['round', 'profile', 'metric'], values='value', aggfunc='first').sort_index()

    def circ(profile, metric, rnd=None):
        if rnd is None:
            return ((w[(1, profile, metric)] + w[(2, profile, metric)]) / 2).to_numpy(float)
        return w[(rnd, profile, metric)].to_numpy(float)
    for metric in ('p_opt', 'p_q5', 'p_feas'):
        tests.append(paired_test(circ('suppressed', metric), circ('basic', metric), f'REP-C|sup-basic|{metric}', B,
                                 family='REP-C', analysis='replication_coupled_v2', metric=metric, refinement='raw',
                                 contrast='suppressed (DD+twirling) - basic, mean of 2 rounds', unit='circuit',
                                 arm_a='suppressed', arm_b='basic', type_label='HW'))
    for profile in ('basic', 'suppressed'):
        for metric in ('p_opt', 'p_feas'):
            tests.append(paired_test(circ(profile, metric, 2), circ(profile, metric, 1), f'REP-C|R2-R1|{profile}|{metric}', B,
                                     family='REP-C', analysis='replication_coupled_v2', metric=metric, refinement='raw',
                                     contrast=f'round2 - round1 ({profile}); same calibration cycle likely', unit='circuit',
                                     arm_a='round 2', arm_b='round 1', type_label='HW'))
    ui = inc.set_index(['instance', 'depth']).sort_index()
    for metric, col in (('p_opt', 'uniform_p_optimal_exact'), ('p_feas', 'uniform_p_feasible_exact')):
        tests.append(paired_test(circ('basic', metric), ui.loc[w.index, col].to_numpy(float), f'REP-C|HW-uniform|{metric}', B,
                                 family='REP-C', analysis='replication_coupled_v2', metric=metric, refinement='raw',
                                 contrast='HW basic (mean 2 rounds) - exact uniform', unit='circuit',
                                 arm_a='IBM basic', arm_b='uniform (exact)', type_label='HW vs SIM-ID'))
    # instance level (n=3) descriptive
    wi = raw.groupby(['instance', 'profile', 'metric'])['value'].mean().unstack(['profile', 'metric']).sort_index()
    for metric in ('p_opt', 'p_q5', 'p_feas'):
        tests.append(paired_test(wi[('suppressed', metric)].to_numpy(float), wi[('basic', metric)].to_numpy(float),
                                 f'REP-I|sup-basic|{metric}', B, family='REP-I', analysis='replication_coupled_v2',
                                 metric=metric, refinement='raw', contrast='suppressed - basic, mean over p and rounds',
                                 unit='instance (n=3)', arm_a='suppressed', arm_b='basic', type_label='HW'))
    tdf = finalize_tests(tests, 'HW')
    # A3 sign test reproduction (circuit-round units, exploratory; ignores intra-job correlation)
    d = (raw[(raw.metric == 'p_opt') & (raw.profile == 'suppressed')].set_index(['instance', 'depth', 'round'])['value'] -
         raw[(raw.metric == 'p_opt') & (raw.profile == 'basic')].set_index(['instance', 'depth', 'round'])['value'])
    wins, ties, losses = int((d > ZERO_TOL).sum()), int((d.abs() <= ZERO_TOL).sum()), int((d < -ZERO_TOL).sum())
    sign = dict(analysis='replication_coupled_v2', contrast='suppressed - basic per circuit-round (p_opt raw)', n=len(d),
                wins=wins, ties=ties, losses=losses, mean_diff_pp=100 * float(d.mean()),
                sign_test_p=float(binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0,
                note='Exploratory: 18 circuit-rounds from 4 jobs in one calibration cycle; not independent units.',
                type_label='HW')
    # depth summary per profile
    summ = raw.groupby(['profile', 'depth', 'metric'])['value'].agg(['mean', 'min', 'max', 'count']).reset_index()
    summ['type_label'] = 'HW'
    inc['excluded_plan_indices_not_decoded'] = ' '.join(map(str, excluded))
    return {'replication_coupled_per_circuit.csv': rec, 'replication_coupled_included.csv': inc,
            'replication_coupled_tests.csv': tdf, 'replication_coupled_sign_test.csv': pd.DataFrame([sign]),
            'replication_coupled_summary.csv': summ}


# ----------------------------------------------------------------------------------------
# Analysis 3: channel pilot (4 qubits, 1 instance)
# ----------------------------------------------------------------------------------------


def pilot4_records():
    folder = UCR / 'ibm_pilot4'
    plan = INPUTS.json(folder / 'plan.json')
    rows = []
    for i, r in enumerate(plan):
        guard(r['id'])
        m = ch.ChannelModel.deserialize(r['model'])
        e = ch.all_energies(m)
        rf = ch.local_refinement_map(e, m.qubits)
        p, n = counts_to_probs(INPUTS.json(folder / f'counts_{i}.json'), m.qubits)
        assert n == 2048
        opt = np.abs(e - e.min()) < 1e-8
        good, _ = quality_masks(e, np.ones(len(e), bool), float(e.min()))
        ideal = np.abs(qa.state(m, r['gammas'], r['betas'], energies=e, start=r['start'])) ** 2
        p0 = np.abs(qa.initial_state(m.qubits, r['start'])) ** 2
        for refinement, mp in (('raw', np.arange(len(e))), ('local', rf)):
            for metric, mask in (('p_opt', opt[mp]), ('p_q5', good[mp])):
                k = int(round(float(p @ mask) * n))
                lo, hi = wilson(k, n)
                rows.append(dict(circuit_id=r['id'], ansatz=r['ansatz'], depth=int(r['depth']), refinement=refinement,
                                 metric=metric, ibm=k / n, ibm_count=k, shots=n, wilson_low=lo, wilson_high=hi,
                                 ideal_p1=float(ideal @ mask), analytical_p0=float(p0 @ mask),
                                 ibm_minus_p0=k / n - float(p0 @ mask), ibm_over_ideal=(k / n) / float(ideal @ mask) if float(ideal @ mask) > 0 else np.nan,
                                 p0_inside_wilson=bool(lo <= float(p0 @ mask) <= hi),
                                 note='Single instance (16 states), no physical p=0 circuit; Wilson CI is within-circuit sampling uncertainty only, not inference over instances.',
                                 type_label='HW (ideal: SIM-ID, p0: SIM-ID analytical)'))
    return pd.DataFrame(rows)


def pilot4(ctx):
    return {'pilot4_summary.csv': pilot4_records()}


# ----------------------------------------------------------------------------------------
# Analysis 4: ideal channel battery (QAOA vs p=0 control)
# ----------------------------------------------------------------------------------------


def channel_ideal(ctx):
    B, smoke = ctx['B'], ctx['smoke']
    qi = INPUTS.csv(UCR / 'main' / 'quantum_ideal.csv')
    Q = qi[qi['mode'].isin(['trained_initial', 'frozen_transfer'])]
    C = qi[qi['mode'] == 'sampling_control']
    key = ['family', 'links', 'seed', 'seed_offset', 'snapshot', 'ansatz']
    mm = Q.merge(C[key + ['p_optimal', 'p_optimal_refined', 'p_within_1pct']], on=key, suffixes=('', '_p0'), validate='m:1')
    assert len(mm) == len(Q)
    traj = limit_keys(mm[['family', 'links', 'seed']].drop_duplicates().itertuples(index=False, name=None), smoke, 9)
    mm = mm[[t in set(traj) for t in mm[['family', 'links', 'seed']].itertuples(index=False, name=None)]]
    bud = INPUTS.csv(ES / 'results' / 'retrospective' / 'channel_ideal_budgets.csv')
    bud = bud[(bud.gap_pct == 5) & (bud.budget == 256)]
    bq = bud[bud.method == 'QAOA']
    bc = bud[bud.method == 'P0 control']
    bkey = ['id', 'family', 'links', 'seed', 'snapshot', 'ansatz', 'depth', 'refinement']
    bm = bq.merge(bc[bkey + ['p_single_quality']], on=bkey, suffixes=('', '_p0'), validate='1:1')
    bm = bm[[t in set(traj) for t in bm[['family', 'links', 'seed']].itertuples(index=False, name=None)]]
    tests, cells = [], []
    specs = [('p_opt', 'raw', mm, 'p_optimal', 'p_optimal_p0'),
             ('p_opt', 'refined', mm, 'p_optimal_refined', 'p_optimal_refined_p0'),
             ('p_q5', 'raw', bm[bm.refinement == 'raw'], 'p_single_quality', 'p_single_quality_p0'),
             ('p_q5', 'refined', bm[bm.refinement == 'local'], 'p_single_quality', 'p_single_quality_p0')]
    for metric, refinement, df, ca, cb in specs:
        fam = f'CI-cell-{metric}-{refinement}'
        for (links, snap, ansatz, depth), g in df.groupby(['links', 'snapshot', 'ansatz', 'depth']):
            g = g.sort_values(['family', 'seed'])
            row = paired_test(g[ca].to_numpy(float), g[cb].to_numpy(float), f'{fam}|{links}|{snap}|{ansatz}|{depth}', B,
                              family=fam, analysis='channel_ideal_battery', metric=metric, refinement=refinement,
                              links=int(links), snapshot=int(snap), ansatz=ansatz, depth=int(depth),
                              contrast=f'QAOA p{depth} - p0 control', arm_a=f'QAOA {ansatz} p{depth}', arm_b=f'p0 {ansatz}',
                              unit='trajectory', type_label='SIM-ID')
            tests.append(row)
    # global per-trajectory test
    for metric, refinement, df, ca, cb in specs:
        d = df[df.snapshot.isin([1, 2])].assign(diff=lambda x: x[ca] - x[cb])
        for ansatz in ('standard', 'warm'):
            g = d[d.ansatz == ansatz].groupby(['family', 'links', 'seed'])
            a = g[ca].mean()
            b = g[cb].mean()
            tests.append(paired_test(a.to_numpy(float), b.to_numpy(float), f'CI-global|{metric}|{refinement}|{ansatz}', B,
                                     family='CI-global', analysis='channel_ideal_battery', metric=metric, refinement=refinement,
                                     ansatz=ansatz, contrast='QAOA (mean over p=1..3, snapshots 1-2) - p0 control',
                                     arm_a=f'QAOA {ansatz}', arm_b=f'p0 {ansatz}', unit='trajectory', type_label='SIM-ID'))
    tdf = finalize_tests(tests, 'SIM-ID')
    cell = tdf[tdf.family.str.startswith('CI-cell')]
    count = []
    for fam, g in cell.groupby('family'):
        count.append(dict(family=fam, cells=len(g), cells_qaoa_mean_above_p0=int((g.mean_diff > 0).sum()),
                          cells_qaoa_mean_below_p0=int((g.mean_diff < 0).sum()),
                          cells_significant_qaoa_better=int(((g.holm_p < ALPHA) & (g.mean_diff > 0)).sum()),
                          cells_significant_qaoa_worse=int(((g.holm_p < ALPHA) & (g.mean_diff < 0)).sum()),
                          cells_qaoa_above_p0_at_snapshot0=int(((g.mean_diff > 0) & (g.get('snapshot', 0) == 0)).sum()),
                          type_label='SIM-ID'))
    return {'channel_ideal_battery_tests.csv': tdf, 'channel_ideal_battery_cell_counts.csv': pd.DataFrame(count)}


# ----------------------------------------------------------------------------------------
# Analysis 5: noisy channel battery
# ----------------------------------------------------------------------------------------


def channel_noisy(ctx):
    B = ctx['B']
    nr = INPUTS.csv(UCR / 'main' / 'all_noise_results.csv')
    nr = nr[nr.status == 'EXECUTED']
    q = nr[nr.depth > 0]
    c = nr[nr.depth == 0]
    key = ['family', 'links', 'seed', 'snapshot', 'ansatz', 'profile']
    m1 = q.merge(c[key + ['p_optimal', 'p_optimal_refined']], on=key, suffixes=('', '_p0'), validate='m:1')
    assert len(m1) == len(q) == 216
    bud = INPUTS.csv(ES / 'results' / 'retrospective' / 'channel_noise_budgets.csv')
    bud = bud[(bud.gap_pct == 5) & (bud.budget == 256)]
    bkey = ['family', 'links', 'seed', 'ansatz', 'profile', 'refinement']
    m2 = bud[bud.method == 'QAOA'].merge(bud[bud.method == 'P0 control'][bkey + ['p_single_quality']], on=bkey,
                                         suffixes=('', '_p0'), validate='m:1')
    assert len(m2) == 432
    long = []
    for _, r in m1.iterrows():
        for metric, refinement, ca, cb in (('p_opt', 'raw', 'p_optimal', 'p_optimal_p0'),
                                           ('p_opt', 'refined', 'p_optimal_refined', 'p_optimal_refined_p0')):
            long.append(dict(family=r.family, links=r.links, profile=r.profile, ansatz=r.ansatz, depth=r.depth,
                             metric=metric, refinement=refinement, qaoa=r[ca], p0=r[cb]))
    for _, r in m2.iterrows():
        long.append(dict(family=r.family, links=r.links, profile=r.profile, ansatz=r.ansatz, depth=r.depth, metric='p_q5',
                         refinement='refined' if r.refinement == 'local' else 'raw', qaoa=r.p_single_quality, p0=r.p_single_quality_p0))
    L = pd.DataFrame(long)
    L['diff'] = L.qaoa - L.p0
    cells = []
    for (metric, refinement, links, profile, ansatz, depth), g in L.groupby(['metric', 'refinement', 'links', 'profile', 'ansatz', 'depth']):
        d = g['diff'].to_numpy(float)
        lo, hi = boot_ci(d, f'CN-cell|{metric}|{refinement}|{links}|{profile}|{ansatz}|{depth}', B)
        cells.append(dict(metric=metric, refinement=refinement, links=int(links), profile=profile, ansatz=ansatz,
                          depth=int(depth), n_instances=len(d), mean_qaoa=float(g.qaoa.mean()), mean_p0=float(g.p0.mean()),
                          mean_diff=float(d.mean()), ci95_low=lo, ci95_high=hi, wins=int((d > ZERO_TOL).sum()),
                          losses=int((d < -ZERO_TOL).sum()), type_label='SIM-R' if profile != 'ideal_shots' else 'SIM-ID (shots)'))
    cdf = pd.DataFrame(cells)
    tests = []
    for (metric, refinement), g0 in L.groupby(['metric', 'refinement']):
        fam = f'CN-profile-{metric}-{refinement}'
        for (profile, ansatz), g in g0.groupby(['profile', 'ansatz']):
            per = g.groupby(['family', 'links'])[['qaoa', 'p0']].mean().sort_index()
            tests.append(paired_test(per.qaoa.to_numpy(float), per.p0.to_numpy(float), f'{fam}|{profile}|{ansatz}', B,
                                     family=fam, analysis='channel_noisy_battery', metric=metric, refinement=refinement,
                                     profile=profile, ansatz=ansatz, contrast='QAOA (mean p=1..3) - p0 control',
                                     arm_a=f'QAOA {ansatz}', arm_b=f'p0 {ansatz}', unit='instance (family x links)',
                                     type_label='SIM-R' if profile != 'ideal_shots' else 'SIM-ID (shots)'))
        for ansatz, g in g0.groupby('ansatz'):
            per = g.groupby(['family', 'links'])[['qaoa', 'p0']].mean().sort_index()
            tests.append(paired_test(per.qaoa.to_numpy(float), per.p0.to_numpy(float), f'CN-global-{metric}|{refinement}|{ansatz}', B,
                                     family=f'CN-global-{metric}', analysis='channel_noisy_battery', metric=metric,
                                     refinement=refinement, profile='all 5 (4 for 8 links)', ansatz=ansatz,
                                     contrast='QAOA - p0, mean over profiles and p=1..3', arm_a=f'QAOA {ansatz}',
                                     arm_b=f'p0 {ansatz}', unit='instance (family x links)', type_label='SIM-R'))
    tdf = finalize_tests(tests, 'SIM-R')
    counts = []
    for (metric, refinement), g in cdf.groupby(['metric', 'refinement']):
        counts.append(dict(metric=metric, refinement=refinement, cells=len(g), cells_qaoa_mean_above_p0=int((g.mean_diff > 0).sum()),
                           cells_qaoa_mean_below_p0=int((g.mean_diff < 0).sum()),
                           cells_ci_above_0=int((g.ci95_low > 0).sum()), cells_ci_below_0=int((g.ci95_high < 0).sum()),
                           note='cell = links x profile x ansatz x depth; mean over 4 instances (descriptive only)', type_label='SIM-R'))
    return {'channel_noisy_battery_cells.csv': cdf, 'channel_noisy_battery_tests.csv': tdf,
            'channel_noisy_battery_cell_counts.csv': pd.DataFrame(counts)}


# ----------------------------------------------------------------------------------------
# Analysis 6: temporal transfer (20 trajectories x 20 windows)
# ----------------------------------------------------------------------------------------

TT_CONTRASTS = [('frozen', 'P0'), ('always', 'P0'), ('frozen', 'always'), ('periodic5', 'always'), ('drift20pct', 'always')]


def channel_temporal(ctx):
    B, smoke = ctx['B'], ctx['smoke']
    t = INPUTS.csv(ES / 'results' / 'channel_temporal' / 'quantum_results.csv')
    assert len(t) == 8000
    trajs = limit_keys(t[['family', 'seed']].drop_duplicates().itertuples(index=False, name=None), smoke, 6)
    t = t[[x in set(trajs) for x in t[['family', 'seed']].itertuples(index=False, name=None)]]
    fut = t[t.snapshot > 0]
    tests = []
    for metric, col in (('p_q5', 'p_single_quality'), ('p_opt', 'p_optimal'), ('P256', 'p_at_least_one_quality')):
        fam = f'TT-{metric}'
        piv = fut.groupby(['family', 'seed', 'ansatz', 'refinement', 'policy'])[col].mean().unstack('policy')
        for ansatz in ('standard', 'warm'):
            for refinement in ('raw', 'local'):
                sub = piv.xs((ansatz, refinement), level=('ansatz', 'refinement')).sort_index()
                for a, b in TT_CONTRASTS:
                    row = paired_test(sub[a].to_numpy(float), sub[b].to_numpy(float), f'{fam}|{ansatz}|{refinement}|{a}-{b}', B,
                                      family=fam, analysis='temporal_transfer', metric=metric,
                                      refinement='refined' if refinement == 'local' else 'raw', ansatz=ansatz,
                                      contrast=f'{a} - {b}', arm_a=a, arm_b=b, unit='trajectory (mean of windows 1..19)',
                                      type_label='SIM-ID' if metric != 'P256' else 'SIM-ID (IID plug-in, saturated)')
                    if (a, b) == ('frozen', 'always'):
                        row['noninferior_margin_1pp'] = bool(row['ci95_low'] > -0.01) if metric != 'P256' else np.nan
                    tests.append(row)
    tdf = finalize_tests(tests, 'SIM-ID')
    raw = t[t.refinement == 'raw']
    train = []
    for (ansatz, policy), g in raw.groupby(['ansatz', 'policy']):
        per = g.groupby(['family', 'seed']).agg(trainings=('retrained', lambda x: int(pd.Series(x).astype(str).str.lower().eq('true').sum())),
                                                cumulative_training_s=('training_s_cumulative', 'max'))
        train.append(dict(ansatz=ansatz, policy=policy, n_trajectories=len(per), mean_trainings=float(per.trainings.mean()),
                          min_trainings=int(per.trainings.min()), max_trainings=int(per.trainings.max()),
                          mean_cumulative_training_s=float(per.cumulative_training_s.mean()),
                          note='offline ideal-simulation seconds (exhaustive-energy training, circular); not QPU time',
                          type_label='SIM-ID'))
    return {'temporal_transfer_tests.csv': tdf, 'temporal_transfer_training.csv': pd.DataFrame(train)}


# ----------------------------------------------------------------------------------------
# Analysis 7: sparsification
# ----------------------------------------------------------------------------------------


def sparsification_p0_controls(smoke=False):
    rows = []
    fams = ch.FAMILIES
    for n in (8, 12, 16):
        for fi, family in enumerate(fams):
            seed = 9300000 + fi * 10000 + n * 100
            d = INPUTS.json(ES / 'results' / 'channel_scale' / 'models' / f'{family}_{n}_{seed}.json')
            m = ch.ChannelModel.deserialize(d['model'])
            e = ch.all_energies(m)
            ref = ch.local_refinement_map(e, n)
            good, opt = quality_masks(e, np.ones(len(e), bool), float(e.min()))
            pw = np.abs(qa.initial_state(n, m.previous)) ** 2
            for ansatz, p in (('standard', None), ('warm', pw)):
                for refinement, mp in (('raw', np.arange(len(e))), ('local', ref)):
                    g = good[mp]
                    val = float(g.mean()) if p is None else float(p @ g)
                    rows.append(dict(links=n, family=family, seed=seed, ansatz=ansatz, refinement=refinement,
                                     p0_p_q5=val, n_good_states=int(good.sum()), states=len(e),
                                     type_label='SIM-ID (analytical p=0 state)'))
    return pd.DataFrame(rows)


def sparsification(ctx):
    B = ctx['B']
    iq = INPUTS.csv(ES / 'results' / 'channel_scale' / 'ideal_quantum.csv')
    p0 = sparsification_p0_controls()
    mm = iq.merge(p0, on=['links', 'family', 'seed', 'ansatz', 'refinement'], validate='m:1')
    assert len(mm) == len(iq) == 192
    tests = []
    for (ansatz, retained, refinement), g in mm.groupby(['ansatz', 'retained_weight', 'refinement']):
        g = g.sort_values(['links', 'family'])
        tests.append(paired_test(g.p_single_quality.to_numpy(float), g.p0_p_q5.to_numpy(float),
                                 f'SP-P0|{ansatz}|{retained}|{refinement}', B, family='SP-P0', analysis='sparsification',
                                 metric='p_q5', refinement='refined' if refinement == 'local' else 'raw', ansatz=ansatz,
                                 retained_weight=float(retained), contrast='sparsified QAOA p2 - p0 control',
                                 arm_a='QAOA (angles of full model, pruned circuit)', arm_b='p0 control',
                                 unit='instance (n=12: 4 geometries x 8/12/16 links)', type_label='SIM-ID'))
    for (ansatz, refinement), g in mm.groupby(['ansatz', 'refinement']):
        base = g[g.retained_weight == 1.0].sort_values(['links', 'family']).p_single_quality.to_numpy(float)
        for r in (0.99, 0.95, 0.90):
            x = g[np.isclose(g.retained_weight, r)].sort_values(['links', 'family']).p_single_quality.to_numpy(float)
            tests.append(paired_test(x, base, f'SP-RET|{ansatz}|{refinement}|{r}', B, family='SP-RET', analysis='sparsification',
                                     metric='p_q5', refinement='refined' if refinement == 'local' else 'raw', ansatz=ansatz,
                                     retained_weight=r, contrast=f'QAOA retention {r} - retention 1.0', arm_a=f'retention {r}',
                                     arm_b='retention 1.0', unit='instance (n=12)', type_label='SIM-ID'))
    sp = INPUTS.csv(ES / 'results' / 'channel_scale' / 'sparsification.csv')
    ctests = []
    for n, g in sp.groupby('links'):
        base = g[g.retained_weight == 1.0].set_index(['family', 'seed']).original_cost.sort_index()
        for r in (0.99, 0.95, 0.90):
            x = g[np.isclose(g.retained_weight, r)].set_index(['family', 'seed']).original_cost.sort_index()
            rel = 100 * (x - base) / base.abs()
            ctests.append(paired_test(rel.to_numpy(float), np.zeros(len(rel)), f'SP-CL|{n}|{r}', B, probability=False,
                                      family='SP-CL', analysis='sparsification', metric='relative original-cost increase (%)',
                                      refinement='n/a', links=int(n), retained_weight=r,
                                      contrast=f'Multistart16 on pruned model (r={r}) - on full model, original objective',
                                      arm_a=f'pruned r={r}', arm_b='full', unit='instance (n=12)', type_label='CLASS'))
    tdf = finalize_tests(tests + ctests, 'SIM-ID')
    # ratio table (resolves "28x")
    ratio = []
    raw = mm[mm.refinement == 'raw']
    for (n, ansatz, retained), g in raw.groupby(['links', 'ansatz', 'retained_weight']):
        q, u = g.p_single_quality.to_numpy(float), g.p0_p_q5.to_numpy(float)
        ratio.append(dict(links=int(n), ansatz=ansatz, retained_weight=float(retained), n_instances=len(g),
                          mean_qaoa_p_q5=float(q.mean()), mean_p0_p_q5=float(u.mean()), ratio_of_means=float(q.mean() / u.mean()),
                          geometric_mean_ratio=float(np.exp(np.mean(np.log(q / u)))), min_ratio=float((q / u).min()),
                          max_ratio=float((q / u).max()),
                          ratio_with_p0_rounded_to_0p01pct=float(round(100 * q.mean(), 2) / round(100 * u.mean(), 2)) if round(100 * u.mean(), 2) > 0 else np.nan,
                          type_label='SIM-ID'))
    exact = INPUTS.csv(ES / 'results' / 'pruning_noise' / 'exact_transfer_bounds.csv')
    loss = []
    for _, r in exact.iterrows():
        guard(r['id'])
        ref = INPUTS.json(ES / 'results' / 'channel_scale' / 'models' / f"{r['id']}.json")['reference']
        loss.append(dict(id=r['id'], links=int(r['links']), retained_weight=float(r['retained_weight']),
                         exact_loss_pct=100 * float(r['original_regret_at_sparse_optimum']) / abs(float(ref['cost'])),
                         reference_status=ref['status'], type_label='CLASS (exact)'))
    ldf = pd.DataFrame(loss)
    lsum = ldf.groupby(['links', 'retained_weight'])['exact_loss_pct'].agg(['count', 'mean', 'max']).reset_index()
    lsum['type_label'] = 'CLASS (exact)'
    return {'sparsification_tests.csv': tdf, 'sparsification_p0_controls.csv': p0,
            'sparsification_qaoa_p0_ratio.csv': pd.DataFrame(ratio), 'sparsification_exact_loss.csv': lsum}


# ----------------------------------------------------------------------------------------
# Analysis 8: offloading integration
# ----------------------------------------------------------------------------------------

INT_CONTRASTS = [('QAOA standard', 'Uniform'), ('QAOA warm', 'Warm P0'), ('QAOA standard', 'QAOA warm'),
                 ('QAOA standard', 'Local block'), ('QAOA warm', 'Local block'), ('Exact block', 'QAOA standard'),
                 ('Exact block', 'QAOA warm'), ('QAOA standard + local', 'Uniform + local'),
                 ('QAOA warm + local', 'Warm P0 + local'), ('QAOA standard + local', 'Exact block')]


def integration(ctx):
    B = ctx['B']
    r = INPUTS.csv(ES / 'results' / 'offloading_integration' / 'results.csv')
    tests = []
    for metric in ('improvement_pct', 'gap_restricted_pct'):
        piv = r.pivot_table(index=['tasks', 'seed'], columns='method', values=metric, aggfunc='first').sort_index()
        for a, b in INT_CONTRASTS:
            tests.append(paired_test(piv[a].to_numpy(float), piv[b].to_numpy(float), f'INT-{metric}|{a}-{b}', B, probability=False,
                                     family=f'INT-{metric}', analysis='offloading_integration', metric=metric, refinement='n/a',
                                     contrast=f'{a} - {b}', arm_a=a, arm_b=b, unit='case (n=20: 10x16 + 10x32 tasks)',
                                     type_label='SIM-ID + CLASS'))
    tdf = finalize_tests(tests, 'SIM-ID + CLASS')
    tr = INPUTS.csv(ES / 'results' / 'offloading_integration' / 'traces.csv')
    acc = tr.groupby('method').agg(steps=('accepted', 'size'), accepted=('accepted', lambda x: int(pd.Series(x).astype(str).str.lower().eq('true').sum())),
                                   failed_batches=('batch_no_feasible_candidate', lambda x: int(pd.Series(x).astype(str).str.lower().eq('true').sum()))).reset_index()
    summ = r.groupby('method').agg(mean_improvement_pct=('improvement_pct', 'mean'), mean_gap_full_pct=('gap_full_pct', 'mean'),
                                   mean_gap_restricted_pct=('gap_restricted_pct', 'mean'),
                                   cases_improved=('improvement_pct', lambda x: int((x > 1e-9).sum())),
                                   cases_within5_full=('gap_full_pct', lambda x: int((x <= 5 + 1e-9).sum()))).reset_index()
    summ = summ.merge(acc, on='method')
    cases = r[r.method == 'Exact block'][['tasks', 'seed', 'initial_cost', 'full_reference', 'restricted_reference']].copy()
    cases['restricted_oracle_gap_full_pct'] = 100 * (cases.restricted_reference - cases.full_reference) / cases.full_reference.abs()
    o = cases.restricted_oracle_gap_full_pct
    summ['type_label'] = 'SIM-ID + CLASS'
    oracle = pd.DataFrame([dict(statistic=k, value=v, type_label='CLASS') for k, v in
                           dict(mean=o.mean(), median=o.median(), min=o.min(), max=o.max(),
                                mean_16_tasks=o[cases.tasks == 16].mean(), mean_32_tasks=o[cases.tasks == 32].mean()).items()])
    return {'offloading_integration_tests.csv': tdf, 'offloading_integration_summary.csv': summ,
            'offloading_integration_restricted_oracle.csv': oracle}


# ----------------------------------------------------------------------------------------
# Analysis 9: disputed claims (docs/00_project_audit.md section 4)
# ----------------------------------------------------------------------------------------


def maxcut_identity():
    frozen = INPUTS.json(UCR / 'main' / 'frozen_circuits.json')
    seen = {}
    for r in frozen:
        k = (r['family'], r['links'], r['seed'], r['snapshot'])
        if k not in seen:
            seen[k] = r
    worst = dict(qubo_vs_phys_rel=0.0, qubo_vs_maxcut_rel=0.0, phys_vs_maxcut_rel=0.0, qubo_vs_phys_abs=0.0)
    for k, r in seen.items():
        m = ch.ChannelModel.deserialize(r['model'])
        data = r['data']
        snap = int(r['snapshot'])
        e = ch.all_energies(m)
        bits = ch.bits_table(m.qubits).astype(int)
        R = ch.received_powers(data, snap)
        S = np.diag(R)
        noise = 10 ** ((-174 + 10 * np.log10(data['bandwidth_hz']) + data['noise_figure_db'] - 30) / 10)
        same = bits[:, :, None] == bits[:, None, :]
        interf = (R[None, :, :] * same).sum(axis=1) - S          # sum_j R[j,i] 1[x_j=x_i], j != i
        q = np.array(data['priority'], float)
        sw = (bits != m.previous[None, :]).astype(float) @ m.switching
        phys = (q * (noise + interf) / S).sum(axis=1) + sw
        iu = np.triu_indices(m.qubits, 1)
        wpair = m.weights[iu]
        cut = ((bits[:, iu[0]] != bits[:, iu[1]]).astype(float)) @ wpair
        maxcut = m.noise_constant + wpair.sum() - cut + sw
        worst['qubo_vs_phys_rel'] = max(worst['qubo_vs_phys_rel'], float(np.max(np.abs(e - phys) / np.abs(phys))))
        worst['qubo_vs_maxcut_rel'] = max(worst['qubo_vs_maxcut_rel'], float(np.max(np.abs(e - maxcut) / np.abs(maxcut))))
        worst['phys_vs_maxcut_rel'] = max(worst['phys_vs_maxcut_rel'], float(np.max(np.abs(phys - maxcut) / np.abs(maxcut))))
        worst['qubo_vs_phys_abs'] = max(worst['qubo_vs_phys_abs'], float(np.max(np.abs(e - phys))))
    worst['models'] = len(seen)
    return worst


def calibration_diffs():
    snaps = {'S1': 'ibm_quantum/runs/pilot/backend_properties.json',
             'S2': 'ibm_quantum/runs/replication_coupled/round1_basic/backend_properties.json',
             'S3': 'ibm_quantum/runs/replication_coupled/round2_basic/backend_properties.json',
             'S4': 'uav_channel_reconfiguration/results/ibm_pilot4/live_properties.json',
             'S5': 'effectiveness_study/results/hardware/round1/backend_properties.json'}
    flat = {}
    for name, rel in snaps.items():
        p = INPUTS.json(REPO / rel)
        d = {}
        for qi, entries in enumerate(p['qubits']):
            for e in entries:
                d[('qubit', e['name'], str(qi))] = e['value']
        for g in p['gates']:
            for e in g['parameters']:
                d[('gate:' + g['gate'], e['name'], ','.join(map(str, g['qubits'])))] = e['value']
        for e in p.get('general', []):
            prefix = e['name'].split('_')[0] + '_*' if '_' in e['name'] else e['name']
            d[('general', prefix, e['name'])] = e['value']
        missing_t2 = [qi for qi, entries in enumerate(p['qubits']) if not any(x['name'] == 'T2' for x in entries)]
        flat[name] = (d, p.get('last_update_date'), missing_t2)
    rows = []
    names = list(snaps)
    for a, b in zip(names[:-1], names[1:]):
        da, db = flat[a][0], flat[b][0]
        keys = set(da) | set(db)
        bucket = {}
        for k in keys:
            grp = (k[0], k[1])
            c = bucket.setdefault(grp, [0, 0])
            c[0] += 1
            if da.get(k) != db.get(k):
                c[1] += 1
        for (scope, param), (n, ndiff) in sorted(bucket.items()):
            rows.append(dict(pair=f'{a}->{b}', last_update_a=flat[a][1], last_update_b=flat[b][1], scope=scope,
                             parameter=param, elements=n, elements_differing=ndiff,
                             qubits_without_T2_a=' '.join(map(str, flat[a][2])), qubits_without_T2_b=' '.join(map(str, flat[b][2])),
                             type_label='HW calibration snapshot'))
    return pd.DataFrame(rows)


def disputed(ctx):
    rows = []

    def add(claim, disputed_values, status, resolution, computation, value, sources):
        rows.append(dict(claim=claim, disputed_values=disputed_values, status=status, resolution=resolution,
                         computation=computation, value=value, sources=sources))
    add('SA on the full offloading model', '56.05% (10/20) vs 88.22% (2/20, greedy_arrival start) / 33.11% (17/20, best greedy start)',
        'not resolvable from stored data', 'Requires re-running SA; auditor scripts not versioned. Deferred to T05 (versioned script).',
        'n/a (no stored SA results for the 20 integration instances in the repository)', 'n/a', 'docs/00_project_audit.md s4; AP/A1 s3.1')
    add('Packing re-execution', 'status 24/24, cost diff 2/24 vs 22/24, 9/24',
        'not resolvable from stored data', 'Both auditors re-ran a time-limited solver; outcome depends on time limit / load. Report as time-limit dependent.',
        'n/a', 'n/a', 'AP/A8')
    # never beats p0
    nr = INPUTS.csv(UCR / 'main' / 'all_noise_results.csv')
    nr = nr[nr.status == 'EXECUTED']
    key = ['family', 'links', 'seed', 'snapshot', 'ansatz', 'profile']
    m = nr[nr.depth > 0].merge(nr[nr.depth == 0][key + ['p_optimal_refined']], on=key, suffixes=('', '_p0'))
    cell = m.groupby(['links', 'profile', 'ansatz', 'depth'])[['p_optimal_refined', 'p_optimal_refined_p0']].mean()
    n_noisy = int((cell.p_optimal_refined > cell.p_optimal_refined_p0).sum())
    ex = cell.loc[(6, 'FakeFez_snapshot', 'warm', 3)]
    qi = INPUTS.csv(UCR / 'main' / 'quantum_ideal.csv')
    Q = qi[qi['mode'].isin(['trained_initial', 'frozen_transfer'])]
    C = qi[qi['mode'] == 'sampling_control']
    k2 = ['family', 'links', 'seed', 'seed_offset', 'snapshot', 'ansatz']
    mi = Q.merge(C[k2 + ['p_optimal_refined']], on=k2, suffixes=('', '_p0'))
    ci = mi.groupby(['links', 'snapshot', 'ansatz', 'depth'])[['p_optimal_refined', 'p_optimal_refined_p0']].mean()
    above = ci[ci.p_optimal_refined > ci.p_optimal_refined_p0]
    add('"QAOA never beats p=0" (channels, refined)', 'draft: never; verifier: 13/54 noisy cells and 2/54 ideal cells',
        'resolved (descriptive counts reproduced); use "no significant or consistent advantage"',
        f'Noisy: {n_noisy}/{len(cell)} cells with mean refined P(opt) QAOA > p0 (e.g. 6 links warm FakeFez p3: {100*ex.p_optimal_refined:.2f}% vs {100*ex.p_optimal_refined_p0:.2f}%). Ideal: {len(above)}/{len(ci)} cells, both at snapshot 0 (training window): {list(above.index)}. Inferential counts in channel_*_battery_tests.csv.',
        'cell = (links,profile,ansatz,depth) [noisy, 4 instances] or (links,snapshot,ansatz,depth) [ideal, 12 trajectories]; mean over units of p_optimal_refined; strict >',
        f'noisy {n_noisy}/{len(cell)}; ideal {len(above)}/{len(ci)}',
        'uav_channel_reconfiguration/results/main/all_noise_results.csv; quantum_ideal.csv')
    # 17/20 vs 18/20
    t = INPUTS.csv(ES / 'results' / 'channel_temporal' / 'quantum_results.csv')
    t = t[t.snapshot > 0]
    out = {}
    for metric in ('p_single_quality', 'p_optimal'):
        s = t[(t.ansatz == 'standard') & (t.refinement == 'local')].groupby(['family', 'seed', 'policy'])[metric].mean().unstack()
        d = s['frozen'] - s['P0']
        out[metric] = (int((d < -ZERO_TOL).sum()), int((d.abs() <= ZERO_TOL).sum()), int((d > ZERO_TOL).sum()), 100 * float(d.mean()))
    a, b = out['p_single_quality'], out['p_optimal']
    add('Trajectories where frozen < P0 after refinement (standard)', '18/20 vs 17/20',
        'resolved: metric-dependent; use 17/20 for per-shot P(q5)',
        f'per-shot P(q5) refined: frozen<P0 in {a[0]}/20, tie {a[1]}, frozen>P0 {a[2]}; mean diff {a[3]:.2f} p.p. | per-shot P(opt) refined: frozen<P0 in {b[0]}/20, tie {b[1]}, > {b[2]}; mean diff {b[3]:.2f} p.p.',
        'per trajectory: mean over windows 1..19 of (frozen - P0), standard ansatz, refinement=local; |d|<=1e-12 counted as tie',
        f'P(q5): {a[0]}/20 (+{a[1]} tie); P(opt): {b[0]}/20', 'effectiveness_study/results/channel_temporal/quantum_results.csv')
    # REM over-correction
    rp = INPUTS.csv(REPO / 'nisq_analysis' / 'results' / 'rem_per_circuit.csv')
    w = rp[(rp.ansatz == 'warm') & (rp.depth == 0)]
    det = {}
    for refinement in ('raw', 'local'):
        x = w[w.refinement == refinement].pivot_table(index=['problem', 'instance'], columns='source', values='p_quality5')
        det[refinement] = {s: (x[s] > x['Ideal'] + 1e-12) for s in ('IBM', 'IBM+REM[S3]', 'IBM+REM[S5]')}
    s3raw = det['raw']['IBM+REM[S3]']
    s3loc = det['local']['IBM+REM[S3]']
    off_rows = int(s3raw.loc['offloading'].sum() + s3loc.loc['offloading'].sum())
    off_inst = int((s3raw.loc['offloading'] | s3loc.loc['offloading']).sum())
    add('REM[S3] over-correction (warm p=0: p_quality5 above ideal)', '"15/20 > ideal" (A7) vs "14/20 rows (10/10 instances)" (verifier)',
        'resolved: both reproduced; they count different things',
        f'raw p_quality5, both problems: REM[S3] > ideal in {int(s3raw.sum())}/20 circuits (offloading {int(s3raw.loc["offloading"].sum())}/10, channels {int(s3raw.loc["channels"].sum())}/10); REM[S5] {int(det["raw"]["IBM+REM[S5]"].sum())}/20; IBM raw {int(det["raw"]["IBM"].sum())}/20. Offloading only, raw+local rows: {off_rows}/20 rows, {off_inst}/10 instances. Refined, both problems: REM[S3] {int(s3loc.sum())}/20.',
        'nisq_analysis/results/rem_per_circuit.csv, ansatz=warm, depth=0, metric p_quality5, strict > ideal + 1e-12',
        f'{int(s3raw.sum())}/20 circuits (raw, both problems); {off_rows}/20 offloading rows', 'nisq_analysis/results/rem_per_circuit.csv')
    # 28x
    p0 = sparsification_p0_controls()
    iq = INPUTS.csv(ES / 'results' / 'channel_scale' / 'ideal_quantum.csv')
    mm = iq.merge(p0, on=['links', 'family', 'seed', 'ansatz', 'refinement'])
    sel = mm[(mm.ansatz == 'standard') & (mm.refinement == 'raw') & (mm.retained_weight == 1.0)]
    means = sel.groupby('links')[['p_single_quality', 'p0_p_q5']].mean()
    rr = means.p_single_quality / means.p0_p_q5
    r16 = sel[sel.links == 16]
    rounded = round(100 * r16.p_single_quality.mean(), 2) / round(100 * r16.p0_p_q5.mean(), 2)
    add('Raw QAOA/uniform ratio in the sparse battery ("28x")', 'draft 28x vs verifier 4.48x / 11.06x / 23.16x',
        'resolved: 28x not reproduced; it arises from rounding the 16-link uniform probability to 0.02%',
        f'ratio of means (standard, retention 1.0, raw P(q5)): 8 links {rr.loc[8]:.2f}x, 12 links {rr.loc[12]:.2f}x, 16 links {rr.loc[16]:.2f}x; with both means rounded to 0.01 p.p. the 16-link ratio becomes {rounded:.1f}x',
        'mean over 4 instances of ideal QAOA p_single_quality (gap 5%) / mean of exact uniform P(q5) on the original model',
        f'{rr.loc[8]:.2f}x / {rr.loc[12]:.2f}x / {rr.loc[16]:.2f}x', 'effectiveness_study/results/channel_scale/ideal_quantum.csv; channel_scale/models/*.json')
    csvs = sorted(p.name for p in (ES / 'results' / 'ibm_analysis_2026_11_09').glob('*.csv'))
    add('Number of CSVs in the IBM analysis folder', '9 vs 8', 'resolved', f'{len(csvs)} CSV files: {", ".join(csvs)}',
        'glob *.csv in effectiveness_study/results/ibm_analysis_2026_11_09', str(len(csvs)), 'effectiveness_study/results/ibm_analysis_2026_11_09/')
    audit = INPUTS.json(ES / 'audit.json')
    entries = audit['files_sha256']
    checked = mism = skipped = missing = 0
    for rel, h in entries.items():
        p = REPO / rel
        if p.name.lower() in CREDENTIAL_NAMES:
            skipped += 1
            continue
        if not p.exists():
            missing += 1
            continue
        checked += 1
        if sha256_file(p) != h:
            mism += 1
    add('Entries in effectiveness_study/audit.json', '421 vs 420', 'resolved',
        f'files_sha256 has {len(entries)} entries; {checked} hashed now, {mism} differ from the recorded hash, {missing} missing, {skipped} skipped (config.json credential-pointer policy)',
        'len(audit["files_sha256"]); SHA-256 of each listed file vs recorded value', str(len(entries)), 'effectiveness_study/audit.json')
    add('F4: S0 shown as "executed" in a simulated-noise figure', 'misleading label vs clarity issue',
        'not a data claim', 'Caption/label fix only (figure panel says "yes"); no computation possible.', 'n/a', 'n/a', 'AP/A7 F4')
    mc = maxcut_identity()
    add('Max-Cut identity deviation', '9.9e-16 vs 3.6e-15', 'resolved: both negligible; value depends on the pair compared',
        f"{mc['models']} channel models: max relative |QUBO - sum q/SINR - switching| = {mc['qubo_vs_phys_rel']:.2e}; |QUBO - MaxCut form| = {mc['qubo_vs_maxcut_rel']:.2e}; |physical - MaxCut form| = {mc['phys_vs_maxcut_rel']:.2e}",
        'all 2^n states of the 108 unique (family,links,seed,snapshot) models in frozen_circuits.json; physical = sum_i q_i (N + I_i(x))/S_i + sum_i rho_i 1[x_i != prev_i]',
        f"{max(mc['qubo_vs_phys_rel'], mc['qubo_vs_maxcut_rel']):.2e}", 'uav_channel_reconfiguration/results/main/frozen_circuits.json')
    add('Full offloading MILP time', '<=0.196 s vs <=0.041 s', 'not resolvable from stored data',
        'The integration CSV does not store the full-MILP runtime; machine/load dependent. Report as a range [0.041, 0.196] s.', 'n/a', 'n/a', 'AP/A1')
    cd = calibration_diffs()
    summ = []
    for pair, g in cd.groupby('pair', sort=True):
        diff = g[g.elements_differing > 0]
        summ.append(f"{pair}: " + (', '.join(f"{r.scope}/{r.parameter} ({r.elements_differing}/{r.elements})" for r in diff.itertuples()) or 'identical'))
    no_t2 = cd['qubits_without_T2_a'].iloc[0]
    err = cd[((cd.scope == 'qubit') & cd.parameter.isin(['T1', 'T2', 'readout_error', 'prob_meas0_prep1', 'prob_meas1_prep0'])) |
             (cd.scope.isin(['gate:cz', 'gate:sx', 'gate:x', 'gate:rzz']) & (cd.parameter == 'gate_error'))]
    changes = err.groupby('pair').elements_differing.sum()
    n_states = 1 + int((changes > 0).sum())
    sx_same = int(cd[(cd.scope == 'gate:sx') & (cd.parameter == 'gate_error')].elements_differing.sum()) == 0
    groups, cur = [], ['S1']
    for pair in sorted(changes.index):
        a_, b_ = pair.split('->')
        if changes[pair] > 0:
            groups.append(cur)
            cur = [b_]
        else:
            cur.append(b_)
    groups.append(cur)
    state_text = ', '.join('{' + ','.join(g) + '}' for g in groups)
    add('F8: number of distinct calibration states among S1..S5', '"S1=S2 and S4=S5 except T2" (A7) vs "only measurement threshold and init_error" (verifier)',
        'resolved from snapshots: verifier correct; T2 is identical S1->S2 and S4->S5',
        ' | '.join(summ) + f' || qubit(s) without any T2 entry in the snapshots: [{no_t2}] -> a NaN-vs-NaN array comparison flags T2 as different, which plausibly explains the A7 statement. Error-rate states (T1, T2, readout, CZ/sx/x/RZZ gate_error): {state_text} = {n_states} distinct; sx identical in all five: {sx_same}.',
        'element-wise equality of every qubit/gate/general parameter value between consecutive snapshots (dates ignored; missing keys compared by presence)', f'{n_states} error-rate states',
        'S1..S5 backend_properties JSON (nisq_analysis/common.py mapping)')
    return {'disputed_claims_resolution.csv': pd.DataFrame(rows), 'calibration_snapshot_diffs.csv': cd}


# ----------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------

ANALYSES = [('hw_round1', hw_round1), ('replication', replication), ('pilot4', pilot4),
            ('channel_ideal', channel_ideal), ('channel_noisy', channel_noisy), ('channel_temporal', channel_temporal),
            ('sparsification', sparsification), ('integration', integration), ('disputed', disputed)]


def plan_digest():
    return hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest()


def versions():
    import scipy
    import qiskit
    out = dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
               qiskit=qiskit.__version__)
    for name in ('qiskit_aer', 'qiskit_ibm_runtime'):
        try:
            out[name] = __import__(name).__version__
        except Exception as ex:  # pragma: no cover
            out[name] = f'not imported ({type(ex).__name__})'
    return out


def transitive_dependencies():
    """Code imported indirectly (hash only). The SBRC coupled_v2 generator imports the shared
    offloading cost-model module; it is used to regenerate SBRC seeds only (no IJNM instance)."""
    deps = {}
    for name, mod in (('uav_channel_reconfiguration/model.py', ch), ('uav_channel_reconfiguration/algorithms.py', qa)):
        deps[name] = sha256_file(mod.__file__)
    if _OFF_MODULE is not None:
        base = getattr(_OFF_MODULE, 'base', None)
        if base is not None:
            deps['shared offloading cost model (imported by complexity_study/models.py)'] = dict(
                file=Path(base.__file__).resolve().relative_to(REPO.resolve()).as_posix(), sha256=sha256_file(base.__file__),
                use='cost/cell definitions needed to regenerate SBRC coupled_v2 seeds 9600800-9600809 and 4000800-4000802')
    return deps


def write_prereg():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    path = OUT_ROOT / 'preregistration.json'
    if path.exists():
        raise SystemExit(f'{path} already exists; preregistration is never overwritten.')
    body = dict(created_utc=utc(), script_sha256_at_registration=sha256_file(__file__), plan_sha256=plan_digest(), plan=PLAN)
    path.write_text(json.dumps(body, indent=2), encoding='utf-8')
    print('Preregistration written:', path, 'plan_sha256', body['plan_sha256'])


def run(smoke=False, resume=False):
    started = utc()
    t0 = time.perf_counter()
    out = OUT_ROOT / 'smoke' if smoke else OUT_ROOT
    out.mkdir(parents=True, exist_ok=True)
    prereg = None
    if not smoke:
        ppath = OUT_ROOT / 'preregistration.json'
        if not ppath.exists():
            raise SystemExit('Full run requires preregistration.json (run the "prereg" command first).')
        prereg = json.loads(ppath.read_text(encoding='utf-8'))
        assert prereg['plan'] == json.loads(json.dumps(PLAN)), 'PLAN differs from the frozen preregistration'
    ctx = dict(B=B_SMOKE if smoke else B_FULL, smoke=smoke, out=out)
    done_dir = out / '_progress'
    done_dir.mkdir(exist_ok=True)
    script_hash = sha256_file(__file__)
    produced, all_tests, timings = {}, [], {}
    for name, fn in ANALYSES:
        marker = done_dir / f'{name}.json'
        if resume and marker.exists() and json.loads(marker.read_text())['script_sha256'] == script_hash:
            info = json.loads(marker.read_text())
            produced.update(info['files'])
            print(f'[resume] {name} already complete', flush=True)
            continue
        a = time.perf_counter()
        tables = fn(ctx)
        files = {}
        for fname, df in tables.items():
            p = out / fname
            df.to_csv(p, index=False)
            files[fname] = sha256_file(p)
        timings[name] = time.perf_counter() - a
        marker.write_text(json.dumps(dict(script_sha256=script_hash, files=files, seconds=timings[name], completed_utc=utc())))
        produced.update(files)
        print(f'{name}: {len(tables)} tables in {timings[name]:.1f} s', flush=True)
    # combined test table with global Holm (sensitivity)
    frames = []
    for fname in sorted(produced):
        if fname.endswith('_tests.csv') or fname.endswith('between_problems.csv'):
            df = pd.read_csv(out / fname)
            df['source_table'] = fname
            frames.append(df)
    allt = pd.concat(frames, ignore_index=True, sort=False)
    allt['holm_p_global'] = holm(allt['p_value'].to_numpy(float))
    fam_sizes = allt.groupby('family').size().to_dict()
    if not smoke:
        declared = {k: v[0] for k, v in PLAN['families'].items()}
        assert fam_sizes == declared, f'family sizes differ from preregistration: {fam_sizes} vs {declared}'
    allt.to_csv(out / 'all_tests.csv', index=False)
    produced['all_tests.csv'] = sha256_file(out / 'all_tests.csv')
    peak = None
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, 'peak_wset', None) or getattr(mi, 'rss', None)
    except Exception:
        pass
    manifest = dict(track='TA8_stats_v2', task='T11', mode='smoke' if smoke else 'full', started_utc=started, finished_utc=utc(),
                    wall_seconds=time.perf_counter() - t0, analysis_seconds=timings, script=str(Path(__file__).relative_to(REPO)),
                    script_sha256=script_hash, args=sys.argv[1:], bootstrap_resamples=ctx['B'], base_seed=BASE_SEED,
                    seed_derivation=PLAN['bootstrap_seed'], worker_processes=1, host_cpu_count=os.cpu_count(),
                    platform=platform.platform(), versions=versions(), peak_memory_bytes=peak,
                    env={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                    preregistration_sha256=sha256_file(OUT_ROOT / 'preregistration.json') if prereg else None,
                    preregistration_created_utc=prereg['created_utc'] if prereg else None, plan_sha256=plan_digest(),
                    family_sizes=fam_sizes, inputs_sha256=INPUTS.files, outputs_sha256=produced,
                    transitive_code_dependencies=transitive_dependencies(),
                    rules='No IBM contact; no credential files opened; no new experiments; IJNM instances/batteries excluded (guarded).')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str), encoding='utf-8')
    print('Done:', out, f'{manifest["wall_seconds"]:.1f} s, {len(allt)} tests', flush=True)
    return out


# ----------------------------------------------------------------------------------------
# Tests (python -B analysis/stats_v2.py test)
# ----------------------------------------------------------------------------------------


class TestStatistics(unittest.TestCase):
    def test_wilcoxon_matches_scipy_exact_without_ties(self):
        from scipy.stats import wilcoxon
        rng = np.random.default_rng(1)
        for n in (5, 8, 10, 12):
            for _ in range(5):
                d = rng.normal(0.3, 1, n)
                self.assertAlmostEqual(wilcoxon_exact(d)['p'], wilcoxon(d, method='exact').pvalue, places=12)

    def test_wilcoxon_bruteforce_with_ties_and_zeros(self):
        import itertools
        d = np.array([0.0, 1.0, -1.0, 2.0, 2.0, 3.0, 0.0, 0.5])
        nz = d[d != 0]
        ranks = rankdata(np.abs(nz))
        obs = ranks[nz > 0].sum()
        c = ranks.sum() / 2
        hits = 0
        total = 0
        for signs in itertools.product([0, 1], repeat=len(nz)):
            w = ranks[np.array(signs, bool)].sum()
            hits += abs(w - c) >= abs(obs - c) - 1e-9
            total += 1
        self.assertAlmostEqual(wilcoxon_exact(d)['p'], hits / total, places=12)
        self.assertEqual(wilcoxon_exact(np.zeros(5))['p'], 1.0)

    def test_minimum_p_for_n10_is_2_over_1024(self):
        self.assertAlmostEqual(wilcoxon_exact(np.arange(1, 11))['p'], 2 / 1024, places=15)

    def test_ranksum_bruteforce(self):
        import itertools
        x = np.array([1.0, 2.0, 2.0, 5.0])
        y = np.array([2.0, 3.0, 4.0, 4.0, 6.0])
        z = np.r_[x, y]
        ranks = rankdata(z)
        obs = ranks[:4].sum()
        c = 4 * ranks.sum() / 9
        hits = total = 0
        for comb in itertools.combinations(range(9), 4):
            s = ranks[list(comb)].sum()
            hits += abs(s - c) >= abs(obs - c) - 1e-9
            total += 1
        self.assertAlmostEqual(ranksum_exact(x, y)['p'], hits / total, places=12)

    def test_holm(self):
        out = holm([0.01, 0.04, 0.03, 0.005])
        np.testing.assert_allclose(out, [0.03, 0.06, 0.06, 0.02])
        self.assertTrue(np.isnan(holm([np.nan, 0.1])[0]))

    def test_hodges_lehmann_and_cliff(self):
        self.assertAlmostEqual(hodges_lehmann([1, 2, 3]), 2.0)
        self.assertAlmostEqual(cliffs_delta([3, 4], [1, 2]), 1.0)

    def test_bootstrap_deterministic_and_keyed(self):
        d = np.array([0.1, -0.2, 0.3, 0.05, 0.0, 0.4])
        self.assertEqual(boot_ci(d, 'k', 500), boot_ci(d, 'k', 500))
        self.assertNotEqual(boot_ci(d, 'k', 500), boot_ci(d, 'other', 500))
        self.assertEqual(seed_for('abc'), int.from_bytes(hashlib.sha256(b'20261213|abc').digest()[:8], 'little'))

    def test_block_success(self):
        seq = np.zeros(64, bool)
        seq[[3, 40]] = True
        self.assertAlmostEqual(block_success(seq, 16), 0.5)
        self.assertAlmostEqual(block_success(seq, 32), 1.0)
        self.assertAlmostEqual(block_success(seq, 64), 1.0)

    def test_guard(self):
        with self.assertRaises(AssertionError):
            guard('tiny_exact_0_2q')
        with self.assertRaises(AssertionError):
            INPUTS.path(HWD / 'config.json')
        self.assertEqual(guard('coupled_8_4000800'), 'coupled_8_4000800')


class TestDataIntegrity(unittest.TestCase):
    """Recomputations must equal the frozen 2026-11-09 analysis exactly."""

    @classmethod
    def setUpClass(cls):
        cls.rec, cls.info = hw_round1_records(False)

    def test_hw_matches_stored_per_circuit(self):
        stored = pd.read_csv(ES / 'results' / 'ibm_analysis_2026_11_09' / 'per_circuit_comparison.csv')
        for source in ('IBM', 'Ideal'):
            s = stored[stored.source == source].set_index(['instance', 'ansatz', 'depth', 'refinement'])
            for metric, col in (('p_q5', 'p_quality5'), ('p_opt', 'p_optimal'), ('p_feas', 'p_feasible')):
                mine = self.rec[(self.rec.source == source) & (self.rec.metric == metric)].set_index(['instance', 'ansatz', 'depth', 'refinement'])['value']
                diff = (mine - s.loc[mine.index, col]).abs().max()
                self.assertLess(diff, 1e-9, (source, metric))

    def test_hw_blocks_match_stored_empirical_blocks(self):
        eb = pd.read_csv(HWD / 'round1' / 'empirical_blocks.csv')
        for K in HW_BLOCKS:
            e = eb[eb.budget == K].set_index(['instance', 'ansatz', 'depth', 'refinement'])['success_fraction']
            mine = self.rec[(self.rec.source == 'IBM') & (self.rec.metric == f'block{K}_q5')].set_index(['instance', 'ansatz', 'depth', 'refinement'])['value']
            self.assertLess((mine - e.loc[mine.index]).abs().max(), 1e-12, K)

    def test_incumbent_counts(self):
        inc = self.rec[(self.rec.source == 'Incumbent') & (self.rec.ansatz == 'standard') & (self.rec.depth == 0) & (self.rec.refinement == 'raw')]
        off = inc[inc.problem == 'offloading'].pivot_table(index='instance', columns='metric', values='value')
        self.assertEqual(int(off['p_opt'].sum()), 8)   # audit A1: incumbent optimal in 8/10
        self.assertEqual(int(off['p_q5'].sum()), 9)    # and within 5% in 9/10

    def test_replication_matches_results_csv_and_excludes_ijnm(self):
        rec, inc, excluded = replication_records()
        self.assertEqual(len(inc), 9)
        self.assertTrue(all(i.startswith('coupled_8_40008') for i in inc.circuit_id))
        self.assertEqual(len(excluded), 12)
        for rnd in (1, 2):
            for profile in ('basic', 'suppressed'):
                res = pd.read_csv(REP / f'round{rnd}_{profile}' / 'results.csv')
                res = res[res['kind'] == 'coupled_v2'].set_index(['id', 'depth'])
                mine = rec[(rec['round'] == rnd) & (rec.profile == profile) & (rec.refinement == 'raw')]
                for metric, col in (('p_opt', 'p_optimal'), ('p_feas', 'compact_feasible_probability')):
                    x = mine[mine.metric == metric].set_index(['instance', 'depth'])['value']
                    self.assertLess((x - res.loc[x.index, col]).abs().max(), 1e-12)

    def test_pilot4_matches_stored(self):
        p = pilot4_records()
        st = pd.read_csv(UCR / 'ibm_pilot4' / 'hardware_results.csv')
        mine = p[(p.metric == 'p_opt')].set_index(['ansatz', 'refinement'])['ibm']
        self.assertAlmostEqual(mine.loc[('standard', 'raw')], 561 / 2048, places=12)
        self.assertAlmostEqual(mine.loc[('warm', 'raw')], 237 / 2048, places=12)
        self.assertGreater(len(st), 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['test', 'prereg', 'run'])
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--quick-tests', action='store_true', help='only statistics unit tests (no data integrity)')
    args = ap.parse_args()
    if args.command == 'test':
        suite = unittest.TestSuite()
        loader = unittest.TestLoader()
        suite.addTests(loader.loadTestsFromTestCase(TestStatistics))
        if not args.quick_tests:
            suite.addTests(loader.loadTestsFromTestCase(TestDataIntegrity))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
    elif args.command == 'prereg':
        write_prereg()
    else:
        run(smoke=args.smoke, resume=args.resume)


if __name__ == '__main__':
    main()
