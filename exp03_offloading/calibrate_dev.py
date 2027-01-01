"""DEV-only calibration for EXP-03 (run BEFORE the pre-registration and any EVAL instance).

1. Improved decomposition D*: exact-block-oracle LNS (Q = 16 -> 8 tasks/block, k = 3 LP-guided
   candidates, PA anchor, 2 passes) on DEV instances; rule: D* = argmin of the mean gap to the
   full optimum among {dual, lpsel, ovl, cd} (tie -> fewer blocks).  'base' (C1) is reported.
2. LR-QAOA ramp amplitude delta (p = 4, domain-wall, 2-local representation): first two
   C1-partition blocks at the PA anchor of each DEV instance (n in {16, 32}); score =
   mean over blocks of (CVaR_0.25 of 512 sampled energies - C_inc) / P, lower is better
   (the C1 criterion, representation_study.run_representation.calibrate).

Usage:  python calibrate_dev.py --workers 4      -> results/dev_calibration.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

LR_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
CANDIDATES = ('dual', 'lpsel', 'ovl', 'cd')


def dev_cfg():
    return dict(cohort='dev', sizes=[16, 32, 64], levels=['het', 'comm', 'energy', 'full'], sweep_level='full',
                rhos=[0.6, 1.0, 1.5], ladder_rho=1.0, seed_offsets=[0, 1], c1_sizes=[16, 32],
                c1_offsets={'default': [0, 1, 2]})


def job(spec):
    from exp03_offloading import gen, solvers as S, blocks as B
    import lns as C1L
    import qaoa_sim as QS
    inst = gen.make_instance(spec)
    F = S.milp(inst, 60.0)
    lp = S.lp_relaxation(inst)
    pa = S.greedy(inst, 'priority_aware')
    cand = B.lp_candidates(inst, pa, lp['mass'], 3)
    ctx = dict(mass=lp['mass'], duals=lp['duals'], Wc1=C1L.interaction_weights(inst, cand),
               Wdual=B.dual_weights(inst, cand, lp['duals']))
    out = dict(name=spec['name'], n=inst.n, level=inst.level, rho=inst.rho, full_cost=F['cost'], full_status=F['status'],
               start_cost=inst.schedule_cost(pa), lns={}, blocks={}, lr=[])
    for d in ('base',) + CANDIDATES:
        fin, hist, tot = B.run_lns(inst, pa, cand, 8, 2, d, B.SolverCfg('exact'), f'dev-{d}', ctx)
        out['lns'][d] = 100 * (hist[-1] - F['cost']) / abs(F['cost'])
        out['blocks'][d] = tot['blocks']
    if inst.n in (16, 32):
        rng = np.random.default_rng([inst.seed % (2 ** 32), 97000003])
        blocks = C1L.partition(inst, cand, 8, np.random.default_rng([inst.seed % (2 ** 32), 1]))[:2]
        for blk in blocks:
            gb = B.GBlock(inst, blk, cand, pa)
            eb = gb.encoded()
            E2, _, _, _ = gb.bit_tables()
            Ehat = (E2 - gb.C_inc) / eb.scale()
            row = {}
            for d in LR_GRID:
                g, b = QS.lr_angles(4, d)
                smp = QS.sample(QS.probabilities(Ehat, eb.nq, g, b), 512, rng)
                row[str(d)] = (QS.cvar(eb.energy_of_indices(smp), 0.25) - gb.C_inc) / gb.P
            out['lr'].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    from exp03_offloading import hpc_module as H
    specs = H.instance_specs(dev_cfg())
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(4, args.workers)) as ex:
        res = list(ex.map(job, specs))
    means = {d: float(np.mean([r['lns'][d] for r in res])) for d in ('base',) + CANDIDATES}
    blocks = {d: float(np.mean([r['blocks'][d] for r in res])) for d in ('base',) + CANDIDATES}
    dstar = min(CANDIDATES, key=lambda d: (round(means[d], 9), blocks[d]))
    lr_rows = [row for r in res for row in r['lr']]
    lr_means = {d: float(np.mean([row[str(d)] for row in lr_rows])) for d in LR_GRID}
    delta = min(LR_GRID, key=lambda d: (lr_means[d], d))
    out = dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), cohort='dev', instances=len(res),
               rule_dstar='argmin mean DEV gap (exact oracle, Q=16, k=3 lp_pa, PA anchor, 2 passes) among '
                          f'{list(CANDIDATES)}; tie -> fewer blocks',
               mean_gap_pct=means, mean_blocks=blocks, dstar=dstar,
               rule_lr='argmin over grid of mean (CVaR_0.25(512 samples) - C_inc)/P on the first two C1-partition '
                       'blocks (8 tasks, 16 qubits, domain-wall 2-local) at the PA anchor, DEV n in {16, 32}',
               lr_grid=list(LR_GRID), lr_mean_score=lr_means, lr_delta=delta, lr_blocks=len(lr_rows),
               per_instance=res, wall_s=time.perf_counter() - t0, code_sha256=H.code_sha256())
    (HERE / 'results').mkdir(exist_ok=True)
    p = HERE / 'results' / 'dev_calibration.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, indent=1), encoding='utf-8')
    os.replace(tmp, p)
    print(json.dumps({k: out[k] for k in ('instances', 'mean_gap_pct', 'mean_blocks', 'dstar', 'lr_mean_score',
                                          'lr_delta', 'lr_blocks', 'wall_s')}, indent=1))


if __name__ == '__main__':
    main()
