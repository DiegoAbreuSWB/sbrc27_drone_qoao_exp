"""Run profiles for EXP-03 / HPC-02.

smoke     DEV seeds only, n in {8, 16}, one 'full' instance per size + one C1 DEV instance,
          short time limits and a small training budget (minutes on 4 workers).
standard  the local evaluation run (EVAL seeds): sizes 8-64, feature ladder at rho = 1.0
          (het, comm, energy, full), contention sweep rho in {0.6, 1.0, 1.5} on 'full',
          C1 control (the 20 C1 evaluation instances at n = 16/32 + 5 seeds at n = 8/64), 5 seeds per cell.
extended  HPC: sizes up to 128, 10 seeds per cell, 7 contention levels, longer time limits.

LR-QAOA ramp amplitude (lr_delta) and the improved decomposition (dstar) were fixed on DEV
instances by calibrate_dev.py (results/dev_calibration.json) BEFORE the pre-registration and
any evaluation run; they are frozen here.
"""
from __future__ import annotations

FROZEN = dict(lr_delta=1.0, dstar='ovl')   # results/dev_calibration.json (42 DEV instances, corrected seeding, 2026-12-14)

COMMON = dict(
    k=3, Q=16, Q_small=8, Q_large=24, ks_selection=[2, 3, 4, 6], lr_p=4, shots=256, train_p=2, train_evals=40,
    warm_eps=0.1, passes=2, passes_more=4, decomps=['base', 'dual', 'lpsel', 'ovl', 'cd'],
    qaoa_solvers=['lr', 'standard', 'warm', 'uniform', 'lr:exact'], qaoa_solvers_base=['lr', 'uniform'],
    block_milp_time=30.0, sa_budget_per_task=1000, uniform_samples_per_task=1000, resource_blocks=2,
    levels=['het', 'comm', 'energy', 'full'], sweep_level='full', ladder_rho=1.0,
    **FROZEN,
)

PROFILES = {
    'smoke': dict(COMMON, cohort='dev', sizes=[8, 16], levels=['full'], rhos=[1.0], seed_offsets=[0],
                  c1_sizes=[16], c1_offsets={'default': [0]}, milp_time=20.0, cpsat_time=10.0, train_evals=12,
                  resource_blocks=1),
    'standard': dict(COMMON, cohort='eval', sizes=[8, 16, 32, 64], rhos=[0.6, 1.0, 1.5], seed_offsets=[0, 1, 2, 3, 4],
                     c1_sizes=[8, 16, 32, 64], c1_offsets={'16': list(range(10)), '32': list(range(10)),
                                                           'default': [0, 1, 2, 3, 4]},
                     milp_time=60.0, cpsat_time=30.0),
    'extended': dict(COMMON, cohort='eval', sizes=[8, 16, 32, 64, 128], rhos=[0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0],
                     seed_offsets=list(range(10)), c1_sizes=[8, 16, 32, 64, 128],
                     c1_offsets={'default': list(range(10))}, milp_time=300.0, cpsat_time=120.0),
}
