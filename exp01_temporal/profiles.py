"""Run profiles for EXP-01 / HPC-01.

smoke     minutes; DEV seeds only (its 'val' stage uses unused DEV-range seeds, k >= 50), 10 windows.
standard  the local pre-registered run: DEV 12 + VALIDATION 20 trajectories per scenario and problem (S0-S6) + S7 exploratory (12).
extended  HPC: validation-only with the FROZEN calibration of the standard run (calibration/standard.json),
          new independent seeds (channels k = 5..14 per family, offloading k = 20..59), plus intensity variants
          S1h, S2x, S3x, S4x, S5x, S6x.
"""
CAL = ['S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6']
LR = {'scenarios': CAL, 'traj_per_scenario': 1, 'windows': [0, 10]}

PROFILES = {
    'smoke': {
        'windows': 10,
        'problems': ['channels', 'offloading'],
        'stages': ['dev', 'val'],
        'task_groups': [
            {'stage': 'dev', 'role': 'calibration', 'split': 'dev', 'scenarios': CAL, 'families': ['spread'],
             'k': {'channels': [0], 'offloading': [0]}},
            {'stage': 'val', 'role': 'smoke_check', 'split': 'dev', 'scenarios': CAL + ['S7'], 'families': ['crossing'],
             'k': {'channels': [50], 'offloading': [50]}},
        ],
        'calibration_scenarios': CAL,
        'lr_calibration': {'scenarios': CAL, 'traj_per_scenario': 1, 'windows': [0]},
        'ta_variants': 'all',
        'requires_prereg': False,
    },
    'standard': {
        'windows': 20,
        'problems': ['channels', 'offloading'],
        'stages': ['dev', 'val'],
        'task_groups': [
            {'stage': 'dev', 'role': 'calibration', 'split': 'dev', 'scenarios': CAL,
             'k': {'channels': [0, 1, 2], 'offloading': list(range(12))}},
            {'stage': 'val', 'role': 'confirmatory', 'split': 'val', 'scenarios': CAL,
             'k': {'channels': [0, 1, 2, 3, 4], 'offloading': list(range(20))}},
            {'stage': 'val', 'role': 'exploratory', 'split': 'val', 'scenarios': ['S7'],
             'k': {'channels': [0, 1, 2], 'offloading': list(range(12))}},
        ],
        'calibration_scenarios': CAL,
        'lr_calibration': LR,
        'ta_variants': 'all',
        'requires_prereg': True,
    },
    'extended': {
        'windows': 20,
        'problems': ['channels', 'offloading'],
        'stages': ['val'],
        'calibration_file': 'calibration/standard.json',
        'task_groups': [
            {'stage': 'val', 'role': 'confirmatory', 'split': 'val', 'scenarios': CAL,
             'k': {'channels': list(range(5, 15)), 'offloading': list(range(20, 60))}},
            {'stage': 'val', 'role': 'intensity', 'split': 'val', 'scenarios': ['S1h', 'S2x', 'S3x', 'S4x', 'S5x', 'S6x'],
             'k': {'channels': list(range(0, 10)), 'offloading': list(range(0, 40))}},
            {'stage': 'val', 'role': 'exploratory', 'split': 'val', 'scenarios': ['S7'],
             'k': {'channels': list(range(3, 13)), 'offloading': list(range(12, 52))}},
        ],
        'calibration_scenarios': CAL,
        'lr_calibration': LR,
        'ta_variants': 'all',
        'requires_prereg': True,
    },
}
