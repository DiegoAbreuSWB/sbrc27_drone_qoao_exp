"""Shared helpers for the TA4 classical benchmark (T05) and network metrics (T08).

* Single-threaded numerical libraries (the machine is shared by parallel tracks).
* Import paths for the frozen SBRC study code (imported, never modified).
* Manifest writer: script SHA-256, arguments, seeds, package versions, UTC times, CPU count.

Nothing here contacts IBM or reads credential files.
"""
import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import csv
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = HERE / 'results'

for _p in (REPO / 'analysis', REPO / 'effectiveness_study', REPO / 'uav_channel_reconfiguration',
           REPO / 'complexity_study', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

def _load_effectiveness_campaign():
    """Bind the module name 'campaign' to effectiveness_study/campaign.py explicitly.

    complexity_study/simulate_coupled.py inserts ibm_quantum/ at sys.path[0] when imported, and
    ibm_quantum/campaign.py would then shadow the effectiveness-study module (notably in spawned
    worker processes, which inherit the parent's sys.path). Loading by file path avoids that.
    """
    import importlib.util
    target = (REPO / 'effectiveness_study' / 'campaign.py').resolve()
    mod = sys.modules.get('campaign')
    if mod is not None and Path(getattr(mod, '__file__', '')).resolve() == target:
        return mod
    spec = importlib.util.spec_from_file_location('campaign', target)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['campaign'] = mod
    spec.loader.exec_module(mod)
    return mod


PACKAGES = ['numpy', 'scipy', 'pandas', 'highspy', 'ortools', 'cvxpy', 'clarabel', 'qiskit',
            'qiskit-aer', 'qiskit-ibm-runtime', 'matplotlib']

# Study modules imported (read-only) by this track; their hashes go to every manifest.
IMPORTED_STUDY_FILES = [
    'effectiveness_study/campaign.py', 'effectiveness_study/channels.py',
    'uav_channel_reconfiguration/model.py', 'uav_channel_reconfiguration/algorithms.py',
    'complexity_study/models.py', 'complexity_study/simulate_coupled.py',
    'ibm_quantum/article_model/run_article_extended_experiments.py',
]

OWN_FILES = [
    'classical_benchmark/cb_common.py', 'classical_benchmark/stats_utils.py',
    'classical_benchmark/offloading_benchmark.py', 'classical_benchmark/channel_benchmark.py',
    'classical_benchmark/analyze.py', 'classical_benchmark/run_all.py',
    'analysis/network_metrics.py', 'analysis/time_to_solution.py',
    'tests/test_classical_benchmark.py',
]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def environment():
    return {'python': sys.version, 'platform': platform.platform(), 'cpu_count': os.cpu_count(),
            'packages': package_versions(),
            'threads': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}


def write_manifest(folder, *, script, args, seeds, started_utc, ended_utc=None, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        'script': script, 'script_sha256': sha256(script),
        'own_files_sha256': {f: sha256(f) for f in OWN_FILES},
        'imported_study_files_sha256': {f: sha256(f) for f in IMPORTED_STUDY_FILES},
        'args': args, 'seeds': seeds, 'started_utc': started_utc, 'ended_utc': ended_utc,
        'environment': environment(),
        'ibm_contacted': False, 'credentials_read': False,
    }
    if extra:
        manifest.update(extra)
    save_json(folder / 'manifest.json', manifest)
    return manifest


def _default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=_default), encoding='utf-8')
    tmp.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(v) for k, v in r.items()})
    tmp.replace(path)


def _cell(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return json.dumps(np.asarray(v).tolist() if isinstance(v, np.ndarray) else list(v), default=_default)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, default=_default) + '\n')


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A partial last line can exist after an interrupted run; ignore it (resume redoes the unit).
                pass
    return rows


campaign = _load_effectiveness_campaign()
