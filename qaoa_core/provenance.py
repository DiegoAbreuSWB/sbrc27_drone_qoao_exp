"""Manifest helpers: script hashes, package versions, host, UTC timestamps."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGES = ['numpy', 'scipy', 'qiskit', 'qiskit-aer', 'qiskit-ibm-runtime', 'pandas', 'highspy', 'matplotlib']


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_versions():
    out = {'python': sys.version.split()[0]}
    for p in PACKAGES:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def git_head():
    """Read-only lookup of the checked-out commit (reads .git files; runs no git command)."""
    try:
        head = (REPO / '.git' / 'HEAD').read_text().strip()
        if head.startswith('ref:'):
            ref = head.split(' ', 1)[1]
            f = REPO / '.git' / ref
            if f.exists():
                return {'branch': ref.split('/')[-1], 'commit': f.read_text().strip()}
            packed = REPO / '.git' / 'packed-refs'
            if packed.exists():
                for line in packed.read_text().splitlines():
                    if line.endswith(ref):
                        return {'branch': ref.split('/')[-1], 'commit': line.split()[0]}
            return {'branch': ref.split('/')[-1], 'commit': None}
        return {'branch': None, 'commit': head}
    except OSError:
        return {'branch': None, 'commit': None}


def code_hashes(paths):
    return {str(Path(p).resolve().relative_to(REPO)).replace('\\', '/'): sha256_file(p) for p in paths}


def host_info():
    return {'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'machine': platform.machine(),
            'omp_num_threads': os.environ.get('OMP_NUM_THREADS')}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=_default), encoding='utf-8')
    tmp.replace(path)


def _default(x):
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, np.bool_):
            return bool(x)
    except ImportError:
        pass
    return str(x)
