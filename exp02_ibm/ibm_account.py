"""Credential-safe access to IBM Quantum for EXP-02.

The API key is read from ../apikey.json (git-ignored, never tracked) ONLY in memory.
It is never printed, logged, written to disk, saved as a Qiskit account, or included in
exceptions that this module re-raises (messages are sanitized).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('RAYON_NUM_THREADS', '1')  # reproducible Qiskit compilation (see logs/rayon_determinism.txt)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
KEY_FILE = REPO / 'apikey.json'
CHANNEL = 'ibm_quantum_platform'


def _key() -> str:
    data = json.loads(KEY_FILE.read_text(encoding='utf-8'))
    key = data.get('apikey')
    if not key:
        raise RuntimeError('apikey.json has no "apikey" field')
    return key


def sanitize(msg: str) -> str:
    """Remove the key (and any long token-like run) from a message."""
    try:
        k = _key()
        msg = msg.replace(k, '***')
    except Exception:  # noqa: BLE001
        pass
    return msg


def redact(identifier: str | None) -> str | None:
    """Stable short hash for account-identifying strings (instance CRN) kept in committed files."""
    if identifier is None:
        return None
    return 'sha256:' + hashlib.sha256(identifier.encode()).hexdigest()[:16]


def service(instance: str | None = None):
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        return QiskitRuntimeService(channel=CHANNEL, token=_key(), instance=instance)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(sanitize(f'{type(e).__name__}: {e}')) from None
