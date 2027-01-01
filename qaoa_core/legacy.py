"""Read-only access to the pre-existing SBRC study modules.

The existing modules use flat imports (``import model``, ``from campaign import *``),
so they must be reached through ``sys.path``. Nothing here modifies those files;
importing them has no side effect beyond creating ``effectiveness_study/results``
if it were missing (it already exists).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_PATHS = [REPO / 'complexity_study', REPO / 'uav_channel_reconfiguration', REPO / 'effectiveness_study']


def setup_paths() -> None:
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    for p in _PATHS:  # effectiveness_study ends up first, so `campaign` is the SBRC one
        s = str(p)
        if s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)


def channel_model():
    """uav_channel_reconfiguration/model.py (scenario, build_model, local_refinement_map...)."""
    setup_paths()
    import model as ch  # noqa: E402
    return ch


def channel_algorithms():
    """uav_channel_reconfiguration/algorithms.py (state, circuit, optimize...)."""
    setup_paths()
    import algorithms as qa  # noqa: E402
    return qa


def hardware():
    """effectiveness_study/hardware.py (decode, plan location). Never call submit/watch."""
    setup_paths()
    import hardware as hw  # noqa: E402
    return hw


def local_refinement_map(energies, n):
    """The existing common 1-flip steepest-descent refinement map (model.local_refinement_map)."""
    return channel_model().local_refinement_map(energies, n)
