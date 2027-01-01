"""qaoa_core: reusable, non-circular QAOA toolkit for the SBRC 2027 study (track TA1).

Modules
  problem    QUBO/Ising cost functions (cost oracle on samples vs exhaustive table)
  sim        numpy statevector QAOA (X, warm-start, XY one-hot mixers) + Qiskit circuit builder
  backend    QPU-like sampling backend (counts only, evaluation/shot accounting, readout error)
  train      shot-based training (mean / CVaR objectives, COBYLA / SPSA, multistart, inits)
  variants   standard / warm / CVaR / LR-QAOA / transfer / RQAOA
  reference  CIRCULAR exhaustive-expectation reference trainers (label as such)
  metrics    evaluator (per-shot, best-of-N, refined)
  stats      paired Wilcoxon + Holm + bootstrap
"""
from .problem import Problem, bits_table, bits_of_indices, index_of_bits  # noqa: F401
from .sim import QAOASimulator, simulator_for, qiskit_circuit  # noqa: F401
from .backend import SamplingBackend, CostOracle, ReadoutError, EnergyAccessError, BudgetExceeded  # noqa: F401
from .train import TrainConfig, TrainResult, train, make_starts, linear_ramp, interp_angles  # noqa: F401

__version__ = '1.0.0'
