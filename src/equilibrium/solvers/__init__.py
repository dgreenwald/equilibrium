"""
Solvers module for deterministic and linear path solving.

This module provides functions for computing deterministic transition paths
using both nonlinear and linearized model dynamics, as well as a unified
calibration interface.
"""

from ._policy import PolicyData, evaluate_policy_jax
from .calibration import (
    CalibrationResult,
    FunctionalTarget,
    GridSearchResult,
    ModelParam,
    PointTarget,
    RegimeParam,
    ShockParam,
    calibrate,
)
from .colloc_spec import CollocationSpec
from .collocation import solve_collocation
from .det_spec import DetSpec
from .egm import EGMIteration, EGMResult, solve_egm
from .egm_lifecycle import EGMLifecycleResult, solve_egm_backward
from .egm_spec import (
    Complementarity,
    EGMAdapter,
    EGMBoundaryPoint,
    EGMConstraint,
    EGMPoint,
    EGMSpec,
)
from .linear_spec import LinearSpec
from .markov import MarkovProcess, rouwenhorst
from .quadrature import (
    ExogenousProcess,
    JaxExogenousProcess,
    JaxQuadratureRule,
    QuadratureRule,
    deterministic_quadrature,
    exogenous_process_from_model,
    gauss_hermite_normal,
    next_exogenous_states_jax,
    smolyak_gauss_hermite,
    tensor_gauss_hermite,
)
from .results import (
    CollocationIteration,
    CollocationResult,
    DeterministicResult,
    SequenceResult,
    SeriesTransform,
)

__all__ = [
    "EGMAdapter",
    "EGMPoint",
    "EGMSpec",
    "EGMConstraint",
    "EGMBoundaryPoint",
    "Complementarity",
    "EGMIteration",
    "EGMResult",
    "EGMLifecycleResult",
    "solve_egm",
    "solve_egm_backward",
    "MarkovProcess",
    "rouwenhorst",
    "PolicyData",
    "evaluate_policy_jax",
    "CollocationSpec",
    "CollocationIteration",
    "CollocationResult",
    "solve_collocation",
    "DeterministicResult",
    "SequenceResult",
    "SeriesTransform",
    "DetSpec",
    "LinearSpec",
    "calibrate",
    "CalibrationResult",
    "GridSearchResult",
    "PointTarget",
    "FunctionalTarget",
    "ModelParam",
    "ShockParam",
    "RegimeParam",
    "QuadratureRule",
    "JaxQuadratureRule",
    "ExogenousProcess",
    "JaxExogenousProcess",
    "deterministic_quadrature",
    "gauss_hermite_normal",
    "tensor_gauss_hermite",
    "smolyak_gauss_hermite",
    "exogenous_process_from_model",
    "next_exogenous_states_jax",
]
