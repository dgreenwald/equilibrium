"""
Equilibrium – Dynamic general-equilibrium solver in JAX
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _v

# Initialize settings early to configure JAX (compilation cache, x64 precision)
# before any JAX code is imported
from .settings import get_settings as _get_settings

_get_settings()

from . import blocks  # noqa: E402
from .estimation import (  # noqa: E402
    RWMC,
    EstimationResult,
    EstimParam,
    Prior,
    estimate,
    load_estimation,
)
from .io import (  # noqa: E402
    align_data,
    load_results,
    read_dated_csv,
    resolve_output_path,
    save_results,
)
from .model import LinearModel, Model, SteadyStateError  # noqa: E402
from .modspec import ModSpec  # noqa: E402
from .plot.plot import (  # noqa: E402
    plot_deterministic_results,
    plot_irf_results,
    plot_model_irfs,
    plot_paths,
)
from .run_item import RunItem  # noqa: E402
from .solvers._policy import PolicyData, evaluate_policy_jax  # noqa: E402
from .solvers.calibration import (  # noqa: E402
    CalibrationResult,
    FunctionalTarget,
    GridSearchResult,
    ModelParam,
    PointTarget,
    RegimeParam,
    ShockParam,
    calib_param_key,
    calibrate,
    calibrate_custom,
)
from .solvers.colloc_spec import CollocationSpec  # noqa: E402
from .solvers.collocation import solve_collocation  # noqa: E402
from .solvers.det_spec import DetSpec  # noqa: E402
from .solvers.egm import EGMIteration, EGMResult, solve_egm  # noqa: E402
from .solvers.egm_lifecycle import EGMLifecycleResult, solve_egm_backward  # noqa: E402
from .solvers.egm_spec import (  # noqa: E402
    Complementarity,
    EGMAdapter,
    EGMBoundaryPoint,
    EGMConstraint,
    EGMPoint,
    EGMSpec,
)
from .solvers.fitting import FitSpec, fit_label, run_fit  # noqa: E402
from .solvers.linear_spec import LinearSpec  # noqa: E402
from .solvers.markov import MarkovProcess, rouwenhorst  # noqa: E402
from .solvers.results import (  # noqa: E402
    CollocationIteration,
    CollocationResult,
    DeterministicResult,
    IrfResult,
    PathResult,
    SequenceResult,
    SeriesTransform,
    resolve_series_transform,
)
from .utils.io import (  # noqa: E402
    build_regime_steady_label,
    has_steady_state,
    latex_key,
    load_deterministic_result,
    load_linear_sequence_result,
    load_model_irfs,
    load_sequence_result,
    read_calibrated_param,
    read_calibrated_params,
    read_regime_steady_value,
    read_regime_steady_values,
    read_steady_value,
    read_steady_values,
    save_calibrated_params,
    save_calibrated_params_to_latex,
    save_steady_values_to_latex,
    steady_state_path,
    write_latex_property_list,
)

try:  # when installed (pip install equilibrium or -e .)
    __version__ = _v(__name__)
except PackageNotFoundError:  # running from a Git checkout w/out install
    __version__ = "0.0.0"

__all__: list[str] = [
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
    "__version__",
    "Model",
    "LinearModel",
    "SteadyStateError",
    "Prior",
    "RWMC",
    "EstimParam",
    "estimate",
    "load_estimation",
    "EstimationResult",
    "plot_paths",
    "plot_deterministic_results",
    "plot_model_irfs",
    "plot_irf_results",
    "resolve_output_path",
    "save_results",
    "load_results",
    "align_data",
    "read_dated_csv",
    "build_regime_steady_label",
    "has_steady_state",
    "read_steady_value",
    "read_steady_values",
    "steady_state_path",
    "read_regime_steady_value",
    "read_regime_steady_values",
    "read_calibrated_param",
    "read_calibrated_params",
    "save_calibrated_params",
    "save_steady_values_to_latex",
    "save_calibrated_params_to_latex",
    "latex_key",
    "write_latex_property_list",
    "load_model_irfs",
    "load_deterministic_result",
    "load_linear_sequence_result",
    "load_sequence_result",
    "blocks",
    "PathResult",
    "IrfResult",
    "DeterministicResult",
    "SequenceResult",
    "SeriesTransform",
    "resolve_series_transform",
    "ModSpec",
    "RunItem",
    "DetSpec",
    "LinearSpec",
    "calibrate",
    "calibrate_custom",
    "FitSpec",
    "run_fit",
    "fit_label",
    "calib_param_key",
    "CalibrationResult",
    "GridSearchResult",
    "PointTarget",
    "FunctionalTarget",
    "ModelParam",
    "ShockParam",
    "RegimeParam",
]
