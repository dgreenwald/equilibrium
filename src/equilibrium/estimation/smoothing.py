"""Kalman-smoothed shocks and paths for a linearized model and observed data.

:func:`smooth_shocks` runs the Kalman filter and the state and shock smoothers
on a model's state space. It returns a :class:`SmoothedShocks` with:

- the smoothed path as a ``DeterministicResult`` (levels, with intermediates,
  plottable and saveable like any other path);
- the smoothed innovations, aligned with that path so that
  ``DetSpec.from_innovations(res.innovations, res.shock_names, ...)``
  replays it.

Timing convention (the same as deterministic paths): row 0 of ``result`` is
the initial state, and innovation row ``t`` hits result row ``t + 1``.

- ``initial="steady_state"``: the economy is exactly at steady state before
  the sample. Row 0 is the steady state, rows 1..T are the data periods, and
  there are T innovations (the first moves the economy into period 1).
- ``initial="unconditional"``: the pre-sample state is drawn from the
  unconditional distribution. Row 0 is the smoothed first data period, there
  are T rows and T - 1 innovations. Replaying needs ``ux_init`` / ``z_init``
  from row 0 (see :meth:`SmoothedShocks.replay_spec`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from ..solvers.results import DeterministicResult
from .likelihood import build_state_space
from .state_space import StateSpaceEstimates

INITIAL_MODES = ("steady_state", "unconditional")


@dataclass
class SmoothedShocks:
    """
    Result of :func:`smooth_shocks`.

    Attributes
    ----------
    result : DeterministicResult
        Smoothed paths in levels (``UX``, ``Z``, ``Y``), with steady states.
        Row 0 is the initial state (see module docstring).
    innovations : np.ndarray
        Smoothed innovations, shape ``(n_innovations, n_shocks)``. Row ``t``
        hits ``result`` row ``t + 1``. Inactive shocks are zero columns.
    shock_names : list of str
        Column names of ``innovations`` (the model's ``exog_list``).
    index : list
        Data period of each innovation row (from the data's index, or
        integer positions for array data).
    log_like : float
        Log-likelihood of the data.
    observables : dict
        ``{model_variable: data_column}`` used for the fit.
    active_shocks : list of str
        Shocks allowed to be nonzero.
    initial : str
        ``"steady_state"`` or ``"unconditional"``.
    """

    result: DeterministicResult
    innovations: np.ndarray
    shock_names: list[str]
    index: list = field(default_factory=list)
    log_like: float = float("nan")
    observables: dict[str, str] = field(default_factory=dict)
    active_shocks: list[str] = field(default_factory=list)
    initial: str = "steady_state"

    def to_frame(self):
        """Innovations as a pandas ``DataFrame`` indexed by data period."""
        import pandas as pd

        return pd.DataFrame(
            self.innovations, index=self.index, columns=self.shock_names
        )

    def replay_spec(self, **kwargs):
        """
        ``DetSpec`` whose linear sequence reproduces the smoothed path.

        Each innovation is an unanticipated shock (one regime per period). For
        ``initial="unconditional"``, the spec starts from ``result`` row 0.
        ``kwargs`` are passed to ``DetSpec.from_innovations``.
        """
        from ..solvers.det_spec import DetSpec

        if self.initial == "unconditional":
            kwargs.setdefault("ux_init", np.asarray(self.result.UX[0]))
            kwargs.setdefault("z_init", np.asarray(self.result.Z[0]))
        return DetSpec.from_innovations(self.innovations, self.shock_names, **kwargs)

    # -- persistence ----------------------------------------------------------

    def save(
        self,
        label: str,
        *,
        filepath: Optional[Union[str, Path]] = None,
        save_dir: Optional[Union[str, Path]] = None,
        overwrite: bool = True,
    ) -> Path:
        """
        Save to ``<save_dir>/smoothed_shocks/<model_label>_<label>.npz``.

        Load it back with :meth:`SmoothedShocks.load`.
        """
        from ..io.results import resolve_output_path, save_results

        path = resolve_output_path(
            filepath,
            result_type="smoothed_shocks",
            model_label=self.result.model_label,
            experiment_label=label,
            save_dir=save_dir,
        )
        res = self.result
        data = {"UX": res.UX, "Z": res.Z, "innovations": self.innovations}
        for name in ("Y", "UX_ss", "Z_ss", "Y_ss"):
            value = getattr(res, name)
            if value is not None:
                data[name] = np.asarray(value)
        metadata = {
            "model_label": res.model_label,
            "var_names": list(res.var_names),
            "exog_names": list(res.exog_names),
            "y_names": list(res.y_names),
            "shock_names": list(self.shock_names),
            "index": [_index_to_json(value) for value in self.index],
            "log_like": float(self.log_like),
            "observables": dict(self.observables),
            "active_shocks": list(self.active_shocks),
            "initial": self.initial,
        }
        return save_results(
            data, path, format="npz", metadata=metadata, overwrite=overwrite
        )

    @classmethod
    def load(
        cls,
        model_label: str,
        label: str,
        *,
        filepath: Optional[Union[str, Path]] = None,
        save_dir: Optional[Union[str, Path]] = None,
    ) -> "SmoothedShocks":
        """Load a result saved with :meth:`save`."""
        from ..io.results import load_results, resolve_output_path

        path = resolve_output_path(
            filepath,
            result_type="smoothed_shocks",
            model_label=model_label,
            experiment_label=label,
            save_dir=save_dir,
        )
        if not path.exists():
            raise FileNotFoundError(
                f"No smoothed shocks saved at {path}. Run smooth_shocks(...).save("
                f"{label!r}) for model {model_label!r} first."
            )
        loaded = load_results(path)
        meta = loaded.get("__metadata__", {})

        def optional(name):
            return np.asarray(loaded[name]) if name in loaded else None

        result = DeterministicResult(
            UX=np.asarray(loaded["UX"]),
            Z=np.asarray(loaded["Z"]),
            Y=optional("Y"),
            UX_ss=optional("UX_ss"),
            Z_ss=optional("Z_ss"),
            Y_ss=optional("Y_ss"),
            model_label=meta.get("model_label", model_label),
            var_names=meta.get("var_names", []),
            exog_names=meta.get("exog_names", []),
            y_names=meta.get("y_names", []),
            terminal_condition="kalman_smoother",
        )
        return cls(
            result=result,
            innovations=np.asarray(loaded["innovations"]),
            shock_names=meta.get("shock_names", []),
            index=meta.get("index", []),
            log_like=float(meta.get("log_like", float("nan"))),
            observables=meta.get("observables", {}),
            active_shocks=meta.get("active_shocks", []),
            initial=meta.get("initial", "steady_state"),
        )


def _index_to_json(value: Any) -> Any:
    """Make an index entry JSON-serializable (dates become ISO strings)."""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _observed_data(data, observables) -> tuple[dict[str, str], np.ndarray, list]:
    """Return ``{model_var: column}``, the data matrix, and the period index."""
    if isinstance(observables, Mapping):
        mapping = {str(k): str(v) for k, v in observables.items()}
    else:
        mapping = {str(name): str(name) for name in observables}
    if not mapping:
        raise ValueError("observables must name at least one model variable")

    if hasattr(data, "columns"):  # DataFrame
        missing = [col for col in mapping.values() if col not in data.columns]
        if missing:
            raise KeyError(
                f"Data columns {missing} not found; available: {list(data.columns)}"
            )
        y = data[list(mapping.values())].to_numpy(dtype=float)
        index = list(data.index)
    else:
        y = np.asarray(data, dtype=float)
        if y.ndim != 2 or y.shape[1] != len(mapping):
            raise ValueError(
                f"Array data must have shape (T, {len(mapping)}) with columns in "
                f"observables order; got {y.shape}"
            )
        index = list(range(y.shape[0]))
    if y.shape[0] < 2:
        raise ValueError("Data must have at least two periods")
    return mapping, y, index


def smooth_shocks(
    mod,
    data,
    *,
    observables: Union[Mapping[str, str], Sequence[str]],
    active_shocks: Optional[Sequence[str]] = None,
    initial: str = "steady_state",
    meas_err=None,
    in_deviations: bool = True,
    fixed_init=None,
) -> SmoothedShocks:
    """
    Recover smoothed shocks and paths from observed data with the Kalman smoother.

    Parameters
    ----------
    mod : Model
        Solved and linearized model. It is not modified.
    data : pandas.DataFrame or array, shape (T, n_obs)
        Observed series. Missing values (NaN) are allowed. A DataFrame's index
        labels the innovations; array columns follow ``observables`` order.
    observables : dict or list of str
        ``{model_variable: data_column}``, or model variable names that are
        also the data column names.
    active_shocks : list of str, optional
        Shocks allowed to be nonzero; the others get zero variance in the
        state space (the model's ``VOL_*`` parameters are left unchanged).
        Default: all shocks.
    initial : {"steady_state", "unconditional"}, default "steady_state"
        Pre-sample state: exactly the steady state, or a draw from the
        unconditional distribution. See the module docstring for the timing.
    meas_err : dict or array, optional
        Measurement error standard deviations ``{observable: sd}`` or a full
        covariance matrix. Default: none.
    in_deviations : bool, default True
        Whether ``data`` is in deviations from steady state (True) or in
        levels of the model variables (False).
    fixed_init : list, optional
        Passed to ``StateSpaceModel.unconditional_cov`` for
        ``initial="unconditional"``.

    Returns
    -------
    SmoothedShocks

    Examples
    --------
    >>> res = smooth_shocks(mod, df, observables={"log_y": "gdp"},
    ...                     active_shocks=["log_Z_til"])  # doctest: +SKIP
    >>> spec = res.replay_spec()          # nonlinear replay of the shocks
    >>> res.save("gdp_fit")               # doctest: +SKIP

    To fit parameters to moments of the smoothed paths, pass the smoother as
    a solution builder (``FunctionalTarget`` objectives evaluate the path):

    >>> def builder(candidate):           # doctest: +SKIP
    ...     return smooth_shocks(candidate, df, observables=obs).result
    >>> run_fit(mod, fit, solver="custom", solution_builder=builder)  # doctest: +SKIP
    """
    if initial not in INITIAL_MODES:
        raise ValueError(f"initial must be one of {INITIAL_MODES}, got {initial!r}")
    if not getattr(mod, "_linearized", False):
        raise RuntimeError("Model must be solved and linearized; call linearize()")

    mapping, y, index = _observed_data(data, observables)
    shock_names = list(mod.exog_list)
    if active_shocks is None:
        active = list(shock_names)
    else:
        active = list(active_shocks)
        unknown = sorted(set(active) - set(shock_names))
        if unknown:
            raise KeyError(f"Active shocks {unknown} are not model shocks")

    ssm = build_state_space(
        mod, observables=list(mapping), meas_err=meas_err, in_deviations=in_deviations
    )
    inactive = [i for i, name in enumerate(shock_names) if name not in active]
    if inactive:
        Q = np.array(ssm.Q, dtype=float)
        Q[inactive, :] = 0.0
        Q[:, inactive] = 0.0
        ssm = type(ssm)(A=ssm.A, R=ssm.R, Q=Q, Z=ssm.Z, H=ssm.H, b=ssm.b)

    if initial == "steady_state":
        n_state = ssm.A.shape[0]
        estimates = StateSpaceEstimates(
            ssm, y, x_init=np.zeros(n_state), P_init=np.zeros((n_state, n_state))
        )
        estimates.kalman_filter(init_is_pred=False)
    else:
        estimates = StateSpaceEstimates(ssm, y, fixed_init=fixed_init)
        if not estimates.valid:
            raise RuntimeError(
                "Unconditional state covariance is not defined (nonstationary "
                "model?); use initial='steady_state' or fixed_init"
            )
        estimates.kalman_filter(init_is_pred=True)
    estimates.state_smoother(disturbance_smooth=True)

    # eps_t = Q R' r_t is the shock into period t; with a steady-state start
    # the first one (t = 0) moves the economy from steady state into period 0.
    shocks = np.asarray(estimates.r @ ssm.QR.T, dtype=float)
    states = np.asarray(estimates.x_smooth, dtype=float)
    if initial == "steady_state":
        states = np.vstack([np.zeros((1, states.shape[1])), states])
        innovation_index = index
    else:
        shocks = shocks[1:]
        innovation_index = index[1:]

    return SmoothedShocks(
        result=_path_result(mod, states),
        innovations=shocks,
        shock_names=shock_names,
        index=innovation_index,
        log_like=float(estimates.log_like),
        observables=mapping,
        active_shocks=active,
        initial=initial,
    )


def _path_result(mod, states: np.ndarray) -> DeterministicResult:
    """Smoothed deviations ``[u, x, z]`` -> ``DeterministicResult`` in levels."""
    from ..solvers.linear import compute_linear_intermediates

    n_ux = mod.N["u"] + mod.N["x"]
    UX_ss = np.concatenate(
        [np.asarray(mod.steady_components["u"]), np.asarray(mod.steady_components["x"])]
    )
    Z_ss = np.asarray(mod.steady_components["z"], dtype=float)
    UX = states[:, :n_ux] + UX_ss
    Z = states[:, n_ux:] + Z_ss
    Y = compute_linear_intermediates(mod, UX, Z, deviations=False)
    Y_ss = compute_linear_intermediates(
        mod, UX_ss[np.newaxis, :], Z_ss[np.newaxis, :], deviations=False
    )[0]
    return DeterministicResult(
        UX=UX,
        Z=Z,
        Y=Y,
        UX_ss=UX_ss,
        Z_ss=Z_ss,
        Y_ss=Y_ss,
        model_label=mod.label,
        var_names=mod.var_lists["u"] + mod.var_lists["x"],
        exog_names=list(mod.exog_list),
        y_names=list(mod.var_lists.get("intermediate", [])),
        terminal_condition="kalman_smoother",
    )
