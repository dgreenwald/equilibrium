"""Explicit economic inversion contracts and scalar EGM configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from .colloc_spec import _validate_integer, _validate_positive_real


class EGMPoint(NamedTuple):
    """Joint inverse in finalized model coordinates; valid includes feasibility."""

    x: jax.Array
    u: jax.Array
    valid: jax.Array


class MomentIntegrand(Protocol):
    def __call__(
        self,
        u_next: jax.Array,
        x_next: jax.Array,
        z: jax.Array,
        z_next: jax.Array,
        params: jax.Array,
    ) -> jax.Array: ...


class EGMInverse(Protocol):
    def __call__(
        self, x_next: jax.Array, z: jax.Array, moments: jax.Array, params: jax.Array
    ) -> EGMPoint: ...


@dataclass(frozen=True)
class EGMAdapter:
    moments_integrand: MomentIntegrand
    invert: EGMInverse
    n_moments: int
    control_names: tuple[str, ...]
    x_names: tuple[str, ...]
    z_names: tuple[str, ...] = ()
    coordinate: Literal["next_state"] = "next_state"

    def __post_init__(self) -> None:
        _validate_integer(self.n_moments, "n_moments", minimum=1)
        if not callable(self.moments_integrand) or not callable(self.invert):
            raise TypeError("adapter callbacks must be callable")
        for name in ("control_names", "x_names", "z_names"):
            names = tuple(getattr(self, name))
            if any(not isinstance(n, str) or not n for n in names) or len(
                set(names)
            ) != len(names):
                raise ValueError(f"{name} must contain unique nonempty names")
            object.__setattr__(self, name, names)
        if len(self.x_names) != 1 or not self.control_names:
            raise ValueError(
                "EGM requires one endogenous state and at least one control"
            )
        if self.coordinate != "next_state":
            raise ValueError("only the next_state coordinate convention is supported")

    def validate_point(
        self,
        u_next: jax.Array,
        x_next: jax.Array,
        z: jax.Array,
        z_next: jax.Array,
        params: jax.Array,
        *,
        integrated_moments: jax.Array | None = None,
    ) -> EGMPoint:
        """Check callback shapes, dtypes and finite output at a feasible probe."""
        integrand = jnp.asarray(
            self.moments_integrand(u_next, x_next, z, z_next, params)
        )
        moments = (
            integrand if integrated_moments is None else jnp.asarray(integrated_moments)
        )
        if integrand.shape != (self.n_moments,) or moments.shape != (self.n_moments,):
            raise ValueError("moments_integrand must return shape (n_moments,)")
        point = self.invert(x_next, z, moments, params)
        if not isinstance(point, EGMPoint):
            raise TypeError("invert must return EGMPoint")
        if point.x.shape != (1,) or point.u.shape != (len(self.control_names),):
            raise ValueError(
                "inverse must return all states and controls in model order"
            )
        if jnp.shape(point.valid) != () or jnp.asarray(point.valid).dtype != jnp.bool_:
            raise ValueError("inverse validity must be a scalar boolean")
        if not all(
            jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating)
            for a in (integrand, moments, point.x, point.u)
        ):
            raise ValueError("moments and inverse outputs must use floating dtypes")
        if not bool(point.valid) or not all(
            np.all(np.isfinite(a)) for a in (integrand, moments, point.x, point.u)
        ):
            raise ValueError("adapter probe returned invalid or nonfinite output")
        return point


@dataclass(frozen=True)
class EGMSpec:
    """Independent EGM settings; grids and initial policies are explicit inputs."""

    tolerance: float = 1e-6
    inverse_tolerance: float = 1e-8
    max_iterations: int = 500
    damping: float = 1.0
    initialization: Literal["steady", "linear"] | None = None
    quadrature_degree: int | tuple[int, ...] = 5
    quadrature_max_nodes: int | None = 100_000
    continuation_extrapolation: Literal["allow", "error"] = "allow"
    regrid_boundary: Literal["error", "linear"] = "error"
    verbose: bool = False

    def __post_init__(self) -> None:
        _validate_positive_real(self.tolerance, "tolerance")
        _validate_positive_real(self.inverse_tolerance, "inverse_tolerance")
        _validate_integer(self.max_iterations, "max_iterations", minimum=1)
        if (
            isinstance(self.damping, bool)
            or not np.isfinite(self.damping)
            or not 0 < self.damping <= 1
        ):
            raise ValueError("damping must satisfy 0 < damping <= 1")
        if self.initialization not in (None, "steady", "linear"):
            raise ValueError("initialization must be None, steady or linear")
        if self.continuation_extrapolation not in ("allow", "error"):
            raise ValueError("invalid continuation_extrapolation")
        if self.regrid_boundary not in ("error", "linear"):
            raise ValueError("invalid regrid_boundary")
        degrees = (
            self.quadrature_degree
            if isinstance(self.quadrature_degree, tuple)
            else (self.quadrature_degree,)
        )
        if not degrees:
            raise ValueError("quadrature_degree cannot be empty")
        for degree in degrees:
            _validate_integer(degree, "quadrature_degree", minimum=1)
        if self.quadrature_max_nodes is not None:
            _validate_integer(
                self.quadrature_max_nodes, "quadrature_max_nodes", minimum=1
            )
        if not isinstance(self.verbose, bool):
            raise ValueError("verbose must be boolean")


class EGMBoundaryPoint(NamedTuple):
    """A model-supplied control vector at an uncovered current target."""

    u: jax.Array
    valid: jax.Array
    binding: jax.Array


class Complementarity(NamedTuple):
    """Oriented nonnegative slack/multiplier pairs and remaining equalities.

    The author fixes signs/scales using the original model's residuals. A
    solution requires slack >= 0, multiplier >= 0, slack*multiplier == 0,
    zero equalities, and feasible=True. Empty equality arrays are supported.
    """

    slack: jax.Array
    multiplier: jax.Array
    equalities: jax.Array
    feasible: jax.Array


class BoundaryCallback(Protocol):
    def __call__(
        self, x: jax.Array, z: jax.Array, side: jax.Array, params: jax.Array
    ) -> EGMBoundaryPoint: ...


class ComplementarityCallback(Protocol):
    def __call__(
        self,
        u: jax.Array,
        x: jax.Array,
        z: jax.Array,
        residual: jax.Array,
        params: jax.Array,
    ) -> Complementarity: ...


@dataclass(frozen=True)
class EGMConstraint:
    boundary: BoundaryCallback
    diagnostics: ComplementarityCallback

    def __post_init__(self) -> None:
        if not callable(self.boundary) or not callable(self.diagnostics):
            raise TypeError("constraint callbacks must be callable")
