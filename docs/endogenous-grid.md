# Endogenous-grid policies

`solve_egm()` solves stationary scalar endogenous-state policies using an
explicit economic inverse. `solve_egm_backward()` applies verified one-period
updates backward from a terminal policy. Both reuse the original model's
transition and optimality equations as correctness checks. The existing
`Model.solve_nonlinear()` and `CollocationSpec.algorithm` retain their
collocation semantics.

## Adapter and grids

An `EGMAdapter` supplies:

- `moments_integrand(u_next, x_next, z, z_next, params) -> (n_moments,)`;
- `invert(x_next, z, moments, params) -> EGMPoint(x, u, valid)`;
- the number of moments and exact finalized state/control name ordering.

Arrays retain their vector dimensions, including one-control models and empty
exogenous-state blocks. Callbacks must use JAX operations and explicit
parameters, return every control, and use finalized transformed coordinates.
For example, a model with `log_K` must recover log capital. Callback closures
should contain fixed algebra and metadata, not mutable model parameters.

The supported future coordinate is the original transition's next endogenous
state, known before next-period innovations. The inverse must produce a
strictly increasing scalar current-state grid in every exogenous slice. EGM
moments can differ from the original model's expectation variables: do not
feed dummy current states or controls into the original expectation integrand.
Unfactorable current-state dependence requires another method.

The target and future grids are independent inputs:

```python
from equilibrium.approx import make_tensor_chebyshev

approximation = make_tensor_chebyshev(
    dimension=2, lb=[-2.1, -.03], ub=[-1.5, .03], n_points=(5, 3)
)
# For a smooth model with an adapter in [log_K, Z_til] coordinates:
# result = model.solve_egm(
#     adapter=adapter, approximation=approximation,
#     future_grid=np.linspace(-2.4, -1.2, 500),
#     spec=EGMSpec(initialization="steady", tolerance=2e-5),
# )
```

Chebyshev targets must form full endogenous lines at every exogenous slice.
Grid construction and basis inversion stay in NumPy; repeated nodal projection
uses the prepared immutable JAX operator. Chebyshev `initial_coefficients`
use the existing basis layout. `NodalGrid` coefficients instead contain policy
values at `get_grid_points()`, with shape `(n_nodes, n_controls)`.

Supply explicit coefficients or choose `initialization="steady"` or
`"linear"`. Initial coefficients conflict with either initializer. An explicit
policy, grid, and finalized base parameters need no steady state. A steady or
linear initializer still needs a solved steady state. EGM requires JAX x64.

## Borrowing-constrained example

This complete example uses log utility, income in levels, and timing
`a_next = R * (a + income - consumption)`. The Euler equation is
`beta * R * consumption / consumption_next - 1 = 0` in the interior.

```python
import jax.numpy as jnp
import numpy as np
from equilibrium import (
    Model, EGMAdapter, EGMPoint, EGMSpec, EGMConstraint,
    EGMBoundaryPoint, Complementarity,
)
from equilibrium.approx import NodalGrid

model = Model(label="egm_household")
model.params.update(beta=.9, R=1.05, income=1.)
model.rules["transition"] += [("a", "R*(a+income-c)")]
model.rules["expectations"] += [("Euler", "beta*R*c/c_NEXT")]
model.rules["optimality"] += [("c", "Euler-1")]
model.finalize()
names = tuple(model.var_lists["params"])
bi, ri, yi = [names.index(n) for n in ("beta", "R", "income")]

def moments(c_next, a_next, z, z_next, p):
    return p[bi] * p[ri] / c_next

def invert(a_next, z, m, p):
    c = 1 / m
    return EGMPoint(c + a_next / p[ri] - p[yi], c, jnp.all(m > 0))

def boundary(a, z, side, p):
    # side=-1 below the endogenous range, +1 above it.
    return EGMBoundaryPoint(a + p[yi], side < 0, jnp.array(True))

def diagnostics(c, a, z, residual, p):
    slack = p[ri] * (a + p[yi] - c)
    return Complementarity(
        slack, -residual, jnp.empty(0),
        jnp.all(c > 0) & jnp.all(slack >= -1e-10),
    )

adapter = EGMAdapter(moments, invert, 1, ("c",), ("a",))
constraint = EGMConstraint(boundary, diagnostics)
grid = NodalGrid(np.linspace(0, 4, 101))
result = model.solve_egm(
    adapter=adapter, constraint=constraint, approximation=grid,
    future_grid=np.linspace(0, 8, 2001),
    initial_coefficients=np.ones((101, 1)),
    spec=EGMSpec(tolerance=3e-4),
)
assert result.converged, result.failure_reason
c = result.evaluate_states([[0.], [2.]])
errors, binding, feasible = result.complementarity_at(result.target_points)
```

A constrained solve requires `NodalGrid` and explicit callbacks. The boundary
callback supplies the entire control vector, validity and binding flags; it
only replaces uncovered targets when valid. `Complementarity` contains
nonnegative slack/multiplier pairs, any remaining equality residuals, and a
feasibility flag. Choose signs and normalization from the original model's
residual convention. Here the multiplier is `-residual`, since the Euler
residual is nonpositive at the borrowing limit. Binding points need not satisfy
zero Euler equalities. The violation measure checks negative slack, negative
multipliers, absolute slack-times-multiplier, remaining equalities, and
feasibility. `complementarity_at()` also returns binding and feasibility masks.

## Gaussian and categorical processes

Gaussian models reuse `ExogenousProcess` and existing quadrature. Explicit
`process=` and `quadrature_rule=` inputs are supported. Innovation impact is
applied once. Tensor quadrature is the EGM default; custom signed rules remain
subject to moment validity checks supplied by the adapter.

For Markov income:

```python
from equilibrium import rouwenhorst

process = rouwenhorst(.9, .2, 5, name="log_income")
# Add log_income to the model with model.add_exog("log_income").
# Use income=np.exp(log_income) in the budget equation.
# Finalize with model.finalize(process=process).
markov_grid = NodalGrid(np.linspace(0, 10, 101), categories=process.states)
```

`MarkovProcess(names, states, transition)` accepts categorical state rows and
`P[i,j] = Pr(z_next=states[j] | z=states[i])`. Both name order and state-row
order must match the model and categorical grid exactly. Probabilities must be
finite, nonnegative and row stochastic. Policies interpolate only in the
endogenous state. Unknown categories yield invalid evaluations; indices are
never treated as continuous coordinates. Gaussian quadrature and linear
initialization are rejected for Markov models, and Markov finalization does
not require `PERS_*` parameters or support linearization. Automatic Gaussian
domains do not apply; supply explicit grids.

The audited stochastic benchmark uses Eggo's log-income calibration but
explicitly converts log income to income levels, correcting its smoke
fixture's coordinate ambiguity. Eggo is neither a dependency nor the
correctness oracle.

## Backward induction and period parameters

Using the deterministic household model above:

```python
terminal = (grid.get_grid_points()[:, :1] + .2)
life = model.solve_egm_backward(
    adapter=adapter, constraint=constraint, approximation=grid,
    future_grid=np.linspace(0, 20, 2001),
    terminal_coefficients=terminal,
    parameters=[
        {"income": .8, "R": 1.04},
        {"income": .4, "R": 1.10},
    ],
    spec=EGMSpec(tolerance=3e-4),
)
assert life.converged, life.failure_period
period_zero = life.policies[0]
```

Each mapping overrides the finalized base parameters for that period. Ordered
parameter arrays are also accepted. All snapshots are copied before solving;
derived parameters continue to be evaluated by compiled rules and cannot be
overridden separately. The original model callables receive that period's
parameter vector for both current and future intermediates. If an equation
needs next-period parameter values, represent those explicitly in the current
vector; this API does not silently change the model's expectation signature.
The target representation and process stay fixed over the horizon.

Each backward step holds its continuation policy fixed, checks inverse
identities, and checks the projected current policy against that continuation.
It does not iterate to a stationary fixed point. Stationary damping and
initializers are rejected in backward solves. The terminal policy is copied
and preserved. Results are chronological, with explicit `periods`; a failure
returns the attempted period plus the solved suffix and does not attempt
earlier periods. An empty horizon returns only the terminal policy.

## Diagnostics and boundaries

Stationary convergence requires both an undamped normalized nodal policy defect
and a freshly evaluated original-model residual (or complementarity violation)
within tolerance. Small damping alone cannot imply convergence. Ordinary
optimality residuals and inverse-identity checks use model units; authors
should scale equations appropriately. After regridding/projection, errors
need not be as small as at the endogenous inverse points.

`continuation_extrapolation="allow"` permits finite future states outside the
policy domain; `"error"` rejects them. Regridding defaults to an error for
uncovered targets. `regrid_boundary="linear"` deliberately extrapolates an
end segment; it does not clamp endpoints or impose a borrowing constraint.
Constraint callbacks are a separate economic boundary rule. Nonfinite
intermediates always fail independently of extrapolation. Failure diagnostics
identify the iteration and, where applicable, the exogenous slice. An invalid
update preserves the last accepted policy.

Results retain parameter, process, quadrature, compiled-function and policy
snapshots. `residuals_at(states)` recomputes the original equations at arbitrary
points; lifecycle results use the continuation snapshot from that period.
For JAX evaluation use the intentional array-only boundary:

```python
from equilibrium import evaluate_policy_jax
values = evaluate_policy_jax(*result.policy_data, jnp.array([[.5]]))
```

Host `evaluate_states()` returns NumPy arrays and retains singleton control
axes. Nodal interpolation and categorical lookup are nonsmooth at knots and
branch changes. No gradients of the converged solver or performance speedup
are promised. Tests separately check endogenous inverse identities, projection
error, off-grid refinement, and independent forward references. Sparse-target,
partial/multidimensional EGM, Newton refinement, simulation and estimation
integration remain outside this implementation.
