# Endogenous grid methods in Equilibrium

Implementation status (2026-12-04): stages 1–6 are implemented and verified.
Stage 7 is excluded at the user's request. See the
[EGM user guide](endogenous-grid.md) for the implemented APIs.

Revised after reviewing the completed Phase 3 implementation, 2026-12-04.
No implementation changes accompany this document. The original assessment
also examined the source and examples in `/home/dan/dev/eggo`. Existing
collocation APIs are identified below; EGM names and signatures remain proposals.

## Recommendation

**Yes: add EGM as a specialized nonlinear policy-update method inside
Equilibrium, sharing model evaluation, expectation integration, policy
representation, and diagnostics with collocation.** Keep the economic inversion
explicit and supplied by the model author. Do not attempt to infer an EGM solver
for every model from its equilibrium residuals.

The existing decomposition into transition, expectations, and optimality is a
good foundation. EGM changes how a policy update is constructed; it does not
require another model language, parameter system, or simulation framework.
Carroll's original method motivates replacing repeated root finding with an
invertible policy update on an endogenous state grid. [Original paper](https://www.econ2.jhu.edu/people/ccarroll/EndogenousGridpoints.pdf)

The strongest initial scope is one endogenous state, potentially several
controls, and deterministic or existing Gaussian exogenous dynamics. This
captures a useful class of growth and consumption-saving models while keeping
regridding unambiguous. Discrete Markov income, binding constraints, finite
horizons, and multiple endogenous states need explicit extensions described
below. Their costs should not be hidden behind an `algorithm="egm"` switch.

Integrate the design lessons from Eggo rather than adding Eggo as a dependency
or copying its complete solver/interpolator/integrator hierarchy. Eggo is a
useful prototype, but its NumPy array conventions and subclass interface would
otherwise create a second execution architecture.

## What exists in this checkout

The global policy solver is now implemented in
[`solvers/collocation.py`](../src/equilibrium/solvers/collocation.py), with public
`solve_collocation()`, `Model.solve_nonlinear()`, `CollocationSpec`,
`CollocationIteration`, and `CollocationResult`. Time iteration, stacked Newton,
and hybrid solving all exist. EGM no longer needs to wait for a forward solver.

| Component | Existing functionality to reuse | Remaining EGM work |
| --- | --- | --- |
| `colloc_spec.py` | Ordered dimensions, process resolution, explicit/automatic domains, conditional linearization | Extract common validation while retaining collocation's solved-steady-state contract |
| `_prepare_collocation()` | Chebyshev construction, immutable JAX arrays, basis inverse, frozen parameter copy, quadrature, steady/linear/coefficient initialization | Split preparation into reusable pieces; do not require `CollocationSpec` to prepare EGM |
| `_build_residuals()` | Forward transition, continuation policy evaluation, integration, point/batched optimality residuals, next-state domain diagnostics | Expose expectations and arbitrary-point batches; separate finite-state checks from extrapolation policy |
| `_build_point_solver()` | Masked, batched JAX Newton and independent backtracking | Retain for collocation; ordinary EGM replaces this operation with inversion/regridding |
| `_time_iteration()` | JAX nodal projection, damping, fresh full residual check, history and failure preservation | Share small acceptance/projection helpers as needed; retain distinct EGM failure diagnostics |
| `_stacked_newton()` / `_solve_stages()` | Dense Newton, allocation guard, hybrid stage orchestration | Optional refinement of a compatible smooth EGM solution already has an implementation |
| `CollocationResult` | Defensive policy/array copies, `evaluate_states()` and `evaluate(x,z)`, names, history, residual/domain summaries | Reuse policy payload/evaluation, preserving public fields; add EGM-specific result metadata |
| `approx` and `quadrature.py` | Stateless Chebyshev evaluation; NumPy setup; Gaussian and deterministic integration | Add irregular endogenous-grid regridding, then constrained nodal/Markov support separately |

The implementation requires JAX x64. Outer algorithm loops are Python; point
Newton and residual kernels use JAX. Projection itself already remains in JAX.
`CollocationResult.evaluate_states()` is a host-facing NumPy API, not a callable
for use inside EGM's JIT kernel. Use `evaluate_jax()` with explicit policy data.

The new tests cover analytic policies, all three algorithms, failure paths,
projection parity and derivatives, and a real stochastic growth model. They
provide the regression baseline for extraction. Simulation, nonlinear IRFs,
and public off-grid residual sampling remain outside Phase 3. The generic
`newton.py` and calibration-oriented `fitting.py` need not be repurposed.

## The mathematical contract that must be added

Write the current forward model as

\[
x'=h(u,x,z;p),\qquad
E=\sum_q w_q g(u,x,z,u'(x',z'_q),x',z'_q;p),\qquad
f(u,x,z,E;p)=0.
\]

These correspond to `Model.transition`, `Model.expectations`, and
`Model.optimality`. In particular, **the existing expectation integrand accepts
both current controls and current endogenous states**. It is not generally a
function of future quantities alone.

For ordinary EGM, introduce a future-state grid point `a` (equal to `x'` in the
first implementation), compute sufficient expected quantities

\[
M(a,z)=\sum_q w_q\,
\widetilde g(u'(a,z'_q),a,z,z'_q;p),
\]

then use a model-specific inverse

\[
(x^*,u^*)=I(a,z,M;p).
\]

The inverse must satisfy the original transition and interior optimality
conditions. The number and interpretation of entries in `M` need not equal the
model's `E`: some models factor current-state terms out of an expectation.
Always validate by recomputing the original `E` with the recovered `x*` and
`u*`, then evaluating the original `f` and `h`.

### Eligibility and limitations

1. Expectations must be computable before the unknown current `x` and `u`.
   Dependence on known current `z` is fine. Factorable current-state dependence
   can be supported through sufficient moments. Unfactorable dependence
   requires a different algorithm or a nested solve and loses the basic EGM
   advantage.
2. The inverse must recover **all** model controls and the endogenous state,
   with the same names, order, timing, and transformed coordinates as the
   finalized model. An inverse for consumption alone is insufficient if the
   model also includes labor or other controls.
3. The mapping from future grid coordinate to current state must be single
   valued and suitable for interpolation. For the first release require a
   strictly increasing scalar endogenous grid at each current `z`.
4. Inequality constraints require a constrained branch and complementarity
   diagnostics. Interior Euler equalities do not hold on a binding branch.
5. The present transition signature has no next-period innovation argument.
   Start with `a=x'` known before the shock. A post-decision grid whose next
   beginning-of-period state also depends on `z'` requires a later explicit
   mapping `x'=H(a,z,z')`; do not silently conflate these coordinates.

For example, under the timing convention `a' = R(a + y(z) - c)`, CRRA
consumption has

\[
M=\beta R\,\mathbb E[c'(a',z')^{-\gamma}\mid z],\quad
c^*=M^{-1/\gamma},\quad a^*=c^*+a'/R-y(z).
\]

This matches the timing used by Eggo's consumption-saving examples. Under the
alternative convention `a'=Ra+y-c`, the inverse is `(a'+c-y)/R` instead.
Use transition-identity tests to catch this difference. Also establish whether
income states represent log income or income levels before porting fixtures.

## Proposed architecture with minimal duplication

### 1. A small explicit EGM adapter

Introduce `solvers/egm_spec.py` for validated configuration and a typed adapter
defined by a `Protocol` or a frozen callback container. Suggested pointwise
contracts, with batching performed by the solver:

```python
# Each argument is an array in finalized model coordinates.
moments_integrand(u_next, x_next, z, z_next, params) -> moments
invert(x_next, z, moments, params) -> EGMPoint
# EGMPoint: x (n_x,), u (n_u,), valid (scalar boolean)
```

Keep the inverse joint: models may not be able to compute `u*` before `x*`.
An Eggo-style pair of `compute_optimal_policy` and `compute_endogenous_state`
functions can be wrapped in `invert` when the sequential decomposition works.
Record the moment dimension, state/control name ordering, and supported
coordinate convention in adapter metadata. Validate shapes and finite outputs
on representative points before iteration; runtime failures still need masks
and diagnostics.

The callback author supplies economic inversion, not integration, iteration,
or ordinary policy evaluation. This leaves only unavoidable model-specific
algebra duplicated. Reuse the forward model's equations as the authoritative
correctness check.

Do not pass dummy zeros for `u,x` to the existing expectation function and
assume it is independent of them. It also computes current intermediates,
which may be invalid at dummy values. A future compiler extension could
construct a future-only integrand using a transitive dependency analysis of
rules and intermediates. Sampling zero derivatives is not proof of independence.

### 2. Shared nonlinear support, extracted narrowly

Extract an internal `solvers/_nonlinear.py` (or similarly named module) from
the completed solver, preserving private wrappers during migration, containing:

- Ordered model metadata and parameter snapshots.
- Common process/quadrature resolution and conditional future-state generation.
- A policy evaluator callback bound to immutable approximation data, with
  coefficients supplied explicitly as an array argument.
- Original-model expectation and optimality residual evaluation at arbitrary
  current states and controls.
- Small convergence, finite-value, and domain-diagnostic helpers.

Move the relevant helpers out of `colloc_spec.py` only when both callers need
them. Keep `CollocationSpec` and its current semantics intact, using a wrapper
around shared validation where needed. Do not inherit `EGMSpec` from it:
stacked-Newton limits, hybrid settings, and pointwise Newton tolerances are not
EGM configuration.

Separate “finalized model and valid explicit parameters” from “solved steady
state available.” Preserve collocation's current steady-state requirement.
For EGM, require a steady state or linearization only when the chosen
initialization/domain needs it. Explicit grids, parameters, and a feasible
initial or terminal policy should eventually work without either. The first
adapter implementation can use the ordinary solved-model parameter snapshot;
supporting lifecycle models without a steady state requires an explicit tested
parameter-packing path, including derived parameters.

Do not build a universal solver superclass. Share the policy update inputs and
diagnostics, then keep algorithm-specific kernels small. Keep the existing Python outer drivers initially. Extract a shared driver only
if both implementations demonstrate a useful common contract; copying the
pointwise Newton loop into EGM or rewriting working stage orchestration is
unnecessary. Stacked Newton remains a separate driver.

### 3. Regridding is separate from policy approximation

There are three different grids:

- The fixed current-state grid where the returned policy is represented.
- The fixed future-state grid used for the EGM calculation.
- The endogenous current-state grid returned by the inverse, changing with
  the policy iterate and current `z`.

They can share coordinates, but the API should name them separately. In
particular, `Function.fit(values)` fits values at its own fixed nodes; it does
not accept arbitrary endogenous abscissae. Mutating a `Scheme` each iteration
would invalidate its precomputed basis inverse.

Add a small pure JAX irregular-grid interpolation primitive, for example in
`approx/regrid.py`, accepting scalar abscissae and vector-valued ordinates.
Its NumPy setup/validation and JAX numerical evaluation should follow the
existing split. Start with linear interpolation, explicit boundary handling,
and monotonicity checks. Do not expand the whole basis hierarchy to implement
this one operation.

For the initial continuous-state implementation:

1. Use a common increasing future `x'` grid and tensor Chebyshev target grid
   in `[x,z]`, with one endogenous dimension.
2. At each unique current `z` slice, integrate and invert along the future grid.
3. Interpolate `(x*,u*)` onto the current `x` nodes for that slice.
4. Restore target-node ordering and apply the fixed interpolation operator
   in JAX; pass the resulting coefficients explicitly to `evaluate_jax()` for
   the next update.

Prepare the operator once with NumPy and reuse the same stateless JAX
projection already used by `_time_iteration()` and initialization. `Function.fit()` remains the NumPy
convenience API and parity reference. This avoids a host round trip for each
fit without moving grid construction or basis inversion into JAX. Benchmark
small CPU workloads before claiming a performance benefit. See the
[Phase 3 contract](nonlinear-phase-3.md#setup-and-repeated-nodal-projection)
for the inverse/factorization distinction and required validation.

Tensor nodes make slices clear. A later sparse-grid target can be supported
by grouping target rows by their `z` coordinates and computing a full EGM
future-state line for each group. Sparse target nodes do not themselves supply
those lines. This is possible but can reduce expected sparse-grid savings;
benchmark before advertising it.

Global Chebyshev interpolation can introduce overshoot near kinks, even if the
regridding step preserves monotonicity. For constrained consumption-saving
models, add a nodal piecewise-linear policy representation and a small common
evaluation interface. Keep Chebyshev's existing API and coefficient layout
unchanged. This is a justified second representation, not a reason to rewrite
all approximation machinery in the first milestone.

### 4. Expectations and exogenous processes

Reuse `ExogenousProcess`, `QuadratureRule`, their `as_jax()` conversions, and
`next_exogenous_states_jax()`. Volatility/correlation is applied exactly once
through `innovation_impact`. Cache quadrature and, for a stationary process,
the conditional `z'` arrays for fixed current `z` nodes.

With `A` future endogenous nodes, `J` current exogenous slices, `Q` quadrature
nodes, and `K` moments, use explicit arrays such as
`u_next[A,J,Q,n_u]`, `integrand[A,J,Q,K]`, and `M[A,J,K]`. The no-exogenous-state
case retains `J=Q=1` and zero-length `z` axes; do not squeeze away control or
moment dimensions. Vectorize or chunk over these dimensions according to
memory needs.

For discrete Markov income, add a separate validated process container with
state values and row-stochastic `P[i,j] = Pr(z'=j | z=i)`. Reduce future
integrands along `j` (the scalar case is `values @ P.T`). Validate finite,
nonnegative probabilities, row sums, and exact state ordering. Do not disguise
the chain as Gaussian innovation nodes or interpolate across categorical
state indices.

Initially a Markov adapter can share the same conditional-nodes/weights
boundary without extending linearization. `Model.finalize()` currently assumes
`PERS_*` entries for every exogenous variable, and automatic domain resolution
assumes a linear Gaussian process. Supporting Markov states cleanly therefore
also requires explicit model lifecycle/process metadata work. Keep that a
separate milestone; temporary fake persistence parameters should not become
the public interface. Rouwenhorst construction can follow once the explicit
transition-matrix path is correct.

### 5. One update kernel, two uses

Implement `egm_step` as a pure array calculation through expectations,
inversion, and regridding, returning target values plus diagnostics. The shared
JAX projection maps target values to coefficients. Parameters and next-policy
coefficients are explicit; no mutation of model rules, `Function.coefficients` inside tracing,
or model state inside JIT.

Stationary solution repeats this operation with optional damping of fixed-node
policy values. Check the undamped fixed-point defect as well as the actual
update: very small damping must not produce false convergence. Return a clear
failure status for nonfinite policies, invalid inversions, invalid endogenous
grids, exhausted iteration limits, or unacceptable residuals.

Finite-horizon solution uses exactly the same operation backward from an
explicit terminal policy. Provide current and next parameter snapshots where
the economics needs both; the stationary callback can use identical snapshots.
Recompute conditional nodes when the process varies over time. Do not require
stationary covariance domains or a stationary fixed point for this mode.
Introduce this extension after the stationary adapter is stable.

### 6. Results and public entry points

Initially expose an explicit function, conceptually:

```python
result = solve_egm(
    model,
    adapter=egm_adapter,
    spec=egm_spec,
    future_grid=x_next_nodes,
    approximation=target_approximation,
    initial_coefficients=initial_coefficients,
    process=process,
    quadrature_rule=quadrature_rule,
)
```

Require a feasible initial policy or a deliberate steady/linear initializer;
zeros are generally invalid inputs to inverse marginal utility. Reject
conflicting configuration and explicit inputs using the same approach as
collocation setup.

Preserve the existing `CollocationResult` public constructor and attributes.
Extract a small internal Chebyshev policy payload/evaluation helper for use by
both it and `EGMResult`, rather than replacing it with a new public base class.
Keep defensive copies and the existing single/batch shape contracts. EGM
history needs inversion validity, grid coverage, and undamped policy defect;
it should not fabricate `time_iterations`, `newton_iterations`, or Newton
failure codes. Introduce a broader policy protocol when the nodal constrained
representation is actually added. Do not subclass `PathResult`.

The existing result stores the solver spec but not the resolved process,
quadrature, or parameter snapshot. Preserve those snapshots in a shared
solution context before adding reproducible post-solve Euler diagnostics;
otherwise custom process inputs or later model changes can alter the check.
Callable model structure must also be fixed or changes explicitly rejected.

Keep `Model.solve_nonlinear(spec=None, **kwargs)` working unchanged for current
callers. Start with public `solve_egm()` and optionally `Model.solve_egm()`.
A later keyword-only solver-family dispatch can be added compatibly; do not
add EGM to `CollocationSpec.algorithm` or reinterpret existing positional specs.

EGM-to-Newton refinement can already call `solve_collocation()` with
`algorithm="newton"`, the same `approximation`, `process`, `quadrature_rule`,
and `initial_coefficients`. If representation or grid differs, evaluate EGM on
the collocation nodes and project first. Preserve the Newton size guard and
compare errors before accepting refinement. Constrained solutions need an
appropriate residual system before Newton refinement can be offered.

## Boundaries and failure handling

Reject duplicate, nonfinite, or folded endogenous grids with the offending
slice and iteration. Silently sorting a folded grid can combine distinct
economic branches. A known globally decreasing parameterization could be
explicitly reversed in a later adapter, but should not be guessed. Multiple
branches need selection or an upper-envelope algorithm, beyond initial scope.

Distinguish three boundary questions: evaluating the next policy outside its
domain, regridding a target outside the recovered endogenous range, and an
economic borrowing/feasibility constraint. Give each an explicit policy.
Default to an error for uncovered EGM target nodes unless a model boundary
callback or deliberate extrapolation rule is supplied. Record coverage and
extrapolation magnitudes. Eggo's default `np.interp` endpoint clamping must not
silently become an economic boundary condition.

For a borrowing bound `a' >= a_min` under the example timing, constrained
consumption is `c=a+y-a_min/R`. A constrained callback must recover the whole
control vector and enforce feasibility, join it to the interior branch, and
report the binding mask. Verify complementary slackness and the correct Euler
inequality sign using the model's residual convention. Do not demand a zero
interior Euler residual at constrained points.

Smolyak quadrature can have signed weights. It may produce invalid nonpositive
expected marginal utility despite positive pointwise inputs; check moment
admissibility rather than assuming Gaussian expectations are always safe.
Default initial EGM examples to positive-weight tensor quadrature.

JAX can differentiate policy evaluation and interpolation away from knots,
but changing interval indices, active constraints, and branch selection are
nonsmooth. Do not promise smooth derivatives of the converged EGM solution or
plug-and-play estimation gradients in the first release.

## Implementation sequence and acceptance criteria

### Recommended changes to the completed solver

The following are review recommendations, not changes made in this pass.

**Correctness: reject nonfinite next states independently of extrapolation.**
In `collocation.py`, `_strict_violation()` returns immediately when
`extrapolation="allow"`. `_build_residuals().diagnostics()` can then return a
NaN maximum, while `solve_collocation()` still reports convergence if the
optimality residual is finite. This is reproducible with a transition returning
NaNs, an expectation integrand returning zeros, and `optimality = u - 1`:
the public solve returned `converged=True`, residual approximately `1.8e-15`,
and `max_extrapolation=nan`. The residual need not depend on every invalid
intermediate, particularly with empty or inactive expectation blocks.

Allowing extrapolation should permit finite states outside the approximation
box, not invalid states. Add a separate validity mask for next states (and
continuation values/integrands where applicable), check it before accepting an
initial or updated policy in every algorithm, and retain the last valid policy
on failure. Add regression coverage for both extrapolation settings and the
already-converged initial-policy path. Keep nonfinite-state counts distinct
from out-of-domain counts. EGM needs the same checks on its future grid and
recovered current grid, so this belongs in shared diagnostics.

**First extraction: split `_prepare_collocation()` by responsibility.**
Extract immutable approximation preparation (data, points, projection),
quadrature selection/validation, and policy initialization. Pass explicit
resolved dimensions, bounds, and parameters rather than an entire
`CollocationSpec` to common numerical helpers. Keep the prerequisite resolver,
Newton allocation guard, algorithm dispatch, and public input conflict checks
in the collocation wrapper. Preserve x64 validation. A one-line projection
does not require a public abstraction; sharing the prepared operator is enough.

**Second extraction: make the forward residual engine independent of the
solve grid.** `_Residuals.point(u,state,coefficients)` already accepts arbitrary
current states. Its `batched()` and `diagnostics()` bind `data.points`, and the
expectation reduction is nested inside `point()`. Extract an expectation
function plus batched residual/diagnostic functions taking explicit validation
points and, when needed, supplied controls. Let existing collocation wrappers
bind the collocation nodes. Keep approximation data, coefficients, parameters,
and process arrays explicit; close over only model callables and dimensions.
This provides off-grid EGM checks without rebuilding a solver setup or
re-linearizing the model. EGM moments still require their own integrand because
the original forward integrand can depend on the unknown current policy.

**Reuse result evaluation through composition.** `CollocationResult` is now a
public API with algorithm-specific fields and a NumPy-facing evaluator. Share
its immutable Chebyshev policy representation and validation with `EGMResult`,
not its entire constructor. Expose an intentional array-only policy data
boundary rather than requiring users to reach into `_approximation_data`.
Persist resolved process, rule, and parameter snapshots for reproducible
diagnostics; the current spec alone cannot reconstruct custom inputs.

**Keep convergence semantics explicit.** The current time-iteration code
checks both damped coefficient change and a freshly recomputed full residual;
this already prevents small damping alone from producing success. It is not
necessary to replace that safeguard to add EGM. EGM should additionally report
its undamped nodal fixed-point defect because regridding and constraints have
their own approximation error. Share acceptance helpers only where their
definitions coincide, and do not impose coefficient-based convergence on a
future nodal representation.

**Optional performance improvement, separate from the EGM prerequisite.**
`_build_point_solver()` evaluates every backtracking trial through
`max_backtracks + 1`, even after all active nodes have accepted a step. A
bounded loop with a conditional skip when no unresolved valid nodes remain
could avoid unnecessary residual/quadrature work. Preserve the documented
bounded-loop choice and independent masks; benchmark before changing it. This
affects the forward reference solver, not the EGM inversion kernel.

### First EGM benchmark: reuse the stochastic growth fixture

Promote the existing `stochastic_growth` fixture in `test_collocation.py` to a
shared fixture when EGM tests are added. It uses full depreciation, log utility,
state `log_K`, and investment control `I`, with exact policy
`I = alpha * beta * Z * K**alpha`. It exercises the real rule compiler and a
current-consumption term inside the original expectation integrand.

For a future grid in `log_K_next`, use these adapter identities:

```text
K_next = exp(log_K_next)
c_next = Z_next * K_next**alpha - I_next
M = beta * E[alpha * Z_next * K_next**(alpha - 1) / c_next | z]
c_star = 1 / M
I_star = K_next
log_K_star = log((c_star + I_star) / Z) / alpha
```

Here `Z = Z_bar + Z_til`; use the fixture's exogenous convention rather than
exponentiating its shock. Verify positive consumption/productivity and finite
moments before inversion. The adapter returns `log_K_star`, not capital in
levels, and the original transition must recover `log_K_next`.

Compare EGM to the analytical policy and production collocation on a common
off-grid validation set. Vary future-grid density separately from target
polynomial degree to distinguish regridding error from projection error.
Choose and document future-grid coverage explicitly: it must cover the target
current domain after inversion, while evaluating continuation policies may
require deliberate extrapolation. Do not hide a coverage failure with endpoint
clamping. Repeat with zero volatility for a deterministic benchmark.

The fixture's original `E` divides by current marginal utility, whereas EGM's
`M` does not. This makes it a concrete test of the moment-versus-model-expectation
distinction. It is a stronger first integration benchmark than duplicating an
Eggo smoke test or using only a synthetic callable model.

### Stages

| Stage | Concrete changes after approval | Acceptance gate |
| --- | --- | --- |
| 1. Shared foundation | Extract existing setup/residual/policy helpers; add arbitrary-point diagnostics and unconditional finite-state validation; preserve public collocation behavior | Existing 113 collocation/spec/residual tests pass; new nonfinite-transition and off-grid checks pass; result snapshots reproduce diagnostics |
| 2. Adapter and regridding | Add `egm_spec.py`, typed callback contracts, `approx/regrid.py`; one scalar endogenous coordinate and explicit future/target grids | Exact affine interpolation; vector controls; deterministic shapes/dtypes; invalid grid and uncovered-target failures; JIT/eager agreement |
| 3. Stationary smooth EGM | Add `egm.py`, iteration driver and shared JAX projection, Chebyshev policy result, positive tensor quadrature examples | Inverse transition/optimality identities; deterministic and stochastic policy convergence; independent forward time-iteration comparison; off-grid error decreases with refinement |
| 4. Constraints and nodal policy | Add explicit boundary/constraint callbacks, piecewise-linear policy storage/evaluation, complementarity diagnostics | Binding and interior regions verified independently; no infeasible consumption; no endpoint clamping disguised as a solution |
| 5. Markov process support | Add validated chain process and conditional integration adapter; resolve model-finalization assumptions; optional Rouwenhorst utility | Non-symmetric transition-matrix test detects transposition; discrete states never interpolated; stochastic Eggo example ported with audited state/timing definitions |
| 6. Lifecycle and public integration | Parameter snapshots for time variation, backward driver, exports, convenience dispatch, documentation | Terminal policy preserved; one-step analytical test; time-varying income/returns test; no steady-state requirement with fully explicit inputs |
| 7. Broader methods, if justified | Sparse target grouping, partial/multidimensional EGM, optional EGM-to-Newton refinement | Separate mathematical contract and benchmarks for each extension |

Stages 1–3 are the smallest useful integration. Stage 4 is necessary before
advertising a robust borrowing-constrained household solver; Stage 5 is
necessary for a clean port of Eggo's discrete stochastic example. Stacked
Newton is already available. Simulation, IRFs, and estimation integration need
not block Stage 3.

Phase 3 is complete. Treat its behavior and public APIs as the baseline, and
make the shared extraction a small, separately reviewable change before adding
EGM. There is no need to reopen the entire solver plan or redesign all results.

### Validation details

Use new tests such as `test_egm_spec.py`, `test_egm.py`, and
`test_approx_regrid.py`, reusing established model fixtures where applicable.
Explicitly cover multiple controls and moments, no shocks, transformed
variables, invalid moments, parameter changes, and iteration exhaustion.

Separate three accuracy checks:

1. **At endogenous points:** the inverse satisfies the original transition and
   equilibrium equations using the old continuation policy.
2. **After regridding/fitting:** measure the extra approximation error; do not
   expect exact inversion identities to survive interpolation.
3. **At convergence and off-grid:** recompute forward expectations using the
   final policy, report normalized optimality/complementarity errors and
   feasibility, and verify refinement improves accuracy.

Compare with an independent forward solve using the same timing, process,
constraints, and validation points. Use the completed production time-iteration
solver for smooth interior comparisons, and analytic identities as a second
check independent of the shared residual code. The current equality-only
collocation solver is not a constrained-household reference. Eggo's tests are useful smoke
fixtures, but several check only positive finite output or iteration execution,
not equilibrium accuracy or convergence. They are not correctness oracles.

Benchmark compilation separately from warmed execution and synchronize JAX
before timing. Report total solve time, iterations, policy evaluation counts,
peak working-array size, and final errors at comparable accuracy. EGM saves
repeated inner expectation/root evaluations, but interpolation, projection,
and host/device transfers can dominate small problems. No speedup is claimed
without measurement.

Run all new tests, then affected existing suites and the full suite for the
shared refactor. Apply repository Ruff/Black checks to changed files, and MyPy
where available. Review validation results are recorded below; EGM
implementation gates remain future work.

Review validation: `PYTHONPATH=src python -m pytest tests/test_collocation.py
tests/test_collocation_residual.py tests/test_colloc_spec.py -q` passed all
113 tests. The focused nonfinite-transition reproduction above was run
separately. JAX emitted persistent-cache write warnings because the configured
cache directory was read-only in this review environment; execution completed.
The full suite was not rerun for this documentation-only change.

## Decision requested for the implementation phase

Approve the narrow integration direction: a shared nonlinear foundation,
explicit model-specific inverse adapter, scalar endogenous-state EGM, and
separate regridding with existing Chebyshev policy evaluation. Build constrained
nodal and Markov support in subsequent stages rather than making them implicit
requirements of the first kernel. Keep generalized multidimensional EGM and
automatic symbolic inversion outside the initial commitment.

This gives Equilibrium an additional policy-update method while retaining its
existing model semantics and numerical infrastructure. The substantive new
work is the inverse contract, endogenous-grid regridding, and their validation.

## Implementation checkpoints (2026-12-04)

Stage 1 is implemented: `_nonlinear.py` supplies immutable approximation,
quadrature, initialization, and arbitrary-point forward residual helpers.
Collocation retains its public configuration and solved-steady-state contract.
Finite next states, continuation policies, and integrands are now required
under both extrapolation settings; invalid updates preserve the previous
accepted policy. Nonfinite-state counts are separate from finite domain exits.
`CollocationResult.policy_data` exposes array-only evaluation data, and
`residuals_at()` uses the retained parameter/process/quadrature/callable snapshot.

Validation: all 113 prior collocation/spec/residual tests plus 16 shared-helper
regressions passed (129 total). The full suite passed (1502 tests; it collected
13 of the new regressions before the final three were added, which passed in
the focused run). Ruff and Black checks passed for changed files; focused MyPy
passed for `_nonlinear.py` and `_policy.py`. No performance claim is made.

Stage 2 is implemented: `EGMAdapter` records ordered coordinates and typed
moment/joint-inverse callbacks, `EGMPoint` carries explicit inversion validity,
and independent `EGMSpec` validates EGM settings. `linear_regrid()` retains
vector control axes, rejects folded/duplicate/nonfinite grids through runtime
masks, and reports coverage. Uncovered targets yield NaNs by default; deliberate
linear extrapolation is separate and never clamps to endpoints. NumPy
`validate_grid()` handles fixed future-grid setup.

Validation: 19 adapter/configuration/regridding tests passed, including affine
exactness, multiple controls/moments, JIT/eager parity, gradients away from
knots, invalid grids and explicit boundary behavior. Changed-file Ruff and
Black checks passed.

Stage 3 is implemented in `solvers/egm.py`. The stationary smooth solver takes
an explicit future grid and tensor Chebyshev target, validates adapter ordering,
uses solved-model parameters and a deliberate initializer, and checks the
original transition/optimality identities at endogenous points. Each update
reports validity, coverage, continuation extrapolation, inverse error, an
undamped nodal defect, and a fresh forward residual. Failed updates preserve
the last accepted policy. `EGMResult` composes the shared defensive policy
payload and frozen residual context. Metadata validation is shared without
requiring `CollocationSpec` for EGM.

The growth fixture is now shared through `tests/conftest.py`. Deterministic and
Gaussian growth tests compare with the analytical investment policy and the
production forward time-iteration solve. Independent changes to future-grid
density and target degree reduce off-grid errors. Additional tests cover
multiple controls/moments, zero exogenous dimensions, JIT/eager agreement,
invalid moments/grids, coverage, failed identities, parameter snapshots, and
iteration exhaustion with small damping. Thirty EGM/adapter/regrid tests and
129 collocation/shared tests passed. The full suite passed (1534 tests, before
the final eager/runtime-moment regression, which passed in the focused run).
Changed-file Ruff/Black and focused MyPy passed. No speedup is claimed.

Stage 4 is implemented. `NodalGrid` stores a fixed tensor grid and uses
stateless multilinear JAX evaluation with explicit nodal values. Constrained
EGM requires this representation and an `EGMConstraint`: a boundary callback
returns all controls plus validity/binding information, and a diagnostics
callback maps original model residuals into oriented nonnegative
slack/multiplier pairs, remaining equalities, and a feasibility mask. Callback
authors must normalize these quantities appropriately. The solve checks the
undamped policy defect and complementarity error; binding points are not
required to satisfy interior Euler equalities. Unhandled boundaries fail.

The deterministic borrowing-constrained log-utility fixture verifies binding
and interior regions separately, positive consumption, the Euler inequality
sign, complementary slackness, and agreement with an independent forward
scalar-bracketing solve. Nodal tests cover vector controls, multidimensional
evaluation, linear extrapolation without endpoint clamping, JIT and derivatives
away from knots. The full suite passed (1538 tests), including all stage 4
regressions. Changed-file Ruff/Black and focused MyPy passed.

The user requested stopping after stage 6; stage 7 is excluded from this run.

Stage 5 is implemented. `MarkovProcess` validates finite unique state rows,
exact name ordering, and nonnegative row-stochastic probabilities. Conditional
integration uses `P[i,j]` directly; categorical `NodalGrid` evaluation interpolates
only the endogenous coordinate and rejects unknown category values through
invalid outputs. Rouwenhorst discretization returns AR(1) coordinate values
and documents the innovation-standard-deviation convention.

`Model.finalize(process=...)` now preserves explicit Gaussian or Markov
process metadata, including in model copies. Markov finalization does not
construct a fake linearization; requesting one is rejected. Collocation's
solved-steady-state/Gaussian contract is retained. Supporting this clean model
path also required the finalized-model parameter packing planned for stage 6:
explicit policies can use packed base parameters without a solved steady
state; derived parameters remain compiled intermediates and cannot be
independently overridden.

Seven new tests cover nonsymmetric matrix orientation, exact categorical
lookup, invalid probabilities/order, Rouwenhorst moments, and a compiled
stochastic consumption-saving model using Eggo's rho=.9, sigma=.2, five states,
beta=.95, R=1.04, gamma=2 calibration. The audit found Eggo's fixture used log
income directly as levels; this port explicitly uses exp(log_income) and the
timing a'=R(a+y-c). It verifies convergence, positive consumption, feasibility,
binding/interior complementarity, and frozen parameter diagnostics rather
than relying on Eggo's smoke-test assertions. The full suite passed (1545
tests); changed-file Ruff/Black and focused MyPy passed.


Stage 6 is implemented. `solve_egm_backward()` holds each continuation policy
fixed during a single verified backward update and preserves the terminal
policy. Period base-parameter snapshots are packed before induction; derived
parameters remain compiled rules. Results retain chronological period indices,
per-period continuation/parameter contexts, and an explicit failure period.
The original expectation signature is unchanged: any required next-period
parameter values must be represented explicitly in the current parameter
vector. The process and target representation remain fixed over the horizon.

Public exports include the EGM adapter/configuration/result types, stationary
and backward solvers, constraints, Markov processes, and array-only policy
access. `Model.solve_egm()` and `Model.solve_egm_backward()` are convenience
entry points; `Model.solve_nonlinear()` keeps its existing semantics. Explicit
initial/terminal policies and finalized parameters work without a steady
state. Compiled functions and ordered metadata are copied for reproducible
post-solve diagnostics, including after source-model structure changes.
The approximation package's exact export contract and provenance note now
include the six original nodal/regridding extensions.

Validation: the full suite passed all 1550 tests. After the final type-only
narrowing fixes, all 177 affected tests and a final 64-test public API/model
check passed. Ruff and Black passed for all 27 scoped Python files. Focused
MyPy passed for eight EGM/shared modules. Package-wide MyPy remains non-green:
the saved baseline reports 141 errors in 34 files, versus 139 in 34 files after
implementation, with no additional diagnostic messages. This existing typing
debt is outside the EGM plan. All five user-guide Python examples executed
successfully.

A synchronized CPU characterization of the stochastic growth benchmark used
500 future nodes, 15 target nodes, three exogenous slices and five quadrature
nodes. With persistent compilation caching disabled, total solve time was
1.275 s for six iterations. Main update tracing/compilation took 0.318 s;
median warmed update execution was 0.645 ms. The compiler reported 1,100,584
bytes of temporary update buffers; the largest explicit future-state array
was 120,000 bytes (these are not process peak-RSS measurements). The driver
performed 46,355 logical scalar-point policy evaluations, excluding post-solve
reporting. Final node residual was 7.81e-6 and maximum analytical off-grid
policy error was 1.04e-6. These are one local CPU measurement, not a claim of
speedup over another method.

This run ends after stage 6 as requested. Stage 7 and additional simulation,
IRF, and estimation work are not implemented.
