# Endogenous grid methods in Equilibrium

Review proposal, 2026-12-04. No implementation changes accompany this document.
This assessment is based on the current Equilibrium checkout and the source and
examples in `/home/dan/dev/eggo`. Proposed names and signatures below are design
suggestions, not APIs that already exist.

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

An important distinction: the full global nonlinear policy solver is **not yet
implemented here**. The current nonlinear path solver and the planned global
policy solver are different facilities. The latter's Phase 3 has completed
configuration and prerequisite resolution only. This makes it possible to
design the shared infrastructure before two solver implementations diverge.

| Component | Current implementation | Relevance to EGM |
| --- | --- | --- |
| [Model](../src/equilibrium/model/model.py) | Finalized rules, ordered variables, parameter arrays, compiled function bundles, derivatives, steady state and linearization | Reuse the forward equations and their variable ordering; add optional inverse callbacks outside the rule compiler initially |
| [Approximation](../src/equilibrium/approx/core/function.py) | NumPy grid construction and nodal fitting; vector-valued coefficients | Reuse fixed-grid policy storage and fitting, but not as an arbitrary endogenous-point interpolator |
| [JAX evaluation](../src/equilibrium/approx/jax_eval.py) | Stateless Chebyshev evaluation with explicit coefficients and immutable PyTree data | Reuse for future policies and common residual evaluation; hat bases are not supported by this JAX adapter |
| [Quadrature](../src/equilibrium/solvers/quadrature.py) | Gaussian tensor/Smolyak rules, deterministic rule, matrix exogenous processes, JAX transitions | Reuse directly; no second volatility convention or Gaussian integrator |
| [Collocation setup](../src/equilibrium/solvers/colloc_spec.py) | `CollocationSpec`, dimension/lifecycle checks, process resolution, explicit/automatic domains | Extract selected common helpers without imposing all collocation prerequisites on EGM |
| [Phase 3 plan](nonlinear-phase-3.md) | Planned residual engine, time iteration, stacked Newton, result container and entry points | Build these common pieces once; `collocation.py`, `CollocationResult`, and `Model.solve_nonlinear()` are not present yet |
| [Results](../src/equilibrium/solvers/results.py) | Path, deterministic, IRF, and sequence results | Reuse for eventual simulated paths; a policy surface needs its own result type |
| [Newton](../src/equilibrium/solvers/newton.py) | General root solver with Python convergence/backtracking loops | Useful reference; not already a pure batched JAX point-solver kernel |
| [Fitting](../src/equilibrium/solvers/fitting.py) | Calibration orchestration | Unrelated to fitting policy approximation coefficients; do not put EGM projection here |

Existing tests include `test_colloc_spec.py`, `test_quadrature.py`, and the
`test_approx_*.py` family. Preserve their contracts during extraction. The
Phase 3 document describes future functionality, so its pseudocode must not be
treated as an implemented reuse dependency.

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

Add an internal `solvers/_nonlinear.py` (or similarly named module) containing:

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
diagnostics, then keep algorithm-specific kernels small. Collocation time
iteration and stationary EGM can share an outer iteration driver once their
actual requirements are known; stacked Newton remains a separate driver.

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
projection planned for collocation. `Function.fit()` remains the NumPy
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
JAX projection maps target values to coefficients. Parameters and next-policy coefficients are
explicit; no mutation of model rules, `Function.coefficients` inside tracing,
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
    quadrature=quadrature,
)
```

Require a feasible initial policy or a deliberate steady/linear initializer;
zeros are generally invalid inputs to inverse marginal utility. Reject
conflicting configuration and explicit inputs using the same approach as
collocation setup.

Plan a shared `NonlinearPolicyResult` with policy evaluation, variable names,
domain/process metadata, convergence status, iteration history, and residual
diagnostics. Store representation-specific policy data separately from
solver-specific diagnostics. A Chebyshev result exposes coefficients; a nodal
result exposes values, rather than calling those values coefficients.
`CollocationResult` and `EGMResult` can wrap this common payload if useful.
Do not subclass `PathResult` for policy surfaces.

Later, the planned `Model.solve_nonlinear()` can dispatch on a solver family
(`method="collocation"` or `"egm"`), leaving collocation's existing planned
`algorithm` choices as time iteration/Newton/hybrid. Simulation and nonlinear
IRFs should consume the common policy evaluator once implemented. An EGM
solution can initialize collocation by evaluating it on collocation nodes;
do not assume coefficient compatibility across representations.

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

| Stage | Concrete changes after approval | Acceptance gate |
| --- | --- | --- |
| 1. Shared foundation | Extract narrow metadata/process helpers from `colloc_spec.py`; implement the planned common original-model residual evaluator; preserve collocation prerequisites | Existing collocation-spec/quadrature/approximation tests unchanged and passing; direct expectation/residual tests with correct variable and shock ordering |
| 2. Adapter and regridding | Add `egm_spec.py`, typed callback contracts, `approx/regrid.py`; one scalar endogenous coordinate and explicit future/target grids | Exact affine interpolation; vector controls; deterministic shapes/dtypes; invalid grid and uncovered-target failures; JIT/eager agreement |
| 3. Stationary smooth EGM | Add `egm.py`, iteration driver and shared JAX projection, Chebyshev policy result, positive tensor quadrature examples | Inverse transition/optimality identities; deterministic and stochastic policy convergence; independent forward time-iteration comparison; off-grid error decreases with refinement |
| 4. Constraints and nodal policy | Add explicit boundary/constraint callbacks, piecewise-linear policy storage/evaluation, complementarity diagnostics | Binding and interior regions verified independently; no infeasible consumption; no endpoint clamping disguised as a solution |
| 5. Markov process support | Add validated chain process and conditional integration adapter; resolve model-finalization assumptions; optional Rouwenhorst utility | Non-symmetric transition-matrix test detects transposition; discrete states never interpolated; stochastic Eggo example ported with audited state/timing definitions |
| 6. Lifecycle and public integration | Parameter snapshots for time variation, backward driver, exports, convenience dispatch, documentation | Terminal policy preserved; one-step analytical test; time-varying income/returns test; no steady-state requirement with fully explicit inputs |
| 7. Broader methods, if justified | Sparse target grouping, partial/multidimensional EGM, optional EGM-to-Newton refinement | Separate mathematical contract and benchmarks for each extension |

Stages 1–3 are the smallest useful integration. Stage 4 is necessary before
advertising a robust borrowing-constrained household solver; Stage 5 is
necessary for a clean port of Eggo's discrete stochastic example. Full stacked
Newton, simulation, IRFs, and estimation integration need not block Stage 3.

Coordinate this work with the unfinished Phase 3 plan: replace its proposed
collocation-only residual/setup/result ownership with shared boundaries when
those pieces are implemented. Do not finish a duplicate collocation framework
just to refactor it immediately afterward. Documentation updates to that plan
would be part of the approved implementation, not this review deliverable.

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
constraints, and validation points. If the production collocation engine is
still absent, a small test reference solver is sufficient; do not claim a
comparison against an API that is only planned. Eggo's tests are useful smoke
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
where available. No runtime tests were needed for this documentation-only
assessment; the implementation gates above remain future work.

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
