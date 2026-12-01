# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Equilibrium is a JAX-based dynamic general-equilibrium solver for economic models. The codebase emphasizes:
- High-performance numerical computing with JAX's automatic differentiation and JIT compilation
- Rule-based model specification with automatic code generation
- Functional programming patterns with immutable state management
- Modular model blocks for reusable economic components

## Development Commands

### Installation
```bash
# Development installation (recommended)
pip install -e .[dev]

# Alternative: conda environment
conda env create -f environment.yml
conda activate equilibrium-env
```

The project uses a `src` layout: package sources are in `src/equilibrium/`, tests in `tests/`. Always install in editable mode (`pip install -e .[dev]`) or set `PYTHONPATH=src` before running scripts.

### Testing
```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_deterministic.py

# Run tests with JAX compilation logging
JAX_LOG_COMPILES=1 python tests/test_deterministic.py

# Run individual test files directly
python tests/test_deterministic.py
python tests/test_compilation_analysis.py
```

### Code Quality
```bash
# Format code with Black (88-char limit)
black .

# Lint with Ruff
ruff check .
ruff check --fix .  # Auto-fix issues

# Pre-commit hooks (recommended)
pre-commit install
pre-commit run --all-files
```

### Project Scaffolding
```bash
equilibrium init my_project            # working RBC example
equilibrium init my_project --blank    # same structure, empty model
equilibrium init . --force             # add missing scaffold files, never overwrite

cd my_project
make steady irfs deterministic plots   # or: python main.py <batch>
```

Templates live in `src/equilibrium/templates/project_scaffold/`. `cli/scaffold.py` renders **every** `*.template` file there (recursively), so adding a file needs no code change:
- `name.ext.template` -> `name.ext`; `gitignore.template` / `env.template` -> `.gitignore` / `.env`
- `{{PROJECT_NAME}}`, `{{PROJECT_SLUG}}`, `{{PROJECT_ENV}}` are substituted with plain string replacement
- Lines between `# >>> example` and `# <<< example` are the RBC example (dropped with `--blank`); `# blank: <code>` lines appear only with `--blank`

Generated layout: `main.py` (an `equilibrium.runner.Runner` plus named `Batch`es of models, experiments and steps), `model.py`, `blocks.py`, `parameters.py`, `specifications.py` (`configure_model` / `configure_experiment`), `fit_specifications.py` (`FitSpec`s run by `equilibrium.run_fit`), `constants.py`, `plot_irfs.py`, `plot_deterministic.py` (`FigureSpec`s), `data_manager.py` + `data/`, `Makefile`, `AGENTS.md` (+ `CLAUDE.md` importing it), `README.md`, `.env`, `.gitignore`. `tests/test_scaffold.py` checks rendering and runs the example end to end. Keep the generated example passing `ruff` and `black`.

## Architecture Overview

### Code Generation Pipeline

Equilibrium's core innovation is automatic code generation from symbolic economic rules:

1. **Rule Definition**: Economic equations defined as symbolic tuples `(variable_name, expression_string)`
2. **Rule Processing** (`core/rules.py`): Dependency resolution, variable classification, topological sorting
3. **Code Generation** (`core/codegen.py`): Converts processed rules to Python functions using Jinja2 templates
4. **Module Compilation**: Dynamically compiles generated code into executable JAX functions
5. **Function Bundling** (`utils/jax_function_bundle.py`): Caches JIT-compiled functions and their derivatives

**Key insight**: Generated functions operate on `State` NamedTuples containing all model variables. The code generator automatically determines variable dependencies and generates optimal computation order.

### Variable Classification System

Variables are automatically classified into categories:

- **u**: Unknown/endogenous variables (solved by optimality conditions)
- **x**: State variables (evolve via transition equations)
- **z**: Exogenous shock processes
- **params**: Model parameters
- **E**: Expectation variables (forward-looking)

Rule categories match the solution algorithm:
- **`intermediate`**: Within-period calculations and identities
- **`expectations`**: Forward-looking equations (use `_NEXT` suffix for next-period variables)
- **`transition`**: State evolution equations
- **`optimality`**: First-order conditions that determine unknowns
- **`calibration`**: Parameter calibration equations
- **`analytical_steady`**: Closed-form steady state solutions

### State NamedTuple and Pytree Registration

The generated `State` NamedTuple is automatically registered as a JAX pytree, enabling efficient tree operations and reducing compilation overhead.

**Structure**:
- **Core variables** (u, x, z, E, params): Fundamental state that gets differentiated through
- **Derived variables** (intermediate, read_expectations): Computed from core vars via `intermediate_variables()`

**Pytree behavior**:
- Only core variables are pytree children (leaves)
- Derived variables excluded from pytree (reconstructed as NaN during unflatten)
- After tree operations, call `intermediate_variables()` to recompute derived vars

**Key functions** (in generated `inner_functions` module):
```python
# Convert between arrays and states
st = mod.inner_functions.array_to_state(arr)  # Array → State
arr = mod.inner_functions.state_to_array(st)  # State → Array (core vars only)

# Compute intermediate variables
st_full = mod.inner_functions.intermediate_variables(st)

# Tree operations (pytree-enabled)
import jax
st_scaled = jax.tree.map(lambda x: x * 2.0, st)  # Scale all core vars
st_sum = jax.tree.map(lambda x, y: x + y, st1, st2)  # Add states element-wise
```

**Performance impact**:
- Reduces trace graph size for state construction (200+ primitives → ~20)
- Enables efficient vectorized operations on states
- Maintains full backward compatibility with existing code

**Important**: Derived variables become NaN after tree operations. Always recompute:
```python
st_scaled = jax.tree.map(lambda x: x * 2.0, st)  # Core vars scaled, derived vars = NaN
st_scaled = mod.inner_functions.intermediate_variables(st_scaled)  # Recompute derived
```

### Model Block System

**Location**: `src/equilibrium/blocks/`

Model blocks are reusable components that encapsulate economic mechanisms:

- **`blocks/macro.py`**: Structural macroeconomic blocks (investment, bonds, debt pricing)
- **`blocks/symbolic.py`**: SymPy-based automatic differentiation for utility functions

Blocks are created using the `@model_block` decorator and accept a `ModelBlock` instance which they modify with rules, parameters, and flags. Blocks can have boolean flags to enable/disable features (e.g., `tv_inv_efficiency`, `include_lag`).

**Important**: When modifying or adding model blocks, understand that they use placeholder names like `AGENT`, `ATYPE`, `INSTRUMENT` which get replaced during model assembly. The symbolic preference block uses SymPy to automatically compute marginal utilities from utility function specifications.

### FunctionBundle and Compilation Optimization

**Critical for performance**: The `FunctionBundle` class (`utils/jax_function_bundle.py`) caches JIT-compiled functions and their Jacobians:

```python
bundle = FunctionBundle(
    f=my_function,
    argnums=[0, 1],  # Differentiate w.r.t. arguments 0 and 1
    static_argnums=(2,),  # Static arguments for JIT
)

# Cached compiled functions
result = bundle.f_jit(x, y, config)
jacobian = bundle.jacobian_fwd_jit[0](x, y, config)
```

**Key behavior**: When creating model variants with `model.update_copy(params=...)`, function bundles are shared between models, resulting in 0 additional compilations for the second linearization. This is verified in `tests/test_bundle_sharing.py`.

Current compilation baseline (from `tests/test_compilation_analysis.py`):
- Full workflow: 46 compilations
- First steady state: 25
- First linearization: 34
- Second linearization after `update_copy()`: 0 (perfect reuse!)

## Common Development Tasks

### Creating a New Model

```python
from equilibrium import Model

model = Model()

# Set parameters
model.params.update({'alp': 0.6, 'bet': 0.95})

# Set initial guesses
model.steady_guess.update({'I': 0.5, 'log_K': np.log(6.0)})

# Define rules by category
model.rules['intermediate'] += [
    ('K', 'np.exp(log_K)'),
    ('y', 'Z * (K ** alp)'),
]

model.rules['transition'] += [
    ('log_K', 'np.log(K_new)'),
]

model.rules['optimality'] += [
    ('I', 'E_Om_K - 1.0'),
]

# Add exogenous processes
model.add_exog('Z_til', pers=0.95, vol=0.1)

# CRITICAL: Must finalize before solving
model.finalize()

# Solve and linearize
model.solve_steady(calibrate=False)
model.linearize()
```

### Working with Generated Code

Debug generated code by examining the output:

```python
# During development, check generated code in debug directory
# Default: ~/.local/share/EQUILIBRIUM/debug/

from equilibrium.settings import get_settings
settings = get_settings()
print(settings.paths.debug_dir)
```

Generated functions follow consistent patterns:
- Use `st` for current state, `st_new` for next period
- All functions take `(state, params)` as arguments
- Return either tuples of values or updated State objects via `_upd()`

### Adding Model Blocks

When adding blocks to `blocks/macro.py` or creating new block modules:

1. Use the `@model_block` decorator
2. Accept `block` as first parameter (type: `ModelBlock`)
3. Modify `block.rules`, `block.params`, `block.steady_guess`, `block.flags`
4. Return the block at the end
5. Use placeholder suffixes (`_AGENT`, `_ATYPE`, `_INSTRUMENT`) for substitution

Example pattern:
```python
@model_block
def my_block(block, *, enable_feature: bool = False) -> ModelBlock:
    block.rules["intermediate"] += [
        ("var_AGENT", "expression with param_ATYPE"),
    ]

    if enable_feature:
        block.rules["optimality"] += [
            ("control_AGENT", "foc_equation"),
        ]

    return block
```

### Using Model Blocks with Suffix and Rename

Model blocks support suffix and rename transformations with precise control over variable naming:

```python
from equilibrium import Model

model = Model()

# Block with placeholder variables
agent_block_rules = {
    "intermediate": {
        "C_AGENT": "wage_AGENT * hours",
        "S_AGENT": "income - C_AGENT",
    }
}

# Add with suffix before placeholders (for better naming)
model.add_block(
    rules=agent_block_rules,
    suffix="_worker",
    suffix_before=["_AGENT"],  # Insert suffix BEFORE _AGENT
    rename={"AGENT": "h"},
)

# Result: C_AGENT → C_worker_AGENT → C_worker_h (not C_AGENT_worker_h)
```

**suffix_before parameter**:
- Controls where suffix is inserted within variable names
- If variable ends with term(s) from `suffix_before + ["_NEXT"]`, suffix goes before that block
- Accepts `list[str]`, `str`, or `None` (default: no special terms besides `_NEXT`)
- Applied before `rename`, so use pre-rename placeholder names

**Common usage**:
```python
# Standard placeholders
model.add_block(
    block,
    suffix="_firm",
    suffix_before=["_AGENT", "_ATYPE", "_INSTRUMENT"],
    rename={"AGENT": "h", "ATYPE": "saver"},
)

# Without suffix_before (old behavior):
# C_AGENT → C_AGENT_firm → C_h_firm

# With suffix_before (new behavior):
# C_AGENT → C_firm_AGENT → C_firm_h
```

### Aggregating Across Agents or Sectors

```python
mod.aggregate(["K", "inv"], ["U", "C"], weight="share_{index}")  # K = share_U * K_U + share_C * K_C
mod.aggregate("L", ["U", "C"], value="lab_{index}")              # L = lab_U + lab_C
```

`equilibrium.blocks.aggregate_block(vars, over, *, value="{var}_{index}", weight=None)` builds the intermediate rules. Templates use `{var}` and `{index}`. `value` may be any expression; leave `{var}` out of it to name a single aggregate differently. Placeholders in `over` survive until `rename`. `Model.aggregate` raises if a rule with an aggregate's name already exists, unless `overwrite=True`.

### Excluding Variables from Blocks

When you want most of a block but need custom implementations for specific variables:

```python
from equilibrium import Model
from equilibrium.blocks.macro import investment_block

model = Model()

# Add block but exclude K_new to define it ourselves
model.add_block(
    investment_block(),
    suffix="_firm",
    suffix_before=["_AGENT"],
    rename={"AGENT": "household"},
    exclude_vars={"K_new_firm_household"}  # Use final name after all transforms
)

# Provide custom transition equation
model.rules['transition'] += [
    ('K_new_firm_household', 'custom_capital_accumulation_formula'),
]
```

**exclude_vars parameter**:
- Specify variable names AFTER all transformations (suffix → suffix_before → rename)
- Applies to rules and exog_list, not params/steady_guess/flags
- Takes precedence over `overwrite=True`
- Accepts `set[str]`, `list[str]`, or `None` (default: no exclusion)

### Configuration and Settings

Equilibrium uses Pydantic-based centralized configuration (`settings.py`):

```python
from equilibrium.settings import get_settings

settings = get_settings()
# Access configured paths:
# - settings.paths.data_dir (default: ~/.local/share/EQUILIBRIUM/)
# - settings.paths.save_dir (data_dir/cache)
# - settings.paths.plot_dir (data_dir/plots)
# - settings.paths.debug_dir (data_dir/debug)
# - settings.paths.log_dir (data_dir/logs)
```

Override via environment variables:
```bash
export EQUILIBRIUM_PATHS__DATA_DIR=/custom/path
export EQUILIBRIUM_LOGGING__ENABLED=true
export EQUILIBRIUM_LOGGING__LEVEL=DEBUG
```

**Important**: Always use `settings.paths` or `resolve_output_path()` instead of hard-coding file paths.

### Deterministic Simulations with DetSpec

`DetSpec` (`solvers/det_spec.py`) specifies multi-regime scenarios:

```python
from equilibrium.solvers.det_spec import DetSpec

spec = DetSpec()

# Add regimes with different parameters
spec.add_regime(0, preset_par_regime={"tau": 0.3})
spec.add_regime(1, preset_par_regime={"tau": 0.35}, time_regime=20)

# Add shocks to specific regimes
spec.add_shock(0, "z_tfp", per=0, val=0.01)

# Build paths for simulation
z_path = spec.build_exog_paths(model, Nt=100, regime=0)
```

Results are stored in `DeterministicResult` and `SequenceResult` containers (`solvers/results.py`) with save/load support for NPZ, JSON, and CSV formats.

### Parameter Calibration

**Location**: `src/equilibrium/solvers/calibration.py`

Equilibrium provides a flexible calibration system for finding parameter values that match target moments. The `calibrate()` function uses typed parameter specifications for clear, type-safe calibration workflows.

#### Basic Calibration with Model Rules

For simple calibration, add calibration rules to the model:

```python
# Add calibration equations
model.rules['calibration'] += [
    ('bet', 'K - 6.0'),  # Calibrate discount factor to match capital target
]

# Solve with calibration enabled
model.solve_steady(calibrate=True)
```

#### Advanced Calibration API

For multi-regime calibration or complex scenarios, use the `calibrate()` function with typed inputs:

```python
from equilibrium import calibrate, PointTarget, RegimeParam, ModelParam, ShockParam

# Define calibration targets
targets = [
    PointTarget(var_name='K', target=6.0, regime=0),
    PointTarget(var_name='Y', target=1.5, regime=0),
    PointTarget(var_name='C', target=1.0, regime=1),
]

# Specify parameters to calibrate
params_to_calibrate = [
    RegimeParam(name='bet', regime=0, initial_guess=0.95),  # Regime-specific
    ModelParam(name='delta', initial_guess=0.1),            # Model-wide
    ShockParam(name='log_Z_til', param='VOL', initial_guess=0.01),  # Shock parameter
]

# Run calibration
result = calibrate(
    model=model,
    spec=det_spec,
    targets=targets,
    params_to_calibrate=params_to_calibrate,
    Nt=100,
    series_transforms={'log_K': SeriesTransform(log_to_level=True)},  # Optional
)

# Access results
print(f"Calibrated values: {result.calibrated_params}")
print(f"Final distance: {result.final_distance}")
```

**Parameter Types**:
- **`RegimeParam`**: Calibrate a parameter specific to a regime (e.g., tax rate in regime 0)
- **`ModelParam`**: Calibrate a model-wide parameter (e.g., depreciation rate)
- **`ShockParam`**: Calibrate shock process parameters (e.g., volatility, persistence)

**Target Types**:
- **`PointTarget`**: Match a variable to a specific value in a regime
- **`FunctionalTarget`**: Match a custom function of simulation paths

#### Declarative Fits: `FitSpec` and `run_fit`

**Location**: `src/equilibrium/solvers/fitting.py`

`FitSpec` bundles a fit (experiment, horizon per solver, params, targets, options) and validates it on construction; `run_fit` checks it against the model, builds the spec, calls `calibrate`, saves under `fit_label(model, fit, solver)` and prints `result.summary()`:

```python
from equilibrium import FitSpec, ModelParam, PointTarget, ShockParam, run_fit

fit = FitSpec(
    name="tfp_fit",
    experiment="tfp_shock",                    # or a DetSpec / LinearSpec
    Nt={"deterministic": 100, "linear_sequence": 40},
    params=[ModelParam("PERS_log_Z_til", 0.95, (0.5, 0.995)),
            ShockParam("log_Z_til", 0.01, (0.0, 0.05))],
    targets=[PointTarget("log_y", 1, 1.2), PointTarget("log_y", 9, 0.6)],
    guess_overrides={"variant": {"PERS_log_Z_til": 0.9}},  # keys: calib_param_key
    options={"tol": 1e-8, "maxiter": 50},     # checked against calibrate()
    solver_options={},                         # passed through to the path solver
)
result = run_fit(mod, fit, solver="linear_sequence",
                 build_spec=configure_experiment,  # (exper, *, mod_spec, mod, Nt) -> DetSpec
                 series_transforms=transforms)
```

- **Custom objectives**: `FunctionalTarget(func, names=[...], target_values=[...])`; names/values make `result.target_table()` / `summary()` show model vs target.
- **Custom solution pipelines**: `run_fit(..., solver="custom", solution_builder=model -> PathResult)` with `Nt={"custom": ...}` routes to `calibrate_custom` (`ModelParam` only).
- Result parameter names come from `calib_param_key` (`shock_<name>_r<regime>_t<period>` for `ShockParam`).

#### Batch Runner (`equilibrium.runner`)

Project entry points (the scaffold's `main.py`) are a `Runner` plus named `Batch`es:

```python
from equilibrium.runner import Batch, Experiment, Runner, RunItem, Step, experiment_step

runner = Runner(create_model=create_model, configure_model=configure_model,
                configure_experiment=configure_experiment, fits=FIT_SPECS,
                init_from={"a_b": ["a"]}, horizons={"irfs": 20, "deterministic": 100},
                step_options={"steady": {"save_tex": True}})

@experiment_step              # once per experiment (ctx.exper); plain steps run once per model
def report(ctx, *, scale=1): ...

@runner.batches(default="irfs", main=["baseline"])
def batches(main):
    return {"irfs": Batch(models=[main, main + "labor"], steps=["steady", "irfs"]),
            "det": Batch(models=[main, RunItem(main + "x", ["e2"])], experiments=["e1"],
                         steps=["steady", "solve", Step(report, scale=2)])}

report = runner.cli()   # python main.py det --solver linear_sequence --dry-run
```

- Built-in steps: `"steady"`, `"irfs"`, `"solve"` (per experiment; `deterministic` or `linear_sequence`), `"fit"` (per experiment; `run_fit(fits[exper])`). Options merge: built-in defaults < `step_options` < `Step(...)`.
- Bare model specs get `Batch.experiments`; `RunItem`s keep their own. `Experiment(features, label=None, **kwargs)` (a `ModSpec` subclass) passes `kwargs` to `configure_experiment`; one model running two different experiments under one label raises at planning time.
- CLI: `--main`, `--model` (replaces models, keeps experiments), `--exper`, `--solver`, `--list`, `--dry-run`, `--continue-on-error`, `--run-type` (alias), plus `runner.add_argument(...)`.
- `ctx` holds `mod`, `mod_spec`, `item`, `exper`, `solver`, `main`, `args`, `results`. `runner.run(...)` is the programmatic equivalent and returns a `RunReport`.

#### Kalman-Smoothed Shocks

`equilibrium.estimation.smooth_shocks(mod, data, observables={model_var: data_col}, active_shocks=[...], initial="steady_state")` returns `SmoothedShocks`: `.result` (a `DeterministicResult` in levels), `.innovations` (row t hits result row t+1; row 0 is the initial state), `.log_like`, `.replay_spec()` (a `DetSpec` that reproduces the path), and `.save(label)` / `SmoothedShocks.load(model_label, label)`. Inactive shocks get zero variance without modifying `mod`; `mod.with_active_shocks(shocks)` makes a re-solved copy when a model is needed.

#### Aligning Data

`equilibrium.io.read_dated_csv(path, date_col=None, required=(), sort=False)` reads a date-indexed CSV and checks required columns, duplicate dates and sort order. `align_data(df, start, base=None, deviations=True, n_periods=None, columns={model_var: data_col}, ffill=False)` selects and renames columns, subtracts the `base` row (default `start`; it may come before `start`), and keeps rows from `start`. For overlays, `start` is the date matching path row 0; plot with `overlay_series_transforms="no_diff"`. For `smooth_shocks(initial="steady_state")`, use `base` = the pre-sample date and `start` = the next period. Model-specific formulas (logs, ratios) stay in project code.

#### Saving and Loading Calibrated Parameters

Persist calibrated parameters for reuse across sessions:

```python
from equilibrium import save_calibrated_params, read_calibrated_param, read_calibrated_params

# Save calibrated parameters with a label and regime
save_calibrated_params(
    params={'bet': 0.96, 'delta': 0.08},
    label='baseline_model',
)

# Read a single calibrated parameter
bet_value = read_calibrated_param('baseline_model', 'bet')

# Read multiple calibrated parameters at once (returns dict)
params = read_calibrated_params('baseline_model', names=['bet', 'delta'])
```

**Important**: These I/O functions are separate from `read_steady_value()` / `read_steady_values()`, which load endogenous variable values. Use `read_calibrated_param()` for parameter values, `read_steady_value()` for state/control variables.

### Overlaying Data on Plots

The `plot_deterministic_results()` function supports overlaying external data (e.g., empirical observations, alternative model outputs) on simulation plots for direct visual comparison. This is useful for model validation, calibration, and comparing simulations with real-world data.

**Basic Usage with Default Styling:**

```python
from equilibrium.plot import plot_deterministic_results

# Simulate model
model.solve_steady(calibrate=True)
model.linearize()
simulation_result = deterministic.solve(model, z_path)

# Empirical data as dict (variable name -> array)
empirical_data = {
    'consumption': np.array([1.0, 1.05, 1.08, 1.12, 1.15]),
    'output': np.array([2.0, 2.1, 2.15, 2.22, 2.3]),
}

# Plot with overlay (default: black dash-dot line)
paths = plot_deterministic_results(
    [simulation_result],
    overlay_data=empirical_data,
    overlay_name="Empirical Data",
    result_names=["Model"],
    include_list=['consumption', 'output'],
    plot_dir="output/comparison",
)
```

**Array Overlay:**

```python
# Overlay as numpy array (requires variable names)
data_array = np.column_stack([consumption_data, output_data])

paths = plot_deterministic_results(
    [simulation_result],
    overlay_data=data_array,
    overlay_var_names=['consumption', 'output'],
    overlay_name="Historical Data",
    result_names=["Model"],
)
```

**Custom Styling with overlay_kwargs:**

The `overlay_kwargs` parameter provides direct control over overlay appearance with standard matplotlib kwargs:

```python
paths = plot_deterministic_results(
    [simulation_result],
    overlay_data=empirical_data,
    overlay_name="Data",
    overlay_kwargs={
        'linestyle': ':',      # Dotted line
        'linewidth': 2.5,      # Thicker line
        'color': 'red',        # Red color
        'alpha': 0.8,          # Slight transparency
    },
)
```

**Style Presets:**

Use built-in presets for common overlay styles:

```python
# Available presets: 'dashdot', 'dashed', 'dotted', 'markers'
paths = plot_deterministic_results(
    [simulation_result],
    overlay_data=empirical_data,
    overlay_name="Data",
    overlay_style='markers',    # Scatter plot with markers
    overlay_color='navy',        # Navy blue
)
```

**Full Control with PlotStyleSpec:**

For maximum control, use `PlotStyleSpec` (highest priority; `PlotSpec` is a backward-compatible alias):

```python
from equilibrium.plot import PlotStyleSpec

overlay_spec = PlotStyleSpec(
    group_colors={'Empirical Data': 'darkgreen'},
    group_styles={'Empirical Data': '-.'},
    marker_styles={'Empirical Data': 's'},  # Square markers
)

paths = plot_deterministic_results(
    [simulation_result],
    overlay_data=empirical_data,
    overlay_name="Empirical Data",
    overlay_spec=overlay_spec,
)
```

**Styling Priority:**

When multiple styling parameters are provided, priority is:
1. `overlay_spec` (highest - full PlotStyleSpec control)
2. `overlay_kwargs` (direct matplotlib kwargs)
3. `overlay_style` + `overlay_color` (preset combinations)
4. Defaults (black dash-dot line if nothing specified)

**Advanced Use Cases:**

```python
# Standalone overlay (no simulation results)
paths = plot_deterministic_results(
    overlay_data=empirical_data,
    overlay_name="Historical Data",
    include_list=['consumption', 'output'],
)

# Multiple simulation results + overlay
paths = plot_deterministic_results(
    [baseline_result, alternative_result],
    overlay_data=empirical_data,
    overlay_name="Data",
    result_names=["Baseline", "Alternative"],
    overlay_style='dashed',
    overlay_color='red',
)

# With SequenceResult
spec = DetSpec(n_regimes=2, time_list=[10])
seq_result = deterministic.solve_sequence(spec, model, Nt=30)

paths = plot_deterministic_results(
    [seq_result],
    overlay_data=empirical_data,
    overlay_name="Data",
    T_max=25,  # Truncate sequence
)

# With series transforms (applied to both simulation and overlay)
paths = plot_deterministic_results(
    [result],
    overlay_data={'log_Y': np.log([1.0, 1.1, 1.2])},
    series_transforms={'log_Y': SeriesTransform(log_to_level=True)},
)
```

**Edge Cases and Behavior:**

- **Partial variables**: If overlay has only some variables, simulation-only variables show NaN for overlay
- **Extra variables**: If overlay has variables not in simulation, they appear with NaN for simulation series
- **Different lengths**: Plot truncates to minimum length across all series
- **Missing var_names**: Array overlay without `overlay_var_names` raises `ValueError`

**Figure sets with `FigureSpec`** (what to plot; shared styling is a `PlotStyleSpec`):

```python
from equilibrium.plot import FigureSpec

fig = FigureSpec(
    [("baseline", "tfp_shock")],
    solver="deterministic",            # or "linear_sequence", "path" (single saved result)
    overlay=True,
    overlay_date_zero="2000-01-01",    # data date aligned with path row 0 (pre-shock)
    style_overrides={"group_styles": {"baseline_tfp_shock": "--"}},
)
fig.render(style=plot_style, include_list=plot_vars, T_max=40,
            overlay_data=df,                      # date-indexed DataFrame
            overlay_aliases={"log_y": "log_gdp"}, # model var -> data column
            overlay_series_transforms="no_diff")  # data already in deviations
```

`plot_deterministic_results` / `prepare_deterministic_paths` accept the same `overlay_date_zero`, `overlay_aliases` and `overlay_series_transforms="no_diff"` directly. The overlay always gets a legend entry (its `overlay_name`) unless titled otherwise or excluded with `legend_exclude`.

**Series transforms by pattern:** `series_transforms` keys may be glob patterns: `{"KY": SeriesTransform(diff=True), "log_r*": SeriesTransform(diff=True, scale=400.0), "log_*": SeriesTransform(diff=True, to_percent=True)}`. An exact name wins, then the first matching pattern (`resolve_series_transform`). This applies everywhere transforms are used (plots, `calibrate`/`run_fit` targets, overlays).

**Style tables:** `PlotStyleSpec.from_style_table({"baseline": ("Baseline", "firebrick", "-", "o"), "alt": ("Alt", "gray"), "baseline_tfp_shock": {"linestyle": ":"}, "x": "Title only"}, var_titles=..., series_transforms=...)`. Entries may be partial; missing fields fall back per field from `"<model>_<exper>"` to `"<model>"` to defaults, and untitled groups are labeled with their name.

**Numbers for the paper text:** `fig.save_stats_tex(key="fig3", stats=("min", "max", "last"), periods=(1, 9), style=..., ...)` writes statistics of exactly the plotted paths to `<plot_dir>/tex/fig3_stats.tex` (read with `\pathstat{fig3_<result>_<var>_<stat>}`); `path_stats` / `save_path_stats_to_latex` do the same for any `PreparedPaths`. Keys go through `latex_key`. Regime parameters are already exported by `solve_sequence(save_regime_steady=True, save_regime_steady_tex=True)`.

**Helper Function:**

For advanced use cases, `overlay_to_result()` converts external data to `DeterministicResult` format:

```python
from equilibrium.plot import overlay_to_result

overlay_result = overlay_to_result(
    overlay_data=empirical_data,
    overlay_name="Empirical",
    reference_result=simulation_result,  # Align variables
    fill_missing=True,  # Fill missing vars with NaN
)

# Now manually include in plot
paths = plot_deterministic_results([simulation_result, overlay_result])
```

## JAX-Specific Guidelines

### Core Principles
- Always import `jax.numpy` as `np` in generated code and JAX-heavy modules
- Functions must be pure (no side effects) for JIT compilation
- Prefer immutable operations and functional patterns
- Use `State._replace(var=new_value)` for state updates, never mutation
- Avoid Python loops; use JAX array operations (vmap, lax.scan, etc.)

### Common Patterns
```python
# State updates (immutable)
new_state = state._replace(consumption=new_c, capital=new_k)

# Avoid this (mutable):
# state.consumption = new_c  # WRONG - State is a NamedTuple

# Array operations over loops
result = jax.vmap(func)(array)  # Good
# result = [func(x) for x in array]  # Bad for JIT
```

### Performance Considerations
- Profile with `JAX_LOG_COMPILES=1` to track compilations
- Function bundles prevent recompilation when sharing across model copies
- Consider memory layout for large arrays
- Use `@jax.jit` selectively; the codebase has configurable JIT flags

## Testing Patterns

### Test Organization
- `test_deterministic.py`: Main regression tests with compilation tracking
- `test_compilation_analysis.py`: Step-by-step compilation breakdown
- `test_bundle_sharing.py`: Verify function bundle reuse
- `test_jax_function_bundle.py`: Unit tests for FunctionBundle

### Writing Tests
- Use `np.allclose()` for numerical comparisons (JAX precision)
- Seed random number generators for reproducibility
- Compare against saved benchmark data for regression tests
- Test both steady-state and dynamic solutions

### CompilationCounter Pattern
Tests use `CompilationCounter` to track JAX compilations:
```python
from tests.utils import CompilationCounter

with CompilationCounter() as counter:
    # Operations to monitor
    model.linearize()

print(f"Compilations: {counter.count}")
```

## Code Style

- **Line length**: 88 characters (Black default)
- **Type hints**: Required for function signatures (Python 3.10+ syntax preferred)
- **Imports**: Use relative imports within package (`.core`, `.model`, not `equilibrium.core`)
- **Docstrings**: NumPy-style format with Parameters/Returns/Examples sections
- **Naming**: Descriptive variable names; follow existing conventions for generated code

## Anti-Patterns to Avoid

### JAX-Related
- Don't mix standard NumPy and JAX arrays without conversion
- Don't use side effects in JIT-compiled functions
- Don't create new FunctionBundle instances repeatedly; cache and reuse
- Don't use Python loops where JAX vectorization applies

### Model Development
- Don't skip `model.finalize()` before solving
- Don't modify parameters after finalization without re-finalizing or using `update_copy()`
- Don't create circular dependencies in rules (dependency resolution will fail)
- Don't hard-code file paths; use `settings.paths` or `resolve_output_path()`

### Code Generation
- Don't modify generated modules directly; update templates instead
- Don't hard-code variable names in templates; use the provided lists
- Don't bypass RuleProcessor dependency resolution

## Import Management

The codebase uses relative imports within the package. If you need to update imports:

```bash
python scripts/relativize_imports.py
```

## Related Documentation

- `tests/README.md`: Testing guide with compilation count baselines
- `.github/copilot-instructions.md`: Comprehensive development patterns (source of truth for advanced patterns)
- `README.md`: User-facing documentation and examples
- `src/equilibrium/migration/README.md`: Migration utilities

## Notes on Recent Changes

Recent work has focused on compilation optimization through function bundle sharing. The `@model_block` decorator system is relatively new and provides a clean API for defining reusable model components. When working with blocks, refer to existing examples in `blocks/macro.py` and `blocks/symbolic.py` for patterns.
