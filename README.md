# Equilibrium

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

**Equilibrium** is a high-performance dynamic general-equilibrium solver built on JAX. It provides a rule-based framework for defining and solving economic models with automatic code generation, JAX-accelerated computations, and support for both steady-state and linear approximation solutions.

## Features

- **Rule-based model specification**: Define economic models through intuitive rules for variables, expectations, transitions, and optimality conditions
- **Automatic code generation**: Converts model rules into optimized Python functions with JAX compilation
- **High-performance computing**: Leverages JAX for automatic differentiation, JIT compilation, and GPU acceleration
- **Multiple solution methods**: Supports Klein and AIM methods for linearization around steady states
- **Deterministic and stochastic simulations**: Compute impulse response functions and simulate model dynamics
- **Multi-regime scenarios**: Define complex policy experiments with `DetSpec` for piecewise-constant parameter regimes
- **Flexible parameter calibration**: Built-in support for parameter calibration during steady-state solving
- **Type-safe operations**: Uses NamedTuple-based state management for reliable computations
- **Results I/O**: Save and load model results in multiple formats (NPZ, JSON, CSV)
- **Plotting utilities**: Built-in functions for visualizing IRFs and deterministic paths
- **Centralized configuration**: Pydantic-based settings with environment variable support
- **Sparse-grid approximation**: Tensor and Smolyak grids with NumPy fitting and stateless, differentiable JAX evaluation

## Installation

### Using pip

```bash
pip install equilibrium
```

### Development Installation

For the latest development version or to contribute:

```bash
git clone https://github.com/dgreenwald/equilibrium.git
cd equilibrium

# Option 1: Install with pip (recommended)
pip install -e .[dev]

# Option 2: Install from requirements files
pip install -r requirements-dev.txt
pip install -e .

# Option 3: Using conda for environment management
conda env create -f environment.yml
conda activate equilibrium-env
```

The project uses a `src` layout: package sources live under `src/equilibrium/`, while the pytest suite resides in `tests/`; install in editable mode (`pip install -e .[dev]`) or export `PYTHONPATH=src` before running scripts or tests.

### Dependencies

Equilibrium requires Python 3.10+ and the following packages:
- JAX and JAXlib (≥0.4)
- NumPy (≥1.26)
- SciPy
- NetworkX
- Jinja2
- Pydantic (≥2) and pydantic-settings (≥2)
- Matplotlib (for plotting)

## Quick Start

Here's a simple example showing how to define and solve a basic RBC (Real Business Cycle) model:

```python
import numpy as np
from equilibrium import Model

# Create a new model
model = Model()

# Set model parameters
model.params.update({
    'alp': 0.3,     # Capital share
    'bet': 0.95,    # Discount factor
    'delta': 0.1,   # Depreciation rate
    'gam': 2.0,     # Risk aversion
    'Z_bar': 1.0,   # Baseline productivity
    'PERS_log_Z_til': 0.95,  # TFP shock persistence
    'VOL_log_Z_til': 0.01,   # TFP shock volatility
})

# Set initial guesses for steady state
model.steady_guess.update({
    'I': 0.25,                   # Investment
    'log_K': np.log(2.5),        # Log capital
})

# Define model equations through rules
model.rules['intermediate'] += [
    ('K_new', 'I + (1.0 - delta) * K'),                 # Capital law of motion
    ('Z', 'Z_bar * np.exp(log_Z_til)'),                 # Total productivity
    ('fk', 'alp * Z * (K ** (alp - 1.0))'),            # Marginal product of capital
    ('y', 'Z * (K ** alp)'),                            # Output
    ('c', 'y - I'),                                     # Consumption
    ('uc', 'c ** (-gam)'),                              # Marginal utility
    ('K', 'np.exp(log_K)'),                             # Capital level
]

# Expectation equations (Euler equation)
model.rules['expectations'] += [
    ('E_Om_K', 'bet * (uc_NEXT / uc) * (fk_NEXT + (1.0 - delta))'),
]

# State transition equations
model.rules['transition'] += [
    ('log_K', 'np.log(K_new)'),
]

# Optimality conditions
model.rules['optimality'] += [
    ('I', 'E_Om_K - 1.0'),
]

# Add exogenous process for productivity shock
model.exog_list += ['log_Z_til']

# Finalize the model (compiles rules into functions)
model.finalize()

# Solve for steady state
model.solve_steady(calibrate=False)

# Linearize around steady state
model.linearize()

# Compute impulse response functions
irfs = model.compute_linear_irfs(Nt_irf=20, save_irfs=False)

# Simulate the model
simulation = model.simulate_linear(Nt=100)
```

## Creating a New Project

The easiest way to start a new equilibrium project is with the scaffolding utility:

```bash
# Create a new project with a working RBC example
equilibrium init my_project

cd my_project
make steady          # solve and calibrate steady states
make irfs            # linearize and compute IRFs
make deterministic   # nonlinear transition paths
make plots           # plot IRFs and transition paths

# Same structure without the example model
equilibrium init my_project --blank

# Add any missing scaffold files to an existing directory (never overwrites)
equilibrium init . --force
```

The project uses a flat layout organized around named batches:

| File | Purpose |
|---|---|
| `main.py` | An `equilibrium.runner.Runner` and named `Batch`es (models × experiments → steps); `python main.py <batch>` with `--main`, `--model`, `--exper`, `--solver`, `--dry-run`, `--list` |
| `model.py` | `create_model(flags, params, ...)`: equations, shocks, blocks |
| `blocks.py` | Project-specific `@model_block` components |
| `parameters.py` | Parameter values and steady-state guesses |
| `specifications.py` | Feature labels to flags/params (`configure_model`) and to `DetSpec`s (`configure_experiment`) |
| `fit_specifications.py` | Parameter fits to targets (`FitSpec`, run by `equilibrium.run_fit`) |
| `constants.py` | Horizons, plotted variables, titles, styles, series transforms |
| `plot_irfs.py`, `plot_deterministic.py` | Plot saved results (numbered `FIGURE_SPECS` of `equilibrium.plot.FigureSpec`) |
| `data_manager.py`, `data/` | Empirical data for plot overlays |
| `Makefile` | `make <batch>` for any batch, plus `list`, `plots`, `all`, `check`, `local` |
| `AGENTS.md`, `CLAUDE.md` | Workflow and conventions for AI agents and contributors |
| `README.md`, `.env`, `.gitignore` | Project notes, `EQUILIBRIUM_*` settings, and ignore defaults |

The example batches are `steady`, `irfs`, `deterministic` and `fit`; `deterministic` and `fit` take `--solver linear_sequence`. The example model (RBC with optional endogenous labor) runs every one of them out of the box.

### Environment Variables

The scaffolded project includes a `.env` file you can edit to override settings without changing code.
You can also export variables in your shell before running:

```bash
# Override data/output locations
export EQUILIBRIUM_PATHS__DATA_DIR=/custom/path

# Enable logging
export EQUILIBRIUM_LOGGING__ENABLED=true
export EQUILIBRIUM_LOGGING__LEVEL=INFO
```

## Model Components

### Rule Types

Equilibrium organizes model equations into several rule categories:

- **`intermediate`**: Definitions of intermediate variables and identities
- **`expectations`**: Forward-looking equations (use `_NEXT` suffix for next period variables)
- **`transition`**: State evolution equations
- **`optimality`**: First-order conditions and equilibrium conditions
- **`calibration`**: Equations used for parameter calibration

### Variable Classifications

The solver automatically classifies variables into:

- **`u`**: Unknown/endogenous variables to be solved
- **`x`**: State variables that evolve over time
- **`z`**: Exogenous shock processes
- **`params`**: Model parameters

## Modular Model Blocks

Equilibrium is designed to be modular: you can assemble models from reusable
`ModelBlock` components. A model block bundles rule definitions and variables so
you can compose larger models without duplicating equations. This is especially
helpful for swapping policy regimes or reusing standard production, preference,
and financial frictions across projects.

```python
from equilibrium.model import Model, ModelBlock, model_block

@model_block
def production_block(block: ModelBlock):
    block.rules["intermediate"] += [
        ("y", "Z * (K ** alp)"),
        ("w", "(1 - alp) * y / L"),
    ]

model = Model()
model.add_block(production_block())
```

## Advanced Usage

### Function Approximation

`equilibrium.approx` provides tensor-product and Smolyak approximation with
Chebyshev and hat bases. Setup and fitting use NumPy, while an explicit-
coefficient Chebyshev evaluator supports JAX compilation, batching, and
automatic differentiation. See the
[function approximation guide](docs/function-approximation.md) for examples and
current boundaries.

### Parameter Calibration

Equilibrium supports flexible parameter calibration through calibration rules or the advanced `calibrate()` function.

#### Basic Calibration with Rules

Enable automatic parameter calibration during steady-state solving:

```python
# Add calibration equations
model.rules['calibration'] += [
    ('bet', 'K - 6.0'),  # Calibrate discount factor to match capital target
]

# Solve with calibration enabled
model.solve_steady(calibrate=True)
```

#### Advanced Calibration with `calibrate()`

For more complex calibration scenarios, use the `calibrate()` function with typed parameter specifications:

```python
from equilibrium import calibrate, PointTarget, RegimeParam, ModelParam

# Define calibration targets
targets = [
    PointTarget(variable='K', time=20, value=6.0),
    PointTarget(variable='Y', time=20, value=1.5),
]

# Specify parameters to calibrate with typed inputs
params_to_calibrate = [
    RegimeParam(name='bet', regime=0, initial=0.95, bounds=(0.90, 0.99)),
    ModelParam(name='delta', initial=0.1, bounds=(0.01, 0.20)),
]

# Run calibration
result = calibrate(
    model=model,
    spec=det_spec,  # DetSpec defining regimes
    targets=targets,
    calib_params=params_to_calibrate,
)

# Access calibrated values
print(f"Calibrated beta: {result.parameters['bet']}")
```

Use `method="trf"` for bounded trust-region least squares, available in both
`calibrate()` and `calibrate_custom()`:

```python
result = calibrate(
    model=model,
    spec=det_spec,
    targets=targets,
    calib_params=params_to_calibrate,  # Uses each parameter's bounds
    method="trf",
    tol=1e-8,
    maxiter=200,
)
```

For this method, `tol` controls cost, step, and gradient convergence, and
`maxiter` limits function evaluations excluding numerical-Jacobian evaluations.
Exactly identified problems must also meet the calibration residual tolerance.
Over-identified problems minimize weighted squared errors.

Both calibration APIs accept flat, backend-specific `optimizer_options`:

```python
# Multiple parameters with more target values than parameters
result = calibrate(
    model=model,
    spec=det_spec,
    targets=overidentified_targets,
    calib_params=params_to_calibrate,
    method="Nelder-Mead",
    optimizer_options={"adaptive": True, "xatol": 1e-8, "maxiter": 500},
)

# Other examples of optimizer_options:
trf_options = {"x_scale": "jac", "max_nfev": 500}
newton_options = {
    "max_backstep_iterations": 30,
    "gradient_kwargs": existing_gradient_options,
}
```

Options go into SciPy's `options` dictionary for `minimize`, `minimize_scalar`,
and `root`. For `root_scalar`, `xtol`, `rtol`, and `maxiter` are direct arguments;
remaining settings go into `options`. TRF and the custom Newton solver receive
options as keyword arguments. Use each backend's native option names without
nesting another `options` dictionary. Explicit settings override defaults derived
from `tol` and `maxiter`; the final calibration residual check still uses `tol`.
Options cannot replace the objective, initial values, method, bounds, or objective
arguments. Caller dictionaries are not modified.

The existing `gradient_kwargs` argument remains supported for Newton. Prefer
`optimizer_options["gradient_kwargs"]`; if both are supplied, their entries are
merged with the new form taking precedence. Extra `**solver_kwargs` continue to
configure the model solution solver, independently of optimizer tuning.

#### Initial Grid Search

Both calibration APIs accept `grid_search` to choose a starting guess before
optimization. For example, with `calib_params=[ModelParam("alpha", ...),
ModelParam("beta", ...)]`:

```python
# Cartesian product: five endpoint-inclusive points per parameter.
result = calibrate(..., method="trf", grid_search=5)

# Cartesian product of counts and/or explicit axes.
result = calibrate_custom(
    ..., method="trf", grid_search={"alpha": 5, "beta": [0.94, 0.97, 0.99]}
)

# Exact candidates, without a Cartesian product; a 2D NumPy array also works.
result = calibrate(
    ..., method="trf", grid_search=[(0.30, 0.94), (0.35, 0.97), (0.40, 0.99)]
)
```

Candidate columns follow **the supplied `calib_params` order**, even when model,
regime, and shock parameters are mixed. Every row specifies every parameter;
for one parameter use `[(0.3,), (0.5,)]`. Mapping keys use result parameter names,
including qualified names such as `regime_tau_r1` and `shock_Z_til_r0_t0`.
Omitted mapping parameters retain their initial guesses during the search and
remain free during optimization. Counts must be at least two and require finite
bounds; explicit values must be finite and within the effective bounds.

The original guess (or saved guess with `initialize_from_saved=True`) is always
an additional candidate. Duplicate candidates are evaluated once, and ties
prefer the original guess, then the first best candidate. Failed or nonfinite
evaluations are skipped; an entirely invalid search raises an error. Scores use
unweighted squared residuals for root finding and exactly identified TRF, and
weighted squared residuals for minimization and over-identified TRF. Custom
robust losses do not change this initial score. Target transforms apply normally.

Scalar searches require an explicit `method="trf"`, `"Nelder-Mead"`, or
`"secant"` (one target only), since the default scalar solvers do not accept a
starting guess. Optimization always follows the search. `grid_search=None`
keeps existing behavior. Searches run sequentially; Cartesian candidate counts
multiply across axes, so explicit candidate rows can reduce work substantially.

`result.grid_search` contains `initial_params`, `best_params`, `best_score`,
`evaluations`, and `failures`. Diagnostic arrays follow `result.parameters_array`
order (model, regime, then shock parameters), while input rows follow caller
order. Grid counts include the baseline and failures; `result.iterations`
continues to describe only the optimizer. `progress_every` controls grid
progress logging as well as optimizer logging.

#### Saving and Loading Calibrated Parameters

Persist calibrated parameters for reuse across sessions:

```python
from equilibrium import save_calibrated_params, read_calibrated_param, read_calibrated_params

# Save calibrated parameters with a label
save_calibrated_params(
    params={'bet': 0.96, 'delta': 0.08},
    label='baseline_model',
)

# Read a single calibrated parameter
bet_value = read_calibrated_param('baseline_model', 'bet')

# Read multiple calibrated parameters at once
params = read_calibrated_params('baseline_model', names=['bet', 'delta'])
```

### Working with Model Variants

Create model variants with different parameters:

```python
# Create a variant with different parameter
params_new = {'bet': model.params['bet'] + 0.01}
model_variant = model.update_copy(params=params_new)
model_variant.solve_steady(calibrate=False)
model_variant.linearize()
```

### Deterministic Simulations

Use `DetSpec` to define policy experiments with one or multiple parameter regimes:

```python
from equilibrium.solvers.det_spec import DetSpec

# Create a scenario specification
spec = DetSpec()

# Add regime 0 with baseline parameters and a shock
spec.add_regime(0, preset_par_regime={"tau": 0.3})
spec.add_shock(0, "z_tfp", shock_per=0, shock_val=0.01)

# Add regime 1 with different parameters, starting at period 20
spec.add_regime(1, preset_par_regime={"tau": 0.35}, time_regime=20)

# Build exogenous paths for simulation
z_path = spec.build_exog_paths(model, Nt=100, regime=0)
```

### Plotting Results

Visualize simulation results and IRFs:

```python
from equilibrium import plot_deterministic_results
from equilibrium.plot import plot_model_irfs

# Plot deterministic results
plot_deterministic_results(
    results=[result1, result2],
    include_list=["c", "k", "y"],
    plot_dir="./plots",
    result_names=["Baseline", "Policy Change"],
)

# Plot model IRFs with automatic save paths
plot_model_irfs(
    model=model,
    shock="z_tfp",
    Nt=40,
    plot_dir=None,  # defaults to settings.paths.plot_dir / "irfs" / model.label
    include_list=["c", "k", "y"],
)
```

### Saving and Loading Results

Read steady-state values and calibrated parameters saved with the model label:

```python
from equilibrium import (
    read_steady_value,
    read_steady_values,
    read_calibrated_param,
    read_calibrated_params,
)

# Read steady-state values
steady_c = read_steady_value("c", label="my_model")
steady_vals = read_steady_values(["c", "k", "y"], label="my_model")

# Read calibrated parameters
bet_value = read_calibrated_param('my_model', 'bet')
params = read_calibrated_params('my_model', names=['bet', 'delta'])
```

## API Reference

### Core Classes

#### `Model`

The main class for defining and solving DSGE models.

**Key Methods:**

- `finalize()`: Compiles model rules into executable functions
- `solve_steady(calibrate=False)`: Solves for steady-state values
- `linearize()`: Linearizes model around steady state
- `simulate_linear(Nt, s_init=None, shocks=None)`: Simulates linearized model
- `compute_linear_irfs(Nt_irf)`: Computes and returns impulse response functions; the full tensor is also stored in `model.linear_mod.irfs`
- `add_exog(var, pers=None, vol=None)`: Adds an exogenous process and optionally sets its persistence and volatility parameters

## Performance Tips

- **Use JAX arrays**: Work with JAX numpy arrays for best performance
- **JIT compilation**: The solver automatically JIT-compiles functions for speed
- **GPU acceleration**: JAX can automatically use GPUs when available
- **Batch operations**: Use vectorized operations over manual loops
- **Function bundle reuse**: Model copies via `update_copy()` share compiled functions

## Configuration

Equilibrium uses a centralized configuration system based on Pydantic:

```python
from equilibrium.settings import get_settings

settings = get_settings()

# Access configured paths
print(settings.paths.data_dir)   # ~/.local/share/EQUILIBRIUM/
print(settings.paths.save_dir)   # data_dir/cache
print(settings.paths.plot_dir)   # data_dir/plots
print(settings.paths.log_dir)    # data_dir/logs
```

### Environment Variables

Override settings via environment variables:

```bash
# Override data directory
export EQUILIBRIUM_PATHS__DATA_DIR=/custom/path

# Enable logging
export EQUILIBRIUM_LOGGING__ENABLED=true
export EQUILIBRIUM_LOGGING__LEVEL=DEBUG
```

## Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature-name`)
3. Make your changes with proper tests
4. Follow the existing code style (Black formatting, type hints)
5. Submit a pull request

### Development Setup

```bash
# Clone and set up development environment
git clone https://github.com/dgreenwald/equilibrium.git
cd equilibrium

# Install with pip (recommended)
pip install -e .[dev]

# Or install from requirements files
pip install -r requirements-dev.txt
pip install -e .

# Or use conda
conda env create -f environment.yml
conda activate equilibrium-env

# Set up pre-commit hooks (recommended)
pre-commit install

# Run tests
pytest
# Or run a specific test file
pytest tests/test_deterministic.py
# Lint and type-check the package
ruff check src/equilibrium tests
mypy src/equilibrium
```

### Pre-commit Hooks

This project uses [pre-commit](https://pre-commit.com/) to ensure code quality. The hooks automatically run on each commit to check and format your code.

```bash
# Install pre-commit hooks (one-time setup)
pre-commit install

# Run hooks manually on all files
pre-commit run --all-files

# Run hooks on staged files only
pre-commit run

# Update hooks to the latest versions
pre-commit autoupdate
```

The pre-commit hooks include:
- **Black**: Code formatting (88-character limit)
- **Ruff**: Linting and import sorting (runs repo-wide to mirror CI)
- **Trailing whitespace removal**
- **End-of-file fixer**
- **YAML/TOML validation**

### Code Style

- Use [Black](https://black.readthedocs.io/) for code formatting (88-character limit)
- Include type hints for function signatures
- Follow NumPy-style docstrings
- Use relative imports within the package
- Pre-commit hooks will automatically format and check your code

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Citation

If you use Equilibrium in your research, please cite:

```bibtex
@software{equilibrium,
  title={Equilibrium: Dynamic General-Equilibrium Solver in JAX},
  author={Daniel L. Greenwald},
  url={https://github.com/dgreenwald/equilibrium},
  year={2026}
}
```

## Support

For questions, bug reports, or feature requests, please open an issue on [GitHub](https://github.com/dgreenwald/equilibrium/issues).
