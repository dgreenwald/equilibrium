# Moving project-side code into `equilibrium`

Suggestions from consolidating the project scaffold (`equilibrium init`) and reviewing a mature project built on it (`bank_capital`). Each item names the code that projects currently write themselves, proposes a package API, and says what the scaffold could then drop.

The guiding rule: **anything that is not about a specific model belongs in the package**. That covers label conventions, result I/O, spec construction from data, plotting plumbing and LaTeX export. Projects should keep only equations, parameters, feature-to-flag mappings, experiment definitions, and lists of what to run and plot.

Priorities: **P1** = duplicated in every project or works around a private API. **P2** = substantial project code that is generic. **P3** = convenience.

---

## P1 — Small, high-value fixes

### 1. `ModSpec` helpers — **done**

**Was:** Every module re-implemented `_coerce_modspec(spec)` (bank_capital had copies in `specifications.py`, `fit_manager.py`, `plot_utils.py`; scaffold2 had another). `_strip_experiment_modifiers()` and `_get_fit_time_series_experiment()` rebuilt a `ModSpec` without some features. `RunItem` had a private `_coerce_modspec`.

**Implemented** in `src/equilibrium/modspec.py`:
```python
ModSpec.coerce(spec) -> ModSpec            # identity for ModSpec; wraps str/list/None
spec + "labor"; spec + ["a", "b"]          # == spec.plus(...); skips features already present
spec - "no_mtm"; spec - ["a", "b"]         # == spec.without(...); ignores absent features
["baseline"] + spec; "baseline" + spec     # __radd__
spec.has_any(*f); spec.has_all(*f)
spec.only_one_of(*f) -> str | None         # raises ValueError if more than one present
ModSpec(other_modspec)                     # now copies features (previously collapsed to one feature)
```
Specs compare and hash by their ordered feature list, so `RunItem`s now compare by value too. Canonical (sorted) ordering was not added.

**Scaffold:** `coerce_modspec` removed from `specifications.py`; `main.py` writes variants as `main + "labor"`.

### 2. Public "cached steady state exists" check — **done**

**Was:** `main.py` (scaffold and bank_capital) called the private `mod._steady_snapshot_path()` / `_steady_snapshot_path(_from_label=...)` to decide where to seed a solve. That private helper also created `save_dir` as a side effect, needed a `Model` instance, and the `<label>_steady_state.json` naming rule was written out in five places.

**Implemented:**
```python
from equilibrium import has_steady_state, steady_state_path

steady_state_path(label, save_dir=None) -> Path      # single definition of the file name; no side effects
has_steady_state(label, save_dir=None, *, include_backups=False) -> bool
mod.has_steady_state(label=None, *, include_backups=False)  # defaults to mod.label
equilibrium.utils.io.steady_state_backups(label, save_dir=None) -> list[Path]
```
`Model._steady_snapshot_path`, `read_steady_value(s)` and the regime-label resolver now use `steady_state_path`; the save directory is created only when saving. There is one cache file per label (calibration only affects how loaded values are applied), so there is no `calibrated=` argument.

**Scaffold:** `get_initial_guess_label()` uses `mod.has_steady_state()` / `has_steady_state(main_label)`. It is still needed because `initial_guess_from_label` takes precedence over the model's own cache; see item 3.

### 3. Unify `INIT_FROM` with `Model(fallback_labels=...)` — **done** (option B)

**Was:** `initial_guess_from_label` always replaced the model's own cache. `fallback_labels` was only tried after every other attempt and was broken: for each fallback label it counted that label's backups but loaded the model's *own* backup files, and it never tried the fallback's main cache. It was not copied by `update_copy`.

**Implemented:** `fallback_labels` is the default seeding mechanism. `solve_steady` tries, in order:
1. `initial_guess_from_label`, if given (unchanged: explicit, and still raises `FileNotFoundError` if missing);
2. the model's own cache;
3. each fallback label that has a cache;
4. `steady_guess` from scratch;
5. own backups, then each fallback label's backups (now loading the right files).

Also:
- Each attempt starts from the model's own guesses. Previously the "from scratch" retry reused the guess loaded by the failed attempt.
- `load_initial_guess=False` is respected. Previously the first attempt loaded the cache regardless.
- `update_copy` copies `fallback_labels`.
- The source that succeeded is stored in `mod.steady_guess_source` and printed when `display=True`.
- The internal steady sub-model no longer saves its own duplicate `<label>_steady[_cal]_steady_state.json` snapshots.

**Scaffold:** `INIT_FROM` maps labels to lists of fallbacks, and `MAIN_MODEL` is appended. They are passed to `create_model(..., fallback_labels=...)`. `get_initial_guess_label()` is gone.

### 4. `solve_steady(raise_on_failure=True)` — **done** (default `True`)

**Was:** Every runner checked `if not result.success: raise RuntimeError(...)`. Code that didn't check carried on with an empty or stale steady state and failed later with an unrelated error, or silently produced wrong results.

**Implemented:** `solve_steady(..., raise_on_failure=True)` raises `equilibrium.SteadyStateError` (a `RuntimeError`) once every attempt in the search order has failed. The error carries:
- `label`;
- `attempts` (the initial guesses tried);
- the solver `message`;
- `residual_norm`;
- `worst_residuals`, labeled like `"bet (calibration)"`, `"log_K (transition)"` or `"I (optimality)"`;
- the raw `result`.

`raise_on_failure=False` restores the old behavior. Internal steady sub-models never raise, so retries still happen. `calibrate()` / `estimate()` turn the exception into their existing penalties.

**Scaffold:** the `solve_steady()` wrapper in `main.py` is gone; it calls `mod.solve_steady(...)` directly.

### 5. `DetSpec` from a matrix of innovations — **done**

**Was:** The scaffold's `tfp_path` experiment and bank_capital's `_build_det_spec_from_fit_time_series` and gradual-shock branches each looped `add_regime(t, time_regime=t)` + `add_shock(t, ...)`, with their own tolerance filters and per-period preset parameters.

**Implemented:**
```python
DetSpec.from_innovations(
    innovations,            # (T, n) array + shock_names, DataFrame, or {shock: series}
    shock_names=None,
    *, anticipated=False,   # True: one regime, shocks at periods t (news; nonlinear solver only)
    start=0,                # row t hits at time start + t (path index start + t + 1)
    tol=0.0,                # drop |value| <= tol
    preset_par_paths=None,  # {param: length-T path}; unanticipated changes
    skip_empty=True,        # no new regime for periods with no news
    **kwargs,               # label, Nt, preset_par_init, z_init, ux_init
)
```
Tests check that the resulting paths match the hand-written regime loop for both solvers. They also check that skipping empty periods leaves linear paths identical and nonlinear paths equal within 1e-6.

**Found along the way:**
- **The linear solver ignores anticipation.** `solve_sequence_linear` computes controls from the linear policy rule, so shocks at `period > 0` within a regime act as surprises when they hit, while `deterministic.solve_sequence` anticipates them. It now warns. Item 19 below proposes supporting news shocks properly.
- **Regime changes are always unanticipated,** because each regime is solved only when it is reached. The scaffold's `delta_regime` comment wrongly said "announced at t=0"; it is fixed, and the template `AGENTS.md` now explains the information timing. Item 20 below covers announced changes.

**Scaffold:** `tfp_path` uses `from_innovations`; adding the `news` feature makes it anticipated.

### 6. Remove the `t=0` timing pitfall — **done** (IRF `drop_initial` option)

**Was:** Deterministic paths include the initial state at index 0, so a regime-0, period-0 shock first appears at `t=1`. IRFs start at impact (`t=0`). `PointTarget(time=...)` is a raw row index, so the same target meant different periods for `linear_irf` and for the sequence solvers, and IRF and deterministic plots were off by one.

**Implemented:** `compute_irfs(Nt, drop_initial=True)` on `LinearModel` and `Model.compute_linear_irfs`, plus `LinearSpec(drop_initial=True)` for `calibrate(solver="linear_irf")`. The default keeps today's output. With `drop_initial=False` a zero row (the pre-shock steady state, exact because IRFs are deviations) is prepended, so impact is row 1 for every solver. `IrfResult.has_initial` records the layout and is saved and loaded; `IrfResult.impact_index` returns 0 or 1. The raw `linear_mod.irfs` tensor always starts at impact. `compute_irfs` now also clears the cached `IrfResult` dict, which previously went stale when IRFs were recomputed. The `PointTarget.time` docstring documents the convention.

**Scaffold:** `main.py` computes IRFs with `drop_initial=False`; `AGENTS.md` now states one rule (pre-shock at `t=0`, impact at `t=1`), and the fit example comment names the target periods.

Not done: flipping the global default to `drop_initial=False`, which would shift every existing IRF index.

---

## P2 — Generic machinery that projects currently own

### 7. Fit specifications as package data types — **done**

**Was:** bank_capital's `fit_manager.py` (344 lines) and the scaffold's `fit_manager.py` turned tuple-based `FIT_SPECS` into `ModelParam`/`ShockParam`/`PointTarget`, looked up horizons per solver, applied per-model initial-guess overrides, built save labels and printed summaries.

**Implemented** (`solvers/fitting.py`, exported from `equilibrium`):
```python
FitSpec(
    name, experiment,              # feature names (-> build_spec) or a DetSpec / LinearSpec
    Nt={"deterministic": 100, "linear_sequence": 40},   # keys = allowed solvers (+ "linear_irf", "custom")
    params=[ModelParam(...), ShockParam(...), RegimeParam(...)],
    targets=[PointTarget(...), FunctionalTarget(...)],
    guess_overrides={model_label: {param_key: initial}},
    series_transforms=None, options={...}, solver_options={...}, description="",
)
run_fit(mod, fit, solver=..., build_spec=configure_experiment, mod_spec=None,
        series_transforms=None, solution_builder=None, label=None,
        save_tex=False, print_summary=True, **overrides)   # overrides merge over options
fit_label(model_label, fit_name, solver)   # "<model>_<fit>_<solver>"
calib_param_key(param)                     # result/saved name, e.g. "shock_Z_til_r0_t0"
```
- **Validation.** `FitSpec` collects every problem into one error when constructed: unknown solvers, non-positive horizons, targets beyond a horizon, duplicate parameters, unknown or out-of-bounds guess overrides, and `options` keys that `calibrate` doesn't accept or that `run_fit` sets itself. Before optimizing, `run_fit` reports parameters, shocks and target variables the model lacks.
- **`options` vs `solver_options`.** `options` holds `calibrate` arguments and is checked. `solver_options` holds solver keyword arguments and is passed through unchecked.
- **`build_spec`.** It is called as `build_spec(experiment, *, mod_spec, mod, Nt)` and may return a tuple. This matches the existing `configure_experiment` signatures.
- **Custom objectives.** `FunctionalTarget` gained `names` / `target_values`. `CalibrationResult` gained `target_details`, `label`, `target_table()` and `summary()`, which replace project summary printers.
- **Custom pipelines.** `run_fit(solver="custom", solution_builder=...)` routes to `calibrate_custom`.
- **Warm start** is `options={"initialize_from_saved": True}` (or `run_fit(..., initialize_from_saved=True)`). `save_tex=True` covers the LaTeX hook from item 12.
- `ShockParam` now checks that `initial` lies within `bounds`.

**Scaffold:** `fit_manager.py` is gone. `fit_specifications.py` defines `FitSpec`s, and `main.py` calls `equilibrium.run_fit`. The end-to-end test runs `fit_linear_sequence`.

**Migrating from dict `FIT_SPECS`** (there is no automatic converter):

| old key | new field |
|---|---|
| `experiment` | `experiment` |
| `Nt_by_solver` | `Nt` |
| `free_params: (name, init, bounds)` | `ModelParam(name, init, bounds)` in `params` |
| `shock_params: (name, init, bounds, r, p)` | `ShockParam(name, init, bounds, regime=r, period=p)` in `params` |
| `point_targets: (var, t, value)` | `PointTarget(var, t, value)` in `targets` |
| project objectives (e.g. `beta_targets`) | `FunctionalTarget(func, names=..., target_values=...)` in `targets` |
| `calibration_options` | `options` (solver keyword arguments go in `solver_options`) |
| `guess_overrides` | `guess_overrides`, keyed by `calib_param_key` |

### 8. Calibration "families" (reading fitted parameters across variants) — **done** (reduced scope)

**Was:** bank_capital's `constants.get_calibration_model_label()` / `get_calibration_run_label()` map variants (`capital_structure_no_mtm`) onto the model whose fit they inherit (`capital_structure`), using substring matching. `parameters.py` then reads fitted values one at a time with defaults, and `specifications._get_fitted_inv_efficiency_shock()` tries several solver labels in order.

**Decided:** keep reading fitted values explicit in project code, with no `Model(calibration_source=...)` hook. Variants deliberately override some fitted values after reading them, for example `high_loan_cost` sets `loan_cost_exp`, and an automatic updater would clobber those overrides. Results normally come from one specific fit, so fallback label sequences matter only for warm starts. Variant-to-family mapping (substring matching) stays in the project.

**Implemented:**
- `read_calibrated_params(label, names=[...], default=None, regime=None)` returns only the requested names, in order.
  - Missing names raise one `KeyError` that lists them alongside the available names.
  - `default` is applied per name, and a warning is logged whenever defaults are used.
  - Without `names`, the behaviour is unchanged.
- `calibrate(..., initialize_from_saved=True, load_label=[a, b, ...])` (also `calibrate_custom`, and `FitSpec.options`) warm-starts from the first label that has a saved file, and logs which one it used.
- Fixed the README/CLAUDE.md examples of `read_calibrated_param(s)` / `save_calibrated_params`, which used signatures that don't exist.

### 9. Time-series (Kalman) fitting workflow — **done**

**Was:** bank_capital's `fit_time_series_manager.py` (248 lines) built the state space; ran the filter, state smoother and shock smoother; converted the smoothed states into a `DeterministicResult`; saved the innovations in an ad hoc `.npz`; and zeroed the volatilities of inactive shocks in place (`update_active_shocks`). The first shock was recovered only by prepending a zero observation and trimming it off afterwards.

**Implemented** (`estimation/smoothing.py`):
```python
from equilibrium.estimation import smooth_shocks, SmoothedShocks

res = smooth_shocks(
    mod, data,                          # DataFrame (index kept) or (T, n_obs) array
    observables={"I": "inv", ...},      # model variable -> data column
    active_shocks=[...],                # others get zero variance; mod is not modified
    initial="steady_state",             # or "unconditional"
    meas_err=None, in_deviations=True, fixed_init=None,
)
res.result          # DeterministicResult in levels (UX, Z, Y, steady states)
res.innovations     # (n, n_shocks) array; res.shock_names, res.index, res.to_frame()
res.log_like
res.replay_spec()   # DetSpec.from_innovations(...) that reproduces the path
res.save(label);  SmoothedShocks.load(model_label, label)
mod.with_active_shocks(shocks)   # copy with other VOL_* = 0, re-solved like mod
```
- **Timing.** This follows the same convention as deterministic paths: row 0 of `result` is the initial state, and innovation row t hits row t+1.
  - `initial="steady_state"` starts the filter exactly at steady state with zero variance. It returns T innovations, the first being the shock into the first data period, and T+1 path rows. This replaces the zero-observation hack and stays exact even when the observables don't pin the state.
  - `initial="unconditional"` starts from the unconditional distribution. Row 0 is the smoothed first period, followed by T-1 innovations.
- **Tests.** Data generated from known innovations is recovered exactly, and `replay_spec()` reproduces the smoothed path under the linear solver in both modes.
- **Fitting to smoothed paths.** Use `run_fit(solver="custom", solution_builder=lambda m: smooth_shocks(m, data, ...).result)`; this is documented in the docstring. No separate helper was added.

**Scaffold:** not added. The scaffold doesn't need to cover every package feature.

### 10. Plot specifications and overlays — **done**

**Was:** bank_capital's `plot_utils.py` and `plot_deterministic.py` (≈900 lines) and the scaffold's `plot_utils.py` reimplemented several pieces: `FigureSpec` with a `solver -> result_kind` map, per-figure style special cases, overlay transform copies with `diff` turned off, include-list swaps for differently named data, and a DataFrame-to-overlay loader. The overlay series was also missing from the legend.

**Implemented:**
- **Naming.** `PlotSpec` is renamed `PlotStyleSpec` (shared styling), and `PlotSpec` remains as an alias. The new figure-set class is `FigureSpec`, and the scaffold's dict is now `FIGURE_SPECS`.
- **`equilibrium.plot.FigureSpec`** says what to plot, while styling comes from a `PlotStyleSpec`. Fields: `result_labels`, `solver`, `name`, `include_list`, `T_max`, `overlay`, `overlay_date_zero`, `deviation_from`, `style_overrides`, `plot_kwargs`.
  - `solver` accepts `"deterministic"`, `"linear_sequence"` or `"path"` (a single saved `DeterministicResult`, e.g. smoothed shocks) and is mapped to the existing `result_kind`. `result_kind` and the saved file layout are unchanged, because `"deterministic"` already meant single saved paths.
  - `fig.render(style=..., include_list=..., T_max=..., overlay_data=df, overlay_aliases=..., overlay_series_transforms=...)` loads the results and plots them, merging `style_overrides` into a copy of the shared `PlotStyleSpec`.
- **`plot_deterministic_results` / `prepare_deterministic_paths`** gained three overlay options:
  - `overlay_data` can be a date-indexed DataFrame, with `overlay_date_zero` naming the data row aligned with path row 0, the pre-shock state. It must match exactly one row.
  - `overlay_aliases={model_var: data_column}` works for DataFrame and dict overlays.
  - `overlay_series_transforms="no_diff"` reuses the model transforms with differencing turned off, for data already in deviations.
  - `resolve_overlay_data` is the public helper behind these.
- **Legend bug fixed.** A line is labelled only if its group has a title, and project title tables never list the overlay. The overlay now gets its `overlay_name` unless the caller titles it, and `legend_exclude` still hides it.

**Scaffold:** `plot_utils.py` and `data_manager.load_overlay_data` are removed. `plot_deterministic.py` is `FIGURE_SPECS` of `FigureSpec`s plus a loop that calls `fig.render(style=K.plot_style, ...)`. `constants.plot_spec` is now `constants.plot_style`.

### 11. LaTeX export of results — **done** (reduced scope)

**Was:** bank_capital's `save_plot_extrema_to_latex` re-read the CSV that `plot_deterministic_results` had just written and wrote six fixed statistics per (group, variable). Two research projects wrote per-regime preset parameters to one `.tex` file per number.

**Decided:**
- **No `DetSpec.save_params_to_latex`.** `deterministic.solve_sequence(..., save_regime_steady=True, save_regime_steady_tex=True)` already writes each regime's parameters, presets included, to `<model>__<exper>__rNN_params.tex`, accessed as `\param{...}`. One-number-per-file output is a project formatting choice.
- **Not added to the scaffold.** The scaffold opens a project; it isn't a tutorial.

**Implemented:**
- `latex_key(value)`: a public key sanitizer, used by the new export. Existing key formats are unchanged.
- `equilibrium.plot.path_stats(prep, key, stats=("min", "max", "last"), periods=(), exclude_groups=())` computes statistics in memory from `PreparedPaths`, with no CSV round-trip.
  - `stats` is any of `min`, `max`, `abs_max`, `first` and `last`.
  - `periods=(1, 9)` exports the values at those rows, e.g. impact and eight periods later.
  - Missing values are ignored.
  - Keys are `<key>_<group>_<variable>_<stat>`.
- `save_path_stats_to_latex(prep, key, ...)` writes `<tex_dir>/<key>_stats.tex` through `write_latex_property_list`. Values are read with `\pathstat{...}`, on a property list shared across figures.
- `FigureSpec.prepare(...)` returns the paths exactly as `render` plots them: transforms, horizon, overlay and deviations. `FigureSpec.save_stats_tex(key=None, stats=..., periods=..., include_overlay=True, ...)` exports their statistics.
  - The deviation step was extracted from `plot_deterministic_results` into `_apply_deviation`, so plotting and export share it.
  - A test checks that exported values equal the plotted CSV, with and without deviations.
- `run_fit(save_tex=True)` (item 7) covers calibrated parameters.

### 12. Style tables for models and experiments — **done**

**Was:** Every `constants.py` defined `{label: (title, color, style, marker)}` with all four fields, split it into four dicts, and looped to copy each model's style to every `"<model>_<experiment>"` key. Scaffold2's version of that loop was broken.

**Implemented:** `PlotStyleSpec.from_style_table(table, **other_fields)`.
- **Partial entries.** An entry can be a tuple in (title, color, linestyle, marker) order, possibly shorter and with `None` to skip a field; a dict with any subset of those keys; or a bare string meaning the title. Invalid entries raise.
- **Field-by-field fallback.** Only the given fields are set, so the existing `style_level="full"` lookup fills the rest one field at a time: `"<model>_<experiment>"`, then `"<model>"`, then `"<experiment>"`, then the defaults (color cycle, solid line, no marker). `{"baseline_tfp_shock": {"linestyle": ":"}}` keeps the baseline title, color and marker. Experiment results inherit their model's style with no loop.
- **Untitled groups are labelled.** Style specs built from a table set the new `title_untitled_groups=True`, so a line whose group has no title is labelled with its group name instead of being dropped from the legend. Plain `PlotStyleSpec` / `plot_paths` behaviour is unchanged.

**Scaffold:** `constants.py` keeps `STYLE_TABLE` and builds `plot_style` with one call. The experiment loop and the four splitting comprehensions are removed.

### 13. Rule-based series transforms — **done** (glob keys)

**Was:** Projects derived `series_transforms` with a loop over `plot_vars ∪ var_titles` when `constants.py` was imported, e.g. `log_*` became a percent deviation, and bank_capital's `if/elif` chain handled rates and ratios. Any variable outside those lists silently got no transform. That included fit targets, extra `FigureSpec` variables, overlays and smoothed paths, so a `PointTarget("log_inv", ...)` could be matched in raw log levels.

**Implemented:** `series_transforms` keys can be glob patterns (`*`, `?`, `[...]`, case-sensitive) alongside exact names, in the same plain dict. An exact name wins; otherwise the first matching pattern in dict order applies. Every lookup goes through `resolve_series_transform(transforms, name)`, which is exported, so plots, fits, overlays (including `"no_diff"`) and statistics all use the same rules. Dicts with only exact names behave exactly as before. A `SeriesTransformRules` class was not needed.

**Scaffold:** the import-time loop is replaced by one `"log_*"` entry.

**Found along the way:** `calibrate(calibrate_initial=False)` did not pass the setting on to the sequence solvers. After the re-solve fix, `linear_sequence` fits therefore ran on the calibrated steady state. It is now passed through. `calibrate(solver="linear_sequence")` also saved a results file on every evaluation, because `solve_sequence_linear` defaults to `save_results=True`; that is now off, matching the deterministic branch.

---

## P3 — Conveniences and optional structure

### 14. A generic runner (optional)

**Today:** The scaffold's `main.py` and bank_capital's `main.py` share the same loop:
1. `configure_model` → `create_model`;
2. steady (seeded) → IRFs → per-experiment `configure_experiment` → solver or fit;
3. explicit `--model-spec` handling and derived `linear_*` run types.

**Proposal:** `equilibrium.runner.run(configs, run_type, *, create_model, configure_model, configure_experiment, fits=None, horizons=...)` plus `equilibrium.runner.cli(...)`, which adds the standard `--run-type/--main-model/--model-spec` arguments.

**Trade-off:** `main.py` is the file users read and edit most, and its explicit loop is easy to customize (bank_capital's `fit_time_series` and `active_shocks` additions). I'd recommend this only if it stays a thin helper that projects can bypass, and keep the explicit loop in the scaffold until the API settles.

### 15. Data alignment helper

**Today:** bank_capital's `process_irf_data` / `load_observable_data` and the scaffold's `load_overlay_data` all slice a date-indexed DataFrame from a start date, normalize relative to a base date, and map data columns to model names.

**Proposal:** `equilibrium.io.align_data(df, start, n_periods=None, base=None, columns_map=None, log_cols=())`. It returns a frame aligned to model period 0 and feeds both overlays (item 10) and `smooth_shocks` (item 9). pandas is already an optional dependency (`equilibrium[dataframe]`).

### 16. Small block utilities

- bank_capital's `partial_sum_block` (an AR(1) partial-sum helper) and the scaffold's `labor_supply_block` are candidates for `equilibrium.blocks`: generic, small, and repeatedly useful.
- `model.get_agent_type()` (stripping digit suffixes from agent names) suggests `add_block(..., rename=...)` could accept a callable or a pattern for families of agents (`C0`, `C1` → type `C`).

### 17. Model-label hygiene

- Warn when `configure_model` receives a feature it doesn't handle. A typo currently produces a model identical to the base one under a new label. A package-side `ModSpec` could support `ModSpec(..., allowed=KNOWN_FEATURES)`, or the runner could compare features against what `configure_model` consumed.
- A guard in `Model.solve_steady(calibrate=True)` that warns when a calibrated discount factor (or any parameter flagged with bounds) leaves its admissible range. The scaffold's first draft calibrated `bet = 1.002` without complaint.

### 18. Scaffold maintenance

- Add `tests/test_scaffold.py`'s end-to-end run to CI, so template drift against API changes is caught (`PointTarget` signatures in the old AGENTS.md were stale for months).
- When items above land, remove the corresponding project-side code from the templates in the same PR, and update the generated `AGENTS.md`.

---

### 19. News shocks in the linear sequence solver

**Today:** `linear.solve_sequence_linear` builds each regime's path from the policy rule `u = G_x x + G_z z`, which ignores known future shocks. A `DetSpec` with shocks at `period > 0` therefore means "news" to the nonlinear solver but "surprise" to the linear one. The linear solver now warns.

**Proposal:** Add the anticipated-shock term to the linear solution. With the model in state-space form this is the standard forward sum over expected future innovations, computed once per regime from the existing linearization matrices. Linear and nonlinear sequences would then agree for small news shocks, and `calibrate(solver="linear_sequence")` could fit anticipated paths.

### 20. Announced (anticipated) regime changes

**Today:** Each regime is solved only when it is reached, so a parameter change at `time_regime=t` is a surprise at `t`. There is no way to say "announced at 0, effective at 20". The scaffold's comment claimed otherwise and has been corrected.

**Proposal:** `add_regime(..., announced_at=0)`, or a `DetSpec(anticipated_regimes=True)` mode. The nonlinear solver would solve one path with time-varying parameters from the announcement date. That needs parameter paths in the deterministic solver, rather than one parameter set per regime.

## Suggested order

1. Items 1–4 (small, unblock scaffold cleanup).
2. Items 5, 6, 12, 13 (spec/plot conveniences; small API surface).
3. Item 7 (FitSpec/run_fit), then 8.
4. Items 9 and 10 (largest reduction in project code).
5. Item 11, then 14–17 as needed.
