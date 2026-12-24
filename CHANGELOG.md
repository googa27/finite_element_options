# Changelog

## Unreleased

- **Breaking:** `fdsolver` is removed at its published date, with the `fd` extra.
  Use `finite_difference_options` for finite-difference solves.
- **Breaking:** `jax_greeks` is removed, with the `jax` extra. It evaluated the
  closed Black-Scholes formula, and its `auto` backend changed precision with the
  measured run time. Use the Greek methods of `EuropeanOptionBs`.
- **Breaking:** the regime-switching quanto study left the wheel. It is now the
  separate package `regime_switching_quanto` in `research/`, which owns the
  `volatility`, `changepoints`, `quantlib`, `identifiability`, `uncertainty` and
  `jax-regime` extras. Its results and stored evidence are unchanged.
- **Breaking:** the American lower-obstacle LCP is solved by policy iteration
  (Reisinger and Witte, arXiv 1012.4976). `PolicyIterationSolver` and
  `PolicyIterationSettings` replace `ProjectedSORSolver` and
  `ProjectedSORSolverSettings`; `LCPDiagnostics` has no `relaxation`, and its
  default `solver` is `policy_iteration`.
- American exercise uses the payoff at each degree of freedom as obstacle and
  starting value. The L2 projection used before lies below the payoff near the
  strike, so prices could fall below intrinsic value. `SpaceDiscretization`
  implementations need the new `obstacle()` method for American exercise.
- The Heston CLI route enforces Dirichlet values at both spot edges and prints the
  price at spot `--k` and variance `--theta`. Calls lacked the upper boundary
  value and came out about a third too low.
- Markov AR(2) hold-out forecasts now apply the AR terms to deviations from the
  lagged regime means and mix over joint regimes, matching the statsmodels
  one-step likelihood. The stored volatility benchmark predates this change.
- The volatility promotion gate requires a 5% QLIKE improvement for negative
  QLIKE too; it promoted a challenger at -1.00 against a baseline at -1.04.
- `SpaceSolver.dirichlet` prices boundaries at the solver's time to maturity under
  a `TimeToMaturity` transform, and Heston-3D boundaries discount at the expected
  average of the rate coordinate instead of the payoff's constant rate.
- Regime-switching FEM boundaries use the product forward for composite payoffs,
  and digital payoffs start from nodal-cell averages, which removes a first-order
  bias. The FEM column in `docs/REGIME_SWITCHING_QUANTO_RESEARCH.md` predates this.
- The smoothed high-volatility probability is dated by the day whose variance it
  describes. At AR order 2 it was one observation early.
- Test profiles bound pytest to `>=9,<9.2` while pytest-benchmark 5.3.0 uses
  the removed private `_nodeid` attribute. Reassess when an upstream compatible
  plugin is released; retain actual benchmark execution. Runtime dependencies
  and numerical tolerances are unchanged.
- Admit exact registered compiler.v1 public Black-Scholes output with explicit
  version selection while preserving historical compiler.v0 defaults and bytes.
- Use maintained sparse scikit-fem P1 assembly and quadrature in manufactured
  validation, retaining the independent SymPy PDE and existing error budgets.

- **Breaking in 0.2.0:** the deterministic `calibration` extra no longer installs
  PyMC or ArviZ. Migrate Bayesian calibration and posterior workflows to Python
  3.12 and install `finite-element-options[bayesian]`; add `[bayesian-jax]` only
  when the JAX-native NumPyro route is required. The legacy `PyMCCalibrator` and
  `sample_pymc_calibration` imports remain as lazy compatibility names and require
  both `[calibration,bayesian]` because their Heston data path also uses pandas.

- Added the exact-pinned Python 3.12 `[jax-regime]` research profile: DYNAMAX
  full-covariance HMM calibration, analytically marginalized NumPyro NUTS,
  daily-boundary Diffrax pricing, chronological held-out selection, audited
  content-addressed PDP inputs, hash-bound evidence and byte-reproducible visuals.
  Canonical writes now require explicit exact-config publication; all outputs
  remain research-only, not market calibrated, and not production ready.

- Added bounded, weighted pricing calibration primitives with explicit quote
  units, bid-ask/vega/explicit weighting, robust-loss metadata, deterministic
  multi-start diagnostics, holdout RMSE, fail-closed pricing-engine checks, and
  validated-engine Heston calibration provenance.
- Added validation meta-gates for benchmark coverage, separated convergence
  error budgets, manufactured residual canaries, no-arbitrage checks,
  same-input cross-backend parity, and American LCP complementarity evidence.
- Replaced American post-step payoff clipping with a reference lower-obstacle
  LCP path in `ThetaScheme`: projected-SOR diagnostics report primal/dual,
  complementarity, projected residual, exercise set, iteration count and
  explicit nonconvergence failures.
- Added constrained PyMC Heston calibration diagnostics: posterior draw validation
  enforces positive variance parameters and bounded correlation, Feller handling is
  explicit, MCMC acceptance gates cover rank-normalized R-hat, bulk/tail ESS,
  divergences, tree-depth hits and held-out RMSE, and `CalibrationResult` can now
  carry artifacts, diagnostics and sampler/pricing provenance.
- Reworked `src/estimation` calibration outputs to return structured
  `CalibrationResult` diagnostics. Synthetic fixture calibration now lives behind
  `SyntheticSurfaceCalibrator`; `HestonCalibrator` fails closed until a real
  Heston pricing engine is available, and `StatsmodelsCalibrator` is a
  deprecation shim that delegates to supported SciPy least squares without
  private Statsmodels imports or monkeypatches.
- Introduced an `AdaptiveMesh` utility enabling residual- or gradient-based
  adaptive refinement. Demo and solver now support configurable criteria and
  tests assert element counts increase or decrease accordingly.
- Added `src/problems` package with `OptionPricingProblem` and an explicit
  reduced-form `CreditRiskProblem` for constant-intensity defaultable zero-coupon
  claims.  The credit route now exposes analytical bond/loss/survival/recovery
  outputs and fails closed if routed through a spatial FEM solver.
- Integrated `pytest-benchmark` for performance tracking and configured CI to
  run tests with coverage reporting.
- Added mesh creation tests covering domain extent accuracy and invalid
  dimension handling.
- Introduced an experimental `FenicsSolver` using FEniCSx/UFL with optional
  dependency and benchmarking scaffolding against scikit-fem.
- Added a basic usage example script and documentation for running it.


### Unreleased: public reference resources (issue155)

- Package the unchanged `fem-bs-001` problem/result snapshots for installed consumers. The existing `*_PATH` names support Traversable reads; use `importlib.resources.as_file` within its context for Path-only APIs.
- Omitted library export paths now raise `ValueError` before generation. Pass an explicit path; `refresh_exports=True` additionally requires `export_directory`. Reference/package destinations are refused.
- Maintainers use `--publish-canonical` to refresh both canonical mirrors; `--output-dir` remains a caller-owned export. Numerical/reference schema/hash/class identities are unchanged.


### Unreleased: installed Pinares references (issue170)

- Package all five unchanged Pinares reference snapshots for ordinary wheel/sdist consumers. Existing public constants expose Traversable reads; use `as_file` within its context for concrete paths.
- Pinares writers now require explicit caller-owned destinations. Refresh additionally requires `export_directory`; its complete bundle preserves original manifest-relative paths beneath that root.
- Maintainer regeneration requires `--output-dir` or deliberate `--publish-canonical`. No implicit reference writes, new dependencies, numerical/hash changes or scientific promotion.
