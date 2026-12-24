# AGENTS.md — Finite Element Options Operating Contract

**Canonical for:** human contributors and coding/review agents  
**Audit baseline:** 2026-06-26  
**Default branch:** `master`  
**Portfolio epic:** [`haircut-engine` #62](https://github.com/googa27/haircut-engine/issues/62)  
**Local modernization epic:** [#43](https://github.com/googa27/finite_element_options/issues/43)

> The prior guide is preserved at
> [`docs/archive/AGENTS.pre-federated-audit-2026-06-26.md`](docs/archive/AGENTS.pre-federated-audit-2026-06-26.md).

## 1. Mission

Build an installable, reusable and numerically trustworthy finite-element library. Weak-form correctness, boundary algebra, convergence, diagnostics, reproducibility and dependency boundaries take priority over feature count or speed.

A module or demo is not a validated capability. A faster solve with worse or unknown error is not an improvement.

## 2. Required reading

Before a non-trivial change, read:

1. `docs/PRD.md`.
2. `docs/ARCHITECTURE.md`.
3. The owning GitHub issue and its parent.
4. Relevant tests and implementation.
5. User-facing README and benchmark documentation when behavior changes.

GitHub issues, canonical docs, tests and release manifests are authoritative. Local agent scratch files, caches and untracked notebooks are not.

## 3. Ownership

This repository owns meshes, finite-element spaces, weak forms, assembly, boundary treatment, time integration, adaptivity, sparse solver policies, sensitivities and FEM diagnostics.

Issue #39 domain/boundary rule: use explicit `DomainSpec`/`DomainAxis` or bound pairs whenever lower bounds, transformed coordinates or tail truncation matter. Meshes must carry named facets (`s_min`, `s_max`, `v_min`, `v_max`, ...), Dirichlet BCs must validate those names before enforcement, and boundary oracles must be evaluated at finite-element degrees of freedom rather than through an `L2` projection.

It does not own Haircut Engine domain or CASCADE policy, PDP internals, or a second production finite-difference implementation.

Cross-repository integration uses released wheels, a versioned solver contract, entry points and parity fixtures. Do not add production Git submodules, local-path release dependencies, branch dependencies or repository-relative imports.

## 4. Workflow

1. Start from current `master`.
2. Link the change to the correct parent/child issue.
3. Add a characterization or failing numerical test before changing semantics.
4. Separate package moves from mathematical changes.
5. Update contracts, tests, benchmarks, docs and deprecation notes together.
6. Run targeted numerical tests, then architecture, packaging and profile gates.
7. Describe mathematical risk, compatibility, performance and rollback in the PR.
8. Do not increase a capability's maturity without the required evidence.

## 5. Dependency direction

```text
contracts and diagnostic schemas
             ↑
mesh / spaces / forms / boundary conditions
             ↑
assembly / time integration / linear solvers / adaptivity / sensitivities
             ↑
validation and integration adapters
             ↑
examples / apps / research workflows
```

Rules:

- The stable import package is `finite_element_options`; no new public `src.*` imports.
- Contracts do not import scikit-fem internals, JAX, FEniCSx, PETSc, pandas, PyMC, Streamlit, plotting or Haircut.
- Numerical core does not import products, calibration, UI, examples or integration adapters.
- Optional imports are lazy and name the required extra.
- Examples and applications import the installed public package.
- Compatibility shims live only at package boundaries and have removal milestones.
- Add architecture tests for every new package boundary.

## 6. Mathematical preflight

For every PDE or FEM change, document:

- strong-form PDE and operator sign;
- forward/backward-time transform;
- domain and coordinates;
- initial or terminal condition;
- boundary partition, type and formula;
- weak form and integration-by-parts terms;
- coefficient regularity and quadrature policy;
- element family/order and expected spatial convergence;
- time integrator and expected temporal convergence;
- linear or nonlinear solver and stopping criterion;
- requested value, functional or sensitivity convention.

Product classes and UI defaults are not substitutes for this specification.

## 7. Mesh, forms and boundary rules

- Validate mesh dimension, topology, element orientation and boundary markers.
- Record mesh identity, refinement lineage and degrees of freedom.
- Element family, order, continuity and quadrature are explicit.
- Keep mass, diffusion, advection, reaction, source and coupling terms distinguishable.
- Evaluate variable coefficients using a documented quadrature or projection policy.
- Preserve sparse structure unless a measured small-system exception is documented.
- Essential-boundary elimination must update the right-hand side correctly.
- Neumann and Robin contributions must be retained in the weak form where required.
- Test boundary residuals, corners, time-dependent data and unsupported conditions.
- Generic FEM code must not guess financial far-field boundaries.
- Heston variance domains use the shared CIR diagnostics: exact time-average boundary variance, exact terminal conditional variance mean, exact CIR variance, Feller ratio and an explicit tail-mass policy.

## 8. Time integration and linear solvers

- New canonical code uses `time_integration`, not a `time` package.
- State the theta-scheme operator sign and formula used by implementation.
- Test spatial and temporal convergence separately.
- Time-dependent operators and boundaries have explicit assembly and reuse behavior.
- Rannacher smoothing, adaptive time stepping and remeshing are separate capabilities.
- A solver policy declares matrix assumptions, method, preconditioner, tolerances, iteration limit, reuse and diagnostics.
- Broad exception-based solver switching is prohibited.
- Return or raise a typed failure with residual and context when convergence fails.
- Record iterations, residual, factorization/preconditioner reuse and regularization.

For #153, `SpaceSolver.operator_cache_size` and `ThetaScheme.factorization_cache_size` default to two resident entries. Preserve exact cache keys, zero-capacity behavior, per-solve LU lifetime and explicit spatial invalidation. See `docs/BOUNDED_OPERATOR_CACHES.md`; run `pytest -q tests/unit/test_operator_cache.py tests/integration/test_bounded_solver_caches.py --no-cov` and `python scripts/benchmark_bounded_caches.py --output /tmp/fem-cache-evidence`. Do not describe retained L/U representation bytes as RSS or change coefficient/timestep mathematics in a cache refactor.

## 9. Adaptivity and sensitivities

Adaptive work identifies estimator or goal functional, norm, marking policy, mesh limits, transfer operator and stopping criterion. Evidence includes DOF growth, estimator behavior, transfer error and convergence. A visual demo alone is not validation.

Every Greek or sensitivity states the differentiated state or parameter, units, evaluation point, method, bump or smoothing policy and reference/error evidence. Finite-difference, tangent, adjoint and JAX routes are separate capabilities. JAX remains optional and does not define core array types.

## 10. Backend plugin

The Haircut adapter must:

- expose Haircut's public `BackendIdentity` and `BackendCapabilityManifest` shapes, solver-contract range, maturity and capabilities;
- register exactly one canonical `haircut.solver_backends` entry point named `finite_element_options`;
- import only Haircut's public solver protocol seam at factory time, without adding a local-path or VCS runtime dependency, and fail closed when that seam is absent or contract majors drift;
- validate the request before mesh or assembly work;
- reject unsupported, private, unsupported-benchmark or mutated public-fixture requests before numerical validation runners or assembly are imported;
- map generic records into canonical native FEM contracts without reinterpretation;
- use only validated native policies;
- return solution, sensitivities and complete diagnostics;
- work from a clean installed wheel;
- import no Haircut domain/application, PDP, UI or calibration modules.

Advertise only capabilities backed by repository-local tests and shared parity evidence.

## 11. Ownership cleanup

Classify modules as stable core, optional, example, research, compatibility, migrate or delete.

- Production FD behavior belongs in `finite_difference_options`.
- Product and market models are thin validation clients unless genuinely FEM-specific.
- Calibration, dataframes, plotting and Streamlit stay outside core.
- JAX, Numba, FEniCSx and PETSc are explicit optional profiles.
- Consolidate duplicate examples so they use the installed package.
- Preserve behavior with tests before moving code; change numerics separately.

## 12. Packaging and dependencies

Packaging changes must:

- use PEP 621 metadata and an explicit build backend;
- place the package under `src/finite_element_options`;
- declare `requires-python`, bounded core dependencies, license and project URLs;
- use published extras for optional capabilities and dependency groups for development tools;
- keep core to NumPy, SciPy and minimal scikit-fem unless evidence justifies more;
- avoid `scikit-fem[all]` in core;
- isolate mesh, visualization, JAX, Numba, calibration, Bayesian, columnar, FEniCSx, PETSc, UI and validation profiles;
- maintain a reproducible lock but publish compatible runtime ranges;
- test minimum-supported and latest-compatible profiles separately;
- build and install sdist/wheel outside the repository;
- test missing-extra messages and wheel contents;
- produce release supply-chain evidence or an owned exception.

Evaluate a dependency by API stability, maintenance, platform support, transitive size, license, security history and measured value.

Issue155: public Black–Scholes reference constants are read-only `importlib.resources` Traversables. Writers require explicit caller-owned paths; `refresh_exports=True` requires `export_directory` and writes a relocatable pair with `result_export_uri="result_export.json"` relative to the spec (issue161). Standalone spec writer URI defaults remain unchanged. Only the maintainer command `python scripts/export_arxiv_lab_black_scholes_fixture.py --publish-canonical` updates both packaged and checkout snapshots. `--output-dir` exports independently. See [resource ownership and migration](docs/PUBLIC_REFERENCE_RESOURCES.md); run `pytest -q tests/validation/test_public_reference_resources.py tests/architecture/test_reference_resource_ownership.py --no-cov`.

Issue168: `tests/packaging_support.py` owns checked child execution, explicit
venv/ensurepip bootstrap, base wheel requirements and normal installation authority.
Copy child environments, remove only PYTHONPATH/PYTHONHOME/VIRTUAL_ENV selectors,
and preserve private cache, temp, index and certificate configuration. Both normal
consumers use isolated targets and `-I -B` probes from unrelated directories;
verify normal direct_url, prefix/module origins and every wheel package byte
before and after the original consumer assertions. Install the first wheel once
with `--no-deps` after its declared core requirements; never force reinstall,
ignore existing installations or retry bootstrap. A failure must retain actual
argv, cwd, exit, stdout and stderr, including explicit ensurepip errors and partial
target artifacts. Run `pytest -q -s tests/test_packaging_subprocesses.py --no-cov`
alongside the unchanged packaging/architecture suites on Python3.11/3.12.
These are test-observer contracts; runtime/numerical/scientific maturity is unchanged.

## 13. Performance

Optimization order:

1. Prove analytical or manufactured correctness and convergence.
2. Profile assembly, boundary application, factorization, solve, transfer and post-processing.
3. Remove dense conversions, repeated assembly and unnecessary solution history.
4. Reuse invariant matrices and factorizations with complete invalidation keys.
5. Compare alternatives at equal numerical error.
6. Establish noise-aware regression budgets.

A benchmark records problem/config hash, DOFs, nonzeros, time steps, versions, hardware/BLAS/threads, dtype/device, cold/warm/JIT/cache state, stage timings, memory, residual/iterations, achieved error and reuse count.

## 14. Tests and verification

Required layers are architecture, contract, unit, numerical, integration, shared parity, performance and packaging.

Current repository commands include:

```bash
python -m pip install -e '.[dev]' -c constraints.txt
python -m build --sdist --wheel
python -m twine check dist/*
python scripts/check_architecture_contract.py
lint-imports
python scripts/check_ci_contract.py
pytest -q tests/architecture tests/test_packaging_contract.py --no-cov
pytest -q
pytest tests/test_black_scholes_1d.py tests/test_american_lcp.py tests/test_fenics_solver.py -q
pytest tests/test_benchmark_black_scholes.py --benchmark-json=benchmark.json
ruff check src tests scripts
mypy --ignore-missing-imports --follow-imports=silent src/finite_element_options/contracts src/finite_element_options/validation scripts/check_ci_contract.py
python -m pip_audit --progress-spinner=off --skip-editable
cyclonedx-py environment --of JSON -o sbom.json
pydocstyle src/finite_element_options research/regime_switching_quanto
```

CI must keep third-party Actions pinned to full commit SHAs, run clean-wheel package checks on Python 3.11/3.12, run separate optional-profile imports for advertised extras, upload package/test/benchmark/SBOM artifacts, and keep least-privilege permissions plus explicit job timeouts.

- Run focused #117 evidence: `pytest -q tests/validation/test_manufactured_solutions.py tests/validation/test_black_scholes_convergence.py`.
- Emit the deterministic FEM evidence bundle: `fem-options validation run-benchmark fem-bs-001 --out /tmp/fem-bs-001-evidence.json`; omit `--out` for JSON stdout.
- Replay the optional pyMOR promotion gates: `uv run --extra reduction python scripts/run_pymor_rom_benchmark.py --verify`; timing bytes are noisy, so verification compares stable identities and current accuracy/speed/amortization/fallback gates.
- Replay PETSc only in the matched external environment documented by `docs/PETSC_VI_ASSESSMENT.md`: `PETSC_DIR="$(brew --prefix petsc)" /tmp/feo-petsc-wheel/bin/python scripts/run_petsc_vi_assessment.py --output /tmp/petsc-vi-assessment.json`. The stored `v1` artifact predates policy iteration and does not replay. A skipped petsc4py import is not support evidence.
- Recreate and replay the Python 3.12 Bayesian wheel profiles from `environments/bayesian-py312/requirements.lock` or `environments/bayesian-jax-py312/requirements.lock` using `--require-hashes`, lock-first installation, and the no-dependencies wheel as documented in `docs/BAYESIAN_JAX_PROFILE.md`; run `scripts/run_bayesian_jax_profile.py --verify` with CPU JAX flags. PyMC/ArviZ do not belong in `calibration`, and NumPyro/JAX evidence does not imply FEM differentiation.
- Replay issue #150 only in the hash-pinned Python 3.12 `jax-regime` wheel profile from `environments/jax-regime-py312/requirements.lock`, `environments/jax-regime-py312/test-requirements.lock`, and `environments/jax-regime-py312/ci-requirements.lock`; install all three with `--require-hashes`. Use `JAX_PLATFORMS` set to `cpu`, `JAX_ENABLE_X64` set to `1`, and `XLA_FLAGS` containing `--xla_force_host_platform_device_count` with value `2`, run `external_tests/jax_regime/`, then `scripts/run_jax_regime_study.py --input "$PDP_ARCHIVE" --output /tmp/jax-regime-replay.json --verify`. The caller supplies the content-addressed PDP export; only an explicit exact-config `--publish-canonical` run may replace canonical evidence. Historical transition reuse under constrained domestic `Qd` is research policy, not market calibration.
- Do not report an unconfigured or unrun gate as passing. Record the gap and owner issue.

Issue184: current UI/viz normal consumers use `environments/ui-py311-py312/requirements.lock`
and real `external_tests/ui/test_profile.py` AppTest controls on both supported
Python minors. Current visual CI uses `environments/jax-regime-visual-current-py312/requirements.lock`
and `generate_jax_regime_plot.py --visual-profile current --qa-layout`; that
profile refuses historical canonical publication. Preserve every original
dated figure/evidence/lock byte. See `docs/UI_VISUAL_SECURITY_MIGRATION.md`.

## 15. Evidence by change type

| Change | Minimum evidence |
|---|---|
| Strong/weak form or coefficients | Mathematical statement, reference/manufactured and residual tests |
| Boundary algebra | Boundary residual, RHS correction, corner and time-dependent cases |
| Mesh or adaptivity | Geometry, transfer and convergence/effectivity evidence |
| Time integration | Temporal convergence and start-up/stability behavior |
| Linear solver | Residual, failure behavior and equal-accuracy benchmark |
| Sensitivities | Convention, method, bump/smoothing and reference error |
| Package topology | Characterization, clean wheel and legacy import mapping |
| Optional dependency | Missing-extra and isolated profile test |
| Haircut adapter | Entry-point discovery, capability negatives, parity and compatibility update |
| Breaking public semantics | Version bump, migration/deprecation note and downstream evidence |

## 16. Compatibility, docs and review

Distribution API and Haircut solver-contract versions are separate. Unknown combinations are unsupported. Public deprecations name replacement, warning version, removal date/version and migration example; shims contain no new numerical behavior.

Update `docs/PRD.md`, `docs/ARCHITECTURE.md`, `AGENTS.md`, tests, benchmarks and issues together when responsibilities or semantics change. Keep README examples aligned with the installed namespace. Do not create competing roadmaps or agent state stores.

Before review, confirm:

- [ ] The change belongs in the FEM repository.
- [ ] Strong/weak form, time and boundary conventions are explicit.
- [ ] Numerical evidence includes convergence, residuals and negative behavior.
- [ ] No optional dependency leaked into core.
- [ ] No new checkout-only import assumption was added.
- [ ] Solver failure and fallback behavior are explicit.
- [ ] Performance compares equal error.
- [ ] API, compatibility and deprecation impact are handled.
- [ ] Examples use the installed package.
- [ ] Docs, issues and release metadata are synchronized.

---

*This file is the canonical Finite Element Options contributor and agent contract.*

<!-- PORTFOLIO-CONSTITUTION:START -->
## Portfolio engineering constitution

This repository follows [Portfolio Project #24](https://github.com/users/googa27/projects/24) and [finite_element_options rollout issue](https://github.com/googa27/finite_element_options/issues/114). A repository-specific, evidence-backed exception in `docs/ARCHITECTURE.yaml` may specialize a rule; undocumented drift is not an exception.

### Research and maintained-library preference

- Research domain theory, maintained libraries, standards, interfaces, datasets, licenses, adjacent repositories, and probable extension paths before design or implementation.
- **Maintained-library preference:** use well-maintained libraries for solved algorithms, protocols, parsers, persistence, orchestration, dataframes, numerical methods, and security controls instead of implementing them from scratch. Record capability, selected library, alternatives, maintenance/API/license evidence, adapter boundary, and any custom-code justification.
- Custom code belongs to domain semantics, composition, adapters/contracts, or genuinely missing algorithms and must be tested against an oracle/reference.
- Turn reusable findings into maintained Hermes skills and concise support files. Add a plugin or MCP server only when stable CLI/contracts have multiple measured consumers or real interoperable external-tool needs.

### Clean and evolutionary architecture

After the dependency route is sound, apply SOLID, DRY knowledge ownership, suitable design patterns, explicit dependencies, low coupling, cohesive modules, extensibility, maintainability, and technical-debt minimization. Design for probable extensions, not speculative frameworks. Every meaningful change reduces named debt or adds an executable fitness function.

`docs/ARCHITECTURE.yaml` is the machine-readable source of truth. Update it in the same change as architecture, public API, test, CI, data, AI-interface, or exception changes.

- At each Python `src/` level, count immediate runtime `.py` files and package directories, excluding `__init__.py` and architecture/readme/typing metadata. Default maximum: 10. Deepen hierarchy around stable responsibilities instead of widening it.
- Default Python module maximum: 500 physical lines. Larger legacy files are exact no-growth exceptions with reason, owner/context, risk, accepted ceiling, and refactoring trigger.
- Keep `tests/unit`, `tests/integration`, `tests/e2e`, and `tests/architecture`; mirror source where useful. Empty suites document their intended boundary and activation trigger.
- `scripts/check_architecture_contract.py`, `lint-imports` and the architecture tests enforce package topology, ownership, exception metadata, required docs, and import/public-API rules. Reviewers check source fan-out and module size.

### Two first-class users

1. **Hermes Agent and compatible agents:** this concise root file, deterministic CLI/public contracts, exact verification commands, and capability discovery are the baseline. Skills encode recurring procedures. Plugins/MCP are optional escalation layers, never substitutes for a stable public interface; mutation tools must be explicit, typed, least-privileged, and separately verifiable.
2. **Human programmer/notebook user:** provide a typed, documented importable API independent of CLI/UI internals and deterministic public-synthetic notebook examples where the repository is a library. Use only lawful Python protocols: compact `__repr__`, value equality/hash for deeply immutable objects, true collection/context/NumPy protocols, and pure IPython display hooks. Prefer named methods for policy, configuration, I/O, diagnostics, expensive/stateful behavior, or ambiguous mathematics. Test every claimed algebraic law and named-method/operator parity.

### AI-assisted change controls

- Treat agent output as untrusted until a human reviews it and executable repository gates verify it. The human author remains accountable.
- Keep agent changes small, single-purpose, and completely reviewable. Generated tests are not a sufficient sole oracle for generated implementation.
- New dependencies require human approval plus package-existence, maintenance, API, license, vulnerability, and typosquat checks; lock reproducibly.
- Security-sensitive code (authentication, cryptography, parsers, serialization, SQL, filesystem, subprocess, network, permissions, or private data) requires dedicated human review.
- Use least privilege: workspace-scoped writes, network/secret access only when approved, no autonomous merge/deploy, and exact command/result provenance.
- Measure AI impact with lead time, review time, CI failures, reverts, escaped defects, and churn; do not infer productivity from self-report.

### Semantic source-tree hierarchy

- Do **not** balance source folders like AVL/B-trees. Package boundaries follow information hiding, cohesion, coupling, public contracts, ownership, and change patterns; naturally heavy-tailed sizes are expected.
- Empty marker packages and speculative folder scaffolds are forbidden unless an exact, dated structural-role exception exists. Keep future plans in architecture/roadmap documents.
- `__init__.py` is a compatibility/public facade only: imports, re-exports, `__all__`, metadata, and bounded lazy hooks. Domain classes and business functions belong in cohesive modules.
- Severe branch concentration is a review trigger, not a command to redistribute files. Fix it only when dependency, churn, ownership, or comprehension evidence shows a bad boundary.


### GitHub Actions supply-chain controls

- Pin every third-party action to a full-length commit SHA; keep the human-readable release in a comment.
- Declare least-privilege workflow `permissions`; read-only `contents` is the default.
- Set `persist-credentials: false` on checkout and provide narrowly scoped credentials only to the step that needs mutation.
- Validate workflow changes with `python3 scripts/check_actions_runtime_contract.py`, then run Pinact with fixing disabled and API access disabled, followed by `zizmor --offline --min-severity medium .`.

### Data and core-repository boundaries

For data-consuming work, design `source registry -> typed acquisition -> immutable Bronze -> canonical Silver -> curated Gold/features -> formulation/model -> governed output -> read-only UI/API/notebook` before implementation. Record grain, units, classification, lineage, quality, freshness/vintage/effective time, identity, replay, and validation.

- `PDP` owns reusable/public data acquisition and products.
- `financial_problem_formulations` owns general problem/formulation/formula/workflow semantics.
- `ui_and_artifacts` owns reusable audience-aware rendering and artifact QA.
- Consume stable public contracts/CLIs, not repository internals. Keep canonical names theoretical/general rather than deal/product-specific.

Repository posture: Consume FPF contracts; avoid PDP/UI runtime dependencies; emit solver evidence bundles. Data posture: No data ownership; public-synthetic/convergence fixtures only.

### Exact commands

- Setup: `python -m pip install -e '.[dev]'`
- Tests: `python -m pytest -q`
- Lint/format: `ruff check . && ruff format --check .`
- Architecture: `python scripts/check_architecture_contract.py && lint-imports`
- Governance setup: `python3 -m pip install -r requirements-architecture.txt`

If a command is declared unavailable, the activation trigger and replacement command belong in `docs/ARCHITECTURE.yaml`; do not fabricate successful output.
<!-- PORTFOLIO-CONSTITUTION:END -->

- Startup controls are exact non-boolean integral counts; do not silently truncate real values or reinterpret truth values as a Rannacher schedule (issue154).


### Time-grid unit invariance (issue 152)

Theta stepping keeps genuinely nonuniform local widths at any supported time scale.
The existing roundoff-uniform policy uses relative tolerance 1e-12 with zero absolute
tolerance; diagnostics use those same canonical widths. Finite node values alone
are insufficient: interval widths and the complete horizon must be representable
and finite before assembly. Unit-invariance scalar oracles, uniform factorization
reuse and manufactured FEM convergence are verified by
`tests/unit/test_time_grid_units.py`, `tests/test_time_stepper.py` and
`tests/validation/test_manufactured_solutions.py`.
NumPy documents the small-magnitude issue in
[allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html).

Startup subdivision must also remain representable: every generated internal
width must be finite and positive, and each endpoint pair finite and strictly
increasing. Refuse invalid subdivision before initial conditions or assembly;
retain representable subnormal steps. Review follow-up: issue157.


### Canonical formatting and cohesive owners (issues 166 and 167)

Development and validation profiles, `constraints.txt` and `[tool.ruff]` pin
Ruff 0.12.12. Use its default 88-column formatting throughout the repository:
`ruff check .` and `ruff format --check .`. The native CI test job executes
both commands, and its contract rejects omitted, commented, narrowed or
failure-suppressed formatting commands. No formatting exclusions or module-size
exception increases are part of this baseline.

Route-value coercions belong to `contracts.route_mapping`. Calibration numeric
input ownership and Jacobian diagnostics belong to `estimation.calibration_values`;
content-addressed Heston-engine admission belongs to `estimation.heston_engine_identity`.
`space.domain` owns the existing truncation and topology estimates through a
read-only scalar protocol, without importing UI classes. Public fixture units,
Pinares metadata and its existing eight-significant-digit publication policy
belong to `validation.evidence.public_fixture`; the Black-Scholes thirteen-digit
policy remains separate. American-LCP diagnostic values belong to
`validation.evidence.american_lcp`, while the public report and error wrapper stay
in `validation.verification_gates`. The UQ study parameter/input owner is
`regime_switching_quanto.adoption.uncertainty.study_parameters`.

Public classes and report/function entry points retain their established modules.
These extractions preserve the numerical bodies, configuration hash inputs,
packaged reference bytes and scientific qualification boundaries. Source checks
do not replace normal installed-package or resulting-default verification.

## Compiled fixture ownership (issue165)

`validation.compiled_weak_form_golden.packaged_golden_fixture()` returns a fresh,
caller-owned dictionary, including nested records and lists, on every call.
Only immutable decompressed package bytes are privately cached. A caller's
mutation cannot replace the screening authority: modified route parameters,
compiled expressions and unknown fields are refused before numerical work,
while the untouched golden record remains accepted. The compressed literal,
compiler.v0 identity, screening diagnostics, solver, numerical tolerances and
public no-argument factory signature remain unchanged. This ownership repair
does not add compiler.v1 admission (issue164) or promote scientific maturity.
Verify `pytest -q tests/validation/test_public_golden_ownership.py --no-cov`
and repeat the controls and unchanged public solve from a normal installed wheel.
The CI package jobs run the ownership unittest with the installed interpreter's
isolated mode on Python 3.11 and 3.12. They also compare every installed package
member with the built wheel and reviewed source before and after the untouched
compiler.v0 solve and public manufactured/convergence benchmark. Original price,
Delta and Gamma budgets remain 0.002, 0.001 and 2e-5; existing evidence validation
retains its spatial/time orders, residual, perturbation and no-arbitrage gates.
No source overlay, new dependency or compiler.v1/scientific promotion is implied.

## Reviewed Actions runtime and runner (issue173)

`governance.github_actions.runtime_contract` owns the immutable Node24 action
selections, exact Ubuntu24.04 runner label, workflow inventory and timeout budget.
After installing `requirements-architecture.txt`, run
`python3 scripts/check_actions_runtime_contract.py` and
`python3 scripts/selftest_actions_runtime_contract.py`, then retain the existing
AI self-test, non-mutating Pinact and offline Zizmor gates.
The policy workflow invokes Pinact4.1.0 with `-fix=false -no-api` via its exact
Go module version (minimum Go1.26.4; automatic toolchain resolution may apply).
Do not replace actual image/profile/installed-package evidence with static checks.
Ubuntu26.04 and other unexercised platforms remain explicit limits; runtime
override variables must not conceal obsolete action metadata.


## Installed Pinares references (issue170)

Read public Pinares reference constants as Traversable resources; use
`importlib.resources.as_file` only within its context for Path-only consumers.
Library writers require explicit caller-owned destinations. Full refresh requires
`refresh_exports=True, export_directory=...` and preflights all five files before
solving. The exported bundle preserves its original `tests/fixtures` layout and
manifest-relative paths. The maintainer script requires `--output-dir` or
`--publish-canonical`; only explicit publication refreshes both sets of mirrors.
Follow `docs/PUBLIC_REFERENCE_RESOURCES.md`, test complete wheel/sdist bytes and
repeat installed controls on both supported minors. Do not change numerical/hash
semantics or scientific claims to satisfy resource-availability tests.

Deliberate Pinares publication preflights its five fixed packaged mirrors before
any solve or checkout write. Preserve refusal of symlink traversal, hardlinked
or non-file targets and non-directory ancestors; run
`tests/validation/test_pinares_canonical_publication.py` with the source suite.
Keep the existing `PINARES_FEM_PROXY_FIXTURE_ROOT` read-only Traversable directory
for compatibility. Do not claim atomic protection against concurrent replacement.

The repository location is trusted and canonicalized first; a location alias
is allowed. Symlink refusal applies to mirror destinations and their ancestors
beneath that canonical root. It is not a policy for aliases above the root.


### Deterministic calibration collection (issue 169)

The lightweight `calibration` profile must run all fifteen deterministic tests
in `tests/test_calibrator.py` with PyMC genuinely absent. Normal wheel jobs on
Python 3.11 and 3.12 use isolated Python, an unrelated working directory,
pytest importlib mode and an empty configuration; all package-member bytes and
loaded package origins are checked before and after. The retained source-text
inspection in that suite is a source check, separate from installed behavior.

`external_tests/calibration/test_pymc_absence.py` runs in both normal core and
calibration profiles: it checks actual pandas/PyMC presence and the legacy
facade's named `finite-element-options[calibration,bayesian]` refusal before
loading Heston. The existing blocked-import method-refusal control remains in
the deterministic suite and acquires its real class only inside that test.

The original synthetic sampler and surface helper live in the locked Python
3.12 `external_tests/bayesian_profile/test_pymc_profile.py`: retain 200 draws,
two chains, seed 123 and parameter tolerance 0.15. Keep its existing independent
300-draw/300-warmup posterior diagnostic control unchanged. These are synthetic
test and packaging contracts, not validated Heston or market calibration.
No runtime dependency, numerical tolerance or capability maturity changes.


## Registered compiler versions (issue164)

The public compiled weak-form adapter admits exactly the registered compiler.v0
and compiler.v1 Black-Scholes records. `packaged_golden_fixture()` retains the
original v0 compressed bytes and default; the additive keyword
`compiler_version="pde_ir_symbolic_compiler.v1"` selects fresh caller-owned JSON
from an immutable packaged v1 resource. Screening selects version-specific exact
compiled expressions and hashes; unknown or inconsistent version/hash pairs,
rehashed expression/unit changes, source/route/boundary changes and private or
unknown fields remain refused before numerical work. No optional dependency or
scientific capability is promoted.

V1 is genuine output of normal-installed FPF producer
`968780defc687cd9296badf980811459e7c14b28` (tree
`95edd8dd36e1b0a10d2b0414c87f1215e52ad936`), with compiled identity
`sha256:b449647e7f8deea870b0e8fbe0cfd4355040a53b9853d69c17443f0b3a6d9cb2`.
The source IR and FEM route are unchanged. Only reviewed public-synthetic result
data cross this boundary; private producer sources/wheels stay private.
`tests/fixtures/compiled_weak_form/compiler_v1_provenance.json` records the new
producer observation separately from historical release evidence. The exact
complete producer checkout and all 129 package files were verified against
source/wheel/installed bytes before and after execution.

Run `pytest -q tests/test_compiled_weak_form_versions.py
tests/validation/test_compiler_versions.py tests/validation/test_public_golden_ownership.py
tests/test_compiled_weak_form_adapter.py --no-cov` and execute the standalone
version controls using normal installed isolated Python on both supported minors.
Keep original price/Delta/Gamma budgets 0.002/0.001/2e-5, residual/convergence gates,
normal wheel/package-byte checks and the public manufactured benchmark. Full
producer release acceptance, prerequisite issue disposition and resulting-default
verification remain separate integration obligations.


## Manufactured FEM library ownership

`validation.evidence.manufactured` uses scikit-fem `MeshLine`, `ElementLineP1`,
`Basis`, maintained mass/Laplacian forms, `LinearForm` and `Functional` for sparse
assembly, loads and L2/H1-seminorm error integration. Degree-five quadrature retains
the original three-Gauss-point integration policy. One basis is reused per solve;
assembled operators remain sparse through boundary elimination and SciPy LU.
The independent SymPy strong-form residual, exact solution and derivative, PDE
coefficients/signs, Crank-Nicolson scheme, essential boundary/RHS algebra and
negative perturbations remain explicit domain/validation semantics.

This replaces the former hand-assembled dense tridiagonals, element shape functions
and quadrature loops. Original convergence/residual/error budgets remain unchanged;
newly computed evidence can differ in floating-point rounding. Historical evidence
and hashes must not be overwritten or relabeled. New comparisons against the
pre-migration implementation at16/64 elements are recorded separately in
`docs/evidence/manufactured_scikit_fem_migration_2026-10-31.json`. Test polynomial
integral oracles and linear sparse nonzero growth at up to1024 elements, then run
`tests/validation/test_manufactured_solutions.py`, Black-Scholes convergence and
the public verification benchmark. This is validation-kernel ownership repair,
without a capability-maturity change.

Primary maintained API reference:
https://scikit-fem.readthedocs.io/en/stable/api.html (scikit-fem12.0.2).
The already-required BSD-3-Clause-licensed scikit-fem owns assembly; SciPy owns sparse LU.
No new runtime dependency or competing generic FEM implementation is introduced.


Successful packaging observer children return stdout unchanged to their consumer;
successful stderr is emitted separately as a retained diagnostic. Failure receipts
still preserve exact argv/cwd/status/stdout/stderr. A warning on stderr must not
corrupt a successful JSON stdout record. The real-child regression is
`tests/test_packaging_subprocesses.py::test_successful_child_keeps_json_separate_from_stderr`.


### Maintained research HMM scalar likelihood

The existing scalar likelihood entry point delegates to the already hash-locked TFP JAX `HiddenMarkovModel.log_prob`; NumPyro continues to own NUTS and all priors. Preserve the existing1e-300 input-probability floor and one-state/zero-probability compatibility. Direct DYNAMAX1.0.2 likelihood reuse fails the strict-interior tail/simplex-gradient oracle because its separate intermediate floor is1e-15. Run `external_tests/jax_regime/test_hmm_likelihood.py` and the unchanged external profile/NUTS suite. The independent scalar derivation is test-only; the separate research pricing filter and historical artifacts remain explicitly unchanged. No capability promotion or new dependency is implied.


The scalar likelihood seam uses public JAX inexact/common dtype promotion for integer and mixed real emission arrays. Covariance promotion follows the original linalg route; homogeneous float32/float64 return precision is retained, and mixed arithmetic is compared within its input-precision budget. The canonical float64 NumPyro model, priors, and probability floor are unchanged. The external likelihood suite checks all54 admitted real-storage combinations against the independent original derivation.
