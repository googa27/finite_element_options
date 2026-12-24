# Finite Element Options — Architecture Specification

**Status:** Canonical target architecture  
**Audit baseline:** 2026-06-26  
**Repository:** `googa27/finite_element_options`  
**Default branch:** `master`  
**Portfolio epic:** [`haircut-engine` #62](https://github.com/googa27/haircut-engine/issues/62)  
**Local modernization epic:** [#43](https://github.com/googa27/finite_element_options/issues/43)

The optional native demonstration source bundle for #188 keeps numerical
execution, field admission and replay in `scripts/validate_native_pde.py`, with
validated plot/archive output in `scripts/native_pde_artifacts.py`. The driver
loads only its exact sibling through the standard-library importlib API under
isolated Python; both files are copied and compared before relocated replay.
Required `source_sha256` identities and `SOURCE_SHA256SUMS` cover the complete
bundle alongside the existing driver digest. Artifact helpers receive the
validated report reader explicitly. The native module fitness test enforces
500 physical lines without an exception and checks copied-bundle isolation and
source drift. This extraction changes no numerical algorithm, field tolerance,
native dependency, or scientific maturity; fresh hosted acceptance remains required.

---

## 1. Architectural mission

Finite Element Options provides reusable and independently verifiable FEM mechanisms for parabolic and related pricing PDEs. It is a numerical library first; product examples, calibration, visualization and downstream integrations are outer adapters.

The core invariant is:

```text
explicit PDE + conventions
        ↓
typed FEM problem
        ↓
mesh + finite-element space + weak form + boundary treatment
        ↓
time integration + sparse linear-solver policy
        ↓
solution + sensitivities + residual/error/performance diagnostics
```

No layer may invent missing model coefficients or hide an unsupported boundary, discretization or solver choice.

Issue #55 applies this rule to the credit-risk example: the supported constant-intensity defaultable zero-coupon claim is state-free, so it is represented by the scalar ODE/closed-form reduced-form reference rather than a fake one-node FEM domain. A stochastic-intensity credit PDE must declare its state process, generator, domain, boundaries and benchmark evidence before becoming a FEM route.

Issue #34 establishes the shared Heston/CIR moment kernel used by the two- and three-dimensional Heston helpers. The finite-time Black-Scholes boundary oracle receives the exact expected average variance
\[
\frac{1}{\tau}\,E\!\left[\int_t^{t+\tau} V_s\,ds\mid V_t=v\right]
=\theta+(v-\theta)\frac{1-e^{-\kappa\tau}}{\kappa\tau},
\]
with the zero-horizon and zero-mean-reversion limit equal to \(v\). Domain diagnostics remain terminal-moment diagnostics: they use
\[
E[V_{t+\tau}\mid V_t=v]=\theta+(v-\theta)e^{-\kappa\tau},
\]
and the exact CIR conditional variance plus a conservative Chebyshev tail-mass bound until distribution-quantile truncation evidence is added.

## 2. Federated portfolio context

```mermaid
flowchart LR
  H[Haircut Engine generic solver contract] --> A[FEM integration adapter]
  A --> C[Native FEM contracts]
  C --> M[Meshes and spaces]
  C --> F[Forms and assembly]
  M --> T[Time integration and adaptivity]
  F --> T
  T --> L[Linear solver policies]
  L --> R[Result and diagnostics]

  PDP[PDP] -. no dependency .-> C
  FD[finite_difference_options] -. no production dependency .-> C
```

Repository ownership:

- `finite_element_options` owns reusable FEM numerical mechanisms and FEM-specific diagnostics.
- `haircut-engine` owns domain/CASCADE policy, solver routing and portfolio evidence.
- `finite_difference_options` owns production FD mechanisms.
- `PDP` owns data acquisition and data-product contracts.

Cross-repository integration uses independently versioned wheels, semantic contracts and parity fixtures—not Git submodules or source-tree imports.

## 3. Audit findings and decisions

| Finding | Risk | Decision / owner |
|---|---|---|
| Historical `setup.py` declared the repository `src` directory itself as a package | Built wheels did not represent the intended nested package API | #44 replaces it with PEP 621 metadata and `src/finite_element_options` package discovery |
| Historical README/source imported `src.*` | Checkout success masked broken distribution installs | #44 removes `src` as a public package and adds clean-wheel tests |
| Historical metadata lived outside `pyproject.toml` | Runtime dependencies, Python support, extras and entry points were undefined | #44 makes `pyproject.toml` the package source of truth |
| Historical `requirements.txt` combined `scikit-fem[all]`, UI, FD, JAX, PyMC, dataframes and test tools | Large mandatory environment and fragile compatibility | #44 splits core dependencies from published extras and dev/test groups |
| FEM, FD, products, calibration, plotting and Streamlit coexist in one distribution | Ambiguous ownership and reverse dependencies | Ownership cleanup remains under #50; #44 keeps optional stacks out of core dependencies |
| Historical `src/time` package name | Conceptual collision with standard-library `time` | #44 renames it to `finite_element_options.time_integration` |
| Historical CI tested only Python 3.11 and one all-dependencies environment | No package/profile or support-edge confidence | #44 adds build/install checks; #59 pins Actions, tests profile-specific wheels, uploads evidence artifacts, and adds supply-chain audit/SBOM gates |
| Benchmark runs are not accuracy-normalized | Faster but less accurate results can look better | #59 keeps a validated benchmark smoke artifact; calibrated performance budgets remain a successor release-maturity task |
| Agent guide points to `main` while default is `master` and records state in `.gemini_project` | Workflow drift and non-versioned source of truth | Correct branch and make GitHub/docs/tests authoritative |
| External backend integration is aspirational | Private-module coupling risk | Thin entry-point adapter under #49 after package/interface gates |

## 4. Architectural principles

1. **Finite-element mechanics are the core.** Product, UI and calibration concerns remain outside.
2. **Strong form, weak form and time transform are explicit.** No hidden sign or measure convention.
3. **Boundary treatment is part of the method.** It is not a post-processing detail.
4. **Sparse and diagnostic by default.** Assembly and solve produce auditable metadata.
5. **Correctness before acceleration.** Analytical/manufactured convergence precedes JAX, Numba, PETSc or GPU claims.
6. **One stable namespace.** A clean wheel is the consumer contract.
7. **Optional capability, optional dependency.** Research and application ecosystems are extras.
8. **No duplicate production ownership.** FD migrates to the FD repository; Haircut domain policy stays in Haircut.
9. **Fail closed.** Unsupported dimensions, coefficients, BCs and outputs are rejected before solve.
10. **Independent release compatibility.** Use entry points, capability manifests and shared parity fixtures.

## 5. Target package topology

```text
src/finite_element_options/
  __init__.py                  # narrow stable API
  contracts/
    problem.py                 # domain-neutral PDE/FEM problem records
    configuration.py           # mesh, element, time and solver policies
    result.py                  # solution, sensitivities and diagnostics
  mesh/
  spaces/
  forms/
  boundary_conditions/
  assembly/
  time_integration/
  adaptivity/
  linear_solvers/
  sensitivities/
  diagnostics/
  validation/
  integrations/
    haircut_backend.py
  _compat/                     # time-bounded legacy import shims only
  examples/                    # installed-package examples and app entry points

benchmarks/                    # reproducible benchmark registry/harness
experiments/                   # explicit research-only profiles

tests/
  architecture/
  contract/
  unit/
  integration/
  numerical/
  performance/
```

Do not create a subpackage merely for visual symmetry. Boundaries are justified by dependency direction, semantic ownership, optional installation or independent testing.



The machine-readable architecture contract is `docs/architecture_contract.toml`. It is the CI-enforced source of truth for the `src/finite_element_options` package-root allowlist, repository-root Python-file policy, topology-count ratchet, optional-stack import boundaries, and module ownership inventory; update it with `docs/MODULE_OWNERSHIP.md`, `tests/architecture`, and `scripts/check_architecture_contract.py` in every hierarchy-changing PR.

### Module ownership

Issue #50 is governed by `docs/MODULE_OWNERSHIP.md` and the `[[module_ownership]]` table in `docs/architecture_contract.toml`. Every package-root module or package is classified exactly once as `core`, `validation`, `compatibility`, `optional`, `example`, `app`, or `cli`. The finite-difference route `fdsolver.py` is compatibility-only, belongs to `finite_difference_options` for production ownership, requires the `fd` extra, emits targeted `DeprecationWarning`s, and must not be re-exported by the base package. UI, plotting, calibration, JAX and IO modules remain optional outer layers and are forbidden from the FEM core import graph; pure-Python UI validation lives in `ui_config.py` so Streamlit widgets can fail closed before allocation without importing Streamlit in core paths. Executable examples live under `finite_element_options.examples`; duplicate root `examples/` Python files are forbidden by the architecture contract.

The `examples.regime_switching_quanto` research package is an outer validation client. It consumes caller-provided/PDP-exported dataframes but imports no PDP internals, lazily imports statsmodels only during calibration, assembles its coupled scikit-fem operator locally, and exposes its non-production assumptions and failed discontinuous-payoff gates in `REGIME_SWITCHING_QUANTO_RESEARCH.md`. Its cached sparse factorizations report reuse counts; this example does not redefine the canonical core solver policy.

Issue #130 adds an adoption-only boundary package at `finite_element_options.examples.regime_switching_quanto.adoption`. The facade is lazy; `optional.py` records JSON-safe registry entries for `arch`, `ruptures`, `QuantLib`, `iminuit`, and `openturns` and raises actionable `finite-element-options[extra]` install errors, while `quantlib_oracle/state.py` is a narrow internal adapter that serializes QuantLib `Settings.instance().evaluationDate` changes and restores the prior process-global date in `finally`. Issue #131 adds a bounded `volatility_benchmark` facade route and CLI that use arch and ruptures only when invoked, refuse immutable CSV hash mismatches, compare four arch challengers with a real statsmodels Markov AR(2) baseline on identical rolling hold-out blocks, and emit canonical JSON summaries without raw PDP time series or local input paths. The #131 report and artifact hash (`3ef33542865cc7370bc639b15b60aba207a2be3981ad77b9d1132f5f0e15f9ad`) are recorded in `docs/REGIME_VOLATILITY_CHALLENGERS.md`. Issue #132 adds a cohesive `quantlib_oracle` package beneath the adoption boundary for one-regime vanilla/fixed-FX quanto oracle parity against QuantLib, the repository Black-Scholes analytical oracle, existing one-regime FEM, and seeded MC. The #132 report and artifact hash (`ca2789e8f686a2f25b9abebc076f18ce7596673b038e52b681478cad22c4a056`) are recorded in `docs/REGIME_QUANTLIB_ORACLE.md`; this evidence does not validate the full multi-regime PDE. Issue #133 adds `identifiability/`, for iminuit-backed public-synthetic instrument-target calibration diagnostics. Contracts remain stdlib/date/JSON-safe, the maintained `Minuit` API owns `migrad`, `hesse`, `minos`, and bounded `mnprofile` scans, and raw iminuit objects never cross the adapter. The identification gate fails closed unless the minimum, EDM, bounds, HESSE covariance, standard errors, MINOS intervals, finite-difference curvature, and two-sided profile crossings all pass. The #133 report is `docs/REGIME_IMINUIT_IDENTIFIABILITY.md` with artifact hash `6294b52e9d6aa26aeda39a1809486272223d41ecc7a00e42e670f5dcbba39a3b`; public-synthetic instrument targets are not observed/live market prices or production calibration. Issue #134 moves the internal QuantLib state adapter into `quantlib_oracle/state.py` to preserve the adoption fan-out limit, then adds exactly one `uncertainty/` package for OpenTURNS-backed propagation/raw Saltelli sensitivity with confidence intervals. The #134 report is `docs/REGIME_OPENTURNS_UQ.md` with artifact hash `d488ea1d2300b3cd1da882479a5a475b22732145335ca3e4a3abd4393e80463f` and input hash `c334b7d7863b46df4aac3a8550aa52587090e79be7605f3f334fe1c224d9bf5b`; it is a public-synthetic estimator/validation diagnostic, not an intrinsic fair-value risk distribution. These extras (`volatility`, `changepoints`, `quantlib`, `identifiability`, `uncertainty`) are independent import profiles, not base dependencies and not numerical capability promotions.

Issue #135 adds `validation.evidence.reduced_order` with a lazy local `pymor_adapter` boundary. The benchmark reuses the existing scikit-fem full-order assembly, proves the volatility dependence is affine in variance on fixed grids with a volatility-independent asymptotic boundary, delegates mass-product POD and Galerkin projection to pyMOR, and keeps online arrays NumPy/SciPy-only. Promotion is narrowly experimental: disjoint holdout price/Delta/Gamma tolerances, repeated timing, offline amortization, memory accounting, predecessor lineage, and hard out-of-envelope fallback all remain executable gates in `BLACK_SCHOLES_PYMOR_ROM.md`. Generic canonical evidence serialization now lives under `validation.evidence.serialization`; the former regime adoption helper is a compatibility re-export.

Issue #136 adds `validation.evidence.petsc_vi` and a structural `LCPSolver` injection point. The already-validated American lower-obstacle route supplies the PETSc trigger. scikit-fem/SciPy continue to own mesh/operator assembly and the base-wheel policy-iteration reference; the lazy external adapter converts canonical CSR LCPs to single-rank PETSc AIJ and delegates only each solve to SNES `vinewtonrsls` with nested KSP `preonly`/PC `lu`. A matched external Python 3.12 environment executes real KSP, SNES-VI, and TS doctors plus full American-put parity, residual, timing, memory, iteration, and typed-failure gates. SciPy remains canonical, and neither distributed assembly nor a capability-matrix upgrade is claimed.

Issue #137 splits deterministic `calibration` (pandas/statsmodels) from Python 3.12-only `bayesian` (PyMC/ArviZ) and `bayesian-jax` (PyMC/ArviZ/JAX/NumPyro). `estimation.bayesian_profile` contains only lazy smoke calls, bounded JSON evidence, an exact conjugate oracle, and the fail-closed JAX/FEM policy. A hash-pinned requirements lock and clean installed-wheel environment run external tests that fail rather than skip; CI repeats the installed-wheel PyMC and NumPyro profiles on Python 3.12. JAX-native inference does not change core array types or imply differentiation through scikit-fem/SciPy.

Issue #150 adds the isolated Python 3.12 `jax-regime` research profile under `examples.regime_switching_quanto.jax_regime`. DYNAMAX owns the bivariate full-covariance Gaussian-HMM EM/filter/smoother. Scalar latent-state marginalization for NumPyro NUTS and chronological scores delegates through the existing forward likelihood entry point to the public TFP JAX `HiddenMarkovModel.log_prob` API from the already locked `tfp-nightly` profile. The original scalar recursion is retained only as an external-test oracle. The separate research pricing-filter recursion remains explicitly governed and unchanged; it is not a second scalar likelihood owner. Pinned DYNAMAX 1.0.2 cannot replace this likelihood: its intermediate 1e-15 weight floor changes a strictly positive finite tail likelihood and its simplex gradient. The TFP adapter preserves the existing 1e-300 input-probability floor, priors, NumPyro sampler, and posterior contracts; tests cover one-state, zero probabilities, JIT and constrained gradients. Historical physical-measure parameters do not determine pricing drifts: the pricing route applies the existing constrained domestic-`Qd` convention and explicitly reuses the fitted physical transition matrix without claiming a calibrated regime-risk premium. Diffrax Euler is forced to every regime boundary and must match the conditionally exact JAX log-diffusion update pathwise; it is an interoperability/extension seam, not an accuracy upgrade. The facade and contracts remain dependency-light, PDP is consumed only through a caller-supplied content-addressed public export, and the hash-pinned profile freezes DYNAMAX's otherwise floating `tfp-nightly` dependency. Existing statsmodels/scikit-fem and NumPy/SciPy routes remain canonical rollback oracles.

## 6. Dependency direction

```text
contracts and diagnostics schemas
             ↑
mesh / spaces / forms / boundary conditions
             ↑
assembly / time integration / linear solvers / adaptivity / sensitivities
             ↑
validation and integration adapters
             ↑
examples / apps / research workflows
```

Hard rules:

- `contracts` cannot import scikit-fem internals, JAX, FEniCSx, PETSc, pandas, PyMC, plotting, Streamlit or Haircut.
- Mesh, spaces, forms and assembly cannot import products, calibration, UI, examples or integration adapters.
- Linear solver policies may depend on SciPy core and optional solver adapters, but core modules do not import optional HPC packages eagerly.
- The Haircut adapter imports canonical public FEM APIs, not legacy/private modules.
- Examples and apps depend inward on the installed package; core never imports examples/apps.
- No module imports the distribution as `src`.
- Architecture tests enforce these rules.

## 7. Mathematical problem contract

A scalar linear parabolic problem is represented explicitly, for example:

\[
\partial_\tau u
= \nabla\!\cdot\!\left(A(x,\tau)\nabla u\right)
+ b(x,\tau)\cdot\nabla u
- c(x,\tau)u
+ f(x,\tau),
\]

with domain, time orientation, initial/terminal condition and boundary partitions supplied by the caller.

A weak form must document integration by parts, boundary flux terms and sign conventions. A representative bilinear form may be written as

\[
a_\tau(u,v)
= \int_\Omega \nabla v^\top A\nabla u\,dx
+ \int_\Omega v\,b\cdot\nabla u\,dx
+ \int_\Omega c\,v u\,dx
+ a_{\partial\Omega}(u,v),
\]

while the mass form is

\[
m(u,v)=\int_\Omega vu\,dx.
\]

The exact signs depend on the declared strong-form convention; code and fixtures must agree. Product adapters cannot silently reinterpret them. Problem identity/hash is distinct from FEM method controls so Pinares, Haircut, and other consumers can ask FD/FEM/analytical methods to solve the same claim without rewriting its economics.

Issue #35 makes coordinate transforms part of the generator, not just mesh cosmetics. For componentwise transformed coordinates \(y_i=h_i(x_i)\), the weak form assembles the transformed Itô generator
\[
\widetilde A_{ij}(y)=h_i'(x_i)h_j'(x_j)A_{ij}(x),\qquad
\widetilde b_i(y)=h_i'(x_i)b_i(x)+\frac12 h_i''(x_i)A_{ii}(x),
\]
with row divergence \(\nabla_y\cdot\widetilde A\) recomputed in transformed coordinates before forming \(\mu=\widetilde b-\frac12\nabla_y\cdot\widetilde A\). This covers identity, log-price and square-root-variance maps and fails closed at singular physical boundaries such as \(v=0\) for \(y=\sqrt v\). A mesh grading/reparameterization is a different object and must not be advertised as a state-variable transform unless these Jacobian/Hessian/measure terms are applied.

Issue #36 extends the same contract to reaction/source coefficients. The generic scikit-fem form assembles the operator contribution
\[
\ell_\tau(u,v)=-\frac12\int_\Omega\nabla v^\top A\nabla u\,dx+\int_\Omega v\,\mu\cdot\nabla u\,dx-\int_\Omega c(x,\tau)vu\,dx
\]
using quadrature-point `discount(state, time)` values, and cell loads use `source(state, time)`. Theta steps assemble endpoint operators \(L_{t_n}\), \(L_{t_{n+1}}\) as
\[
(M-\theta\Delta t L_{t_{n+1}})u^{n+1}=(M+(1-\theta)\Delta t L_{t_n})u^n+\Delta t[\theta f_{t_{n+1}}+(1-\theta)f_{t_n}],
\]
so callable coefficients are refreshed with the same endpoint semantics as boundary data and cannot be silently frozen into a constant matrix. For Heston 3D, the third coordinate is the short-rate state used by `discount(state, time)`; constant-rate states reproduce the 2D Heston reaction limit.

## 8. Native contract model

```text
FEMProblem
├── state domain and coordinates
├── time interval and orientation
├── coefficient fields and regularity
├── initial/terminal and source terms
├── typed boundary specifications
└── units and convention metadata

FEMConfiguration
├── mesh family, refinement and identity
├── element family/order and quadrature
├── theta/time-step/start-up policy
├── linear solver/preconditioner/tolerances
├── adaptivity and transfer policy
└── dtype/device/resource limits

FEMResult
├── solution field and coordinates
├── point/functionals and sensitivities
├── residual/convergence/error estimates
├── mesh/refinement/transfer diagnostics
├── assembly/factorization/solve timings
├── warnings/regularization/failure trace
└── version and reproducibility metadata
```

Public contracts are immutable or snapshot-able and serialization-tested. `tests/fixtures/quant_problem_specs/pinares_fixed_price_proxy.json` is the public-synthetic compatibility smoke for the Pinares fixed-price option proxy: it verifies that Pinares owns the financial problem and this backend owns only mesh/element/weak-form/linear-solver controls.

## 9. Meshes and spaces

Mesh APIs declare dimension, coordinate system, topology, geometric mapping, boundary markers, refinement lineage and deterministic identity. Element spaces declare family, polynomial order, continuity and quadrature assumptions.

Issue #39 makes tensor-product domains explicit through `DomainSpec` and `DomainAxis`: legacy numeric extents still mean `[0, upper]`, while axis records and `(lower, upper)` pairs support negative-rate/OU states and transformed-coordinate meshes. Mesh construction attaches canonical facet labels such as `s_min`, `s_max`, `v_min`, and `v_max`, plus public domain metadata. Solver diagnostics now report state-domain metadata, named facets, mesh size, and variance-domain tail evidence for each theta solve.

Validation includes:

- nondegenerate elements and orientation;
- explicit lower/upper domain bounds, including nonzero or negative lower bounds;
- domain and named boundary-marker consistency;
- dimensional compatibility;
- interpolation/projection shape checks;
- refinement lineage and state-transfer stability.

Mesh I/O and external generators belong to optional adapters.

## 10. Forms and assembly

Assembly separates mass, diffusion, advection, reaction, source and optional coupled terms. Matrix/operator properties are surfaced where mathematically expected: symmetry, positivity, definiteness, sparsity and condition proxies.

Rules:

- Variable coefficients are evaluated consistently at the declared quadrature or interpolation policy.
- Boundary contributions are not dropped silently.
- Essential boundary elimination modifies right-hand sides correctly.
- Sparse matrices remain sparse unless a measured small-system path explicitly permits dense conversion.
- Reassembly and cache keys include every mathematical dependency.

## 11. Boundary conditions

Typed BC hierarchy:

```text
BoundaryCondition
├── Dirichlet(value, boundary_set)
├── Neumann(flux, boundary_set)
├── Robin(alpha, beta, value, boundary_set)
└── optional periodic/asymptotic adapter when validated
```

Each BC declares whether it contributes to the weak form, algebraic elimination or both. Tests inspect boundary residuals, interior RHS correction and corner/intersection policy. Dirichlet elimination validates named facets before enforcement, materializes boundary iterables exactly once, rejects duplicate labels, and evaluates boundary oracles at finite-element degree-of-freedom coordinates rather than through an `L2` projection that can smear endpoint values. Black-Scholes boundary values therefore retain full carry, strike, maturity and coordinate-transform semantics at `s_min`/`s_max`.

## 12. Time integration and state transfer

The canonical package name is `time_integration`, not `time`.

Theta-family integration is explicit:

\[
\left(M+\theta\Delta\tau K_{n+1}\right)u_{n+1}
=
\left(M-(1-\theta)\Delta\tau K_n\right)u_n
+\Delta\tau\left[\theta f_{n+1}+(1-\theta)f_n\right],
\]

subject to the repository's declared operator sign. Time grids are materialized and validated as finite, strictly increasing output coordinates. Nonuniform grids use each local `dt_n`; roundoff-uniform `np.linspace` grids are canonicalized to a single width for deterministic factorization reuse. Source terms use theta-consistent endpoint timing, while essential Dirichlet conditions are enforced at the new time node. Rannacher startup is represented by subdividing the first `startup_steps` intervals into `startup_substeps` with `startup_theta`, and the result exposes output grid, internal step widths, theta schedule, uniform-grid status and forward orientation diagnostics. Adaptive stepping and remeshing transfer remain separate capabilities with independent validation.

American exercise uses the discrete lower-obstacle LCP convention
\[
u\ge g,\qquad Au-b\ge0,\qquad (u-g)\odot(Au-b)=0.
\]
`ThetaScheme.solve(..., is_american=True)` sends each boundary-enforced theta system to its injected structural `LCPSolver`; the default is the SciPy policy-iteration solver (Reisinger and Witte, [arXiv 1012.4976](https://arxiv.org/abs/1012.4976)), so existing callers never acquire an optional dependency. The obstacle and the starting value are the payoff at each degree of freedom, not its L2 projection. Each step records primal violation, dual violation, complementarity residual, projected residual, iteration count, solver/backend reason, nested linear iterations, exercise-set mask and solve time in `last_lcp_diagnostics`; nonconvergence raises `LCPConvergenceError` with the failed diagnostics rather than returning a marked-success last iterate. The PETSc/SNES-VI route is a separately evidenced single-rank external adapter, not a distributed assembly or broad American-option capability.

## 13. Linear solver architecture

A solver policy declares:

- applicable matrix properties and problem sizes;
- direct or iterative method;
- preconditioner/factorization options;
- absolute/relative tolerances and iteration limit;
- reuse/invalidation policy;
- fallback policy, if any;
- diagnostics and failure semantics.

Potential profiles include SciPy sparse direct/iterative baseline, optional AMG and optional PETSc. Broad exception fallback is prohibited. A failure returns a failed result/exception with residual and context, not a numerical field presented as success.

Issue #38 pins the optional FEniCSx spike to supported DOLFINx/PETSc semantics: endpoint facets/DOFs are located geometrically rather than inferred from local vector order, Dirichlet data are represented as DOLFINx `dirichletbc` objects, system matrices are assembled with those BCs, RHS vectors receive `apply_lifting`/`set_bc`, KSP operators are set after boundary modification, and non-positive KSP convergence reasons raise with prefix, reason, iteration and residual diagnostics. The CI `fenicsx_contract` job executes backend contract tests even when the optional runtime is unavailable; true serial/MPI numerical parity remains conditional on a FEniCSx-compatible environment.

## 14. Adaptivity architecture

Adaptivity pipeline:

```text
solve → estimate → mark → refine/coarsen → transfer → verify → continue
```

The estimator, norm or goal functional, marking fraction, mesh limits, transfer operator and stopping condition are typed. Diagnostics include estimator totals/local values, marked elements, degrees of freedom, transfer error, effectivity where reference error exists and target-functional evolution.

`AdaptiveMesh.refine_with_transfer` is the canonical refinement entry point: it validates positive element measures and unchanged domain measure, materializes a non-empty scikit-fem marking set, restores named boundary/domain metadata after `Mesh.refined()` invalidates it, transfers nodal values to the refined basis by interpolation, and returns `AdaptiveDiagnostics`. `SpaceSolver.refine_with_transfer` rebuilds the mesh, basis and assembled matrices from that transferred state. Coarsening raises `NotImplementedError` until parent/child hierarchy, restriction/prolongation and coverage invariants are implemented.

## 15. Sensitivities and Greeks

Sensitivity methods are distinct adapters:

- solution interpolation and finite differences;
- tangent or adjoint solve;
- automatic differentiation in an optional JAX-capable route;
- parameter bump and re-solve.

Each result names the differentiated parameter/state coordinate, units, evaluation point, method, smoothing policy and error evidence. Nonsmooth payoff behavior is explicitly tested rather than hidden by optimistic tolerances.

The Black-Scholes analytical oracle distinguishes volatility `sigma` from variance `sigma**2` at the API boundary. Legacy variance-based `call`/`put` methods are compatibility wrappers; new code uses `*_from_volatility` or `*_from_variance`. Volatility Vega (`dV/dsigma`) and variance sensitivity (`dV/d(sigma**2)`) are not interchangeable; the variance route raises at zero variance where the chain-rule sensitivity is singular. Expiry, deterministic zero-volatility, zero-spot and invalid-input branches are explicit tests rather than implicit division-by-zero behavior.

## 16. Backend plugin architecture

Implemented canonical entry point:

```toml
[project.entry-points."haircut.solver_backends"]
finite_element_options = "finite_element_options.integrations.haircut_backend:create_backend"
```

The adapter:

1. exposes lightweight identity and capability metadata;
2. validates solver-contract version and request compatibility;
3. maps generic records to native immutable FEM contracts;
4. selects only explicit validated native policies;
5. solves and normalizes values, sensitivities and diagnostics;
6. records backend/package/contract and benchmark IDs.

The adapter cannot import Haircut domain/application, PDP, UI or calibration code. `integrations/haircut_protocol.py` is the only optional protocol boundary: at factory time it imports Haircut's public `haircut.solvers.backend_protocol` and `haircut.solvers.contracts` modules, constructs Haircut-owned `BackendIdentity` and `BackendCapabilityManifest` values, and fails closed if that released seam is absent or contract majors drift. `integrations/haircut_backend.py` owns only FEM screening and executable public-synthetic evidence. The FEM wheel has no local-path, VCS, or mandatory Haircut dependency, and registers exactly one canonical `haircut.solver_backends` entry point named `finite_element_options`; legacy `haircut_engine.solver_backends` is absent. Both Haircut discovery and native QuantProblemSpec screening use the existing evidenced backend id `finite_element_options.fem_backend.v0`.

Issue #64 adds `finite_element_options.contracts.backend_capabilities` and `finite_element_options.validation.black_scholes_parity` as executable FEM adapter evidence. `FEMRouteRequest.from_quant_problem_spec` consumes the same public-synthetic vanilla-call JSON fixture validated by Haircut Engine and finite_difference_options, preserves schema version, measure, numeraire, units, valuation/vintage timing, time-domain or maturity information, boundary details, mesh/element policy, linear solver policy and requested outputs, and fails closed before mesh/weak-form allocation for unsupported dimensions, variational terms, boundaries, exercise styles, outputs or controls. The default manifest intentionally advertises only the validated one-dimensional uniform-line/Lagrange-P2/theta/SciPy-direct European route; higher-dimensional, adaptive, product-level American, jump and HJB/control capabilities remain unsupported until their own parity evidence lands. The `fem-bs-001` parity fixture solves the public-synthetic Black-Scholes call against the Haircut analytical oracle with named endpoint boundary enforcement, deterministic weak-form metadata, typed boundary metadata, value/Delta/Gamma error evidence, and deterministic mesh/time refinement export.

Issue #74 publishes the public arxiv-lab contract artifacts in `tests/fixtures/fem_bs_001/` alongside the executable report: `problem_spec.json` (fixture/problem spec), deterministic mesh/time-step configuration and boundary metadata, `result_export.json` (convergence rows and summary), and explicit equal-error comparison policy for parity consumers. Serialization-boundary helpers live in `finite_element_options.validation.evidence.public_fixture`: they attach result hashes only after all adapter mutations, emit fixture provenance/PDE convention metadata, and canonicalize published numerical rows to a documented 13-significant-digit representation before JSON hashing. This canonicalization targets ULP-level SciPy/SuperLU serialization drift only and does not change the advertised price/Delta/Gamma acceptance tolerances.

Issue #78 extends the same adapter-screening architecture to Pinares without importing Pinares domain modules. `finite_element_options.validation.pinares_fixed_price_proxy` publishes `PINARES-FEM-FIXED-PRICE-PROXY-V0` and `PINARES-QPS-FIXED-PRICE-PROXY-V0` artifacts in `tests/fixtures/fem_pinares_fixed_price_proxy_v1/` plus the shared `tests/fixtures/quant_problem_specs/pinares_fixed_price_proxy.json`. The executable route solves the public-synthetic fixed-price option proxy as a normalized Black-Scholes weak form ($x=S/K$, UF value = survival probability × $K_{uf}$ × normalized call value), records mesh/time/weak-form/boundary metadata, and checks value/Delta/Gamma plus no-arbitrage bounds. `PINARES-FEM-FAIL-CLOSED-V0` is the negative contract: full family contract, ROFR, legal/tax, obstacle/free-boundary, jump/liquidity and HJB/control requests are rejected by `FEMRouteRequest` diagnostics before mesh or assembly work.

Issue #116 adds `finite_element_options.validation.compiled_weak_form_adapter` and the public fixture `tests/fixtures/compiled_weak_form/black_scholes_call_v0.json`. The adapter consumes serialized FPF `pde_ir.v0` plus `compiled_symbolic_operator.v0` evidence as data, never through source-tree imports, and releases only the exact public-synthetic Black-Scholes line-uniform/Lagrange-P2/theta/SciPy-direct route. It fails closed before mesh allocation if privacy class, schema, source/compiled hashes, strong/weak-form sign, measure, numeraire, units, one-dimensional domain/time metadata, boundary essential/natural partition, outputs, mesh, element, solver controls, route parameters, terminal/boundary expressions, expression hashes or semantic evidence drift. The screen compares `pde_ir`, `compiled_operator` and FEM route subobjects to the packaged golden fixture, rejects nested unknown fields, and reports unsupported typed conversions as `CompiledWeakFormDiagnostic` values rather than raw exceptions. The `fem-options qps screen|solve` CLI emits deterministic JSON and writes machine-readable result/evidence artifacts.

Issue #117 adds `finite_element_options.validation.fem_evidence` as the versioned evidence-bundle generator for `fem-bs-001`. It records SymPy manufactured-source provenance, h/time convergence rows, perturbation-failure rows, Black-Scholes price/Delta/Gamma oracle rows, no-arbitrage evidence, backend/request/convention/mesh-time/result hashes, and a full evidence hash. The CLI route `fem-options validation run-benchmark fem-bs-001 --out PATH` validates before writing; without `--out` it emits the same validated JSON to stdout.

Project #17 exposes `DEFAULT_RELEASED_FEM_SOLVER_CONTRACT` as the public released FEM solver contract for fixed-price proxy parity. The contract points only at public-synthetic fixtures and the validated `line_uniform`/`lagrange_p2`/theta/`scipy_direct` route. `finite_element_options.validation.solver_cache_benchmark` provides `FEM-SOLVER-CACHE-001` residual evidence: invariant theta systems are assembled once per solve, factorized once with SciPy sparse LU, reused for repeated time-step right-hand sides, and checked by max linear residual. Banded, AMG and PETSc routes are listed as unsupported solver backends and fail closed until separate equal-error residual evidence lands.


## 17. Ownership cleanup

| Existing concern | Target treatment |
|---|---|
| FEM mesh/space/form/assembly | Stable core |
| Time stepping and FEM state transfer | Stable core |
| Sparse solver/factorization policies | Core plus optional solver adapters |
| `fdsolver.py` or production FD routes | Migrate/remove production FD ownership; keep only the #51 time-bounded, uniform-grid 1D Black-Scholes benchmark oracle with fail-closed route validation, carry-aware/nonnegative-call boundaries, Dirichlet RHS elimination, residual/convergence metadata and factorization-reuse diagnostics. |
| Black–Scholes/Heston/product classes | Thin validation/example adapters, not core ownership |
| Calibration and statistical workflows | Optional profile or downstream consumer; issue #45 provides bounded SciPy pricing calibration primitives, but production Heston evidence still requires an injected validated PDE/Fourier/oracle artifact. |
| pandas/xarray/Arrow persistence | Optional experiment/interop profile |
| Streamlit/sidebar/plotting | Installed `finite_element_options.examples.streamlit_app`, `ui` extra and `viz` extra |
| JAX/Numba/FEniCSx/PETSc | Explicit experimental/optional profiles |
| Duplicate `src/examples` and top-level examples | Consolidated into the installed `finite_element_options.examples` tree; repository-root `examples/` Python files are forbidden. |

Moves should first preserve behavior, then change numerics in separate commits/PRs. Legacy imports live only in `_compat` with warnings and removal milestones.

## 18. Dependency profiles and packaging

Use PEP 621 metadata with an explicit build backend, `requires-python`, bounded runtime dependencies, package discovery under `src`, optional dependencies and entry points. Use development dependency groups for tests, lint, typing, documentation, build and audit.

The minimal wheel includes only core numerical dependencies. `scikit-fem[all]` is not acceptable for core because it makes optional features mandatory. FEniCSx/PETSc platform constraints are documented and tested in dedicated environments. The issue #130 adoption libraries are split by purpose as `volatility` (`arch>=8,<9`), `changepoints` (`ruptures>=1.1.10,<2`), `quantlib` (`QuantLib>=1.43,<2`), and `identifiability` (`iminuit>=2.32,<3`). Import success for these profiles proves only the adapter boundary; the QuantLib profile also executes the #132 state/oracle tests, and the identifiability profile executes the #133 profile-likelihood tests, on Python 3.11 and 3.12 from clean installed-wheel environments. These optional jobs do not promote volatility modeling, changepoint detection, QuantLib oracle parity, or identifiability calibration to production capabilities.

A checked lock reproduces development CI; published metadata uses compatible ranges. Build with sources disabled where relevant and test the wheel outside the repository.

## 19. Performance architecture

Optimization order:

1. establish analytical/manufactured correctness and observed order;
2. profile assembly, boundary application, factorization, solve, transfer and post-processing;
3. eliminate dense conversions and repeated work;
4. reuse matrices/factorizations with complete cache keys;
5. compare solver/preconditioner and optional accelerator routes at equal error;
6. set regression budgets after noise characterization.

Benchmark metadata includes problem/mesh/config hash, DOFs, nonzeros, time steps, versions, hardware/BLAS/threads, dtype/device, cold/warm/JIT/cache state, stage timings, memory, iterations/residuals and achieved error.

## 20. Validation architecture

Test layers:

| Layer | Purpose |
|---|---|
| Architecture | Import boundaries, namespace, optional imports and public API |
| Contract | Native problem/config/result serialization and compatibility |
| Unit | Mesh, forms, BC algebra, assembly, solver policy and transfers |
| Numerical | Manufactured/analytical solutions, convergence, invariants and Greeks |
| Integration | End-to-end mesh→assembly→time→result and optional adapters |
| Parity | Shared Haircut backend fixtures from #64/#74 |
| Performance | Accuracy-adjusted stage/memory regressions |
| Packaging | sdist/wheel content, clean install, missing-extra behavior |

Default tests are deterministic and offline. Heavy FEniCSx/PETSc/JAX/Bayesian profiles run in explicit jobs.

Issue #42 adds `finite_element_options.validation.verification_gates` as the executable validation meta-layer behind `FEM-VALIDATION-GATES-V0`; declarative benchmark contracts and the fail-closed validation error now live in `finite_element_options.validation.evidence.benchmark_registry`, while compatibility re-exports preserve the established validation API. A `BenchmarkSpec` must name model, instrument, state convention, domain, grid, time schedule, oracle, norm, expected order and separated discretization/oracle/floating-point tolerance components before a capability record can cite it as evidence. `ConvergenceStudy` evaluates spatial, temporal and domain-truncation studies independently and raises with row-level actionable tables when observed order, final error budgets or non-finite tolerance components fail. `manufactured_solution_cases()` provides explicit smooth manufactured residual canaries for diffusion, convection-diffusion, mixed-derivative and state-dependent-reaction operators; unknown operators fail closed. `evaluate_call_arbitrage()` requires one contract surface (same strike/rate/maturity) and fails closed on duplicate spot coordinates, positivity/bounds, monotonicity, convexity, Delta and Gamma violations. `compare_backend_reports()` refuses cross-backend parity unless PDE-convention, grid and time-schedule hashes plus output metric sets match, and `evaluate_american_lcp_gate()` requires complementarity residuals plus a real exercise/continuation front transition. These gates deliberately stay lightweight; large QuantLib/FEniCSx work-precision studies can plug into the same report shapes later.

Issue #45 adds `CalibrationObjective`, `PricingCalibrationDataset`, `PricingModelCalibrator` and `HestonPricingCalibrator` as the diagnosable calibration boundary. Market data must carry spot, strike, maturity, rate, carry, quote units and optional bid/ask, explicit weights or vega before an objective can request bid-ask or vega scaling. Calibration uses bounded SciPy least squares, robust loss metadata, deterministic multi-start candidates, finite price/residual checks, holdout RMSE and optimizer/Jacobian diagnostics; a result is successful only when the optimizer and every pricing call succeed and fitted parameters remain inside declared bounds. Heston calibration does not ship a hidden toy pricer: callers inject a separately validated Heston pricing function plus a content-addressed validation artifact, and toy/synthetic/polynomial engine names fail closed while positivity/correlation/Feller policy diagnostics are attached to the result.

## 21. Architecture fitness gates and CI release topology

The package and CI gates for #44/#59 are:

```bash
python scripts/check_architecture_contract.py
python scripts/check_ci_contract.py
pytest -q tests/architecture tests/test_packaging_contract.py --no-cov
python -m build --sdist --wheel
python -m twine check dist/*
ruff check src tests scripts
mypy --ignore-missing-imports --follow-imports=silent src/finite_element_options/contracts src/finite_element_options/validation scripts/check_ci_contract.py
python -m pip_audit --progress-spinner=off --skip-editable
cyclonedx-py environment --of JSON -o sbom.json
```

These gates are ratcheted around the real `src/finite_element_options` package: new package-root source modules/packages require an architecture-doc and TOML-contract update, FEM core cannot import application or research-only stacks, the base package import stays lightweight, a built wheel must not export a top-level package named `src`, and `.github/workflows/ci.yml` must keep pinned Actions plus explicit package/test/profile/supply-chain jobs.

Ownership cleanup #50 remains the successor for retiring FD/application duplicates. Until then, the architecture gate carries explicit baseline exceptions only for the known FD compatibility module and keeps optional-profile import checks for FEniCSx/PETSc/JAX isolated from core packaging evidence.

| Job | Purpose | Policy |
|---|---|---|
| `package` | Build sdist/wheel on Python 3.11 and 3.12, run `twine check`, install the wheel outside the checkout, and upload dist artifacts | Blocking |
| `test` | Dev-profile tests, Ruff, mypy over contract-critical modules, docstrings, architecture/CI/packaging contracts, coverage XML, JUnit, and validated benchmark smoke artifact | Blocking |
| `optional_imports` | Clean-wheel imports for `fd`, `jax`, `calibration`, `viz`, `ui`, `volatility`, `changepoints`, `quantlib`, and `identifiability` extras; the `quantlib` profile runs focused #132 oracle/state tests and the `identifiability` profile runs focused #133 profile-likelihood tests on Python 3.11 and 3.12 | Blocking for advertised extras |
| `supply_chain` | `pip-audit --skip-editable`, CycloneDX SBOM, and uploaded evidence | Blocking |
| FEniCSx/PETSc/MPI | Platform-specific solver adapters | Scheduled/opt-in until support is stable |
| Haircut parity | Clean-wheel plugin and shared fixtures | Blocking for compatibility changes |
| Performance budgets | Accuracy-equivalent runtime/memory thresholds | Successor release-maturity policy |

Python 3.11-only CI and one all-dependencies environment are insufficient evidence of support. The issue #59 workflow intentionally exercises clean wheels and optional profiles separately so skipped optional-backend tests cannot masquerade as production support.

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

## 22. Compatibility and deprecation policy

This policy maps #57 to its successor issues: #44 creates the replacement namespace and package metadata, #50 retires duplicate ownership and predecessor modules, and #49 connects the Haircut adapter only through the replacement public API after those gates pass.

- Distribution API and Haircut solver-contract versions are independent.
- The compatibility matrix is owned by Haircut #65 and mirrored in release notes.
- Unknown combinations are unsupported.
- Public deprecations name replacement, warning version, removal version/date and migration example.
- Shims contain no new numerical behavior.
- Breaking weak-form, boundary, time or sensitivity semantics require versioned contract changes and migration fixtures.

## 23. Migration plan

### Phase 0 — Freeze coupling growth

- Do not add mandatory optional dependencies or product/UI imports into numerical core.
- Add characterization tests before moves.

### Phase 1 — Package foundation

- #44 complete: `pyproject.toml`, real `finite_element_options` namespace, build metadata, clean-wheel CI, and `src` import-package retirement.
- #59 complete: full-SHA-pinned GitHub Actions, installed-wheel/profile CI, CI-contract tests, coverage/JUnit/benchmark artifacts, `pip-audit`, and CycloneDX SBOM generation.
- Architecture contracts and package/install/CI tests guard the public namespace, workflow supply chain, and optional dependency split.
- Contributor guidance uses the repository's `master` default branch.

### Phase 2 — Canonical FEM modules

- Continue moving mesh, spaces, forms, BCs, assembly, time integration and solvers into sharper subpackages without behavior changes.
- `time_integration` is the canonical replacement for historical `src/time`.
- Add `_compat` shims only where downstream usage is known.

### Phase 3 — Ownership cleanup

- Execute #50 inventory.
- Remove/migrate production FD behavior.
- Move UI, plotting, calibration and research stacks behind extras or out of core.
- Consolidate examples.

### Phase 4 — Typed contracts and correctness

- Complete local numerical, interface, Greek and solver-policy blockers (#33–#48).
- Ensure capabilities reflect validated behavior only.

### Phase 5 — Backend integration

- Implement #49 entry-point adapter.
- Run shared Haircut conformance/parity from installed wheels.
- Publish compatibility under Haircut #65.

### Phase 6 — Release maturity

- Establish minimum/latest/profile CI, performance budgets and supply-chain evidence.
- Begin legacy import removal only after the deprecation window and downstream evidence.

## 24. Architecture decisions

| ADR | Decision | Rationale |
|---|---|---|
| FEM-ADR-001 | Real `finite_element_options` package under `src`; `src` is not the import package | Correct wheel behavior and public API |
| FEM-ADR-002 | FEM mechanics are core; FD/application/domain concerns are outer or migrated | Clear ownership and maintainability |
| FEM-ADR-003 | `time_integration` replaces `time` | Avoid ambiguity and communicate responsibility |
| FEM-ADR-004 | Minimal `scikit-fem`, not `scikit-fem[all]`, in core | Keep optional ecosystems optional |
| FEM-ADR-005 | Entry-point plugin for Haircut integration | Independent releases and lazy discovery |
| FEM-ADR-006 | Shared generic contract plus native FEM contracts | Avoid Haircut-domain coupling while preserving FEM-specific policy |
| FEM-ADR-007 | Correctness and convergence precede performance | Numerical credibility |
| FEM-ADR-008 | Compatibility shims are time-bounded boundary code | One canonical implementation |
| FEM-ADR-009 | GitHub/docs/tests are authoritative, not agent scratch state | Durable governance |
| FEM-ADR-010 | Profile-specific CI replaces one all-dependency job | Honest support and maintainable dependencies |
| FEM-ADR-011 | GitHub Actions are pinned to full commit SHAs | Immutable CI supply-chain inputs |
| FEM-ADR-012 | CI produces coverage, benchmark, package and SBOM artifacts | Reviewable release evidence |
| FEM-ADR-013 | ARCH, ruptures, QuantLib, and iminuit are adoption-only optional boundaries | Preserve base-wheel imports and require executable adapter evidence before numerical promotion |

## 25. Issue map

- Numerical verification and model correctness: #33–#42
- Modernization and package foundation: #43, #44, #59
- Interfaces, calibration, Greeks and solver policy: #45–#48
- Haircut backend adapter: #49, FEM parity fixture extension: `finite_element_options` #74
- Ownership and duplicate retirement: #50
- Portfolio protocol/parity/release: `haircut-engine` #62–#65

## 26. References

- PyPA `pyproject.toml`: https://packaging.python.org/en/latest/guides/writing-pyproject-toml/
- PyPA `src` layout: https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
- PyPA plugin discovery: https://packaging.python.org/en/latest/guides/creating-and-discovering-plugins/
- Python `importlib.metadata`: https://docs.python.org/3/library/importlib.metadata.html
- uv dependencies and groups: https://docs.astral.sh/uv/concepts/projects/dependencies/
- scikit-fem: https://scikit-fem.readthedocs.io/
- SciPy sparse linear algebra: https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html
- PETSc: https://petsc.org/release/
- DOLFINx: https://docs.fenicsproject.org/dolfinx/main/python/

---

*End of canonical Finite Element Options architecture specification.*

<!-- PORTFOLIO-CONSTITUTION:START -->
## Portfolio architecture baseline

Source of truth: `docs/ARCHITECTURE.yaml`. Tracking: [Project #24](https://github.com/users/googa27/projects/24), [finite_element_options issue](https://github.com/googa27/finite_element_options/issues/114). Profile: `strict`; enforcement: `Blocking`.

### Research-backed defaults

| Decision | Evidence | Repository application |
|---|---|---|
| Agent context | [Hermes context files](https://hermes-agent.nousresearch.com/docs/user-guide/features/context-files), [AGENTS.md](https://agents.md/) | Root `AGENTS.md`; progressive detail stays in linked docs. |
| AI tool escalation | [MCP tools specification](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) | Stable CLI/contracts and skills first; plugin/MCP only after measured need and least-privilege review. |
| Python source layout | [PyPA src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) | Declared Python roots: `src`. |
| Test layout | [pytest good practices](https://docs.pytest.org/en/stable/explanation/goodpractices.html) | Unit/integration/e2e/architecture boundaries are explicit. |
| Module budget | [Pylint too-many-lines rationale](https://pylint.readthedocs.io/en/latest/user_guide/messages/convention/too-many-lines.html) plus AI review locality | 500 physical lines is stricter than Pylint's broad default; existing excess is a no-growth ratchet. |
| Evolution | [Evolutionary architecture](https://evolutionaryarchitecture.com/precis.html) | Architecture characteristics have executable fitness functions and incremental exceptions. |
| Data layers | [Medallion architecture](https://learn.microsoft.com/en-us/azure/databricks/lakehouse/medallion) | Applied only where data is consumed; simple repos record an explicit non-use decision. |
| Python protocols | [Python data model](https://docs.python.org/3/reference/datamodel.html), [NumPy dispatch](https://numpy.org/doc/stable/user/basics.dispatch.html) | Dunders express true protocols/laws; named methods own policy and effects. |

### Maintained-library decision table

| Capability | Selected route | Alternatives | Boundary / custom-code rule |
|---|---|---|---|
| Existing runtime stack | `numpy`, `pydantic`, `scikit-fem`, `scipy` | Reimplementation from scratch | Preserve public adapters; research maintenance/API/license before additions. |
| Architecture contract bootstrap | Python standard-library JSON parser over the JSON subset of YAML 1.2 | Hand-written YAML parser; mandatory platform service | Repo-local dependency-free structural gate; richer maintained tools remain repo-specific. |
| Import/dependency rules | Existing repo lint/import tools where configured; declarative YAML boundary is authoritative | Custom import framework | Keep custom AST checks narrow; use maintained Import Linter/Tach/Ruff/deptry when warranted. |
| AI interaction | AGENTS + deterministic CLI/contracts + capability discovery + skills | MCP/plugin in every repo | Escalate only after measured interoperability/lifecycle need. |

### Two-user design

- AI: AGENTS + solver CLI/capability matrix + maintained Hermes skill; MCP only for demonstrated cross-client dispatch.
- Human/notebook: Typed solver/weak-form API and notebooks; NumPy protocols for genuine arrays, lawful immutable value-object dunders only.
- Planned Python protocols: Immutable mesh/problem/result specs: deterministic __repr__ and explicit value semantics.; Mesh/function collections may use __iter__/__len__; pure forms/operators may use __call__.; Assembly, solve, adaptivity, calibration, I/O, and diagnostics remain named methods; NumPy protocols require shape/dtype tests.
- Core posture: Consume FPF contracts; avoid PDP/UI runtime dependencies; emit solver evidence bundles.
- Data posture: No data ownership; public-synthetic/convergence fixtures only.

### Extension and exception discipline

Probable extensions must cross named ports/capability registries rather than adding sibling modules indefinitely. Every exception is exact, risk-bearing, no-growth, and has a refactoring trigger. Generated/vendor/migration/resource paths are declared explicitly; they do not silently weaken runtime rules.
<!-- PORTFOLIO-CONSTITUTION:END -->

## Exact theta startup policy

The stepper owns count validation before any solve: `numbers.Integral` values excluding booleans normalize to native integers, with minima0/1 for startup intervals/substeps. This preserves integral NumPy inputs while rejecting accidental real-valued schedule changes. The public theta/LCP algebra and cache keys are unchanged. Mirrored time-step tests include invalid-input refusal and an independently computed scalar theta product with exact NumPy counts.

[Giles and Carter (2006), Convergence analysis of Crank–Nicolson and Rannacher time-marching](https://people.maths.ox.ac.uk/~gilesm/files/giles_carter.pdf) analyzes how backward-Euler startup affects convergence of values and derivatives for the studied Black–Scholes discretization. Its initial interval/subdivision choices are mathematical algorithm parameters, not numeric values to truncate. This count validation does not select a universal optimal startup or establish a new convergence theorem for every FEM problem.

## Bounded operator reuse (#153)

[BOUNDED_OPERATOR_CACHES.md](BOUNDED_OPERATOR_CACHES.md) defines the two-entry default LRU policy shared through `core/operator_cache.py`. Exact endpoint and enforced-system keys are unchanged. Space invalidation refreshes both time operators and the separately retained initial stiffness; refinement also rebuilds mass and bases. Each theta solve owns its factor cache. Cache size zero disables retention. Resource tests check actual object release and full-history numerical equality; the benchmark separates retained sparse payloads from RSS and output storage. The matching policy is recorded in `ARCHITECTURE.yaml`.

## Public reference and export ownership (issue155)

`validation/evidence/reference_artifacts.py` owns standard-library resource access and explicit output validation/serialization. Existing `black_scholes_parity` wrappers and report classes retain their public module identities; no numerical kernel or canonical payload changes. The two `reference_data/fem_bs_001/*.json` files are explicit setuptools package-data with checkout mirrors protected by a fitness test. The library never selects a reference path for output. Only the maintainer script with `--publish-canonical` can deliberately refresh both mirrors. [Migration and commands](PUBLIC_REFERENCE_RESOURCES.md) explain Traversable reads, temporary `as_file` lifetime and required export destinations.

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

Pure theta/count/grid validation now belongs to `time_integration/time_grid.py`. The stepper retains its solver, internal schedule, diagnostics and public class identities, and imports the same exact private function names for compatibility. Four function bodies move unchanged; this keeps combined cache/grid/count work under the500-line runtime limit without increasing any exception.

Issue161 keeps paired exports relocatable: the run wrapper explicitly names the
adjacent `result_export.json`; standalone writer defaults and canonical references
remain unchanged. The existing `evidence/public_fixture.py` serialization owner now
also holds `_config_hash`, with its body unchanged and a private import alias at
`black_scholes_parity._config_hash`. The helper imports the report class only under
`TYPE_CHECKING`; public report classes retain their original module/pickle identity.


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
`examples.regime_switching_quanto.adoption.uncertainty.study_parameters`.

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

Reviewed2026-10-09: the canonical selection is
`governance.github_actions.runtime_contract` in `docs/ARCHITECTURE.yaml`.
It covers every workflow, immutable action commit, explicit Ubuntu24.04 image,
read-only token, non-persistent checkout credentials and bounded job timeout.
The existing source, normal-wheel, optional-profile, supply-chain and exact
PNG/PDF byte gates retain their commands, Python versions and numerical floors.

The selected official releases are [checkout7.0.1](https://github.com/actions/checkout/releases/tag/v7.0.1),
[setup-python7.0.0](https://github.com/actions/setup-python/releases/tag/v7.0.0) and
[upload-artifact7.0.2](https://github.com/actions/upload-artifact/releases/tag/v7.0.2).
Their exact reviewed action.yml files declare Node24. Checkout and setup-python
require Actions Runner2.327.1 or later. Checkout's authenticated Docker Git route
requires2.329.0 and is unused here. No privileged pull_request_target/workflow_run
trigger or removed setup-python pip-install input is used. Artifact ZIP semantics,
names and paths are retained; this repository uses GitHub.com, not GHES.

The [announced ubuntu-latest migration](https://github.com/actions/runner-images/issues/14748)
starts2026-10-19 and targets completion2026-11-19. Pinning Ubuntu24.04 keeps the
actually exercised numerical/profile and byte-reproducibility baseline explicit.
Ubuntu26.04, self-hosted runners, Windows and macOS remain unexercised; no future
image compatibility is inferred. Re-selecting the image requires current
runner/action review and the same full source and normal-installed profile gates.

Reproduce the runtime/security policy gates after installing the pinned governance
requirements (PyYAML6.0.3); these commands complement the full CI suite:

```bash
python3 -m pip install -r requirements-architecture.txt
python3 scripts/check_actions_runtime_contract.py
python3 scripts/selftest_actions_runtime_contract.py
python3 scripts/selftest_ai_hierarchy_policy.py
go run github.com/suzuki-shunsuke/pinact/v4/cmd/pinact@v4.1.0 run -fix=false -no-api
zizmor --offline --min-severity medium .
```

Pinact4.1.0 requires Go1.26.4 or later; automatic Go toolchain resolution may
download the matched toolchain on the hosted runner. Fixing and API resolution
are disabled. Real parsed-workflow controls reject runner drift, old/mutable or
unknown action identities, timeout removal, credential persistence, permission
escalation, runtime override variables, removed inputs and artifact semantic drift.
These controls do not authenticate an arbitrary newly selected upstream commit;
primary upstream review and actual hosted execution remain separate requirements.


## Installed Pinares reference ownership (issue170)

The existing `validation.evidence.reference_artifacts` owner also holds all
five immutable Pinares Traversable references and preflight of their complete
caller-owned export bundle. The public Pinares facade re-exports the established
names and retains its report classes, numerical kernels and configuration hash
bodies. Package data and sdist metadata include both identical problem-spec
consumer copies. No runtime dependency or fan-out/module-size exception is added.

All library writers require explicit destinations. Refresh validates all five
paths before numerical work. The independent bundle keeps the historical
`tests/fixtures` layout beneath its caller-chosen root so original manifest
references, JSON bytes and hashes remain coherent after relocation.
Only the explicit maintainer `--publish-canonical` command refreshes both
checkout and packaged mirrors; `--output-dir` never publishes references.
See [migration and ownership](PUBLIC_REFERENCE_RESOURCES.md#installed-pinares-references-issue170).

Run `tests/validation/test_pinares_reference_resources.py` with the ordinary
installed wheel interpreter's `-I -B` from an unrelated directory on Python3.11
and3.12. Source analytical/hash/no-arbitrage/unsupported controls, complete
wheel/sdist resource identities and all existing CI gates remain required.
Original Pinares budgets1UF/Delta1e-3/Gamma5e-6 and scientific limitations remain.

The deliberate maintainer command preflights a fixed five-file packaged-mirror
allowlist before solving or changing checkout fixtures. It rejects symlink
traversal, multiply-linked or non-file targets, and non-directory ancestors;
only admitted destinations receive bytes. This check does not claim atomicity
against concurrent replacement. Source controls in
`tests/validation/test_pinares_canonical_publication.py` preserve unrelated and
checkout bytes on refusal. The established `PINARES_FEM_PROXY_FIXTURE_ROOT`
facade name remains a read-only Traversable directory for compatibility.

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


The scalar likelihood seam uses public JAX inexact/common dtype promotion for integer and mixed real emission arrays. Covariance promotion follows the original linalg route; homogeneous float32/float64 return precision is retained, and mixed arithmetic is compared within its input-precision budget. The canonical float64 NumPyro model, priors, and probability floor are unchanged. The external likelihood suite checks all54 admitted real-storage combinations against the independent original derivation.
