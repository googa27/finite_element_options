# FEM Solver Contract

This repository exposes a conservative public FEM backend contract for downstream parity consumers. The contract is domain-neutral and uses only public-synthetic fixtures; it does not import Pinares, Haircut Engine, PDP, UI, calibration, or private application modules.

## Released contract object

Python consumers can inspect:

```python
from finite_element_options.contracts import DEFAULT_RELEASED_FEM_SOLVER_CONTRACT

payload = DEFAULT_RELEASED_FEM_SOLVER_CONTRACT.to_public_dict()
```

The contract id is `finite-element-options-fem-solver-contract-v0.1` and the backend id is `finite_element_options.fem_backend.v0`.

## Advertised route

The manifest intentionally advertises only the validated route:

- dimension: 1
- mesh family: `line_uniform`
- element family: `lagrange_p2`
- PDE terms: drift, diffusion, reaction
- boundary class: endpoint Dirichlet, including public linear-growth far-field metadata
- exercise style: European on the released downstream contract; the base library also exposes a validated reference lower-obstacle LCP stepper for American exercise diagnostics
- outputs: value, Delta, Gamma
- time control: theta/Crank-Nicolson with validated increasing grids, nonuniform local steps, new-time Dirichlet enforcement, optional Rannacher startup schedule diagnostics, and American LCP residual diagnostics when `is_american=True`
- linear solver: `scipy_direct` with per invariant theta-system sparse LU factorization reuse for European solves; policy iteration for reference lower-obstacle LCP solves

Unsupported solver routes fail closed in the manifest:

- `scipy_banded`: unsupported until banded extraction, residual, and equal-error evidence exists for boundary-eliminated FEM matrices.
- `amg`: unsupported until optional dependency, convergence, tolerance, and equal-error evidence exists.
- `petsc`: unsupported until PETSc profile/platform and parity evidence exists.

## VQPW compiled weak-form fixture

Issue #116 adds the public-synthetic compiled weak-form route:

- `tests/fixtures/compiled_weak_form/black_scholes_call_v0.json`

The fixture packages serialized FPF `pde_ir.v0` and `compiled_symbolic_operator.v0` evidence. The FEM adapter reads that JSON as data, verifies the exact public hashes and conventions, then routes to the existing scikit-fem/SciPy direct Black-Scholes solver. It preserves `Q` measure, USD money-market numeraire, source/compiled hashes, backward-generator-minus-discount sign metadata, the finite `[0, 400]` spot domain, theta time horizon, and the essential lower/upper boundary split with no natural boundary contribution in v0. Screening is exact against the packaged golden fixture for the `pde_ir`, `compiled_operator` and FEM route subobjects; it also rejects nested unknown fields, incomplete boundary/time blocks, and typed conversion failures before assembly. Time is limited to backward orientation, exactly 80 positive steps, tau `[0, 1]`, and theta `0.5`. Mutated/private/unsupported schema, mesh, boundary, dimension, exercise, output, unit, sign, measure, numeraire, route, expression-hash/semantic, or hash fields fail closed with `CompiledWeakFormDiagnostic` entries before assembly.

CLI evidence commands:

```bash
fem-options qps screen tests/fixtures/compiled_weak_form/black_scholes_call_v0.json --json
fem-options qps solve tests/fixtures/compiled_weak_form/black_scholes_call_v0.json --out /tmp/vqpw-fem-result.json --evidence /tmp/vqpw-fem-evidence.json
```

## FEM #117 verification evidence

Issue #117 adds a deterministic, public-synthetic verification bundle for
`fem-bs-001`. The benchmark records the strong/weak form, SymPy-generated
manufactured source, boundary conditions, Crank-Nicolson time convention,
mesh/time separation policy, backend versions, tolerance taxonomy, negative
perturbation checks, Black-Scholes price/Delta/Gamma rows, no-arbitrage report,
and immutable SHA-256 hashes for every evidence section plus the full bundle.
The generator validates the evidence before writing it and rejects tampered
sections, hashes, or final bundle identity.

CLI evidence command:

```bash
fem-options validation run-benchmark fem-bs-001 --out /tmp/fem-bs-001-evidence.json
```

Omit `--out` to emit the validated evidence JSON on stdout.

## Pinares fixed-price proxy parity

Pinares parity is limited to the public-synthetic fixed-price purchase-option proxy fixtures:

- `tests/fixtures/quant_problem_specs/pinares_fixed_price_proxy.json`
- `tests/fixtures/fem_pinares_fixed_price_proxy_v1/problem_spec.json`
- `tests/fixtures/fem_pinares_fixed_price_proxy_v1/result_export.json`
- `tests/fixtures/fem_pinares_fixed_price_proxy_v1/unsupported_full_deal_problem_spec.json`

The supported benchmark ids are `PINARES-FEM-FIXED-PRICE-PROXY-V0` and `PINARES-QPS-FIXED-PRICE-PROXY-V0`. The fail-closed negative benchmark id is `PINARES-FEM-FAIL-CLOSED-V0`.

Full family contract, ROFR, obstacle/free-boundary, jump/liquidity, HJB/control, legal/tax output, and private-data requests remain unsupported and must be rejected before mesh allocation.

## Verification

Focused contract checks:

```bash
pytest -q --override-ini addopts= tests/test_fem_backend_capabilities.py tests/test_pinares_fem_proxy.py tests/test_solver_cache_benchmark.py
```
