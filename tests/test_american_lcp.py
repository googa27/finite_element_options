"""American-option LCP regressions for issue #41."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest
import scipy.sparse as sps

from finite_element_options.core.dynamics_black_scholes import (
    DynamicsParametersBlackScholes,
)
from finite_element_options.core.market import Market
from finite_element_options.core.vanilla_bs import EuropeanOptionBs
from finite_element_options.space.mesh import create_mesh
from finite_element_options.space.solver import SpaceSolver
from finite_element_options.time_integration.lcp import (
    DiscreteLCP,
    LCPConvergenceError,
    PolicyIterationSettings,
    PolicyIterationSolver,
)
from finite_element_options.time_integration.stepper import ThetaScheme


@dataclass
class _FakeBasis:
    N: int = 2


@dataclass
class _AmericanTwoNodeSpace:
    """Minimal two-node system where post-step clipping violates dual feasibility."""

    Vh: _FakeBasis = field(default_factory=_FakeBasis)
    matrix_calls: list[tuple[float, float]] = field(default_factory=list)
    boundary_term_calls: list[float] = field(default_factory=list)

    def obstacle(self) -> np.ndarray:
        return np.array([1.0, 0.0])

    def matrices(
        self,
        theta: float,
        dt: float,
        *,
        start: float | None = None,
        end: float | None = None,
    ):
        self.matrix_calls.append((theta, dt))
        del start, end
        return (
            sps.csr_matrix([[2.0, -1.0], [-1.0, 2.0]]),
            sps.csr_matrix([[0.0, 0.0], [0.0, 0.0]]),
        )

    def boundary_term(self, th: float) -> np.ndarray:
        self.boundary_term_calls.append(th)
        return np.zeros(2)

    def domain_diagnostics(self, *, horizon: float, tail_mass: float = 1.0e-6) -> dict:
        return {"horizon": horizon, "tail_mass": tail_mass}

    def dirichlet(self, th: float) -> np.ndarray:
        return np.array([th, th])

    def apply_dirichlet(self, A, b, boundaries, u_dirichlet):
        del boundaries, u_dirichlet
        return A, b


class _FalseyLCPSolver:
    """Valid structural solver whose application-level truth value is false."""

    def __bool__(self) -> bool:
        return False

    def solve(self, *args, **kwargs):
        raise AssertionError("constructor identity test must not execute the solver")


def test_theta_scheme_rejects_ambiguous_lcp_solver_configuration() -> None:
    with pytest.raises(ValueError, match="not both"):
        ThetaScheme(
            lcp_solver=PolicyIterationSolver(),
            lcp_solver_settings=PolicyIterationSettings(),
        )


def test_theta_scheme_preserves_explicit_falsey_lcp_solver() -> None:
    solver = _FalseyLCPSolver()

    scheme = ThetaScheme(lcp_solver=solver)

    assert scheme.lcp_solver is solver


def test_policy_iteration_solves_coupled_lcp_instead_of_post_step_clipping() -> None:
    matrix = sps.csr_matrix([[2.0, -1.0], [-1.0, 2.0]])
    rhs = np.array([0.0, 0.0])
    obstacle = np.array([1.0, 0.0])
    clipped_unconstrained = np.maximum(np.linalg.solve(matrix.toarray(), rhs), obstacle)

    result = PolicyIterationSolver(PolicyIterationSettings(tolerance=1.0e-10)).solve(
        DiscreteLCP(matrix=matrix, rhs=rhs, obstacle=obstacle)
    )

    assert result.success is True
    np.testing.assert_allclose(clipped_unconstrained, np.array([1.0, 0.0]))
    np.testing.assert_allclose(result.values, np.array([1.0, 0.5]), atol=1.0e-8)
    assert result.diagnostics.primal_violation_max <= 1.0e-10
    assert result.diagnostics.dual_violation_max <= 1.0e-10
    assert result.diagnostics.complementarity_max <= 1.0e-10
    assert result.diagnostics.exercise_count == 1
    assert result.diagnostics.exercise_set == (True, False)


def test_policy_iteration_rejects_a_small_dual_with_a_large_slack() -> None:
    """Accept only when both ``min(slack, dual)`` and their product are small."""

    problem = DiscreteLCP(
        matrix=sps.csr_matrix([[1.0e-9, 0.0], [0.0, 1.0]]),
        rhs=np.array([1.0e-6, 0.0]),
        obstacle=np.array([0.0, 0.0]),
    )

    result = PolicyIterationSolver().solve(problem)

    np.testing.assert_allclose(result.values, [1000.0, 0.0])
    assert result.diagnostics.dual_violation_max <= 1.0e-12


def test_policy_iteration_reports_a_singular_held_system() -> None:
    problem = DiscreteLCP(
        matrix=sps.csr_matrix([[1.0, -1.0], [-1.0, 1.0]]),
        rhs=np.array([1.0, 1.0]),
        obstacle=np.array([0.0, 0.0]),
    )

    result = PolicyIterationSolver().solve(problem, fail_on_nonconvergence=False)

    assert result.success is False
    assert "singular system" in result.diagnostics.message


def test_policy_iteration_returns_failed_result_and_can_raise_on_nonconvergence() -> (
    None
):
    size = 20
    problem = DiscreteLCP(
        matrix=sps.diags_array(
            [-1.0, 2.0, -1.0], offsets=[-1, 0, 1], shape=(size, size), format="csr"
        ),
        rhs=np.zeros(size),
        obstacle=np.sin(np.linspace(0.0, np.pi, size)) - 0.5,
    )
    solver = PolicyIterationSolver(PolicyIterationSettings(max_iterations=1))

    result = solver.solve(problem, fail_on_nonconvergence=False)

    assert result.success is False
    assert result.diagnostics.iterations == 1
    assert result.diagnostics.projected_residual_max > 0.0
    assert result.diagnostics.message.startswith("policy iteration did not converge")
    with pytest.raises(LCPConvergenceError) as excinfo:
        solver.solve(problem)
    assert excinfo.value.diagnostics.success is False
    assert excinfo.value.diagnostics.iterations == result.diagnostics.iterations
    assert excinfo.value.diagnostics.exercise_set == result.diagnostics.exercise_set


def test_theta_scheme_american_path_uses_lcp_solver_and_records_residuals() -> None:
    space = _AmericanTwoNodeSpace()
    stepper = ThetaScheme(
        theta=1.0,
        lcp_solver_settings=PolicyIterationSettings(
            tolerance=1.0e-10,
        ),
    )

    values = stepper.solve([0.0, 1.0], space, is_american=True)

    np.testing.assert_allclose(values[-1], np.array([1.0, 0.5]), atol=1.0e-8)
    assert stepper.last_lcp_diagnostics[-1].success is True
    assert stepper.last_lcp_diagnostics[-1].primal_violation_max <= 1.0e-10
    assert stepper.last_lcp_diagnostics[-1].dual_violation_max <= 1.0e-10
    assert stepper.last_lcp_diagnostics[-1].complementarity_max <= 1.0e-10
    assert stepper.last_lcp_diagnostics[-1].exercise_count == 1
    assert stepper.last_solve_diagnostics.solve_count == 1


def test_american_stepper_fails_explicitly_when_lcp_does_not_converge() -> None:
    stepper = ThetaScheme(
        theta=1.0,
        lcp_solver_settings=PolicyIterationSettings(max_iterations=1),
    )
    space = _american_space(False, 0.05, 0.0, 0.2, refinement=5)

    with pytest.raises(LCPConvergenceError, match="policy iteration did not converge"):
        stepper.solve([0.0, 1.0], space, is_american=True)
    assert stepper.last_lcp_diagnostics[-1].success is False


def test_rannacher_startup_schedule_is_reported_for_american_lcp_solves() -> None:
    stepper = ThetaScheme(
        theta=0.5,
        startup_theta=1.0,
        startup_steps=1,
        startup_substeps=2,
        lcp_solver_settings=PolicyIterationSettings(tolerance=1.0e-10),
    )

    stepper.solve([0.0, 0.2, 0.5], _AmericanTwoNodeSpace(), is_american=True)

    assert stepper.last_time_grid_diagnostics["theta_schedule"] == pytest.approx(
        (1.0, 1.0, 0.5)
    )
    assert len(stepper.last_lcp_diagnostics) == 3


def _american_tree(
    is_call: bool, spot: float, rate: float, carry: float, sigma: float, steps: int
) -> float:
    """Unit-strike, one-year American price: mean of two binomial (CRR) trees."""

    def price(n: int) -> float:
        dt, up = 1.0 / n, np.exp(sigma * np.sqrt(1.0 / n))
        weight = (np.exp((rate - carry) * dt) - 1.0 / up) / (up - 1.0 / up)
        sign = 1.0 if is_call else -1.0
        value = np.maximum(sign * (spot * up ** np.arange(-n, n + 1, 2.0) - 1.0), 0.0)
        for level in range(n - 1, -1, -1):
            held = weight * value[1:] + (1.0 - weight) * value[:-1]
            nodes = spot * up ** np.arange(-level, level + 1, 2.0)
            value = np.maximum(np.exp(-rate * dt) * held, sign * (nodes - 1.0))
        return float(value[0])

    return 0.5 * (price(steps) + price(steps + 1))


def _american_space(
    is_call: bool,
    rate: float,
    carry: float,
    sigma: float,
    refinement: int,
    s_max: float = 4.0,
) -> SpaceSolver:
    mesh, config = create_mesh([s_max], refinement)
    return SpaceSolver(
        mesh,
        DynamicsParametersBlackScholes(r=rate, q=carry, sig=sigma),
        EuropeanOptionBs(k=1.0, q=carry, mkt=Market(r=rate)),
        is_call=is_call,
        config=config,
    )


@pytest.mark.parametrize(
    ("is_call", "rate", "carry", "sigma"),
    [
        (False, 0.05, 0.0, 0.2),
        (False, 0.08, 0.03, 0.4),
        (True, 0.03, 0.08, 0.2),
        (True, 0.05, 0.05, 0.3),
    ],
)
def test_american_fem_prices_match_a_high_resolution_tree(
    is_call: bool, rate: float, carry: float, sigma: float
) -> None:
    """Price through assembly, time stepping and the LCP solver."""

    space = _american_space(is_call, rate, carry, sigma, refinement=8)
    stepper = ThetaScheme(theta=0.5)
    values = stepper.solve(np.linspace(0.0, 1.0, 101) ** 2, space, is_american=True)

    spots = np.array([0.8, 1.0, 1.2])
    prices = space.Vh.probes(spots[None, :]) @ values[-1]
    expected = [
        _american_tree(is_call, spot, rate, carry, sigma, 1000) for spot in spots
    ]
    np.testing.assert_allclose(prices, expected, atol=5.0e-5)
    assert max(item.iterations for item in stepper.last_lcp_diagnostics) <= 10


def test_american_value_never_falls_below_the_nodal_payoff() -> None:
    """With the strike inside an element, the L2 projection undershoots the payoff."""

    space = _american_space(False, 0.05, 0.0, 0.2, refinement=5, s_max=3.0)
    payoff = np.maximum(1.0 - space.Vh.doflocs[0], 0.0)
    values = ThetaScheme(theta=1.0).solve(
        np.linspace(0.0, 1.0, 21), space, is_american=True
    )

    np.testing.assert_array_equal(values[0], payoff)
    assert np.all(values >= payoff - 1.0e-15)
