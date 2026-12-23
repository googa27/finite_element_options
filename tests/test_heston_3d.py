import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from finite_element_options.core.dynamics_heston_3d import (  # noqa: E402
    DynamicsParametersHeston3D,
)
from finite_element_options.core.market import Market  # noqa: E402
from finite_element_options.core.vanilla_bs import EuropeanOptionBs  # noqa: E402
from finite_element_options.space.mesh import create_mesh  # noqa: E402
from finite_element_options.space.solver import SpaceSolver  # noqa: E402
from finite_element_options.space.boundary import DirichletBC  # noqa: E402
from finite_element_options.time_integration.stepper import ThetaScheme  # noqa: E402


def test_heston_3d_runs():
    dh = DynamicsParametersHeston3D(
        r=0.03,
        q=0.02,
        kappa=1.0,
        theta=0.04,
        sig_v=0.2,
        rho=0.0,
        kappa_r=0.5,
        theta_r=0.03,
        sig_r=0.1,
    )
    mkt = Market(r=dh.r)
    bsopt = EuropeanOptionBs(k=1.0, q=dh.q, mkt=mkt)
    t = np.linspace(0.0, 0.5, 3)
    mesh, cfg = create_mesh([1.0, 1.0, 1.0], 1)
    space = SpaceSolver(mesh, dh, bsopt, is_call=True, config=cfg)
    stepper = ThetaScheme(theta=0.5)
    bc = DirichletBC([])
    v_tsv = stepper.solve(t, space, boundary_condition=bc)
    assert v_tsv.shape[0] == 3


def test_heston_3d_dirichlet_discounts_at_the_rate_coordinate():
    """A deep call is S exp(-q th) - K exp(-R th) with R the mean of the state rate."""
    dh = DynamicsParametersHeston3D(
        r=0.03,
        q=0.02,
        kappa=1.0,
        theta=0.0,
        sig_v=0.2,
        rho=0.0,
        kappa_r=0.5,
        theta_r=0.04,
        sig_r=0.01,
    )
    option = EuropeanOptionBs(k=1.0, q=dh.q, mkt=Market(r=dh.r))
    mesh, cfg = create_mesh([2.0, 1.0, 0.12], 2)
    space = SpaceSolver(mesh, dh, option, is_call=True, config=cfg)

    spot, variance, rate = space.Vh.doflocs
    deep = (spot == 2.0) & (variance == 0.0)
    maturity = 2.0
    mean_rate = 0.04 + (rate - 0.04) * (1.0 - np.exp(-0.5 * maturity)) / (
        0.5 * maturity
    )

    assert np.ptp(rate[deep]) > 0.1
    np.testing.assert_allclose(
        space.dirichlet(maturity)[deep],
        2.0 * np.exp(-0.02 * maturity) - np.exp(-mean_rate[deep] * maturity),
        rtol=1e-10,
    )
