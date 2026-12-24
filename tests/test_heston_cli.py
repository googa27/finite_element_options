"""Prices printed by the Heston command-line route."""

import pytest

from finite_element_options import cli

# QuantLib 1.43 AnalyticHestonEngine at the CLI defaults: spot 0.4, variance 0.5.
EUROPEAN = 0.108108


@pytest.mark.parametrize("flags", [["--call"], []])
def test_heston_cli_prints_the_price_at_strike_and_long_run_variance(
    flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main([*flags, "--refine", "3", "--nt", "21"]) == 0
    assert float(capsys.readouterr().out) == pytest.approx(EUROPEAN, abs=3.0e-4)


def test_heston_cli_rejects_a_price_point_outside_the_domain() -> None:
    with pytest.raises(SystemExit):
        cli.main(["--k", "2.0"])
