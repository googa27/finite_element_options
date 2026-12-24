"""Command line interface for FEM option pricing and public fixture routes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from .core.dynamics_heston import DynamicsParametersHeston
from .core.market import Market
from .core.vanilla_bs import EuropeanOptionBs
from .space.boundary import DirichletBC
from .space.mesh import create_mesh
from .space.solver import SpaceSolver
from .time_integration.stepper import ThetaScheme
from .validation.compiled_weak_form_adapter import (
    CompiledWeakFormUnsupportedError,
    evidence_for_result,
    load_compiled_weak_form_json,
    screen_compiled_weak_form,
    solve_compiled_weak_form,
)


_LEGACY_HESTON_FLAGS = frozenset(
    {
        "--k",
        "--T",
        "--r",
        "--q",
        "--kappa",
        "--theta",
        "--sig",
        "--rho",
        "--s-max",
        "--v-max",
        "--nt",
        "--refine",
        "--lam",
        "--call",
        "--american",
    }
)


def main(args: Sequence[str] | None = None) -> int:
    """Parse command-line arguments and run the requested public route."""

    parser = _build_parser()
    raw_args = tuple(sys.argv[1:] if args is None else args)
    if _qps_uses_legacy_heston_flags(raw_args):
        parser.error(
            "legacy Heston flags cannot be used with qps; pass a compiled "
            "weak-form JSON payload to 'qps screen' or 'qps solve' instead"
        )
    ns = parser.parse_args(args=raw_args)
    if ns.command == "qps":
        return _run_qps(ns)
    if ns.command == "validation":
        return _run_validation(ns)
    if not (0.0 <= ns.k <= ns.s_max and 0.0 <= ns.theta <= ns.v_max):
        parser.error("--k and --theta must lie inside [0, --s-max] x [0, --v-max]")
    return _run_legacy_heston(ns)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Finite Element Options CLI")
    subparsers = parser.add_subparsers(dest="command")

    qps = subparsers.add_parser("qps", help="Screen/solve public Quant PDE fixtures")
    qps_sub = qps.add_subparsers(dest="qps_command", required=True)
    screen = qps_sub.add_parser(
        "screen", help="Fail-closed screen a compiled weak-form fixture"
    )
    screen.add_argument("payload", help="Path to compiled weak-form JSON")
    screen.add_argument("--json", action="store_true", help="Emit deterministic JSON")
    solve = qps_sub.add_parser(
        "solve", help="Solve an accepted compiled weak-form fixture"
    )
    solve.add_argument("payload", help="Path to compiled weak-form JSON")
    solve.add_argument("--out", required=True, help="Result JSON path")
    solve.add_argument("--evidence", required=True, help="Evidence JSON path")

    validation = subparsers.add_parser(
        "validation", help="Run deterministic validation evidence benchmarks"
    )
    validation_sub = validation.add_subparsers(dest="validation_command", required=True)
    run_benchmark = validation_sub.add_parser(
        "run-benchmark", help="Run a public validation benchmark"
    )
    run_benchmark.add_argument("benchmark_id", choices=["fem-bs-001"])
    run_benchmark.add_argument("--out", help="Write evidence JSON to this path")

    parser.add_argument("--k", type=float, default=0.4, help="Strike price")
    parser.add_argument("--T", type=float, default=1.0, help="Maturity")
    parser.add_argument("--r", type=float, default=0.03, help="Risk free rate")
    parser.add_argument("--q", type=float, default=0.03, help="Dividend yield")
    parser.add_argument("--kappa", type=float, default=0.5)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--sig", type=float, default=0.2)
    parser.add_argument("--rho", type=float, default=0.5)
    parser.add_argument("--s-max", type=float, default=1.0, dest="s_max")
    parser.add_argument("--v-max", type=float, default=1.0, dest="v_max")
    parser.add_argument("--nt", type=int, default=10)
    parser.add_argument("--refine", type=int, default=2)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--call", action="store_true", help="Price a call option")
    parser.add_argument("--american", action="store_true")
    return parser


def _qps_uses_legacy_heston_flags(args: Sequence[str]) -> bool:
    """Return whether a qps invocation includes legacy Heston-only flags."""

    if "qps" not in args:
        return False
    for item in args:
        flag = item.split("=", 1)[0]
        if flag in _LEGACY_HESTON_FLAGS:
            return True
    return False


def _run_validation(ns: argparse.Namespace) -> int:
    """Run deterministic validation benchmarks and emit validated evidence."""

    from .validation.fem_evidence import (
        FEM_VERIFICATION_BENCHMARK_ID,
        run_verification_benchmark,
        validate_evidence,
    )

    if ns.validation_command != "run-benchmark":
        raise ValueError(f"unknown validation command: {ns.validation_command}")
    if ns.benchmark_id != FEM_VERIFICATION_BENCHMARK_ID:
        raise ValueError(f"unknown validation benchmark: {ns.benchmark_id}")
    evidence = run_verification_benchmark()
    validate_evidence(evidence)
    if ns.out:
        _write_json(ns.out, evidence)
        print(
            json.dumps(
                {
                    "status": evidence["status"],
                    "benchmark_id": evidence["benchmark_id"],
                    "evidence_hash": evidence["evidence_hash"],
                    "out": ns.out,
                },
                sort_keys=True,
            )
        )
    else:
        print(json.dumps(evidence, sort_keys=True))
    return 0


def _run_qps(ns: argparse.Namespace) -> int:
    try:
        payload = load_compiled_weak_form_json(ns.payload)
    except CompiledWeakFormUnsupportedError as exc:
        if ns.qps_command == "screen" and not ns.json:
            print("rejected")
        else:
            print(json.dumps(exc.screen.to_public_dict(), sort_keys=True))
        return 2
    if ns.qps_command == "screen":
        screen = screen_compiled_weak_form(payload)
        if ns.json:
            print(json.dumps(screen.to_public_dict(), sort_keys=True))
        else:
            print("accepted" if screen.accepted else "rejected")
        return 0 if screen.accepted else 2
    if ns.qps_command == "solve":
        try:
            result = solve_compiled_weak_form(payload)
        except CompiledWeakFormUnsupportedError as exc:
            print(json.dumps(exc.screen.to_public_dict(), sort_keys=True))
            return 2
        _write_json(ns.out, result)
        _write_json(ns.evidence, evidence_for_result(result))
        print(
            json.dumps(
                {"status": result["status"], "out": ns.out, "evidence": ns.evidence},
                sort_keys=True,
            )
        )
        return 0
    raise AssertionError(f"unknown qps command: {ns.qps_command}")


def _run_legacy_heston(ns: argparse.Namespace) -> int:
    """Print the Heston price at spot ``--k`` and variance ``--theta``."""

    dh = DynamicsParametersHeston(
        r=ns.r, q=ns.q, kappa=ns.kappa, theta=ns.theta, sig=ns.sig, rho=ns.rho
    )
    market = Market(r=ns.r)
    bsopt = EuropeanOptionBs(ns.k, dh.q, market)

    times = np.linspace(0, ns.T, ns.nt)
    mesh, cfg = create_mesh([ns.s_max, ns.v_max], ns.refine)
    space = SpaceSolver(mesh, dh, bsopt, is_call=ns.call, config=cfg)
    stepper = ThetaScheme(theta=ns.lam)

    values = stepper.solve(
        times,
        space,
        boundary_condition=DirichletBC(["s_min", "s_max"]),
        is_american=ns.american,
    )
    print(float((space.Vh.probes(np.array([[ns.k], [ns.theta]])) @ values[-1])[0]))
    return 0


def _write_json(path: str | Path, payload: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
