"""Executable architecture gates for the FEM package namespace.

These checks keep the issue #44 packaging migration honest: the project now uses
``src/finite_element_options`` as a real package namespace while ``src`` remains
only the source-layout container.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.architecture

ROOT = Path(__file__).resolve().parents[2]
SRC_LAYOUT_ROOT = ROOT / "src"
PACKAGE_ROOT = SRC_LAYOUT_ROOT / "finite_element_options"
PACKAGE = "finite_element_options"
ARCHITECTURE_DOC = ROOT / "docs" / "ARCHITECTURE.md"
ARCHITECTURE_YAML = ROOT / "docs" / "ARCHITECTURE.yaml"
MODULE_OWNERSHIP_DOC = ROOT / "docs" / "MODULE_OWNERSHIP.md"
ARCHITECTURE_CONTRACT = ROOT / "docs" / "architecture_contract.toml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

PACKAGE_ROOT_ENTRIES = {
    "__init__.py",
    "cli.py",
    "contracts",
    "core",
    "data_utils.py",
    "estimation",
    "examples",
    "integrations",
    "plots.py",
    "problems",
    "sidebar.py",
    "space",
    "time_integration",
    "transform.py",
    "ui_config.py",
    "validation",
}

FEM_CORE_PACKAGES_AND_MODULES = {
    "contracts",
    "core",
    "problems",
    "space",
    "time_integration",
    "transform.py",
    "validation",
}

OUTER_LAYER_PACKAGES_AND_MODULES = {
    "cli.py",
    "data_utils.py",
    "estimation",
    "examples",
    "integrations",
    "plots.py",
    "sidebar.py",
    "ui_config.py",
}

REQUIRED_ARCHITECTURE_PHRASES = {
    "Target package topology",
    "Dependency direction",
    "Architecture tests enforce these rules",
    "Optional capability, optional dependency",
    "No module imports the distribution as `src`",
    "Compatibility and deprecation policy",
    "Module ownership",
    "Architecture fitness gates",
    "haircut-engine",
    "executable FEM adapter evidence",
    "finite_element_options",
}


def test_architecture_contract_file_is_executable_source_of_truth() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/check_architecture_contract.py"],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _load_architecture_contract() -> dict[str, object]:
    return tomllib.loads(ARCHITECTURE_CONTRACT.read_text(encoding="utf-8"))


def _actual_package_root_entries() -> set[str]:
    return {
        path.name
        for path in PACKAGE_ROOT.iterdir()
        if (path.is_file() and path.suffix == ".py")
        or (
            path.is_dir() and not path.name.startswith("__") and any(path.rglob("*.py"))
        )
    }


def _module_ownership_entries() -> dict[str, dict[str, object]]:
    contract = _load_architecture_contract()
    entries = contract.get("module_ownership", [])
    assert isinstance(entries, list), "[[module_ownership]] must be an array."
    return {str(entry["path"]): entry for entry in entries if isinstance(entry, dict)}


def test_architecture_document_exists_and_covers_required_transition_rules() -> None:
    assert ARCHITECTURE_DOC.is_file(), (
        "docs/ARCHITECTURE.md is the architecture source of truth."
    )
    text = ARCHITECTURE_DOC.read_text(encoding="utf-8")
    missing = sorted(
        phrase for phrase in REQUIRED_ARCHITECTURE_PHRASES if phrase not in text
    )
    assert not missing, (
        "docs/ARCHITECTURE.md is missing required package-transition language: "
        + ", ".join(missing)
    )


def test_architecture_yaml_limits_and_exceptions_are_enforced() -> None:
    architecture = json.loads(ARCHITECTURE_YAML.read_text(encoding="utf-8"))
    assert architecture["repository"]["name"] == "finite_element_options"
    assert architecture["limits"] == {
        "max_immediate_runtime_entries": 10,
        "max_python_module_lines": 500,
        "measurement": (
            "physical UTF-8 lines; immediate runtime .py files excluding "
            "__init__.py plus runtime package directories"
        ),
    }
    assert (
        "haircut.solver_backends:finite_element_options"
        in (architecture["interfaces"]["ai"]["declared_entrypoints"])
    )
    exceptions = {
        (entry["rule"], entry["path"]): entry for entry in architecture["exceptions"]
    }
    backend_exception = exceptions[
        (
            "python_module_max_lines",
            "src/finite_element_options/contracts/backend_capabilities.py",
        )
    ]
    assert backend_exception["accepted_ceiling"] == 638
    for entry in exceptions.values():
        assert (
            isinstance(entry["accepted_ceiling"], int) and entry["accepted_ceiling"] > 0
        )
        for field in ("owner", "reason", "risk", "refactoring_trigger"):
            assert isinstance(entry[field], str) and entry[field]


def test_source_layout_exports_only_finite_element_options_package() -> None:
    assert not (SRC_LAYOUT_ROOT / "__init__.py").exists(), (
        "The source-layout container must not itself be importable as package `src`."
    )
    assert PACKAGE_ROOT.is_dir(), (
        "The real package root must be src/finite_element_options."
    )
    actual = _actual_package_root_entries()
    unexpected = actual - PACKAGE_ROOT_ENTRIES
    missing = PACKAGE_ROOT_ENTRIES - actual
    assert not unexpected, (
        "New package-root modules/packages must update docs/architecture_contract.toml "
        f"in the same PR. Unexpected entries: {sorted(unexpected)}"
    )
    assert not missing, (
        "Removed package-root modules/packages must shrink docs/architecture_contract.toml "
        f"in the same PR. Missing entries: {sorted(missing)}"
    )


def test_module_ownership_contract_covers_every_package_root_entry() -> None:
    entries = _module_ownership_entries()
    actual = _actual_package_root_entries()
    assert set(entries) == actual, (
        "docs/architecture_contract.toml [[module_ownership]] must classify every current "
        f"package-root entry exactly once. Missing={sorted(actual - set(entries))}; "
        f"stale={sorted(set(entries) - actual)}"
    )
    allowed_layers = {
        "app",
        "cli",
        "compatibility",
        "core",
        "example",
        "optional",
        "validation",
    }
    for entry_path, entry in entries.items():
        assert entry.get("layer") in allowed_layers, (
            f"Unknown module layer for {entry_path}: {entry}"
        )
        for key in ("owner", "treatment", "public_surface"):
            assert isinstance(entry.get(key), str) and entry[key], (
                f"{entry_path} must declare non-empty module ownership {key}."
            )
        if entry.get("layer") in {"app", "optional"}:
            assert entry.get("extra"), (
                f"{entry_path} optional/app layer must name an extra."
            )
        if entry.get("layer") == "compatibility":
            assert entry.get("extra"), (
                f"{entry_path} compatibility layer must name an extra."
            )
            assert entry.get("removal_target"), (
                f"{entry_path} compatibility layer must name a removal target."
            )
            assert entry.get("warning"), (
                f"{entry_path} compatibility layer must name a warning."
            )
            assert entry.get("migration_example"), (
                f"{entry_path} compatibility layer must include a migration example."
            )
            assert entry.get("removal_version"), (
                f"{entry_path} compatibility layer must name a removal version."
            )
            assert entry.get("removal_date"), (
                f"{entry_path} compatibility layer must name a removal date."
            )


def test_module_ownership_doc_matches_executable_contract() -> None:
    assert MODULE_OWNERSHIP_DOC.is_file(), (
        "docs/MODULE_OWNERSHIP.md owns #50's reviewed inventory."
    )
    text = MODULE_OWNERSHIP_DOC.read_text(encoding="utf-8")
    for entry_path, entry in _module_ownership_entries().items():
        documented = f"`{entry_path}`" in text or f"`{entry_path}/`" in text
        assert documented, f"docs/MODULE_OWNERSHIP.md must document {entry_path}."
        assert str(entry["layer"]) in text, (
            f"docs/MODULE_OWNERSHIP.md must document {entry_path}'s layer."
        )


def test_examples_are_consolidated_into_installed_package_tree() -> None:
    root_examples = ROOT / "examples"
    if root_examples.exists():
        assert not any(root_examples.rglob("*.py")), (
            "Executable examples must live under finite_element_options.examples, "
            "not a duplicate repository-root examples tree."
        )
    installed_examples = PACKAGE_ROOT / "examples"
    for module in ("basic_usage.py", "adaptive_mesh_refinement.py", "streamlit_app.py"):
        assert (installed_examples / module).is_file(), (
            f"{module} must live in the installed package example tree."
        )


def test_package_root_entries_are_classified_as_core_or_outer_layer() -> None:
    classified = (
        FEM_CORE_PACKAGES_AND_MODULES
        | OUTER_LAYER_PACKAGES_AND_MODULES
        | {"__init__.py"}
    )
    duplicated = FEM_CORE_PACKAGES_AND_MODULES & OUTER_LAYER_PACKAGES_AND_MODULES
    unclassified = PACKAGE_ROOT_ENTRIES - classified
    stale_classifications = classified - PACKAGE_ROOT_ENTRIES
    assert not duplicated, (
        "Entries cannot be both FEM core and outer-layer modules: "
        + repr(sorted(duplicated))
    )
    assert not unclassified, (
        "Every package root must be classified before it is accepted: "
        + repr(sorted(unclassified))
    )
    assert not stale_classifications, (
        "Removed roots must also be removed from layer classifications: "
        + repr(sorted(stale_classifications))
    )


def test_solver_protocols_do_not_depend_on_signature_introspection() -> None:
    forbidden_fragments = {
        "__code__": "callable bytecode details",
        "co_varnames": "callable local variable names",
        "inspect.signature": "argument-name introspection",
    }
    violations: dict[str, list[str]] = {}
    for relative in (
        "space/solver.py",
        "time_integration/stepper.py",
    ):
        text = (PACKAGE_ROOT / relative).read_text(encoding="utf-8")
        hits = [
            label for fragment, label in forbidden_fragments.items() if fragment in text
        ]
        if hits:
            violations[f"src/{PACKAGE}/{relative}"] = hits

    assert not violations, (
        "Solver protocols must use explicit typed contracts instead of introspection: "
        + repr(violations)
    )


def test_ci_exposes_architecture_and_packaging_gates() -> None:
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "tests/architecture" in workflow, "CI must run the architecture gate."
    assert "tests/test_packaging_contract.py" in workflow, (
        "CI must run packaging import gates."
    )
