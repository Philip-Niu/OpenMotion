#!/usr/bin/env python3
"""Audit the platform surface without starting a simulator.

This is a structural release check, not a benchmark evaluator.  It verifies
that the broad OpenMotion coordinate system has synchronized catalog, protocol,
seed-policy, evidence-index and coverage-graph views, while keeping catalog
presence separate from measured success.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root: Path) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    input_status: dict[str, str] = {}
    def read_input(path: Path) -> Any:
        relative = path.relative_to(root).as_posix()
        try:
            value = _read(path)
        except FileNotFoundError:
            input_status[relative] = "missing"
            errors.append(f"required audit input missing: {relative}")
            return {}
        except (OSError, json.JSONDecodeError) as exc:
            input_status[relative] = "unavailable"
            errors.append(f"cannot read audit input {relative}: {type(exc).__name__}")
            return {}
        input_status[relative] = "available"
        return value
    robots = read_input(root / "openmotion/catalog/robots.json")
    algorithms = read_input(root / "openmotion/catalog/algorithms.json")
    tasks = read_input(root / "openmotion/catalog/task_registry_v1.json")
    domains = read_input(root / "openmotion/catalog/motion_domains_v1.json")
    seed_policies = read_input(root / "openmotion/catalog/seed_policy_v1.json")
    index = read_input(root / "evidence/index_v05.json")
    graph = read_input(root / "evidence/coverage_graph_v1.json")
    inventory = read_input(root / "openmotion/catalog/program_inventory_20261003.json")
    program_contract = read_input(root / "openmotion/catalog/program_contract_v1.json")
    clean_install = read_input(root / "evidence/clean_install_smoke_v04.json")
    prereg_dir = root / "evidence/preregistration"

    robot_rows = robots.get("robots", robots) if isinstance(robots, dict) else robots
    algorithm_rows = algorithms.get("algorithms", algorithms) if isinstance(algorithms, dict) else algorithms
    task_rows = tasks.get("tasks", tasks) if isinstance(tasks, dict) else tasks
    domain_rows = domains.get("domains", [])
    policy_rows = seed_policies.get("policies", [])
    counts = {
        "bodies": len(robot_rows) if isinstance(robot_rows, list) else 0,
        "algorithms": len(algorithm_rows) if isinstance(algorithm_rows, list) else 0,
        "tasks": len(task_rows) if isinstance(task_rows, list) else 0,
        "domains": len(domain_rows) if isinstance(domain_rows, list) else 0,
        "seed_policies": len(policy_rows) if isinstance(policy_rows, list) else 0,
        "evidence_cohorts": int(index.get("summary", {}).get("manifest_count", -1)),
        "current_preregistrations": len(list(prereg_dir.glob("*_stochastic_v05.json")))
        if prereg_dir.is_dir() else 0,
    }
    if any(value <= 0 for value in counts.values()):
        errors.append("every platform axis must contain at least one registered record")
    if program_contract.get("schema") != "openmotion.program_contract.v1":
        errors.append("program contract schema is missing or unexpected")
    if program_contract.get("showcase_projection", {}).get("is_project_boundary") is not False:
        errors.append("showcase projection must remain explicitly outside the project boundary")
    contract_snapshot = program_contract.get("current_snapshot", {})
    snapshot_mapping = {
        "bodies": "robot_profiles",
        "algorithms": "algorithm_records",
        "tasks": "task_specifications",
        "domains": "motion_domains",
        "seed_policies": "seed_policies",
    }
    for count_key, contract_key in snapshot_mapping.items():
        if contract_snapshot.get(contract_key) != counts[count_key]:
            errors.append(f"program contract snapshot disagrees with {count_key} catalog count")
    if contract_snapshot.get("evidence_cohorts") != counts["evidence_cohorts"]:
        errors.append("program contract snapshot disagrees with evidence cohort count")
    if contract_snapshot.get("benchmark_eligible_cohorts") != graph.get("summary", {}).get("benchmark_eligible_cohorts"):
        errors.append("program contract snapshot disagrees with benchmark-eligible cohort count")
    if contract_snapshot.get("benchmark_claim") is not False:
        errors.append("program contract must not make a benchmark claim in the current preview")
    if clean_install.get("schema") != "openmotion.clean_install_smoke.v1":
        errors.append("clean-install smoke evidence schema is missing or unexpected")
    if clean_install.get("status") != "passed":
        errors.append("clean-install smoke evidence must pass before the release view is published")
    if domains.get("schema") != "openmotion.motion_domains.v1":
        errors.append("motion domain registry schema is missing or unexpected")
    if seed_policies.get("schema") != "openmotion.seed_policy.v1":
        errors.append("seed policy registry schema is missing or unexpected")
    if index.get("summary", {}).get("manifest_count") != graph.get("summary", {}).get("evidence_cohorts"):
        errors.append("evidence index and coverage graph cohort counts disagree")
    if graph.get("summary", {}).get("catalog_bodies") != counts["bodies"]:
        errors.append("coverage graph body count disagrees with catalog")
    if graph.get("summary", {}).get("catalog_algorithms") != counts["algorithms"]:
        errors.append("coverage graph algorithm count disagrees with catalog")
    if graph.get("summary", {}).get("catalog_tasks") != counts["tasks"]:
        errors.append("coverage graph task count disagrees with catalog")
    if graph.get("summary", {}).get("benchmark_eligible_cohorts", 0) > 0:
        warnings.append("benchmark-eligible cohorts exist; inspect their matched protocol before release")
    if not any(row.get("id") == "deterministic_reset_v1" and row.get("status") == "frozen"
               for row in policy_rows if isinstance(row, dict)):
        errors.append("frozen deterministic_reset_v1 policy is required")
    if not any(row.get("id") == "stochastic_reset_v1" and row.get("status") == "planned"
               for row in policy_rows if isinstance(row, dict)):
        warnings.append("planned stochastic_reset_v1 policy is absent; future benchmark track needs one")

    # Current preregistration objects are planning artifacts.  Validate their
    # identities here, but never treat them as evidence cohorts or results.
    try:
        from openmotion.bench.cohort_contract import audit_cohort_manifest
        current_preregs = sorted(prereg_dir.glob("*_stochastic_v05.json"))
        for path in current_preregs:
            report = audit_cohort_manifest(_read(path))
            if report["status"] != "passed":
                errors.append(f"preregistration failed contract audit: {path.name}")
            if _read(path).get("results") is not None:
                errors.append(f"preregistration must not contain results: {path.name}")
    except (ImportError, OSError, json.JSONDecodeError) as exc:
        errors.append(f"cannot audit current preregistrations: {type(exc).__name__}")

    next_gates = inventory.get("next_platform_gates", []) if isinstance(inventory, dict) else []
    return {
        "schema": "openmotion.platform_surface_audit.v1",
        "status": "unavailable" if any(v != "available" for v in input_status.values()) else ("passed" if not errors else "failed"),
        "input_status": input_status,
        "benchmark_claim": False,
        "counts": counts,
        "program_contract": {
            "schema": program_contract.get("schema"),
            "coordinate_system": program_contract.get("coordinate_system", []),
            "surfaces": [row.get("id") for row in program_contract.get("surfaces", [])],
            "domains": program_contract.get("domains", []),
            "showcase_projection": program_contract.get("showcase_projection", {}),
            "gate_status": program_contract.get("gate_status", {}),
        },
        "clean_install_smoke": {
            "schema": clean_install.get("schema"),
            "status": clean_install.get("status", input_status.get("evidence/clean_install_smoke_v04.json", "unavailable")),
            "wheel_sha256": clean_install.get("wheel", {}).get("sha256"),
        },
        "coverage": graph.get("summary", {}),
        "next_gates": next_gates,
        "errors": errors,
        "warnings": warnings,
        "interpretation": "Structural synchronization only; catalog and evidence states do not imply success.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
