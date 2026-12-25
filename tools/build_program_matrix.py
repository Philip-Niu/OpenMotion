#!/usr/bin/env python3
"""Build the project-wide OpenMotion matrix from canonical registries.

This is a release view, not a benchmark evaluator.  It joins the program
contract, catalog, runtime registry, protocol registry, evidence index and
coverage graph without pooling scores or inferring compatibility.  The 10x10
showcase is retained as a named projection rather than used as the matrix
source.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read(root: Path, relative: str) -> Any:
    return json.loads((root / relative).read_text(encoding="utf-8"))


def _rows(payload: Any, key: str) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get(key), list):
        return payload[key]
    return payload if isinstance(payload, list) else []


def build(root: Path) -> dict[str, Any]:
    contract = _read(root, "openmotion/catalog/program_contract_v1.json")
    robots = _read(root, "openmotion/catalog/robots.json")
    algorithms = _read(root, "openmotion/catalog/algorithms.json")
    tasks = _read(root, "openmotion/catalog/task_registry_v1.json")
    domains = _read(root, "openmotion/catalog/motion_domains_v1.json")
    runtime = _read(root, "openmotion/catalog/runtime_support.json")
    index = _read(root, "evidence/index_v05.json")
    graph = _read(root, "evidence/coverage_graph_v1.json")
    clean_install = _read(root, "evidence/clean_install_smoke_v04.json")

    robot_rows = _rows(robots, "robots")
    algorithm_rows = _rows(algorithms, "algorithms")
    task_rows = _rows(tasks, "tasks")
    domain_rows = _rows(domains, "domains")
    runtime_counts = runtime.get("counts", {}) if isinstance(runtime, dict) else {}
    evidence_summary = index.get("summary", {})
    graph_summary = graph.get("summary", {})

    # Keep one compact realization row per evidence edge.  Accounting is copied
    # from the source graph and never combined across edges.
    realization_rows = []
    for edge in graph.get("edges", {}).get("realizes", []):
        realization_rows.append({
            "id": edge.get("id"),
            "state": edge.get("state"),
            "state_reason": edge.get("state_reason"),
            "source_kind": edge.get("source_kind"),
            "bodies": edge.get("bodies", []),
            "algorithms": edge.get("algorithms", []),
            "tasks": edge.get("tasks", []),
            "seeds": edge.get("seeds", []),
            "seed_policy_id": edge.get("seed_policy_id"),
            "accounting": edge.get("accounting", {}),
            "artifacts": edge.get("artifacts", {}),
            "benchmark_eligible": edge.get("benchmark_eligible", False),
        })

    counts = {
        "robot_profiles": len(robot_rows),
        "algorithm_records": len(algorithm_rows),
        "task_specifications": len(task_rows),
        "motion_domains": len(domain_rows),
        "registered_controller_factories": runtime_counts.get("registered_runtime_factories", 0),
        "trainable_body_profiles": contract.get("current_snapshot", {}).get("trainable_body_profiles", 0),
        "seed_policies": contract.get("current_snapshot", {}).get("seed_policies", 0),
        "evidence_cohorts": evidence_summary.get("manifest_count", 0),
        "benchmark_eligible_cohorts": graph_summary.get("benchmark_eligible_cohorts", 0),
    }
    return {
        "schema": "openmotion.program_matrix.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "Project-wide release view; catalog, runtime, protocol and evidence states remain separate.",
        "benchmark_claim": False,
        "coordinate_system": contract.get("coordinate_system", []),
        "showcase_projection": contract.get("showcase_projection", {}),
        "counts": counts,
        "surfaces": [
            {"id": row.get("id"), "question": row.get("question"), "output": row.get("output")}
            for row in contract.get("surfaces", [])
        ],
        "domain_states": contract.get("domains", []),
        "views": {
            "catalog": {
                "bodies": [row.get("id") for row in robot_rows],
                "algorithms": [row.get("id") for row in algorithm_rows],
                "tasks": [row.get("id") for row in task_rows],
            },
            "runtime": {
                "registered_controller_factories": runtime_counts.get("registered_runtime_factories", 0),
                "benchmark_reference_families": runtime_counts.get("benchmark_reference_families", 0),
                "executed_pretrained_instances": runtime_counts.get("executed_pretrained_instances", 0),
                "executed_artifacts": runtime_counts.get("executed_artifacts", 0),
            },
            "protocol": {
                "task_registry_schema": tasks.get("schema") if isinstance(tasks, dict) else None,
                "task_count": len(task_rows),
                "domain_count": len(domain_rows),
            },
            "evidence": {
                "index_id": index.get("index_id"),
                "summary": evidence_summary,
                "realizations": realization_rows,
            },
            "coverage": graph_summary,
            "release": {
                "clean_install_smoke": {
                    "status": clean_install.get("status"),
                    "wheel_sha256": clean_install.get("wheel", {}).get("sha256"),
                },
                "release_gates": contract.get("release_gates", []),
            },
        },
        "source_files": [
            "openmotion/catalog/program_contract_v1.json",
            "openmotion/catalog/robots.json",
            "openmotion/catalog/algorithms.json",
            "openmotion/catalog/task_registry_v1.json",
            "openmotion/catalog/motion_domains_v1.json",
            "openmotion/catalog/runtime_support.json",
            "evidence/index_v05.json",
            "evidence/coverage_graph_v1.json",
            "evidence/clean_install_smoke_v04.json",
        ],
    }


def render(matrix: dict[str, Any]) -> str:
    counts = matrix["counts"]
    lines = [
        "# OpenMotion programme matrix",
        "",
        f"Generated {matrix['generated_utc']} by `tools/build_program_matrix.py`.",
        "",
        "> This is a project-wide release view. The 10×10 page is a curated projection; no score is pooled across bodies, tasks, budgets or evidence states.",
        "",
        "## Coordinate system",
        "",
        "`" + " × ".join(matrix["coordinate_system"]) + "`",
        "",
        "## Current counts",
        "",
        "| Surface | Count |",
        "| --- | ---: |",
    ]
    labels = [
        ("Robot profiles", "robot_profiles"),
        ("Algorithm records", "algorithm_records"),
        ("Task specifications", "task_specifications"),
        ("Motion domains", "motion_domains"),
        ("Registered controller factories", "registered_controller_factories"),
        ("Trainable body profiles", "trainable_body_profiles"),
        ("Evidence cohorts", "evidence_cohorts"),
        ("Benchmark-eligible cohorts", "benchmark_eligible_cohorts"),
    ]
    lines.extend(f"| {label} | {counts[key]} |" for label, key in labels)
    lines += ["", "## Domain states", "", "| Domain | State |", "| --- | --- |"]
    lines.extend(f"| `{row['id']}` | {row['state']} |" for row in matrix["domain_states"])
    lines += ["", "## Evidence realizations", "", "| Evidence ID | State | Bodies | Algorithms | Tasks | Benchmark eligible |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in matrix["views"]["evidence"]["realizations"]:
        lines.append(f"| `{row['id']}` | {row['state']} | {len(row['bodies'])} | {len(row['algorithms'])} | {len(row['tasks'])} | {'yes' if row['benchmark_eligible'] else 'no'} |")
    lines += ["", "## Release boundary", "", "- Clean-install smoke: **" + str(matrix["views"]["release"]["clean_install_smoke"]["status"]) + "**.", "- `benchmark_claim`: **false** in this snapshot.", "- A realization row is evidence metadata; it is not a pooled leaderboard score.", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / "evidence" / "program_matrix_v1.json"
    markdown = args.markdown or root / "docs" / "program_matrix_v1.md"
    matrix = build(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown.write_text(render(matrix), encoding="utf-8")
    print(json.dumps({"schema": matrix["schema"], "output": str(output), "markdown": str(markdown), "benchmark_claim": False, "realizations": len(matrix["views"]["evidence"]["realizations"])}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
