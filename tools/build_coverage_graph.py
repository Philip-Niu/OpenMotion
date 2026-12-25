#!/usr/bin/env python3
"""Build the platform-level OpenMotion coverage graph.

The graph is a derived view over the catalog and the unified evidence index.  It
does not infer performance or compatibility from names: only explicit manifest
fields create cohort edges, and benchmark eligibility is a conservative state
check.  The output is intentionally small enough to review in a pull request and
stable enough to regenerate in a release job.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _node(kind: str, key: str, *, label: str | None = None, status: str | None = None,
          metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"id": key, "kind": kind}
    if label is not None:
        row["label"] = label
    if status is not None:
        row["status"] = status
    if metadata:
        row["metadata"] = metadata
    return row


def _catalog_nodes(root: Path) -> dict[str, list[dict[str, Any]]]:
    robots_payload = _read(root / "openmotion/catalog/robots.json")
    algorithms_payload = _read(root / "openmotion/catalog/algorithms.json")
    robots = robots_payload.get("robots", robots_payload) if isinstance(robots_payload, dict) else robots_payload
    algorithms = (algorithms_payload.get("algorithms", algorithms_payload)
                  if isinstance(algorithms_payload, dict) else algorithms_payload)
    tasks_payload = _read(root / "openmotion/catalog/task_registry_v1.json")
    tasks = tasks_payload.get("tasks", tasks_payload if isinstance(tasks_payload, list) else [])
    return {
        "algorithms": [
            _node("algorithm", row["id"], label=row.get("name"),
                  status=row.get("local_status"),
                  metadata={"family": row.get("family"), "level": row.get("level"),
                            "year": row.get("year")})
            for row in algorithms if isinstance(row, dict) and row.get("id")
        ],
        "bodies": [
            _node("body", row["id"], label=row.get("name"),
                  status=row.get("local_status", row.get("availability")),
                  metadata={"profile": row.get("body_profile")})
            for row in robots if isinstance(row, dict) and row.get("id")
        ],
        "tasks": [
            _node("task", row["task_id"], label=row.get("title", row.get("task_id")),
                  status=row.get("status"),
                  metadata={"difficulty": row.get("difficulty"),
                            "runtime_key": row.get("runtime_key")})
            for row in tasks if isinstance(row, dict) and row.get("task_id")
        ],
    }


def _cohort_edge(record: dict[str, Any]) -> dict[str, Any]:
    """Project an evidence record into a typed, auditable realization edge."""
    bodies = list(record.get("body_profiles") or record.get("robots") or [])
    algorithms = list(record.get("methods") or [])
    tasks = list(record.get("tasks") or [])
    if not tasks and record.get("terrains"):
        tasks = [f"terrain:{item}" for item in record["terrains"]]
    if not tasks and record.get("levels"):
        tasks = [f"hard_course:L{int(item):02d}" for item in record["levels"]]
    accounting = record.get("accounting") or {}
    return {
        "id": record.get("evidence_id"),
        "kind": "realizes",
        "state": record.get("state"),
        "state_reason": record.get("state_reason"),
        "source_kind": record.get("source_kind"),
        "bodies": sorted(set(str(item) for item in bodies)),
        "algorithms": sorted(set(str(item) for item in algorithms)),
        "tasks": sorted(set(str(item) for item in tasks)),
        "seeds": record.get("seeds", []),
        "seed_policy_id": record.get("seed_policy_id"),
        "seed_policy_sha256": record.get("seed_policy_sha256"),
        "accounting": accounting,
        "artifacts": {
            "manifest": record.get("manifest_path"),
            "manifest_sha256": record.get("manifest_sha256"),
            "has_preflight": bool(record.get("has_preflight")),
            "has_audit": bool(record.get("has_audit")),
            "has_summary": bool(record.get("has_summary")),
            "has_runs": bool(record.get("has_runs")),
            "has_traces": bool(record.get("has_traces")),
        },
        "benchmark_eligible": (
            record.get("state") == "benchmark"
            and bool(record.get("has_audit"))
            and bool(record.get("has_runs"))
            and bool(record.get("has_traces"))
        ),
    }


def build_graph(root: Path = ROOT) -> dict[str, Any]:
    index = _read(root / "evidence/index_v05.json")
    nodes = _catalog_nodes(root)
    records = index.get("records", [])
    cohort_nodes = []
    realizes = []
    for record in records:
        if not isinstance(record, dict):
            continue
        edge = _cohort_edge(record)
        if not edge["id"]:
            continue
        cohort_nodes.append(_node("cohort", edge["id"], status=edge["state"],
                                  metadata={"source_kind": edge["source_kind"],
                                            "state_reason": edge["state_reason"]}))
        realizes.append(edge)
    nodes["cohorts"] = cohort_nodes
    state_counts: dict[str, int] = {}
    for edge in realizes:
        state = edge.get("state") or "unknown"
        state_counts[state] = state_counts.get(state, 0) + 1
    return {
        "schema": "openmotion.coverage_graph.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "purpose": "platform coverage view; catalog presence and evidence state are kept separate",
        "source_files": [
            "openmotion/catalog/robots.json",
            "openmotion/catalog/algorithms.json",
            "openmotion/catalog/task_registry_v1.json",
            "evidence/index_v05.json",
        ],
        "nodes": nodes,
        "edges": {"realizes": realizes},
        "summary": {
            "catalog_bodies": len(nodes["bodies"]),
            "catalog_algorithms": len(nodes["algorithms"]),
            "catalog_tasks": len(nodes["tasks"]),
            "evidence_cohorts": len(realizes),
            "cohorts_by_state": dict(sorted(state_counts.items())),
            "benchmark_eligible_cohorts": sum(1 for row in realizes if row["benchmark_eligible"]),
            "accounting_note": "Counts are projected from explicit catalog/index fields; no rates or compatibility are inferred.",
        },
        "audit_rules": [
            "catalog_only is not executable evidence",
            "curated_only and training_telemetry never enter benchmark denominators",
            "benchmark_eligible requires benchmark state plus audit, runs and traces",
            "missing body/algorithm/task links remain visible as empty edge lists",
            "all success claims must be expanded to a cohort manifest and run records",
        ],
    }


def render_markdown(graph: dict[str, Any]) -> str:
    summary = graph["summary"]
    lines = [
        "# OpenMotion coverage graph",
        "",
        "> Derived from the catalog and `evidence/index_v05.json`; this is a coverage view, not a leaderboard.",
        "",
        f"Generated: `{graph['generated_utc']}`",
        "",
        "## Inventory",
        "",
        f"- bodies: **{summary['catalog_bodies']}**",
        f"- algorithms: **{summary['catalog_algorithms']}**",
        f"- tasks: **{summary['catalog_tasks']}**",
        f"- evidence cohorts: **{summary['evidence_cohorts']}**",
        f"- benchmark-eligible cohorts: **{summary['benchmark_eligible_cohorts']}**",
        "",
        "## Cohort realization edges",
        "",
        "| Cohort | State | Bodies | Algorithms | Tasks | Benchmark eligible |",
        "|---|---|---|---|---|---|",
    ]
    for row in graph["edges"]["realizes"]:
        def join(values: list[str]) -> str:
            return ", ".join(values) if values else "—"
        lines.append(
            f"| `{row['id']}` | `{row['state']}` | {join(row['bodies'])} | "
            f"{join(row['algorithms'])} | {join(row['tasks'])} | "
            f"{'yes' if row['benchmark_eligible'] else 'no'} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "A catalog node records that a body, algorithm or task is known to the project. "
        "A realization edge records that an explicit evidence record links some of these "
        "nodes. Empty links and non-benchmark states are retained so that coverage gaps "
        "remain actionable.",
        "",
        "The graph is regenerated with `openmotion coverage --execute`; its JSON is the "
        "machine-readable source for future matrix, report and web views.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    graph = build_graph(args.root)
    json_path = args.json_output or args.root / "evidence/coverage_graph_v1.json"
    md_path = args.markdown_output or args.root / "docs/coverage_graph_v1.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(graph), encoding="utf-8")
    print(f"json: {json_path}")
    print(f"markdown: {md_path}")
    print(json.dumps(graph["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
