#!/usr/bin/env python3
"""Compare two planned/executed cohort manifests for matched evaluation.

Body profiles, controller revisions, action mappings and model hashes are
allowed to differ.  The task protocol, budget, seed policy and information
privilege must agree before a cross-body matched claim can be promoted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"manifest must be an object: {path}")
    return value


def audit(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    allowed_body_differences = ["body_id", "body_profile", "controller_key", "controller_revision"]
    required_equal = [
        ("task_id", "task protocol"),
        ("task_version", "task protocol version"),
        ("horizon_s", "horizon"),
        ("seeds", "seed set"),
        ("seed_policy_id", "seed policy"),
        ("seed_policy_sha256", "seed policy digest"),
        ("privilege_profile", "information privilege"),
    ]
    for field, label in required_equal:
        if left.get(field) != right.get(field):
            errors.append(f"{label} differs: left={left.get(field)!r}, right={right.get(field)!r}")
    left_levels = set(left.get("levels") or [])
    right_levels = set(right.get("levels") or [])
    shared_levels = sorted(left_levels & right_levels)
    if not shared_levels:
        errors.append("level sets have no common evaluation level")
    elif left_levels != right_levels:
        warnings.append(
            f"level sets differ; a matched claim must be scoped to the intersection {shared_levels}"
        )
    for name, manifest in (("left", left), ("right", right)):
        if manifest.get("status") not in {"planned", "executed"}:
            errors.append(f"{name} status is not planned or executed")
        if manifest.get("results") is not None and manifest.get("status") == "planned":
            errors.append(f"{name} planned manifest contains results")
        evidence = manifest.get("evidence")
        if not isinstance(evidence, dict) or not evidence.get("protocol_sha256"):
            errors.append(f"{name} has no protocol evidence identity")
    comparison = {
        "allowed_body_specific_fields": allowed_body_differences,
        "required_equal_fields": [field for field, _ in required_equal],
        "left": {field: left.get(field) for field in ["cohort_id", *[x[0] for x in required_equal]]},
        "right": {field: right.get(field) for field in ["cohort_id", *[x[0] for x in required_equal]]},
    }
    return {
        "schema": "openmotion.matched_cohort_audit.v1",
        "status": "passed" if not errors else "failed",
        "matched_claim": not errors,
        "errors": errors,
        "warnings": warnings,
        "shared_levels": shared_levels,
        "comparison": comparison,
        "interpretation": (
            "Protocol-level match only; body/controller differences remain explicit and "
            "must be interpreted through transfer and adapter evidence."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(_read(args.left), _read(args.right))
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
