#!/usr/bin/env python3
"""Build the machine-readable OpenMotion evidence index.

The index is deliberately conservative: a legacy manifest role such as
``production`` does not become a benchmark result unless the manifest already
contains the canonical ``state`` field.  Counts are copied from explicit
manifest, summary, or audit fields; no success rate or completion count is
derived from directory contents.

Usage:
    python tools/build_evidence_index.py
    python tools/build_evidence_index.py --root /path/to/OpenMotion \
        --output evidence/index_v05.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


CANONICAL_STATES = {
    "benchmark",
    "smoke",
    "curated_only",
    "training_telemetry",
    "pending_verification",
    "blocked",
}


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def unique_strings(value: Any) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    result: list[str] = []
    for item in values:
        if item is None:
            continue
        text = str(item)
        if text not in result:
            result.append(text)
    return result


def unique_values(value: Any) -> list[Any]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    result: list[Any] = []
    for item in values:
        if item not in result:
            result.append(item)
    return result


def canonical_state(manifest: dict[str, Any]) -> tuple[str, str]:
    explicit = manifest.get("state")
    if isinstance(explicit, str) and explicit in CANONICAL_STATES:
        return explicit, "manifest.state"

    role = str(manifest.get("role", "")).strip().lower()
    role_map = {
        "smoke": ("smoke", "legacy role smoke"),
        "diagnostic": ("smoke", "legacy role diagnostic"),
        "curated_only": ("curated_only", "legacy role curated_only"),
        "showcase_diagnostic": ("curated_only", "legacy role showcase_diagnostic"),
        "training_telemetry": ("training_telemetry", "legacy role training_telemetry"),
        "blocked": ("blocked", "legacy role blocked"),
    }
    if role in role_map:
        return role_map[role]

    # ``production``, ``hard_course_candidate`` and ``protocol_cohort`` are
    # historical labels.  They can carry useful audit files but do not state
    # the canonical benchmark contract by themselves.
    if role == "benchmark":
        return "benchmark", "manifest.role=benchmark"
    if role in {"production", "hard_course_candidate", "protocol_cohort"}:
        return "pending_verification", f"legacy role {role}; canonical state not declared"
    return "pending_verification", "no canonical state declared"


def direct_count_fields(obj: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Copy only explicit scalar accounting fields, never derive values."""
    fields: dict[str, Any] = {}
    for key in ("requested", "completed", "success", "errors", "records", "verified_records", "expected_records"):
        value = obj.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fields[f"{prefix}{key}"] = value
    states = obj.get("states")
    if isinstance(states, dict):
        fields[f"{prefix}states"] = {
            str(k): v for k, v in states.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    return fields


def find_nearest(path: Path, stop: Path, patterns: Iterable[str]) -> Path | None:
    current = path.parent
    while True:
        candidates: list[Path] = []
        for pattern in patterns:
            candidates.extend(sorted(current.glob(pattern)))
        if candidates:
            return candidates[0]
        if current == stop or current.parent == current:
            return None
        current = current.parent


def manifest_record(root: Path, manifest_path: Path) -> dict[str, Any]:
    manifest = read_json(manifest_path) or {}
    relative_manifest = manifest_path.relative_to(root).as_posix()
    evidence_dir = manifest_path.parent.relative_to(root).as_posix()
    source_kind = relative_manifest.split("/", 1)[0]
    state, state_reason = canonical_state(manifest)

    audit_path = find_nearest(manifest_path, root / source_kind, ("audit.json", "*audit*.json"))
    summary_path = find_nearest(
        manifest_path,
        root / source_kind,
        ("summary.json", "evaluation_summary.json"),
    )
    audit = read_json(audit_path) if audit_path else None
    summary = read_json(summary_path) if summary_path else None
    audit_dataset = None
    if audit is not None and isinstance(audit.get("datasets"), list):
        leaf = manifest_path.parent.name
        audit_dataset = next(
            (item for item in audit["datasets"] if isinstance(item, dict) and item.get("id") == leaf),
            None,
        )

    # Preserve explicitly declared accounting only.  ``records`` in an audit
    # is intentionally namespaced; it is not silently promoted to completed.
    accounting: dict[str, Any] = {}
    accounting.update(direct_count_fields(manifest))
    if summary is not None:
        accounting.update(direct_count_fields(summary, "summary_"))
    if audit is not None:
        accounting.update(direct_count_fields(audit, "audit_"))
    if audit_dataset is not None:
        accounting.update(direct_count_fields(audit_dataset, "audit_dataset_"))

    robots = unique_strings(manifest.get("robots"))
    body_profiles = unique_strings(manifest.get("body_profile"))
    body_profiles.extend(x for x in unique_strings(manifest.get("body")) if x not in body_profiles)
    methods = unique_strings(manifest.get("methods"))
    methods.extend(x for x in unique_strings(manifest.get("controller")) if x not in methods)
    tasks = unique_strings(manifest.get("tasks"))
    tasks.extend(x for x in unique_strings(manifest.get("task")) if x not in tasks)
    terrains = unique_strings(manifest.get("terrains"))
    levels = unique_values(manifest.get("levels"))
    seeds = unique_values(manifest.get("seeds"))
    if "seed" in manifest and manifest.get("seed") not in seeds:
        seeds.append(manifest.get("seed"))

    seed_policy = manifest.get("seed_policy_id")
    seed_policy_sha256 = manifest.get("seed_policy_sha256")

    source_hashes = manifest.get("source_sha256")
    hash_fields: dict[str, Any] = {}
    for key in ("preflight_sha256", "policy_sha256", "model_sha256", "model_path", "policy_model_sha256", "policy_model_path"):
        if key in manifest:
            hash_fields[key] = manifest[key]
    if isinstance(source_hashes, dict):
        hash_fields["source_sha256"] = source_hashes

    record: dict[str, Any] = {
        "evidence_id": evidence_dir,
        "manifest_path": relative_manifest,
        "source_kind": source_kind,
        "manifest_sha256": sha256_file(manifest_path),
        "schema": manifest.get("schema", manifest.get("schema_version")),
        "role": manifest.get("role"),
        "legacy_role": manifest.get("role"),
        "state": state,
        "state_reason": state_reason,
        "created_utc": manifest.get("created_utc", manifest.get("derived_utc")),
        "robots": robots,
        "body_profiles": body_profiles,
        "methods": methods,
        "tasks": tasks,
        "terrains": terrains,
        "levels": levels,
        "seeds": seeds,
        "seed_policy_id": seed_policy,
        "seed_policy_sha256": seed_policy_sha256,
        "accounting": accounting,
        "has_preflight": (manifest_path.parent / "preflight.json").exists(),
        "has_audit": audit_path is not None,
        "has_summary": summary_path is not None,
        "has_runs": (manifest_path.parent / "runs").exists() or (manifest_path.parent / "runs.jsonl").exists(),
        "has_traces": (manifest_path.parent / "traces").exists(),
        "hash_fields": hash_fields,
    }
    if audit_path:
        record["audit_path"] = audit_path.relative_to(root).as_posix()
    if summary_path:
        record["summary_path"] = summary_path.relative_to(root).as_posix()
    if audit_dataset is not None:
        record["audit_dataset_id"] = audit_dataset.get("id")
    for key in ("protocol", "protocol_config", "claim_boundary", "comparison", "success"):
        if key in manifest:
            value = manifest[key]
            if key == "success" and not isinstance(value, str):
                continue
            record[key] = value
    return record


def build_index(root: Path) -> dict[str, Any]:
    enum_path = root / "openmotion" / "catalog" / "state_enums.json"
    manifests = sorted(
        path
        for base in (root / "outputs", root / "evidence")
        if base.exists()
        for path in base.rglob("manifest.json")
    )
    records = [manifest_record(root, path) for path in manifests]
    states = {state: 0 for state in sorted(CANONICAL_STATES)}
    by_source: dict[str, int] = {}
    for record in records:
        states[record["state"]] += 1
        by_source[record["source_kind"]] = by_source.get(record["source_kind"], 0) + 1

    return {
        "schema_version": 1,
        "index_id": "index_v05",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "purpose": "Provenance index for OpenMotion evidence cohorts; not a leaderboard.",
        "generated_from": ["outputs/**/manifest.json", "evidence/**/manifest.json"],
        "state_enum_path": "openmotion/catalog/state_enums.json",
        "state_enum_sha256": sha256_file(enum_path),
        "canonical_states": sorted(CANONICAL_STATES),
        "summary": {
            "manifest_count": len(records),
            "by_source_kind": by_source,
            "by_state": states,
            "accounting_note": "Counts are copied only when explicitly present in a manifest, summary, or audit; no success rates are inferred.",
        },
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or (root / "evidence" / "index_v05.json")).resolve()
    index = build_index(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output} ({len(index['records'])} manifests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
