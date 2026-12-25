"""Versioned reset-seed semantics shared by OpenMotion cohorts.

Seed labels are part of evidence provenance, but they are deliberately kept
separate from task protocol digests.  This allows the seed contract to evolve
without invalidating a frozen task definition or historical cohort.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib.resources import files
from typing import Any

__all__ = [
    "SEED_POLICY_SCHEMA",
    "seed_policy_digest",
    "seed_policy_manifest",
    "seed_policy_record",
    "get_seed_policy",
    "validate_seed_policy_binding",
]

SEED_POLICY_SCHEMA = "openmotion.seed_policy.v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _load() -> dict[str, Any]:
    path = files("openmotion.catalog").joinpath("seed_policy_v1.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SEED_POLICY_SCHEMA:
        raise ValueError("unexpected seed-policy schema")
    policies = payload.get("policies")
    if not isinstance(policies, list) or not policies:
        raise ValueError("seed-policy registry must contain policies")
    ids = [row.get("id") for row in policies]
    if any(not isinstance(item, str) or not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("seed-policy registry contains missing or duplicate ids")
    return payload


def seed_policy_record(policy: str | Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical record used for the policy digest."""
    if isinstance(policy, str):
        policy = get_seed_policy(policy)
    if not isinstance(policy, Mapping):
        raise TypeError("policy must be an id or mapping")
    return dict(policy)


def get_seed_policy(policy_id: str) -> dict[str, Any]:
    for row in _load()["policies"]:
        if row["id"] == policy_id:
            return dict(row)
    raise KeyError(f"Unknown seed policy id {policy_id!r}")


def seed_policy_digest(policy: str | Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(seed_policy_record(policy))).hexdigest()


def seed_policy_manifest() -> dict[str, Any]:
    policies = [seed_policy_record(row) for row in sorted(_load()["policies"], key=lambda x: x["id"])]
    return {
        "schema": SEED_POLICY_SCHEMA,
        "registry_sha256": hashlib.sha256(_canonical(policies)).hexdigest(),
        "policies": [dict(row, policy_sha256=seed_policy_digest(row)) for row in policies],
        "interpretation": (
            "Seed-policy identity describes reset/randomization semantics; it does not "
            "turn an executed cohort into a benchmark result."
        ),
    }


def validate_seed_policy_binding(
    policy_id: str,
    *,
    seeds: Sequence[int] | None = None,
    trace_fields: Sequence[str] | None = None,
    claim_class: str | None = None,
) -> dict[str, Any]:
    """Validate a cohort's declared seed policy without running a simulator."""
    errors: list[str] = []
    warnings: list[str] = []
    try:
        policy = get_seed_policy(policy_id)
    except KeyError as exc:
        return {"schema": SEED_POLICY_SCHEMA, "status": "failed", "policy_id": policy_id,
                "errors": [str(exc)], "warnings": []}
    supplied_seeds = list(seeds or [])
    if any(not isinstance(seed, int) or isinstance(seed, bool) for seed in supplied_seeds):
        errors.append("seeds must contain integers")
    if len(set(supplied_seeds)) != len(supplied_seeds):
        errors.append("seeds must be unique")
    fields = set(trace_fields or ())
    missing = sorted(set(policy.get("required_trace_fields", [])) - fields)
    if missing:
        errors.append(f"missing required trace fields: {missing}")
    minimum = policy.get("minimum_distinct_seeds", 1)
    if len(set(supplied_seeds)) < minimum:
        errors.append(f"policy requires at least {minimum} distinct seed(s)")
    if claim_class and claim_class != policy.get("claim_class"):
        errors.append(f"claim_class must be {policy.get('claim_class')!r} for {policy_id!r}")
    if policy.get("status") != "frozen":
        warnings.append(f"policy status is {policy.get('status')}; it is not frozen")
    if policy.get("benchmark_eligible") is False:
        warnings.append("policy is replay/provenance evidence and is not benchmark-eligible")
    return {
        "schema": SEED_POLICY_SCHEMA,
        "status": "passed" if not errors else "failed",
        "policy_id": policy_id,
        "policy_sha256": seed_policy_digest(policy),
        "mode": policy.get("mode"),
        "errors": errors,
        "warnings": warnings,
    }
