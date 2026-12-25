"""Pure validation for an OpenMotion algorithm × body × task cohort.

This module intentionally has no simulator dependency.  It is the small contract
that a clean install can use before an expensive rollout or a GPU job.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

__all__ = ["audit_cohort_manifest", "CohortManifestError"]


class CohortManifestError(ValueError):
    """Raised by callers that require a valid cohort manifest."""


def _nonempty(manifest: Mapping[str, Any], key: str, errors: list[str]) -> Any:
    value = manifest.get(key)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{key} must be a non-empty string")
        return None
    return value.strip()


def _sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _canonical_states() -> set[str]:
    path = Path(__file__).resolve().parents[1] / "catalog" / "state_enums.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {row["id"] for row in payload["states"]}


def audit_cohort_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deterministic audit report for a planned or executed cohort.

    This checks identity, accounting, hashes and the evidence state.  It does not
    claim that a checkpoint loads or that an adapter is physically compatible;
    those are separate runtime checks.
    """
    errors: list[str] = []
    if not isinstance(manifest, Mapping):
        return {"schema_version": 1, "status": "failed", "errors": ["manifest must be a mapping"]}
    if manifest.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    for key in ("cohort_id", "body_id", "body_profile", "controller_key",
                "controller_revision", "task_id", "task_version"):
        _nonempty(manifest, key, errors)

    horizon = manifest.get("horizon_s")
    if not isinstance(horizon, (int, float)) or horizon <= 0:
        errors.append("horizon_s must be a positive number")
    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(not isinstance(seed, int) for seed in seeds):
        errors.append("seeds must be a non-empty list of integers")
        seeds = []
    elif len(set(seeds)) != len(seeds):
        errors.append("seeds must be unique")

    status = manifest.get("status", "planned")
    if status not in {"planned", "executed"}:
        errors.append("status must be planned or executed")

    # Seed semantics are an additive contract.  Historical manifests may omit
    # the field and remain auditable; new cohorts should bind an explicit policy.
    seed_policy_id = manifest.get("seed_policy_id")
    seed_policy_digest = manifest.get("seed_policy_sha256")
    if seed_policy_id is not None:
        try:
            from .seed_policy import get_seed_policy, seed_policy_digest as canonical_seed_policy_digest
            policy = get_seed_policy(seed_policy_id)
        except (KeyError, TypeError, ImportError) as exc:
            errors.append(f"seed_policy_id must name a registered policy: {exc}")
            policy = None
        if policy is not None:
            expected_digest = canonical_seed_policy_digest(policy)
            if seed_policy_digest is not None and seed_policy_digest != expected_digest:
                errors.append("seed_policy_sha256 does not match the registered seed policy")
            if status == "executed" and policy.get("status") != "frozen":
                errors.append("executed cohorts cannot bind a non-frozen seed policy")
            if not isinstance(seed_policy_digest, str):
                errors.append("seed_policy_sha256 is required when seed_policy_id is declared")
    evidence_state = manifest.get("evidence_state", "pending_verification")
    if evidence_state not in _canonical_states():
        errors.append(f"evidence_state must be one of the canonical state IDs: {sorted(_canonical_states())}")
    evidence = manifest.get("evidence", {})
    if not isinstance(evidence, Mapping):
        errors.append("evidence must be a mapping")
        evidence = {}
    for key in ("protocol_sha256", "source_snapshot_sha256", "task_geometry_sha256"):
        if not _sha256(evidence.get(key)):
            errors.append(f"evidence.{key} must be a SHA-256 hex digest")

    # ``evidence.protocol_sha256`` has carried two different things in this project, and
    # conflating them makes the audit wrong in both directions:
    #
    #   * the digest of the *preregistration artifact* that froze the protocol for a cohort -
    #     what the executed G1 hard-course cohort carries, and what the deployed revision of
    #     this contract checked only for shape;
    #   * the digest of the *canonical protocol definition* for a registered task, which
    #     ``protocol_registry.protocol_digest`` computes and which a preregistration artifact
    #     does not equal (measured: the executed cohort records c3c65bf4..., the registry
    #     computes a6514e92... for the same task).
    #
    # So the manifest says which one it is carrying. A historical manifest that says nothing
    # still audits, with the check recorded as shape-only rather than silently reported as a
    # match - the weaker guarantee has to be visible or it is worse than no check.
    task_id = manifest.get("task_id")
    protocol_check: dict[str, Any] = {"source": evidence.get("protocol_source")}
    if isinstance(task_id, str):
        registered = False
        try:
            from .protocol_registry import protocol_digest
            from .task_registry import get_task
            get_task(task_id)
        except (KeyError, ImportError):
            registered = False
        else:
            registered = True
            protocol_check["registered_task"] = True
        source = evidence.get("protocol_source")
        declared = evidence.get("protocol_sha256")
        if source == "registry":
            if not registered:
                errors.append(f"evidence.protocol_source is 'registry' but {task_id!r} is not a "
                              f"registered task, so there is no canonical digest to compare")
                protocol_check["verdict"] = "unverifiable"
            elif declared == protocol_digest(task_id):
                protocol_check["verdict"] = "matches the canonical protocol digest"
            else:
                errors.append(
                    f"evidence.protocol_sha256 does not match canonical protocol {task_id!r}"
                )
                protocol_check["verdict"] = "mismatch"
        elif source == "preregistration":
            if not _sha256(declared):
                errors.append("evidence.protocol_sha256 must be a SHA-256 hex digest")
                protocol_check["verdict"] = "malformed"
            else:
                protocol_check["verdict"] = (
                    "the digest of the preregistration artifact that froze this cohort's "
                    "protocol; intentionally not equal to the canonical registry digest")
                protocol_check["preregistration"] = evidence.get("preregistration")
        elif source is None:
            protocol_check["verdict"] = ("shape-only: this manifest predates "
                                         "evidence.protocol_source, so the digest is checked "
                                         "for form and not against a registered protocol")
        else:
            errors.append("evidence.protocol_source must be 'registry' or 'preregistration'")
            protocol_check["verdict"] = "unrecognised source"

    results = manifest.get("results")
    if status == "executed":
        if not isinstance(results, Mapping):
            errors.append("executed cohorts require results accounting")
        else:
            counts = {}
            for key in ("requested", "executed", "completed", "success", "failure", "timeout", "unsupported", "errors"):
                value = results.get(key, 0)
                if not isinstance(value, int) or value < 0:
                    errors.append(f"results.{key} must be a non-negative integer")
                counts[key] = value if isinstance(value, int) else 0
            unit = results.get("unit", manifest.get("accounting_unit", "seed"))
            if unit not in {"seed", "level_trial"}:
                errors.append("results.unit must be seed or level_trial")
                expected_requested = len(seeds)
            elif unit == "seed":
                expected_requested = len(seeds)
            else:
                levels = manifest.get("levels")
                levels_per_seed = manifest.get("levels_per_seed")
                if isinstance(levels, list) and levels:
                    expected_requested = len(seeds) * len(levels)
                elif isinstance(levels_per_seed, int) and levels_per_seed > 0:
                    expected_requested = len(seeds) * levels_per_seed
                else:
                    errors.append("level_trial accounting requires non-empty levels or levels_per_seed")
                    expected_requested = len(seeds)
            if counts["requested"] != expected_requested:
                errors.append(f"results.requested must equal {expected_requested} for unit={unit}")
            if counts["executed"] > counts["requested"]:
                errors.append("results.executed exceeds results.requested")
            if counts["completed"] + counts["errors"] > counts["executed"]:
                errors.append("results.completed + results.errors exceeds results.executed")
            if counts["success"] > counts["completed"]:
                errors.append("results.success exceeds results.completed")

    normalized = {
        "schema_version": 1,
        "cohort_id": manifest.get("cohort_id"),
        "body_id": manifest.get("body_id"),
        "body_profile": manifest.get("body_profile"),
        "controller_key": manifest.get("controller_key"),
        "controller_revision": manifest.get("controller_revision"),
        "task_id": manifest.get("task_id"),
        "task_version": manifest.get("task_version"),
        "horizon_s": horizon,
        "seeds": sorted(seeds),
        "status": status,
        "evidence_state": evidence_state,
        "evidence": dict(evidence),
    }
    if seed_policy_id is not None:
        normalized["seed_policy_id"] = seed_policy_id
        normalized["seed_policy_sha256"] = seed_policy_digest
    normalized["protocol_check"] = protocol_check
    if isinstance(results, Mapping):
        normalized["results"] = dict(results)
        normalized["accounting_unit"] = results.get("unit", manifest.get("accounting_unit", "seed"))
    return {"schema_version": 1, "status": "passed" if not errors else "failed",
            "errors": errors, "normalized": normalized}
