"""Stable identities and binding checks for community benchmark protocols.

``task_registry`` is the human-maintained source of protocol definitions.  This
module adds the missing machine-facing boundary: a canonical digest for each
protocol and a cheap preflight that checks a controller/body capability set before
an expensive rollout is requested.  It deliberately does not inspect a simulator
or claim that a trial succeeded.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .task_registry import TASKS_V1, TaskSpec, get_task

__all__ = [
    "PROTOCOL_SCHEMA",
    "protocol_digest",
    "protocol_manifest",
    "protocol_record",
    "validate_protocol_binding",
]

PROTOCOL_SCHEMA = "openmotion.protocol_registry.v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def protocol_record(task: str | TaskSpec) -> dict[str, Any]:
    """Return the canonical protocol record used for hashing and evidence pins."""
    spec = get_task(task) if isinstance(task, str) else task
    if not isinstance(spec, TaskSpec):
        raise TypeError("task must be a task id or TaskSpec")
    record = spec.as_dict()
    # A task definition has historically been versioned by the registry itself.
    # Keep the explicit protocol version in the derived record without changing
    # the older TaskSpec constructor/API.
    record["protocol_version"] = "v1"
    record["protocol_schema"] = PROTOCOL_SCHEMA
    return record


def protocol_digest(task: str | TaskSpec) -> str:
    """Return the SHA-256 identity of one frozen protocol definition."""
    return hashlib.sha256(_canonical(protocol_record(task))).hexdigest()


def _registry_records() -> list[dict[str, Any]]:
    records = []
    for spec in sorted(TASKS_V1, key=lambda item: item.task_id):
        row = protocol_record(spec)
        row["protocol_sha256"] = protocol_digest(spec)
        records.append(row)
    return records


def protocol_manifest() -> dict[str, Any]:
    """Return a complete, deterministic manifest suitable for evidence metadata."""
    records = _registry_records()
    digest = hashlib.sha256(_canonical(records)).hexdigest()
    return {
        "schema": PROTOCOL_SCHEMA,
        "registry_sha256": digest,
        "protocols": records,
        "interpretation": (
            "Protocol identity and compatibility preflight only; this manifest "
            "contains no execution or success result."
        ),
    }


def _finite_number(value: Any) -> bool:
    # bool is an int subclass but is not a meaningful physical command.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_protocol_binding(
    task: str | TaskSpec,
    *,
    capabilities: Sequence[str] | None = None,
    command: Mapping[str, Any] | None = None,
    horizon_s: float | None = None,
) -> dict[str, Any]:
    """Check a proposed adapter binding against one protocol.

    Missing capabilities and command fields are actionable errors.  Extra
    capabilities/command keys are retained as warnings because plugins may expose
    additional sensors or tuning knobs.  The return value is JSON-serialisable and
    includes the digest that should be copied into a cohort manifest.
    """
    spec = get_task(task) if isinstance(task, str) else task
    if not isinstance(spec, TaskSpec):
        raise TypeError("task must be a task id or TaskSpec")
    supplied_caps = {str(item) for item in (capabilities or ())}
    supplied_command = command or {}
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(supplied_command, Mapping):
        errors.append("command must be a mapping")
        supplied_command = {}
    missing_caps = sorted(set(spec.required_capabilities) - supplied_caps)
    if missing_caps:
        errors.append(f"missing required capabilities: {missing_caps}")
    missing_fields = [field for field in spec.command_fields if field not in supplied_command]
    if missing_fields:
        errors.append(f"missing command fields: {missing_fields}")
    for field, value in supplied_command.items():
        if field in spec.command_fields and not _finite_number(value):
            errors.append(f"command.{field} must be a finite number")
    extra_fields = sorted(set(supplied_command) - set(spec.command_fields))
    if extra_fields:
        warnings.append(f"extra command fields retained: {extra_fields}")
    if horizon_s is not None and (not _finite_number(horizon_s) or horizon_s <= 0):
        errors.append("horizon_s must be a positive finite number")
    if spec.status == "benchmark_runtime" and not spec.runtime_key:
        errors.append("benchmark_runtime protocol has no runtime_key")
    record = protocol_record(spec)
    return {
        "schema": PROTOCOL_SCHEMA,
        "status": "passed" if not errors else "failed",
        "task_id": spec.task_id,
        "protocol_version": record["protocol_version"],
        "protocol_sha256": protocol_digest(spec),
        "required_capabilities": list(spec.required_capabilities),
        "missing_capabilities": missing_caps,
        "errors": errors,
        "warnings": warnings,
    }
